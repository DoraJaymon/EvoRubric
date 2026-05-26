"""Run batch-level decision policy search.

Usage:
    python -m src.PolicySearch.run_policy_search --config configs/policy_search_pst.yaml
    python -m src.PolicySearch.run_policy_search --human-guidance "Pay attention to methodology inheritance."
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.PolicySearch.policy_search import run_policy_search


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run decision policy search for literature tracing")
    parser.add_argument("--config", default="configs/policy_search_pst.yaml", help="Policy search YAML config")
    parser.add_argument("--output-dir", default=None, help="Override output directory")
    parser.add_argument("--rounds", type=int, default=None, help="Override search.max_rounds")
    parser.add_argument("--feedback-sample-min", type=int, default=None, help="Override data.feedback_sample_min")
    parser.add_argument("--feedback-sample-max", type=int, default=None, help="Override data.feedback_sample_max")
    parser.add_argument("--selection-samples-per-round", type=int, default=None, help="Override data.selection_samples_per_round")
    parser.add_argument("--selection-pool-samples", type=int, default=None, help="Override data.selection_pool_samples")
    parser.add_argument("--train-samples", type=int, default=None, help="Legacy alias for data.feedback_sample_min/max")
    parser.add_argument("--dev-samples", type=int, default=None, help="Legacy alias for data.selection_samples_per_round")
    parser.add_argument(
        "--human-guidance",
        action="append",
        default=[],
        help="Additional human guidance to seed the policy; can be repeated",
    )
    parser.add_argument("--guidance-file", default=None, help="Text file with extra human guidance")
    return parser.parse_args()


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def merge_guidance(config: Dict[str, Any], guidance_items: List[str]) -> None:
    if not guidance_items:
        return
    config.setdefault("policy", {})
    existing = list(config["policy"].get("human_guidance") or [])
    existing.extend(item for item in guidance_items if item and item.strip())
    config["policy"]["human_guidance"] = existing


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    if args.rounds is not None:
        config.setdefault("search", {})["max_rounds"] = args.rounds
    if args.feedback_sample_min is not None:
        config.setdefault("data", {})["feedback_sample_min"] = args.feedback_sample_min
    if args.feedback_sample_max is not None:
        config.setdefault("data", {})["feedback_sample_max"] = args.feedback_sample_max
    if args.selection_samples_per_round is not None:
        config.setdefault("data", {})["selection_samples_per_round"] = args.selection_samples_per_round
    if args.selection_pool_samples is not None:
        config.setdefault("data", {})["selection_pool_samples"] = args.selection_pool_samples
    if args.train_samples is not None:
        config.setdefault("data", {})["feedback_sample_min"] = args.train_samples
        config.setdefault("data", {})["feedback_sample_max"] = args.train_samples
    if args.dev_samples is not None:
        config.setdefault("data", {})["selection_samples_per_round"] = args.dev_samples

    extra_guidance = list(args.human_guidance or [])
    if args.guidance_file:
        with open(args.guidance_file, "r", encoding="utf-8") as f:
            extra_guidance.append(f.read().strip())
    merge_guidance(config, extra_guidance)

    logger.info("Starting policy search with config: %s", args.config)
    if extra_guidance:
        logger.info("Using %d additional human guidance item(s)", len(extra_guidance))

    try:
        best_policy = asyncio.run(run_policy_search(config, output_dir=args.output_dir))
    except KeyboardInterrupt:
        logger.warning("Interrupted by user")
        return 1

    logger.info("Best policy: %s", best_policy.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
