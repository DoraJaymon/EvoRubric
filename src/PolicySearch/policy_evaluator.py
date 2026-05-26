"""Evaluate decision policies on literature trace samples."""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.evaluator import LiteratureTraceEvaluator
from src.llm_client import LLMClient

from .policy_renderer import render_user_prompt
from .policy_schema import DecisionPolicy

logger = logging.getLogger(__name__)


@dataclass
class PolicyEvaluation:
    """Predictions and metrics for one evaluated policy."""

    policy_name: str
    predictions: List[Dict[str, Any]]
    ground_truth: List[Dict[str, Any]]
    source_mapping: Dict[str, str]
    metrics_by_source: Dict[str, Dict[str, float]]
    failed_sample_ids: List[str] = field(default_factory=list)

    def primary_metrics(self, source: str) -> Dict[str, float]:
        return self.metrics_by_source.get(source, {})


class PolicyEvaluator:
    """Runs a rendered decision policy through the LLM and computes metrics."""

    def __init__(
        self,
        llm_client: LLMClient,
        threshold: float = 0.95,
        concurrency: int = 3,
        max_retries: int = 2,
        retry_delay: float = 1.0,
    ):
        self.llm_client = llm_client
        self.threshold = threshold
        self.concurrency = concurrency
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.metric_evaluator = LiteratureTraceEvaluator(threshold=threshold)

    async def evaluate(
        self,
        policy: DecisionPolicy,
        samples: List[Dict[str, Any]],
    ) -> PolicyEvaluation:
        ground_truth, source_mapping = self._build_ground_truth(samples)
        predictions: List[Dict[str, Any]] = []
        failed_ids: List[str] = []
        semaphore = asyncio.Semaphore(self.concurrency)

        async def run_one(sample: Dict[str, Any]) -> Tuple[bool, str, List[Dict[str, Any]]]:
            async with semaphore:
                return await self._evaluate_sample_with_retry(policy, sample)

        results = await asyncio.gather(*(run_one(sample) for sample in samples))
        for success, sample_id, sample_predictions in results:
            predictions.extend(sample_predictions)
            if not success:
                failed_ids.append(sample_id)

        raw_metrics = self.metric_evaluator.compute_metrics_by_source(
            predictions, ground_truth, source_mapping
        )
        metrics_by_source = {
            source: {
                "map": metrics.map_score,
                "ndcg@5": metrics.ndcg_5,
                "ndcg@10": metrics.ndcg_10,
                "mrr": metrics.mrr,
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
            }
            for source, metrics in raw_metrics.items()
        }

        return PolicyEvaluation(
            policy_name=policy.name,
            predictions=predictions,
            ground_truth=ground_truth,
            source_mapping=source_mapping,
            metrics_by_source=metrics_by_source,
            failed_sample_ids=failed_ids,
        )

    async def _evaluate_sample_with_retry(
        self,
        policy: DecisionPolicy,
        sample: Dict[str, Any],
        retry_count: int = 0,
    ) -> Tuple[bool, str, List[Dict[str, Any]]]:
        try:
            return await self._evaluate_sample(policy, sample)
        except Exception as exc:
            if retry_count < self.max_retries:
                await asyncio.sleep(self.retry_delay)
                return await self._evaluate_sample_with_retry(policy, sample, retry_count + 1)

            logger.warning("Policy evaluation failed for %s: %s", sample.get("id"), exc)
            fallback = []
            for ref in sample.get("refs", []):
                fallback.append({
                    "sample_id": sample.get("id"),
                    "ref_id": ref.get("rid"),
                    "score": 0.0,
                    "raw_label": 0,
                    "raw_response": f"ERROR: {exc}",
                    "policy_name": policy.name,
                })
            return False, sample.get("id", ""), fallback

    async def _evaluate_sample(
        self,
        policy: DecisionPolicy,
        sample: Dict[str, Any],
    ) -> Tuple[bool, str, List[Dict[str, Any]]]:
        sample_id = sample["id"]
        refs = sample.get("refs", [])
        refs_text = self._format_refs(refs)
        user_prompt = render_user_prompt(
            policy=policy,
            main_text=sample.get("main_text", ""),
            refs_text=refs_text,
            num_refs=len(refs),
        )
        response = await self.llm_client.async_call(
            system_prompt=policy.system_prompt,
            user_prompt=user_prompt,
        )
        raw_scores = self._extract_raw_scores(response, len(refs), policy.score_pattern)
        normalized = self._normalize_scores(raw_scores, policy.score_range)

        predictions = []
        for ref, raw_label, score in zip(refs, raw_scores, normalized):
            predictions.append({
                "sample_id": sample_id,
                "ref_id": ref["rid"],
                "score": score,
                "raw_label": raw_label,
                "raw_response": response,
                "policy_name": policy.name,
            })
        return True, sample_id, predictions

    def _format_refs(self, refs: List[Dict[str, Any]]) -> str:
        lines = []
        for idx, ref in enumerate(refs, 1):
            year = ref.get("year", "N/A")
            rid = ref.get("rid", "")
            lines.append(f"[{idx}] ID: {rid} | Year: {year}")
            lines.append(str(ref.get("ref_text", "")).strip())
            lines.append("")
        return "\n".join(lines)

    def _extract_raw_scores(self, response: str, num_refs: int, pattern: str) -> List[float]:
        match = re.search(pattern, response, re.IGNORECASE)
        if not match:
            return [0.0] * num_refs

        scores = []
        for value in match.group(1).split(","):
            value = value.strip()
            if not value:
                continue
            try:
                scores.append(float(value))
            except ValueError:
                scores.append(0.0)

        if len(scores) < num_refs:
            scores.extend([0.0] * (num_refs - len(scores)))
        elif len(scores) > num_refs:
            scores = scores[:num_refs]
        return scores

    def _normalize_scores(self, scores: List[float], score_range: Tuple[int, int]) -> List[float]:
        min_score, max_score = score_range
        if max_score <= min_score:
            return [min(max(score, 0.0), 1.0) for score in scores]
        return [
            min(max((score - min_score) / (max_score - min_score), 0.0), 1.0)
            for score in scores
        ]

    def _build_ground_truth(self, samples: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
        ground_truth = []
        source_mapping = {}
        for sample in samples:
            sample_id = sample["id"]
            source_mapping[sample_id] = sample["source"]
            for ref in sample.get("refs", []):
                ground_truth.append({
                    "sample_id": sample_id,
                    "ref_id": ref["rid"],
                    "label": ref["label"],
                })
        return ground_truth, source_mapping
