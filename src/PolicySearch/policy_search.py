"""Batch-level policy search for literature trace scoring prompts."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from src.data_loader import load_literature_trace_data
from src.llm_client import LLMClient, LLMConfig

from .action_proposer import ActionProposer
from .policy_actions import PolicyEditor
from .policy_evaluator import PolicyEvaluation, PolicyEvaluator
from .policy_feedback import CaseSelectionConfig, FeedbackBuilder
from .policy_renderer import (
    load_seed_policy,
    render_prompt_config,
)
from .policy_schema import DecisionPolicy

logger = logging.getLogger(__name__)


class PolicySearchRunner:
    """Runs feedback-driven policy search over lightweight decision policies.

    The runner keeps a small set of active policies. Each round asks the LLM to
    propose bounded edit bundles from concrete feedback cases, evaluates every
    child on the same round selection batch as its parents, and keeps the best
    policies for the next round.
    """

    def __init__(self, config: Dict[str, Any], output_dir: Optional[str] = None):
        self.config = config
        self.source = config.get("task", "pst")
        self.output_dir = Path(output_dir or self._default_output_dir())
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.llm_client = self._build_llm_client()
        self.evaluator = PolicyEvaluator(
            llm_client=self.llm_client,
            threshold=config.get("evaluation", {}).get("threshold", 0.95),
            concurrency=config.get("execution", {}).get("max_workers", 3),
            max_retries=config.get("execution", {}).get("max_retries", 2),
            retry_delay=config.get("execution", {}).get("retry_delay", 1.0),
        )
        self.action_proposer = ActionProposer(
            llm_client=self.llm_client,
            max_tokens=config.get("action_proposer", {}).get("max_tokens", 2048),
            temperature=config.get("action_proposer", {}).get("temperature", 0.4),
            use_feedback=config.get("action_proposer", {}).get("use_feedback", True),
        )
        self.editor = PolicyEditor()
        self.history: List[Dict[str, Any]] = []
        self.evaluation_records: List[Dict[str, Any]] = []
        self.evaluation_log_path = self.output_dir / "all_evaluations.jsonl"

    async def run(self) -> DecisionPolicy:
        feedback_pool, selection_pool = self._load_data()
        seed_policy = self._load_seed_policy()
        self._save_policy(seed_policy, "seed")

        initial_selection_data = self._sample_selection_data(selection_pool, "initial")
        self._save_sample_ids("initial_selection_sample_ids.json", initial_selection_data)

        logger.info("Evaluating seed policy on initial selection batch (%d samples)", len(initial_selection_data))
        seed_eval = await self.evaluator.evaluate(seed_policy, initial_selection_data)
        seed_objective = self._objective(seed_eval)
        self._record_evaluation(
            stage="seed_selection",
            evaluation=seed_eval,
            sample_count=len(initial_selection_data),
            sample_ids=self._sample_ids(initial_selection_data),
            objective=seed_objective,
        )

        active_policies = [{
            "policy": seed_policy,
            "selection_eval": seed_eval,
            "objective": seed_objective,
        }]

        max_rounds = self.config.get("search", {}).get("max_rounds", 3)
        survivor_count = self._search_int("survivor_count", "beam_size", 2)
        active_policies = await self._initialize_population(
            seed_policy=seed_policy,
            seed_item=active_policies[0],
            feedback_pool=feedback_pool,
            selection_data=initial_selection_data,
            survivor_count=survivor_count,
        )

        edit_bundles_per_policy = self._search_int("edit_bundles_per_policy", "bundles_per_parent", 4)
        max_actions_per_bundle = self.config.get("search", {}).get("max_actions_per_bundle", 3)
        round_bests = []

        for round_idx in range(1, max_rounds + 1):
            logger.info("Starting policy-search round %d", round_idx)
            round_dir = self.output_dir / f"round_{round_idx:02d}"
            round_dir.mkdir(exist_ok=True)
            selection_data = self._sample_selection_data(selection_pool, f"round_{round_idx}")
            self._save_sample_ids(round_dir / "selection_sample_ids.json", selection_data, explicit_path=True)

            candidates = []
            evaluated_parents = []
            for parent_idx, parent in enumerate(active_policies):
                parent_policy: DecisionPolicy = parent["policy"]
                logger.info("Evaluating parent %s on round selection batch", parent_policy.name)
                parent_selection_eval = await self.evaluator.evaluate(parent_policy, selection_data)
                parent_objective = self._objective(parent_selection_eval)
                self._record_evaluation(
                    stage="parent_selection",
                    evaluation=parent_selection_eval,
                    sample_count=len(selection_data),
                    sample_ids=self._sample_ids(selection_data),
                    round_idx=round_idx,
                    parent=parent_policy.name,
                    objective=parent_objective,
                )
                evaluated_parents.append({
                    "policy": parent_policy,
                    "selection_eval": parent_selection_eval,
                    "objective": parent_objective,
                })

                feedback_data = self._sample_feedback_data(feedback_pool, parent_policy.name, round_idx)
                self._save_sample_ids(
                    round_dir / f"feedback_sample_ids_parent_{parent_idx}.json",
                    feedback_data,
                    explicit_path=True,
                )
                logger.info("Evaluating parent %s on feedback batch", parent_policy.name)
                feedback_eval = await self.evaluator.evaluate(parent_policy, feedback_data)
                self._record_evaluation(
                    stage="parent_feedback",
                    evaluation=feedback_eval,
                    sample_count=len(feedback_data),
                    sample_ids=self._sample_ids(feedback_data),
                    round_idx=round_idx,
                    parent=parent_policy.name,
                )
                feedback = self._build_feedback(
                    feedback_data,
                    feedback_eval,
                    selection_summary=self._selection_summary(parent_selection_eval, parent_objective),
                )
                self._save_json(round_dir / f"feedback_parent_{parent_idx}.json", feedback)

                bundles, raw_action_response = await self.action_proposer.propose_bundles(
                    policy=parent_policy,
                    feedback=feedback,
                    num_bundles=edit_bundles_per_policy,
                    max_actions_per_bundle=max_actions_per_bundle,
                    return_raw=True,
                )
                self._save_text(round_dir / f"edit_raw_parent_{parent_idx}.txt", raw_action_response)
                self._save_json(round_dir / f"edit_bundles_parent_{parent_idx}.json", [bundle.to_dict() for bundle in bundles])

                for bundle_idx, bundle in enumerate(bundles):
                    child_name = f"policy_r{round_idx:02d}_p{parent_idx}_b{bundle_idx}"
                    result = self.editor.apply_many(parent_policy, bundle.actions, name=child_name)
                    if not result.applied or result.policy is None:
                        logger.info("Skipping invalid edit bundle: %s", result.reason)
                        continue

                    logger.info("Evaluating child policy %s on round selection batch", child_name)
                    selection_eval = await self.evaluator.evaluate(result.policy, selection_data)
                    objective = self._objective(selection_eval)
                    self._record_evaluation(
                        stage="child_selection",
                        evaluation=selection_eval,
                        sample_count=len(selection_data),
                        sample_ids=self._sample_ids(selection_data),
                        round_idx=round_idx,
                        parent=parent_policy.name,
                        objective=objective,
                        extra={
                            "edit_goal": bundle.mutation_goal,
                            "bundle_index": bundle_idx,
                        },
                    )

                    candidate = {
                        "policy": result.policy,
                        "selection_eval": selection_eval,
                        "objective": objective,
                        "parent": parent_policy.name,
                        "bundle": bundle,
                    }
                    candidates.append(candidate)
                    self._save_candidate(round_dir, candidate)

            if not candidates:
                logger.warning("No valid candidates produced in round %d; stopping", round_idx)
                break

            combined = evaluated_parents + candidates
            combined.sort(key=lambda item: item["objective"], reverse=True)
            active_policies = combined[:survivor_count]
            round_bests.append(active_policies[0])

            round_summary = {
                "round": round_idx,
                "active_policies": [
                    {
                        "policy": item["policy"].name,
                        "objective": item["objective"],
                        "metrics": item["selection_eval"].primary_metrics(self.source),
                    }
                    for item in active_policies
                ],
            }
            self.history.append(round_summary)
            self._save_json(round_dir / "round_summary.json", round_summary)
            self._save_json(self.output_dir / "search_history.json", self.history)

        best = max(active_policies, key=lambda item: item["objective"])
        final_summaries = []
        if self.config.get("evaluation", {}).get("final_selection_pool_eval", True):
            final_top_k = int(self.config.get("evaluation", {}).get("final_top_k", 2))
            final_candidate_source = self.config.get("evaluation", {}).get(
                "final_candidate_source",
                "round_bests",
            )
            if final_candidate_source == "round_bests" and round_bests:
                candidate_pool = round_bests
            else:
                candidate_pool = active_policies
            final_candidates = self._dedupe_policy_items(
                sorted(candidate_pool, key=lambda item: item["objective"], reverse=True)
            )[:final_top_k]
            for rank, item in enumerate(final_candidates, 1):
                policy = item["policy"]
                logger.info("Evaluating final top-%d policy %s on full selection pool", rank, policy.name)
                final_eval = await self.evaluator.evaluate(policy, selection_pool)
                final_objective = self._objective(final_eval)
                self._record_evaluation(
                    stage="best_selection_pool",
                    evaluation=final_eval,
                    sample_count=len(selection_pool),
                    sample_ids=self._sample_ids(selection_pool),
                    objective=final_objective,
                    extra={"final_rank": rank},
                )
                self._save_evaluation(final_eval, self.output_dir / f"best_top{rank}_selection_pool_evaluation.json")
                final_summaries.append({
                    "rank": rank,
                    "policy": policy.name,
                    "candidate_source": final_candidate_source,
                    "round_selection_objective": item["objective"],
                    "round_selection_metrics": item["selection_eval"].primary_metrics(self.source),
                    "selection_pool_objective": final_objective,
                    "selection_pool_metrics": final_eval.primary_metrics(self.source),
                })

        self._save_policy(best["policy"], "best_policy")
        self._save_evaluation(best["selection_eval"], self.output_dir / "best_selection_evaluation.json")
        self._save_json(
            self.output_dir / "best_summary.json",
            {
                "policy": best["policy"].name,
                "objective": best["objective"],
                "metrics": best["selection_eval"].primary_metrics(self.source),
                "final_selection_pool": final_summaries,
            },
        )
        return best["policy"]

    async def _initialize_population(
        self,
        seed_policy: DecisionPolicy,
        seed_item: Dict[str, Any],
        feedback_pool: List[Dict[str, Any]],
        selection_data: List[Dict[str, Any]],
        survivor_count: int,
    ) -> List[Dict[str, Any]]:
        """Optionally create and evaluate an initial batch of edited policies."""
        search_config = self.config.get("search", {})
        initial_policy_count = self._search_int("initial_policy_count", "initial_population_size", 1)
        if initial_policy_count <= 1:
            return [seed_item]

        init_dir = self.output_dir / "initial_population"
        init_dir.mkdir(exist_ok=True)
        num_bundles = initial_policy_count - 1
        max_actions = search_config.get(
            "initial_max_actions_per_bundle",
            search_config.get("max_actions_per_bundle", 3),
        )

        logger.info("Creating initial policy population with %d edited policies", num_bundles)
        feedback_data = self._sample_feedback_data(feedback_pool, seed_policy.name, 0)
        self._save_sample_ids(init_dir / "feedback_sample_ids_seed.json", feedback_data, explicit_path=True)
        feedback_eval = await self.evaluator.evaluate(seed_policy, feedback_data)
        self._record_evaluation(
            stage="initial_seed_feedback",
            evaluation=feedback_eval,
            sample_count=len(feedback_data),
            sample_ids=self._sample_ids(feedback_data),
            parent=seed_policy.name,
        )
        feedback = self._build_feedback(
            feedback_data,
            feedback_eval,
            selection_summary=self._selection_summary(seed_item["selection_eval"], seed_item["objective"]),
        )
        self._save_json(init_dir / "feedback_seed.json", feedback)

        bundles, raw_action_response = await self.action_proposer.propose_bundles(
            policy=seed_policy,
            feedback=feedback,
            num_bundles=num_bundles,
            max_actions_per_bundle=max_actions,
            return_raw=True,
        )
        self._save_text(init_dir / "edit_raw_seed.txt", raw_action_response)
        self._save_json(init_dir / "edit_bundles_seed.json", [bundle.to_dict() for bundle in bundles])

        population = [seed_item]
        for bundle_idx, bundle in enumerate(bundles):
            child_name = f"policy_init_b{bundle_idx}"
            result = self.editor.apply_many(seed_policy, bundle.actions, name=child_name)
            if not result.applied or result.policy is None:
                logger.info("Skipping invalid initial edit bundle: %s", result.reason)
                continue

            logger.info("Evaluating initial child policy %s", child_name)
            selection_eval = await self.evaluator.evaluate(result.policy, selection_data)
            objective = self._objective(selection_eval)
            self._record_evaluation(
                stage="initial_child_selection",
                evaluation=selection_eval,
                sample_count=len(selection_data),
                sample_ids=self._sample_ids(selection_data),
                parent=seed_policy.name,
                objective=objective,
                extra={
                    "edit_goal": bundle.mutation_goal,
                    "bundle_index": bundle_idx,
                },
            )
            candidate = {
                "policy": result.policy,
                "selection_eval": selection_eval,
                "objective": objective,
                "parent": seed_policy.name,
                "bundle": bundle,
            }
            population.append(candidate)
            self._save_candidate(init_dir, candidate)

        population.sort(key=lambda item: item["objective"], reverse=True)
        selected = population[:survivor_count]
        self._save_json(
            init_dir / "initial_population_summary.json",
            {
                "selected_active_policies": [
                    {
                        "policy": item["policy"].name,
                        "objective": item["objective"],
                        "metrics": item["selection_eval"].primary_metrics(self.source),
                    }
                    for item in selected
                ],
                "population": [
                    {
                        "policy": item["policy"].name,
                        "objective": item["objective"],
                        "metrics": item["selection_eval"].primary_metrics(self.source),
                    }
                    for item in population
                ],
            },
        )
        return selected

    def _load_data(self):
        data_config = self.config.get("data", {})
        min_samples = data_config.get("min_samples_per_policy", 10)
        feedback_pool_samples = data_config.get("feedback_pool_samples")
        selection_pool_samples = data_config.get(
            "selection_pool_samples",
            data_config.get("dev_samples", 24),
        )
        feedback_min = data_config.get(
            "feedback_sample_min",
            data_config.get("feedback_samples", data_config.get("train_samples", 10)),
        )
        if feedback_min is not None and feedback_min < min_samples:
            logger.warning(
                "feedback_sample_min=%s is below min_samples_per_policy=%s; using %s",
                feedback_min,
                min_samples,
                min_samples,
            )
            data_config["feedback_sample_min"] = min_samples
        selection_per_round = data_config.get(
            "selection_samples_per_round",
            data_config.get("selection_samples", selection_pool_samples),
        )
        if selection_per_round is not None and selection_per_round < min_samples:
            logger.warning(
                "selection_samples_per_round=%s is below min_samples_per_policy=%s; using %s",
                selection_per_round,
                min_samples,
                min_samples,
            )
            data_config["selection_samples_per_round"] = min_samples
        feedback_pool, selection_pool = load_literature_trace_data(
            dataset_path=data_config.get("dataset_path", "data/literature_trace_dataset.json"),
            source=self.source,
            train_split=data_config.get("feedback_split", data_config.get("train_split", "train")),
            val_split=data_config.get("selection_split", data_config.get("dev_split", "test")),
            max_train=feedback_pool_samples,
            max_val=selection_pool_samples,
            max_refs_per_sample=data_config.get("max_refs_per_sample"),
            seed=data_config.get("seed", 42),
        )
        logger.info("Loaded %d feedback-pool samples and %d selection-pool samples", len(feedback_pool), len(selection_pool))
        return feedback_pool, selection_pool

    def _search_int(self, preferred: str, legacy: str, default: int) -> int:
        search_config = self.config.get("search", {})
        return int(search_config.get(preferred, search_config.get(legacy, default)))

    def _dedupe_policy_items(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        deduped = []
        seen = set()
        for item in items:
            policy_name = item["policy"].name
            if policy_name in seen:
                continue
            seen.add(policy_name)
            deduped.append(item)
        return deduped

    def _sample_feedback_data(
        self,
        feedback_pool: List[Dict[str, Any]],
        policy_name: str,
        round_idx: int,
    ) -> List[Dict[str, Any]]:
        data_config = self.config.get("data", {})
        min_count = data_config.get(
            "feedback_sample_min",
            data_config.get("feedback_samples", data_config.get("train_samples", 10)),
        )
        max_count = data_config.get("feedback_sample_max", min_count)
        min_count = min(max(1, int(min_count)), len(feedback_pool))
        max_count = min(max(min_count, int(max_count)), len(feedback_pool))
        rng = self._rng(f"feedback|{round_idx}|{policy_name}")
        count = rng.randint(min_count, max_count)
        return rng.sample(feedback_pool, count)

    def _sample_selection_data(
        self,
        selection_pool: List[Dict[str, Any]],
        key: str,
    ) -> List[Dict[str, Any]]:
        data_config = self.config.get("data", {})
        count = data_config.get(
            "selection_samples_per_round",
            data_config.get("selection_samples", len(selection_pool)),
        )
        count = min(max(1, int(count)), len(selection_pool))
        rng = self._rng(f"selection|{key}")
        return rng.sample(selection_pool, count)

    def _rng(self, key: str) -> random.Random:
        seed = int(self.config.get("data", {}).get("seed", 42))
        digest = hashlib.sha256(f"{seed}|{key}".encode("utf-8")).hexdigest()
        return random.Random(int(digest[:16], 16))

    def _sample_ids(self, samples: List[Dict[str, Any]]) -> List[str]:
        return [str(sample.get("id")) for sample in samples]

    def _save_sample_ids(self, name: Any, samples: List[Dict[str, Any]], explicit_path: bool = False) -> None:
        path = Path(name) if explicit_path else self.output_dir / str(name)
        self._save_json(path, self._sample_ids(samples))

    def _load_seed_policy(self) -> DecisionPolicy:
        policy_config = self.config.get("policy", {})
        seed_policy = policy_config.get("seed_policy")
        if not seed_policy:
            raise ValueError(
                "Anonymous release does not include initial rubrics. "
                "Set policy.seed_policy to a local YAML/JSON seed policy file."
            )
        logger.info("Initializing policy from seed policy file: %s", seed_policy)
        return load_seed_policy(
            path=seed_policy,
            source=self.source,
            name=policy_config.get("name"),
        )

    def _build_llm_client(self) -> LLMClient:
        model_config = self.config.get("model", {})
        api_key = model_config.get("api_key")
        api_key_env = model_config.get("api_key_env")
        if not api_key and api_key_env:
            api_key = os.getenv(api_key_env)
        if not api_key:
            api_key = os.getenv("API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("No API key configured. Set model.api_key, model.api_key_env, API_KEY, or DEEPSEEK_API_KEY.")

        api_base = model_config.get("api_base")
        api_base_env = model_config.get("api_base_env")
        if not api_base and api_base_env:
            api_base = os.getenv(api_base_env)
        if not api_base:
            api_base = os.getenv("API_BASE")
        if not api_base:
            raise ValueError("No API base configured. Set model.api_base or API_BASE.")

        return LLMClient(
            LLMConfig(
                name=model_config.get("name", "deepseek-v3.2"),
                api_base=api_base,
                api_key=api_key,
                temperature=model_config.get("temperature", 0.3),
                max_tokens=model_config.get("max_tokens", 3072),
                timeout=model_config.get("timeout", 60),
            ),
            retry_config={
                "max_retries": self.config.get("execution", {}).get("max_retries", 2),
                "retry_delay": self.config.get("execution", {}).get("retry_delay", 1.0),
                "exponential_backoff": True,
            },
        )

    def _build_feedback(
        self,
        samples: List[Dict[str, Any]],
        evaluation: PolicyEvaluation,
        selection_summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        case_config = self.config.get("feedback", {})
        builder = FeedbackBuilder(
            source=self.source,
            config=CaseSelectionConfig(
                max_error_cases=case_config.get("max_error_cases", 6),
                max_success_cases=case_config.get("max_success_cases", 2),
                max_text_chars=case_config.get("max_text_chars", 900),
                include_raw_response=case_config.get("include_raw_response", False),
            ),
        )
        feedback = builder.build(samples, evaluation)
        eval_feedback_config = self.config.get("evaluation_feedback", {})
        if eval_feedback_config.get("include_summary", True) and selection_summary:
            feedback["selection_summary"] = selection_summary
        return feedback

    def _selection_summary(self, evaluation: PolicyEvaluation, objective: Optional[float] = None) -> Dict[str, Any]:
        return {
            "policy_name": evaluation.policy_name,
            "objective": objective,
            "metrics": evaluation.primary_metrics(self.source),
            "failed_sample_count": len(evaluation.failed_sample_ids),
            "sample_count": len(set(pred.get("sample_id") for pred in evaluation.predictions)),
            "prediction_count": len(evaluation.predictions),
        }

    def _objective(self, evaluation: PolicyEvaluation) -> float:
        metrics = evaluation.primary_metrics(self.source)
        weights = self.config.get("search", {}).get("objective_weights", {})
        return (
            weights.get("map", 1.0) * metrics.get("map", 0.0)
            + weights.get("ndcg@10", 0.5) * metrics.get("ndcg@10", 0.0)
            + weights.get("f1", 0.2) * metrics.get("f1", 0.0)
            + weights.get("mrr", 0.0) * metrics.get("mrr", 0.0)
        )

    def _default_output_dir(self) -> str:
        timestamp = datetime.now().strftime("%m%d_%H%M")
        return str(Path("outputs/policy_search") / f"{self.source}_{timestamp}")

    def _save_candidate(self, round_dir: Path, candidate: Dict[str, Any]) -> None:
        policy = candidate["policy"]
        prefix = policy.name
        evaluation = candidate["selection_eval"]
        self._save_policy(policy, str(round_dir / prefix), explicit_path=True)
        self._save_evaluation(evaluation, round_dir / f"{prefix}_selection_eval.json")
        self._save_json(
            round_dir / f"{prefix}_summary.json",
            {
                "policy": policy.name,
                "objective": candidate["objective"],
                "parent": candidate["parent"],
                "bundle": candidate["bundle"].to_dict(),
                "metrics": evaluation.primary_metrics(self.source),
            },
        )

    def _save_policy(self, policy: DecisionPolicy, name: str, explicit_path: bool = False) -> None:
        base = Path(name) if explicit_path else self.output_dir / name
        base.parent.mkdir(parents=True, exist_ok=True)
        self._save_json(base.with_suffix(".json"), policy.to_dict())
        with open(base.with_suffix(".prompt.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(render_prompt_config(policy), f, allow_unicode=True, sort_keys=False)

    def _save_evaluation(self, evaluation: PolicyEvaluation, path: Path) -> None:
        self._save_json(
            path,
            {
                "policy_name": evaluation.policy_name,
                "metrics_by_source": evaluation.metrics_by_source,
                "failed_sample_ids": evaluation.failed_sample_ids,
                "predictions": evaluation.predictions,
            },
        )

    def _record_evaluation(
        self,
        stage: str,
        evaluation: PolicyEvaluation,
        sample_count: int,
        sample_ids: Optional[List[str]] = None,
        round_idx: Optional[int] = None,
        parent: Optional[str] = None,
        objective: Optional[float] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Persist metrics for every LLM policy evaluation."""
        record = {
            "stage": stage,
            "round": round_idx,
            "policy_name": evaluation.policy_name,
            "parent": parent,
            "sample_count": sample_count,
            "sample_ids": sample_ids or [],
            "failed_sample_ids": evaluation.failed_sample_ids,
            "objective": objective,
            "metrics_by_source": evaluation.metrics_by_source,
        }
        if extra:
            record.update(extra)

        self.evaluation_records.append(record)
        with open(self.evaluation_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._save_json(self.output_dir / "all_evaluations.json", self.evaluation_records)

    def _save_json(self, path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _save_text(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)


async def run_policy_search(config: Dict[str, Any], output_dir: Optional[str] = None) -> DecisionPolicy:
    runner = PolicySearchRunner(config=config, output_dir=output_dir)
    return await runner.run()
