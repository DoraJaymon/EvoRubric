"""Feedback case selection for policy search."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .policy_evaluator import PolicyEvaluation


def truncate_text(text: str, max_chars: int = 900) -> str:
    text = " ".join(str(text).split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


@dataclass
class CaseSelectionConfig:
    max_error_cases: int = 6
    max_success_cases: int = 2
    max_text_chars: int = 900
    include_raw_response: bool = False


class FeedbackBuilder:
    """Builds compact feedback from concrete success and failure cases."""

    def __init__(self, source: str = "pst", config: Optional[CaseSelectionConfig] = None):
        self.source = source
        self.config = config or CaseSelectionConfig()

    def build(
        self,
        samples: List[Dict[str, Any]],
        evaluation: PolicyEvaluation,
    ) -> Dict[str, Any]:
        sample_lookup = {sample["id"]: sample for sample in samples}
        pred_lookup = {
            (pred["sample_id"], pred["ref_id"]): pred
            for pred in evaluation.predictions
        }

        buckets = defaultdict(list)
        for sample in samples:
            for ref_idx, ref in enumerate(sample.get("refs", []), 1):
                pred = pred_lookup.get((sample["id"], ref["rid"]))
                if pred is None:
                    continue

                gold = int(ref.get("label", 0))
                raw_label = int(round(float(pred.get("raw_label", 0))))
                bucket = self._bucket_case(gold, raw_label)
                if bucket:
                    buckets[bucket].append(
                        self._format_case(sample_lookup[sample["id"]], ref, ref_idx, pred, gold, raw_label, bucket)
                    )

        case_counts = {
            key: len(value)
            for key, value in buckets.items()
        }
        error_cases = self._select_error_cases(buckets)
        selected = {
            "error_cases": error_cases,
            "success_cases": buckets["success_cases"][: self.config.max_success_cases],
        }

        metrics = evaluation.primary_metrics(self.source)
        return {
            "policy_name": evaluation.policy_name,
            "source": self.source,
            "metrics": metrics,
            "cases": selected,
            "case_counts": case_counts,
        }

    def _select_error_cases(self, buckets: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """Select a compact, mixed set of error cases without exposing many knobs."""
        selected = []
        if self.source == "relish":
            priority = ["over_scored_relevance", "under_scored_relevance", "boundary_errors"]
        else:
            priority = ["false_positive_score2", "false_negative_score2", "boundary_errors"]
        while len(selected) < self.config.max_error_cases:
            added = False
            for bucket_name in priority:
                bucket = buckets[bucket_name]
                if bucket:
                    selected.append(bucket.pop(0))
                    added = True
                    if len(selected) >= self.config.max_error_cases:
                        break
            if not added:
                break
        return selected

    def _bucket_case(self, gold: int, raw_label: int) -> Optional[str]:
        if self.source == "pst":
            # Dataset gold is binary; raw score 2 is the true-source prediction.
            if raw_label == 2 and gold == 0:
                return "false_positive_score2"
            if raw_label < 2 and gold == 1:
                return "false_negative_score2" if raw_label == 0 else "boundary_errors"
            if raw_label == 1 and gold == 0:
                return "boundary_errors"
            if (raw_label == 2 and gold == 1) or (raw_label == 0 and gold == 0):
                return "success_cases"
            return None

        # Relish-style multiclass fallback.
        if raw_label != gold:
            if raw_label > gold:
                return "over_scored_relevance"
            if raw_label < gold:
                return "under_scored_relevance"
            return "boundary_errors"
        return "success_cases"

    def _format_case(
        self,
        sample: Dict[str, Any],
        ref: Dict[str, Any],
        ref_idx: int,
        pred: Dict[str, Any],
        gold: int,
        raw_label: int,
        bucket: str,
    ) -> Dict[str, Any]:
        note = self._case_note(bucket)

        case = {
            "case_type": bucket,
            "sample_id": sample.get("id"),
            "candidate_index": ref_idx,
            "ref_id": ref.get("rid"),
            "target_paper": truncate_text(sample.get("main_text", ""), self.config.max_text_chars),
            "candidate_paper": truncate_text(ref.get("ref_text", ""), self.config.max_text_chars),
            "gold_label": gold,
            "predicted_score": raw_label,
            "note": note,
        }
        if self.config.include_raw_response:
            case["raw_response"] = truncate_text(pred.get("raw_response", ""), self.config.max_text_chars)
        return case

    def _case_note(self, bucket: str) -> str:
        if self.source == "relish":
            notes = {
                "over_scored_relevance": "The policy assigned a relevance score that was too high.",
                "under_scored_relevance": "The policy assigned a relevance score that was too low.",
                "boundary_errors": "The policy confused a boundary between adjacent relevance levels.",
                "success_cases": "This behavior was correct and should be preserved.",
            }
        else:
            notes = {
                "false_positive_score2": "The policy over-scored this candidate as a true source.",
                "false_negative_score2": "The policy missed or under-scored a true source.",
                "boundary_errors": "The policy confused a boundary between adjacent score meanings.",
                "success_cases": "This behavior was correct and should be preserved.",
            }
        return notes.get(bucket, "")
