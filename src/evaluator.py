"""
Metrics Evaluator for Literature Trace Task.
"""

from dataclasses import dataclass
from typing import List, Dict, Any
import numpy as np
from collections import defaultdict


@dataclass
class MetricsResult:
    """Evaluation metrics result for one source."""
    source: str                   # "pst" or "relish"
    map_score: float              # Mean Average Precision
    ndcg_5: float                 # nDCG@5
    ndcg_10: float                # nDCG@10
    mrr: float                    # Mean Reciprocal Rank
    precision: float
    recall: float
    f1: float


class LiteratureTraceEvaluator:
    """Evaluator for literature trace metrics."""

    def __init__(self, threshold: float = 0.5):
        """
        Initialize evaluator.

        Args:
            threshold: Threshold for binary classification (default: 0.5)
        """
        self.threshold = threshold

    def compute_metrics_by_source(
        self,
        predictions: List[Dict[str, Any]],
        ground_truth: List[Dict[str, Any]],
        source_mapping: Dict[str, str]  # sample_id -> source
    ) -> Dict[str, MetricsResult]:
        """
        Compute evaluation metrics grouped by source.

        Args:
            predictions: List of dicts with keys: sample_id, ref_id, score
            ground_truth: List of dicts with keys: sample_id, ref_id, label
            source_mapping: Dict mapping sample_id to source ("pst" or "relish")

        Returns:
            Dict mapping source to MetricsResult
        """
        results = {}

        for source in ["pst", "relish"]:
            # Filter by source
            source_samples = {
                sid for sid, src in source_mapping.items() if src == source
            }

            if not source_samples:
                continue

            filtered_preds = [
                p for p in predictions if p["sample_id"] in source_samples
            ]
            filtered_gt = [
                g for g in ground_truth if g["sample_id"] in source_samples
            ]

            if not filtered_preds or not filtered_gt:
                continue

            # Compute metrics for this source
            map_score = self._compute_map_for_source(filtered_preds, filtered_gt)
            ndcg_5 = self._compute_ndcg_for_source(filtered_preds, filtered_gt, k=5)
            ndcg_10 = self._compute_ndcg_for_source(filtered_preds, filtered_gt, k=10)
            mrr = self._compute_mrr_for_source(filtered_preds, filtered_gt)
            precision, recall, f1 = self._compute_binary_metrics(filtered_preds, filtered_gt, source)

            results[source] = MetricsResult(
                source=source,
                map_score=map_score,
                ndcg_5=ndcg_5,
                ndcg_10=ndcg_10,
                mrr=mrr,
                precision=precision,
                recall=recall,
                f1=f1
            )

        return results

    def _compute_map_for_source(
        self,
        predictions: List[Dict],
        ground_truth: List[Dict]
    ) -> float:
        """Compute MAP for one source."""
        pred_by_sample = self._group_by_sample(predictions, value_key="score")
        gt_by_sample = self._group_by_sample(ground_truth, value_key="label")
        return self._compute_map(pred_by_sample, gt_by_sample)

    def _compute_ndcg_for_source(
        self,
        predictions: List[Dict],
        ground_truth: List[Dict],
        k: int
    ) -> float:
        """Compute nDCG@k for one source."""
        pred_by_sample = self._group_by_sample(predictions, value_key="score")
        gt_by_sample = self._group_by_sample(ground_truth, value_key="label")
        return self._compute_ndcg(pred_by_sample, gt_by_sample, k)

    def _compute_mrr_for_source(
        self,
        predictions: List[Dict],
        ground_truth: List[Dict]
    ) -> float:
        """Compute MRR for one source."""
        pred_by_sample = self._group_by_sample(predictions, value_key="score")
        gt_by_sample = self._group_by_sample(ground_truth, value_key="label")
        return self._compute_mrr(pred_by_sample, gt_by_sample)

    def _group_by_sample(
        self,
        data: List[Dict],
        value_key: str
    ) -> Dict[str, List[tuple]]:
        """
        Group data by sample_id.

        Args:
            data: List of data items
            value_key: Key to extract value (score or label)

        Returns:
            Dict mapping sample_id to list of (ref_id, value) tuples
        """
        grouped = defaultdict(list)
        for item in data:
            grouped[item["sample_id"]].append(
                (item["ref_id"], item[value_key])
            )
        return grouped

    def _compute_map(
        self,
        pred_by_sample: Dict,
        gt_by_sample: Dict
    ) -> float:
        """Compute Mean Average Precision."""
        aps = []

        for sample_id, preds in pred_by_sample.items():
            if sample_id not in gt_by_sample:
                continue

            # Sort by predicted score (descending)
            sorted_preds = sorted(preds, key=lambda x: x[1], reverse=True)

            # Get ground truth positives
            gt_positives = {ref_id for ref_id, label in gt_by_sample[sample_id] if label == 1}

            if not gt_positives:
                continue

            # Compute AP
            hits = 0
            precision_sum = 0.0

            for rank, (ref_id, score) in enumerate(sorted_preds, 1):
                if ref_id in gt_positives:
                    hits += 1
                    precision_sum += hits / rank

            ap = precision_sum / len(gt_positives)
            aps.append(ap)

        return np.mean(aps) if aps else 0.0

    def _compute_ndcg(
        self,
        pred_by_sample: Dict,
        gt_by_sample: Dict,
        k: int
    ) -> float:
        """Compute nDCG@k."""
        ndcgs = []

        for sample_id, preds in pred_by_sample.items():
            if sample_id not in gt_by_sample:
                continue

            # Sort by predicted score (descending) and take top k
            sorted_preds = sorted(preds, key=lambda x: x[1], reverse=True)[:k]

            # Build ground truth label dict
            gt_dict = {ref_id: label for ref_id, label in gt_by_sample[sample_id]}

            # Compute DCG
            dcg = 0.0
            for rank, (ref_id, score) in enumerate(sorted_preds, 1):
                rel = gt_dict.get(ref_id, 0)
                dcg += (2 ** rel - 1) / np.log2(rank + 1)

            # Compute ideal DCG
            ideal_rels = sorted([label for _, label in gt_by_sample[sample_id]], reverse=True)[:k]
            idcg = sum(
                (2 ** rel - 1) / np.log2(rank + 1)
                for rank, rel in enumerate(ideal_rels, 1)
            )

            ndcg = dcg / idcg if idcg > 0 else 0.0
            ndcgs.append(ndcg)

        return np.mean(ndcgs) if ndcgs else 0.0

    def _compute_mrr(
        self,
        pred_by_sample: Dict,
        gt_by_sample: Dict
    ) -> float:
        """Compute Mean Reciprocal Rank."""
        rrs = []

        for sample_id, preds in pred_by_sample.items():
            if sample_id not in gt_by_sample:
                continue

            # Sort by predicted score (descending)
            sorted_preds = sorted(preds, key=lambda x: x[1], reverse=True)

            # Get ground truth positives
            gt_positives = {ref_id for ref_id, label in gt_by_sample[sample_id] if label == 1}

            # Find rank of first positive
            for rank, (ref_id, score) in enumerate(sorted_preds, 1):
                if ref_id in gt_positives:
                    rrs.append(1.0 / rank)
                    break
            else:
                rrs.append(0.0)

        return np.mean(rrs) if rrs else 0.0

    def _compute_binary_metrics(
        self,
        predictions: List[Dict],
        ground_truth: List[Dict],
        source: str = "pst"
    ) -> tuple:
        """Compute precision, recall, F1."""
        # Build ground truth lookup
        gt_lookup = {
            (item["sample_id"], item["ref_id"]): item["label"]
            for item in ground_truth
        }

        tp = fp = fn = 0

        for pred in predictions:
            key = (pred["sample_id"], pred["ref_id"])
            pred_positive = pred["score"] >= self.threshold
            actual_label = gt_lookup.get(key, 0)
            if source == "relish":
                actual_positive = actual_label >= 1
            else:
                actual_positive = actual_label == 1

            if pred_positive and actual_positive:
                tp += 1
            elif pred_positive and not actual_positive:
                fp += 1
            elif not pred_positive and actual_positive:
                fn += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return precision, recall, f1

if __name__ == "__main__":
    # Test evaluator
    evaluator = LiteratureTraceEvaluator(threshold=0.5)

    # Dummy data
    predictions = [
        {"sample_id": "s1", "ref_id": "r1", "score": 0.9},
        {"sample_id": "s1", "ref_id": "r2", "score": 0.3},
        {"sample_id": "s1", "ref_id": "r3", "score": 0.7},
    ]

    ground_truth = [
        {"sample_id": "s1", "ref_id": "r1", "label": 1},
        {"sample_id": "s1", "ref_id": "r2", "label": 0},
        {"sample_id": "s1", "ref_id": "r3", "label": 1},
    ]

    metrics = evaluator.compute_metrics(predictions, ground_truth)
    print("Metrics:", metrics)
