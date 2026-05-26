"""
Data Loader for Literature Trace Dataset.
"""

import json
import random
from typing import List, Dict, Any, Optional
from pathlib import Path


class LiteratureTraceDataLoader:
    """Load and filter literature trace dataset."""

    def __init__(self, dataset_path: str):
        """
        Initialize data loader.

        Args:
            dataset_path: Path to literature_trace_dataset.json
        """
        self.dataset_path = Path(dataset_path)
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

        with open(self.dataset_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

    def load(
        self,
        sources: Optional[List[str]] = None,
        splits: Optional[List[str]] = None,
        max_samples: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Load and filter dataset.

        Args:
            sources: List of sources to include (e.g., ['pst', 'relish'])
            splits: List of splits to include (e.g., ['test', 'train'])
            max_samples: Maximum number of samples to load (for testing)

        Returns:
            List of samples
        """
        filtered_data = self.data

        # Filter by source
        if sources:
            filtered_data = [s for s in filtered_data if s['source'] in sources]

        # Filter by split
        if splits:
            filtered_data = [s for s in filtered_data if s['tag'] in splits]

        # Limit samples
        if max_samples:
            filtered_data = filtered_data[:max_samples]

        return filtered_data

    def sample_from_split(
        self,
        split: str,
        source: str,
        n_samples: int,
        max_refs_per_sample: Optional[int] = None,
        seed: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Sample n_samples from a specific split and source.

        Args:
            split: Split name (e.g., 'train', 'val', 'test')
            source: Source name (e.g., 'pst', 'relish')
            n_samples: Number of samples to sample
            max_refs_per_sample: Limit refs per sample (for faster optimization)
            seed: Random seed for reproducibility

        Returns:
            List of sampled samples
        """
        if seed is not None:
            random.seed(seed)

        # Filter by source and split
        candidates = [
            s for s in self.data
            if s['source'] == source and s['tag'] == split
        ]

        if not candidates:
            raise ValueError(f"No samples found for source={source}, split={split}")

        # Sample
        n_samples = min(n_samples, len(candidates))
        sampled = random.sample(candidates, n_samples)

        # Limit refs if specified
        if max_refs_per_sample:
            for sample in sampled:
                if len(sample['refs']) > max_refs_per_sample:
                    sample['refs'] = sample['refs'][:max_refs_per_sample]

        return sampled

    def get_statistics(self, data: Optional[List[Dict]] = None) -> Dict[str, Any]:
        """
        Get dataset statistics.

        Args:
            data: Data to analyze (defaults to full dataset)

        Returns:
            Dictionary with statistics
        """
        if data is None:
            data = self.data

        stats = {
            'total_samples': len(data),
            'by_source': {},
            'by_split': {},
            'avg_refs_per_sample': 0,
            'total_positive': 0,
            'total_negative': 0
        }

        total_refs = 0
        for sample in data:
            # Count by source
            source = sample['source']
            stats['by_source'][source] = stats['by_source'].get(source, 0) + 1

            # Count by split
            split = sample['tag']
            stats['by_split'][split] = stats['by_split'].get(split, 0) + 1

            # Count refs and labels
            total_refs += len(sample['refs'])
            for ref in sample['refs']:
                if ref['label'] == 1:
                    stats['total_positive'] += 1
                else:
                    stats['total_negative'] += 1

        stats['avg_refs_per_sample'] = total_refs / len(data) if data else 0

        return stats


if __name__ == "__main__":
    # Test data loader
    loader = LiteratureTraceDataLoader("data/literature_trace_dataset.json")

    print("Full dataset statistics:")
    stats = loader.get_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")

    print("\nLoading test split:")
    test_data = loader.load(splits=['test'])
    print(f"Loaded {len(test_data)} test samples")

    print("\nLoading PST test data:")
    pst_test = loader.load(sources=['pst'], splits=['test'])
    print(f"Loaded {len(pst_test)} PST test samples")


def load_literature_trace_data(
    dataset_path: str,
    source: str = 'pst',
    train_split: str = 'train',
    val_split: str = 'test',
    max_train: Optional[int] = None,
    max_val: Optional[int] = None,
    max_refs_per_sample: Optional[int] = None,
    seed: int = 42
) -> tuple:
    """
    Load train and validation data for rubric learning.

    Args:
        dataset_path: Path to dataset JSON
        source: Dataset source ('pst' or 'relish')
        train_split: Split name for training
        val_split: Split name for validation
        max_train: Max training samples
        max_val: Max validation samples
        max_refs_per_sample: Limit refs per sample
        seed: Random seed

    Returns:
        Tuple of (train_data, val_data)
    """
    loader = LiteratureTraceDataLoader(dataset_path)

    # For PST, train split includes 'train', 'train.1', etc.
    # For Relish, it uses 'test', 'val'
    if source == 'pst':
        train_splits = ['train', 'train.1']
        val_splits = ['test']
    else:
        train_splits = ['test']  # Relish uses test for training
        val_splits = ['val']

    # Override if specified
    if train_split:
        train_splits = [train_split] if '.' not in train_split else [train_split, train_split.split('.')[0]]
    if val_split:
        val_splits = [val_split]

    # Load data
    random.seed(seed)

    # Get all samples for source
    all_data = loader.load(sources=[source])

    # Filter by splits
    train_candidates = [s for s in all_data if any(s['tag'].startswith(sp) for sp in train_splits)]
    val_candidates = [s for s in all_data if any(s['tag'].startswith(sp) for sp in val_splits)]

    # If train is empty, use val data for train (cross-validation style)
    if not train_candidates and val_candidates:
        train_candidates = val_candidates

    # Sample
    if max_train and len(train_candidates) > max_train:
        train_data = random.sample(train_candidates, max_train)
    else:
        train_data = train_candidates

    if max_val and len(val_candidates) > max_val:
        val_data = random.sample(val_candidates, max_val)
    else:
        val_data = val_candidates

    # Limit refs if specified
    if max_refs_per_sample:
        for sample in train_data + val_data:
            if len(sample['refs']) > max_refs_per_sample:
                sample['refs'] = sample['refs'][:max_refs_per_sample]

    return train_data, val_data
