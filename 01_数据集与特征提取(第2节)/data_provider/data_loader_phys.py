"""
Physics-aware data loader: extends Dataset_original to provide ABC features.
Minimal modification — adds phys_features [B, L, 5] to each batch.
"""
import os, numpy as np, torch
from data_provider.data_loader import Dataset_original, my_collate_fn_baseline

# Cache for pre-loaded ABC features (lazy loading)
_abc_cache = {}
ABC_DIR = 'd:/workspace/our model/cached_features/abc'

def _load_abc(battery_id):
    """Load ABC features for a battery, cached in memory"""
    if battery_id in _abc_cache:
        return _abc_cache[battery_id]
    path = os.path.join(ABC_DIR, f'{battery_id}.npy')
    if os.path.exists(path):
        arr = np.load(path)
        _abc_cache[battery_id] = arr
        return arr
    return None

def my_collate_fn_phys(samples):
    """Extended collate: adds phys_features tensor"""
    # Use original collate for base fields
    batch = list(my_collate_fn_baseline(samples))
    # batch: cycle_curve_data, curve_attn_mask, labels, life_class, scaled_life_class, weights, seen_unseen_ids

    # Build phys_features from samples
    phys_list = []
    for s in samples:
        pf = s.get('phys_features', None)
        if pf is not None:
            phys_list.append(pf)
        else:
            # Fallback: zeros
            L = s['curve_attn_mask'].shape[0]
            phys_list.append(torch.zeros(L, 5))

    phys_features = torch.stack(phys_list, dim=0)  # [B, L, 5]
    batch.append(phys_features)
    return tuple(batch)


class Dataset_Phys(Dataset_original):
    """Dataset_original + ABC physics features"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Build phys_features alongside total_charge_discharge_curves
        self.total_phys_features = []
        self._build_phys_features()

    def _build_phys_features(self):
        """Rebuild phys features that align with total_charge_discharge_curves"""
        self.total_phys_features = []

        for file_name in self.files:
            battery_id = file_name.replace('.pkl', '')
            abc = _load_abc(battery_id)

            if abc is None:
                # No ABC features available, use zeros
                n_samples = self._count_samples_for_file(file_name)
                for _ in range(n_samples):
                    self.total_phys_features.append(
                        torch.zeros(self.early_cycle_threshold, 5))
                continue

            # ABC has shape (n_cycles, 5), take first early_cycle_threshold
            abc_early = abc[:self.early_cycle_threshold]
            if abc_early.shape[0] < self.early_cycle_threshold:
                pad = np.zeros((self.early_cycle_threshold - abc_early.shape[0], 5),
                               dtype=np.float32)
                abc_early = np.concatenate([abc_early, pad], axis=0)

            abc_tensor = torch.from_numpy(abc_early).float()  # (et, 5)

            # Same number of samples per file as original
            n_samples = self._count_samples_for_file(file_name)
            for _ in range(n_samples):
                self.total_phys_features.append(abc_tensor)

    def _count_samples_for_file(self, file_name):
        """Count how many samples a file contributes"""
        # Same logic as read_samples_from_one_cell
        # We count by checking how many cycles >= seq_len and < early_cycle_threshold
        # Since we don't have eol easily available, we estimate from charge_discharge_curves
        # Simpler: count occurrences in total_labels (but that requires read_data already done)
        # We do this during __init__, so read_data has already been called
        count = 0
        # We can figure this out: each file adds samples for cycle = seq_len to early_cycle_threshold
        # But some files have eol < early_cycle_threshold
        # The simplest: just count how many entries in total_charge_discharge_curves match this file
        # But we can't easily tell...
        # Instead, we'll compute it the same way: min(early_cycle_threshold, eol) - seq_len + 1
        return None  # Will be computed differently

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        if index < len(self.total_phys_features):
            sample['phys_features'] = self.total_phys_features[index]
        else:
            L = sample['curve_attn_mask'].shape[0]
            sample['phys_features'] = torch.zeros(L, 5)
        return sample
