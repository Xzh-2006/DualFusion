# -*- coding: utf-8 -*-
"""
11.17 experiment T1 — runtime exclusion of ISU_ILCC and MICH_EXP (final 10-source protocol)
=====================================================================
Filters the MIX_large_train/val/test_files lists of split_recorder in place:
  - ISU_ILCC: file names containing the 'ISU-ILCC' prefix
  - MICH_EXP: removed exactly by the official MICH_EXP_train/val/test_files lists (file names start with MICH_;
    cannot filter by prefix alone, otherwise MICH would be removed by mistake)
In-memory override only; the baseline repository is not modified; the remaining 10 sources are untouched.
Usage (in training/evaluation scripts, before constructing the Dataset): import exclude_isuilcc_michexp
"""
import sys

sys.path.insert(0, 'd:/workspace/baseline/BatteryLife')
from data_provider import data_split_recorder as _sr

_ISU = 'ISU-ILCC'
_mexp = (set(_sr.split_recorder.MICH_EXP_train_files)
         | set(_sr.split_recorder.MICH_EXP_val_files)
         | set(_sr.split_recorder.MICH_EXP_test_files))

for _flag in ('train', 'val', 'test'):
    _attr = f'MIX_large_{_flag}_files'
    _old = getattr(_sr.split_recorder, _attr)
    _new = [f for f in _old if _ISU not in f and f not in _mexp]
    setattr(_sr.split_recorder, _attr, _new)
    print(f'[exclude_isuilcc_michexp] MIX_large_{_flag}: {len(_old)} -> {len(_new)} '
          f'(removed {len(_old) - len(_new)})', flush=True)

if __name__ == '__main__':
    # Self-check: count assertions + source-composition verification
    rec = _sr.split_recorder
    assert len(rec.MIX_large_train_files) == 359, len(rec.MIX_large_train_files)
    assert len(rec.MIX_large_val_files) == 114, len(rec.MIX_large_val_files)
    assert len(rec.MIX_large_test_files) == 112, len(rec.MIX_large_test_files)
    for f in rec.MIX_large_train_files + rec.MIX_large_val_files + rec.MIX_large_test_files:
        assert _ISU not in f and f not in _mexp, f
    from collections import Counter
    for flag in ('train', 'val', 'test'):
        files = getattr(rec, f'MIX_large_{flag}_files')
        srcs = Counter(f.split('_')[0] for f in files)
        print(f'MIX_large_{flag} source composition: {dict(sorted(srcs.items()))}')
    print('[exclude_isuilcc_michexp] self-check passed: 359 / 114 / 112, no ISU-ILCC or MICH_EXP remaining')
