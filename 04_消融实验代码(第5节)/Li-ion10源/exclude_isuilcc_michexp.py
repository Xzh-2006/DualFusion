# -*- coding: utf-8 -*-
"""
11.17 实验 T1 —— 运行时剔除 ISU_ILCC 与 MICH_EXP（10 源最终口径）
=====================================================================
把 split_recorder 的 MIX_large_train/val/test_files 就地过滤：
  - ISU_ILCC：文件名含 'ISU-ILCC' 前缀
  - MICH_EXP：按官方 MICH_EXP_train/val/test_files 名单精确剔除（文件名以 MICH_ 开头，
    不能按前缀过滤，否则会误伤 MICH）
只做内存覆盖，不改 baseline 仓库；其余 10 源完全不动。
用法（训练/评估脚本中，构建 Dataset 之前）：import exclude_isuilcc_michexp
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
    # 自检：数量断言 + 源构成核对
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
        print(f'MIX_large_{flag} 源构成: {dict(sorted(srcs.items()))}')
    print('[exclude_isuilcc_michexp] 自检通过: 359 / 114 / 112，无 ISU-ILCC 与 MICH_EXP 残留')
