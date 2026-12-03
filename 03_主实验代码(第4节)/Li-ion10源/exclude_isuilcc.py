# -*- coding: utf-8 -*-
"""
11.12 补充实验 T1 —— 运行时剔除 ISU_ILCC
=====================================================================
把 split_recorder 的 MIX_large_train/val/test_files 就地过滤掉 ISU-ILCC 电池。
只做内存中覆盖，不改动 baseline 仓库任何文件；其余 11 源完全不动。

用法（训练/评估脚本中，在构建 Dataset 之前）：
    sys.path.insert(0, 'd:/workspace/batterylife/总结/11.12Li-ion数据集去掉数据缺失的源中的补充实验/代码')
    import exclude_isuilcc   # 导入即生效
"""
import sys

sys.path.insert(0, 'd:/workspace/baseline/BatteryLife')
from data_provider import data_split_recorder as _sr

_ISU = 'ISU-ILCC'

for _flag in ('train', 'val', 'test'):
    _attr = f'MIX_large_{_flag}_files'
    _old = getattr(_sr.split_recorder, _attr)
    _new = [f for f in _old if _ISU not in f]
    setattr(_sr.split_recorder, _attr, _new)
    print(f'[exclude_isuilcc] MIX_large_{_flag}: {len(_old)} -> {len(_new)} '
          f'(removed {len(_old) - len(_new)} ISU-ILCC)', flush=True)

if __name__ == '__main__':
    # 自检：数量断言 + 源构成核对
    rec = _sr.split_recorder
    assert len(rec.MIX_large_train_files) == 371, len(rec.MIX_large_train_files)
    assert len(rec.MIX_large_val_files) == 117, len(rec.MIX_large_val_files)
    assert len(rec.MIX_large_test_files) == 115, len(rec.MIX_large_test_files)
    for f in rec.MIX_large_train_files + rec.MIX_large_val_files + rec.MIX_large_test_files:
        assert _ISU not in f, f
    from collections import Counter
    for flag in ('train', 'val', 'test'):
        files = getattr(rec, f'MIX_large_{flag}_files')
        srcs = Counter(f.split('_')[0] for f in files)
        print(f'MIX_large_{flag} 源构成: {dict(sorted(srcs.items()))}')
    print('[exclude_isuilcc] 自检通过: 371 / 117 / 115，无 ISU-ILCC 残留')
