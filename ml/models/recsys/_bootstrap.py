# -*- coding: utf-8 -*-
"""
路径引导：让 ml/ 下各子模块都能以 `python xxx.py` 直接运行而不必设置 PYTHONPATH。

做法：从当前文件所在目录向上查找包含 `generators/config.py` 的目录（即 ml 根目录），
将其与 generators/ 一并加入 sys.path。这样无论脚本位于 ml/ 的哪一层子目录都能生效。

用法：在脚本顶部（其他本地 import 之前）加入
    import _bootstrap  # noqa: F401
"""
import sys
from pathlib import Path


def _find_ml_root(start: Path) -> Path:
    for parent in [start, *start.parents]:
        if (parent / "generators" / "config.py").exists():
            return parent
    return start


_ML_ROOT = _find_ml_root(Path(__file__).resolve().parent)

for _p in (_ML_ROOT / "generators", _ML_ROOT):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
