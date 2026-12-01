#!/usr/bin/env python
"""trace 重 tokenize 入口（conda env: infer）。

用法:
  python scripts/retokenize_trace.py                # 全量
  python scripts/retokenize_trace.py --limit 2000   # 每个分片只处理前 N 条事件（冒烟）
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.trace.retokenize import main

if __name__ == '__main__':
    main()
