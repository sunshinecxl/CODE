#!/usr/bin/env python
"""根据 results/*.json 的真实聚合摘要刷新 README 实验结果表。

只读取正式结果（跳过 *_smoke_* 文件），不会伪造任何数据；
未运行的策略在表格中显示“未运行”。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import RESULTS_DIR, STRATEGIES
from scripts.run_strategy import load_all_summaries, update_readme

if __name__ == '__main__':
    summaries = load_all_summaries()
    update_readme(summaries)
    print(f'README 已刷新，包含策略: {sorted(summaries)}')
