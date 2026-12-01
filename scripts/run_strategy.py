#!/usr/bin/env python
"""单策略回放实验入口（conda env: infer）。

用法:
  python scripts/run_strategy.py --strategy fixed_2            # 全量 test split
  python scripts/run_strategy.py --strategy fixed_3 --limit 20000   # 冒烟

职责：
1. 加载 test split 的元数据列（不加载 token 大数组）；
2. 构造副本策略并跑 3 个故障种子；
3. 结果 JSON 写入 results/，并刷新 README 的实验结果表。
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import (
    FIXED_REPLICAS,
    RESULTS_DIR,
    STRATEGIES,
)
from src.experiments.report import render_cold_hot_table, render_readme_table
from src.experiments.runner import aggregate_results, run_experiment
from src.predictors.policy import PrecomputedProbabilityPolicy
from src.storage.replica_policy import FixedReplicaPolicy
from src.trace.loader import REPLAY_COLUMNS, load_split


def build_policy(strategy: str):
    """根据策略名构造副本策略对象。

    - fixed_2 / fixed_3：固定副本基线；
    - lightgbm / mlp / lpc / wa：加载 results/predictors/{strategy}.json
      中训练脚本导出的概率表与 validation 选出的阈值 (a,b)。
    """
    if strategy in FIXED_REPLICAS:
        return FixedReplicaPolicy(FIXED_REPLICAS[strategy])

    artifact_path = RESULTS_DIR / 'predictors' / f'{strategy}.json'
    if not artifact_path.exists():
        raise FileNotFoundError(
            f'策略 {strategy} 缺少预测器 artifact: {artifact_path}；请先运行 '
            'scripts/train_predictor.py'
        )
    artifact = json.loads(artifact_path.read_text(encoding='utf-8'))
    return PrecomputedProbabilityPolicy(
        artifact['probabilities'], artifact['a'], artifact['b'])


def update_readme(results: dict) -> None:
    """用 results/*.json 的真实摘要刷新 README 结果表（主表+冷/热明细）。"""
    readme_path = Path(__file__).resolve().parents[1] / 'README.md'
    table = render_readme_table(results, strategies=STRATEGIES)
    cold_hot = render_cold_hot_table(results, strategies=STRATEGIES)
    table = f'{table}\n\n冷/热请求明细：\n\n{cold_hot}'
    text = readme_path.read_text(encoding='utf-8') if readme_path.exists() else ''
    marker_start = '<!-- EXPERIMENT_RESULTS_START -->'
    marker_end = '<!-- EXPERIMENT_RESULTS_END -->'
    section = f'{marker_start}\n{table}\n{marker_end}'
    if marker_start in text and marker_end in text:
        before = text.split(marker_start, 1)[0]
        after = text.split(marker_end, 1)[1]
        text = before + section + after
    else:
        text = f'{text}\n\n## 实验结果\n\n{section}\n' if text else f'# KV Cache 多副本实验\n\n{section}\n'
    readme_path.write_text(text, encoding='utf-8')


def load_all_summaries() -> dict:
    """读取 results/ 下所有已运行策略的聚合摘要。"""
    summaries = {}
    for path in sorted(RESULTS_DIR.glob('*.json')):
        # 冒烟结果（--limit 模式）不代表全量实验，不进入 README 汇总
        if 'smoke' in path.stem:
            continue
        payload = json.loads(path.read_text(encoding='utf-8'))
        if 'summary' in payload:
            summaries[payload.get('strategy', path.stem)] = payload['summary']
    return summaries


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description='运行单个副本策略的回放实验')
    parser.add_argument('--strategy', required=True, choices=STRATEGIES)
    parser.add_argument('--split', default='test', choices=['train', 'validation', 'test'])
    parser.add_argument('--limit', type=int, default=None, help='只回放前 N 条请求（冒烟测试）')
    args = parser.parse_args(argv)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f'加载 {args.split} split 元数据...', flush=True)
    records = load_split(args.split, columns=REPLAY_COLUMNS)
    if args.limit is not None:
        records = records[:args.limit]
    print(f'共 {len(records):,} 条请求', flush=True)

    policy = build_policy(args.strategy)
    started = time.time()
    results = run_experiment(records, policy)
    summary = aggregate_results(results)
    # 存储节省计算需要 chunk 字节数；聚合层只算统计量，这里统一补齐
    summary['chunk_byte_size'] = results[0]['chunk_byte_size']
    elapsed = time.time() - started

    payload = {
        'strategy': args.strategy,
        'split': args.split,
        'limit': args.limit,
        'records': len(records),
        'elapsed_seconds': elapsed,
        'summary': summary,
        'runs': results,
    }
    # 冒烟结果不要覆盖正式结果文件：limit 模式写到 smoke 文件
    suffix = '' if args.limit is None else f'_smoke_limit{args.limit}'
    output_path = RESULTS_DIR / f'{args.strategy}{suffix}.json'
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')

    print(f'完成，耗时 {elapsed:.1f}s，结果写入 {output_path}', flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    if args.limit is None:
        update_readme(load_all_summaries())


if __name__ == '__main__':
    main()
