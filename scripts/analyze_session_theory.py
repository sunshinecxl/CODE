#!/usr/bin/env python
"""会话级可用性（单轮 vs 多轮 × 固定副本数 k）的理论分析入口（conda env: infer）。

用法:
  python scripts/analyze_session_theory.py

产出（写入 results/fixed_k/session_theory.json）：
1. 逐会话结构扫描（turn 小时 + chunk 写入轮次/小时），与 fixed_3.json
   的依赖总数逐位对账（口径与 replay 一致性校验）；
2. 会话级联合可用性的四种理论估计量（按会话长度 12 桶聚合）：
   refined（写入小时分组精确模型）/ naive（逐 chunk 独立）/
   union_lower（组级 union 下界）/ upper（最弱组上界）；
3. 请求级按轮次位置的修复感知 DP 理论可用性（12 桶）；
4. 单轮 vs 多轮聚合（单轮恒为 1，作基线）。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.common.config import (
    CHUNK_TOKENS,
    FAIL_BUCKETS_PER_HOUR,
    FIXED_K_RANGE,
    MAX_CONTEXT_TOKENS,
    N_BUCKETS,
    RESULTS_DIR,
)
from src.experiments.session_availability import BUCKET_LABELS, bucket_index
from src.experiments.session_theory import (
    request_level_by_turn_theory,
    session_chunk_table,
    session_level_theory,
)
from src.trace.loader import REPLAY_COLUMNS, load_split

Q = FAIL_BUCKETS_PER_HOUR / N_BUCKETS  # 0.01


def main() -> None:
    started = time.time()
    print('加载 test split 元数据...', flush=True)
    records = load_split('test', columns=REPLAY_COLUMNS)
    print(f'共 {len(records):,} 条请求，构建逐会话结构表...', flush=True)

    table = session_chunk_table(records, CHUNK_TOKENS, MAX_CONTEXT_TOKENS)
    n_turns_total = sum(len(s['turn_hours']) for s in table)
    # 依赖总数（表口径）= 完成轮次 < L 的 chunk 数 × 各自被读次数
    dep_total = sum(
        len(s['turn_hours']) - pos
        for s in table for pos, _hour in s['chunks']
        if pos < len(s['turn_hours']))
    print(f'会话 {len(table):,} 个 / 处理轮 {n_turns_total:,} / '
          f'依赖 {dep_total:,}，耗时 {time.time()-started:.1f}s', flush=True)

    # ---- 口径对账：依赖总数必须与 fixed_3.json 逐位一致 ----
    reconciliation = {}
    ref_path = RESULTS_DIR / 'fixed_3.json'
    if ref_path.exists():
        ref = json.loads(ref_path.read_text(encoding='utf-8'))
        ref_run = ref['runs'][0]
        reconciliation = {
            'dep_total_matches_fixed_3': (
                dep_total == ref_run['availability_dependency_total']),
            'processed_matches_fixed_3': (
                n_turns_total == ref_run['processed_requests']),
            'expected_dep_total': ref_run['availability_dependency_total'],
            'expected_processed': ref_run['processed_requests'],
        }
        assert reconciliation['dep_total_matches_fixed_3'], (
            f"依赖总数对账失败: {dep_total} != "
            f"{ref_run['availability_dependency_total']}")
        assert reconciliation['processed_matches_fixed_3'], (
            f"处理请求数对账失败: {n_turns_total} != "
            f"{ref_run['processed_requests']}")
        print('口径对账通过（依赖数/处理轮数与 fixed_3.json 逐位一致）',
              flush=True)
    else:
        print('警告：缺少 fixed_3.json，跳过口径对账', flush=True)

    k_max = max(FIXED_K_RANGE)

    # ---- 会话级理论 ----
    print('计算会话级理论（分组精确模型 / naive / 上下界）...', flush=True)
    t0 = time.time()
    sessions = session_level_theory(table, k_max=k_max, q=Q)
    print(f'耗时 {time.time()-t0:.1f}s', flush=True)

    by_length = {}
    for b, label in enumerate(BUCKET_LABELS):
        bucket_sessions = [s for s in sessions
                           if bucket_index(s['n_turns']) == b]
        if not bucket_sessions:
            continue
        entry = {'n_sessions': len(bucket_sessions)}
        for key in ('refined', 'naive', 'union_lower', 'upper'):
            entry[key] = {
                str(k): float(np.mean([s[key][k] for s in bucket_sessions]))
                for k in FIXED_K_RANGE
            }
        by_length[label] = entry

    def _agg(mask_fn):
        sel = [s for s in sessions if mask_fn(s['n_turns'])]
        out = {'n_sessions': len(sel)}
        for key in ('refined', 'naive', 'union_lower', 'upper'):
            out[key] = {
                str(k): float(np.mean([s[key][k] for s in sel]))
                for k in FIXED_K_RANGE
            } if sel else None
        return out

    single_turn = _agg(lambda n: n == 1)
    multi_turn = _agg(lambda n: n >= 2)

    # ---- 请求级按轮次理论（修复感知 DP） ----
    print('运行请求级按轮次修复感知 DP...', flush=True)
    t0 = time.time()
    by_turn_raw = request_level_by_turn_theory(table, k_max=k_max, q=Q)
    print(f'DP 耗时 {time.time()-t0:.1f}s', flush=True)
    loss_sums = by_turn_raw['loss_sums']
    read_counts = by_turn_raw['read_counts']
    # 聚合到 12 桶
    bucket_loss: list[np.ndarray] = [np.zeros(k_max + 1) for _ in range(12)]
    bucket_reads = [0] * 12
    for turn_pos, vec in loss_sums.items():
        b = bucket_index(turn_pos)
        bucket_loss[b] += vec
        bucket_reads[b] += read_counts[turn_pos]
    by_turn = {}
    for b, label in enumerate(BUCKET_LABELS):
        if bucket_reads[b] == 0:
            by_turn[label] = {'n_reads': 0, 'availability': None}
            continue
        by_turn[label] = {
            'n_reads': bucket_reads[b],
            'availability': {
                str(k): float(1.0 - bucket_loss[b][k] / bucket_reads[b])
                for k in FIXED_K_RANGE
            },
        }

    payload = {
        'split': 'test',
        'q_per_bucket_per_hour': Q,
        'n_sessions': len(table),
        'processed_requests': n_turns_total,
        'dep_total': dep_total,
        'reconciliation': reconciliation,
        'length_buckets': list(BUCKET_LABELS),
        'turn_buckets': list(BUCKET_LABELS),
        'by_length': by_length,
        'single_turn': single_turn,
        'multi_turn': multi_turn,
        'by_turn': by_turn,
        'elapsed_seconds': time.time() - started,
    }
    out_dir = RESULTS_DIR / 'fixed_k'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'session_theory.json'
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding='utf-8')
    print(f'结果写入 {out_path}', flush=True)

    print('\n会话级理论（refined）按长度桶（k=1/2/3/5/10）:')
    for label in BUCKET_LABELS:
        entry = by_length.get(label)
        if not entry or not entry['n_sessions']:
            continue
        r = entry['refined']
        print(f"  L={label:>5s} (n={entry['n_sessions']:>7,}): "
              + ' '.join(f'k{k}={r[str(k)]*100:.4f}%'
                         for k in (1, 2, 3, 5, 10)), flush=True)


if __name__ == '__main__':
    main()
