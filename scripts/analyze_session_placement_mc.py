#!/usr/bin/env python
"""放置感知的会话级蒙特卡洛理论模型入口（conda env: infer）。

用法:
  python scripts/analyze_session_placement_mc.py

流程：k=1..10 各跑一次单种子（42）带放置埋点的回放，冻结其贪心放置
结构，再用 n_schedules 个独立合成故障调度做 MC，得到逐会话
P(全程可用|放置)，按长度桶聚合写入 results/fixed_k/session_mc.json。

动机（偏差循环的结论）：纯解析的小时分组模型假设同小时 chunk 同桶，
但贪心放置在桶近乎等容时退化为 round-robin——实测同小时 chunk 仅
5% 同桶；naive 逐 chunk 独立模型则完全忽略共享。两者把真实值夹在
中间；放置感知 MC 冻结真实桶相关结构，是唯一闭合偏差链的模型。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.common.config import (
    BUCKET_CAPACITY_BYTES,
    CHUNK_TOKENS,
    FAIL_BUCKETS_PER_HOUR,
    FIXED_K_RANGE,
    MAX_CONTEXT_TOKENS,
    N_BUCKETS,
    RESULTS_DIR,
)
from src.experiments.chunks import chunk_bytes
from src.experiments.replay import ReplayExperiment
from src.experiments.session_availability import BUCKET_LABELS, bucket_index
from src.experiments.session_theory import (
    placement_aware_session_mc,
    session_chunk_table,
)
from src.storage.replica_policy import FixedReplicaPolicy
from src.trace.loader import REPLAY_COLUMNS, load_split

MC_SCHEDULES = 64
MC_SEED = 913_000


def main() -> None:
    started = time.time()
    print('加载 test split 元数据...', flush=True)
    records = load_split('test', columns=REPLAY_COLUMNS)
    print(f'共 {len(records):,} 条请求，构建逐会话结构表...', flush=True)
    table = session_chunk_table(records, CHUNK_TOKENS, MAX_CONTEXT_TOKENS)
    print(f'会话 {len(table):,} 个，耗时 {time.time()-started:.1f}s', flush=True)

    outcomes = {}
    for k in FIXED_K_RANGE:
        t0 = time.time()
        exp = ReplayExperiment(
            records,
            FixedReplicaPolicy(k),
            n_buckets=N_BUCKETS,
            bucket_capacity_bytes=BUCKET_CAPACITY_BYTES,
            chunk_tokens=CHUNK_TOKENS,
            chunk_byte_size=chunk_bytes(CHUNK_TOKENS),
            failure_per_hour=FAIL_BUCKETS_PER_HOUR,
            failure_seed=42,
            max_context_tokens=MAX_CONTEXT_TOKENS,
            prefill_tokens_per_second=10_000.0,   # TTFT 与本模型无关，省内存
            load_seconds_per_chunk=0.0,
            collect_placements=True,
        )
        result = exp.run()
        probs = placement_aware_session_mc(
            table, result['placements'],
            n_buckets=N_BUCKETS, fail_per_hour=FAIL_BUCKETS_PER_HOUR,
            n_schedules=MC_SCHEDULES, seed=MC_SEED)
        by_length = {}
        for b, label in enumerate(BUCKET_LABELS):
            mask = np.array([bucket_index(len(s['turn_hours'])) == b
                             for s in table])
            if mask.any():
                by_length[label] = {
                    'n_sessions': int(mask.sum()),
                    'availability': float(probs[mask].mean()),
                }
        single = np.array([len(s['turn_hours']) == 1 for s in table])
        multi = ~single
        outcomes[f'fixed_{k}'] = {
            'k': k,
            'placement_seed': 42,
            'mc_schedules': MC_SCHEDULES,
            'mc_seed': MC_SEED,
            'by_length': by_length,
            'single_turn': {
                'n_sessions': int(single.sum()),
                'availability': float(probs[single].mean()),
            },
            'multi_turn': {
                'n_sessions': int(multi.sum()),
                'availability': float(probs[multi].mean()),
            },
        }
        print(f"  k={k}: MC 多轮 A_sess={outcomes[f'fixed_{k}']['multi_turn']['availability']:.6f} "
              f"耗时 {time.time()-t0:.1f}s", flush=True)
        del result

    payload = {
        'mode': 'session_placement_mc',
        'note': '冻结 seed=42 的贪心放置结构，独立合成故障调度 MC 评估',
        'outcomes': outcomes,
        'elapsed_seconds': time.time() - started,
    }
    out_dir = RESULTS_DIR / 'fixed_k'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'session_mc.json'
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding='utf-8')
    print(f'结果写入 {out_path}', flush=True)


if __name__ == '__main__':
    main()
