"""单轮/多轮会话可用性与轮次拆分 TTFT 的离线聚合（会话级研究）。

输入是 ReplayExperiment(collect_turn_records=True) 的逐请求埋点
（turn_records 五元组），输出三类口径的跨种子池化统计：

1. 会话级联合可用性 A_sess(k|L)：一个会话的全部已处理轮次的完整前缀
   依赖在各自请求时刻全部满足（会话等权，每会话一票）。轮的
   deps_total=0（冷启动或依赖全是跨界未写入 chunk）视为 vacuously OK，
   因此 L=1（单轮会话）恒为 1——可用性风险完全是多轮现象。
   会话长度 L = 该会话在回放中实际处理的轮数：max_context 超限会话
   从超限轮起被剔除（观测长度为截断前缀）；剔除只依赖 token 数，
   与副本数 k 和故障种子无关，因此跨 k 比较无偏。
2. 请求级可用性 A_req(k|t)：第 t 轮请求的逐依赖可用性
   （deps_ok/deps_total 池化）；t=1 无依赖，availability 记 None。
3. TTFT 按轮次位置分桶 + 单轮/多轮聚合，均值与 P50/P80/P90/P95/P99
   （线性插值，与 src/experiments/ttft.py 同口径）。

分桶（两轮设计确认）：L 与 t 均为 1..10 逐值 + {11-20, 21+} 共 12 桶。
统计：多故障种子池化为主口径，另附逐种子 min/max 离散带。

本模块为纯函数，供 scripts/run_fixed_k_sweep.py 与单元测试复用。
"""
from __future__ import annotations

import numpy as np

from src.experiments.ttft import DEFAULT_QUANTILES, percentile_stats

# (lo, hi)，hi=None 表示无上界；标签：'1'..'10'、'11-20'、'21+'
_BUCKET_EDGES = [(i, i) for i in range(1, 11)] + [(11, 20), (21, None)]


def _label(lo: int, hi: int | None) -> str:
    if hi is None:
        return f'{lo}+'
    return f'{lo}' if hi == lo else f'{lo}-{hi}'


BUCKET_LABELS = tuple(_label(lo, hi) for lo, hi in _BUCKET_EDGES)


def bucket_index(n: int) -> int:
    """会话长度/轮次 -> 桶下标（0..11）。"""
    if n < 1:
        raise ValueError(f'桶索引要求 n>=1，得到 {n}')
    if n <= 10:
        return n - 1
    if n <= 20:
        return 10
    return 11


def _bucket_array(values: np.ndarray) -> np.ndarray:
    """向量化分桶：1..10 -> 0..9，11..20 -> 10，>=21 -> 11。"""
    idx = np.clip(values, 1, None) - 1
    idx = np.where(idx <= 9, idx, np.where(values <= 20, 10, 11))
    return idx.astype(np.int64)


def _per_run_scalars(run: dict) -> dict:
    """从单次回放的 turn_records 计算逐标量（供逐种子 min/max 带）。

    返回 {'by_length_avail': (12,) 数组（无会话的桶为 nan），
          'by_turn_avail': (12,) 数组（deps_total=0 的桶为 nan）}。
    """
    tr = run['turn_records']
    roots = np.asarray(tr['session_root'], dtype=np.uint64)
    deps_total = np.asarray(tr['deps_total'], dtype=np.int64)
    deps_ok = np.asarray(tr['deps_ok'], dtype=np.int64)
    turn_index = np.asarray(tr['turn_index'], dtype=np.int64)

    _, inverse, counts = np.unique(roots, return_inverse=True, return_counts=True)
    bad_turn = (deps_ok < deps_total).astype(np.int64)
    bad_per_session = np.bincount(inverse, weights=bad_turn,
                                  minlength=len(counts))
    fully = (bad_per_session == 0).astype(np.float64)
    length_bucket = _bucket_array(counts)

    by_length_avail = np.full(12, np.nan)
    n_sessions = np.bincount(length_bucket, minlength=12)
    full_sessions = np.bincount(length_bucket, weights=fully, minlength=12)
    mask = n_sessions > 0
    by_length_avail[mask] = full_sessions[mask] / n_sessions[mask]

    turn_bucket = _bucket_array(turn_index)
    deps_t = np.bincount(turn_bucket, weights=deps_total, minlength=12)
    deps_o = np.bincount(turn_bucket, weights=deps_ok, minlength=12)
    # 带权 bincount 返回 float64，显式取整
    deps_t = deps_t.astype(np.int64)
    deps_o = deps_o.astype(np.int64)
    by_turn_avail = np.full(12, np.nan)
    has = deps_t > 0
    by_turn_avail[has] = deps_o[has] / deps_t[has]

    return {'by_length_avail': by_length_avail, 'by_turn_avail': by_turn_avail}


def summarize_session_runs(runs: list[dict],
                           quantiles=DEFAULT_QUANTILES) -> dict:
    """把同一 k 的多种子带埋点回放结果池化，输出会话级/轮次级汇总。

    runs 中每个结果须含 turn_records（collect_turn_records=True 的
    回放结果）。会话级与请求级可用性、TTFT 分位数均在池化数据上计算；
    逐种子 min/max 带基于各种子的标量值。
    """
    if not runs:
        raise ValueError('runs 不能为空')

    # ---- 跨种子池化的累积结构 ----
    sess_len = np.zeros(12, dtype=np.int64)      # 每桶会话数
    sess_full = np.zeros(12, dtype=np.int64)     # 每桶全程可用会话数
    turn_req = np.zeros(12, dtype=np.int64)      # 每桶请求数
    turn_deps_t = np.zeros(12, dtype=np.int64)
    turn_deps_o = np.zeros(12, dtype=np.int64)
    ttft_by_turn: list[list[float]] = [[] for _ in range(12)]
    ttft_single: list[float] = []
    ttft_multi: list[float] = []
    per_seed = []

    for run in runs:
        tr = run['turn_records']
        roots = np.asarray(tr['session_root'], dtype=np.uint64)
        deps_total = np.asarray(tr['deps_total'], dtype=np.int64)
        deps_ok = np.asarray(tr['deps_ok'], dtype=np.int64)
        turn_index = np.asarray(tr['turn_index'], dtype=np.int64)
        ttft = np.asarray(tr['ttft_seconds'], dtype=np.float64)
        if not len(roots):
            continue

        _, inverse, counts = np.unique(
            roots, return_inverse=True, return_counts=True)
        bad_turn = (deps_ok < deps_total).astype(np.int64)
        bad_per_session = np.bincount(inverse, weights=bad_turn,
                                      minlength=len(counts))
        fully = bad_per_session == 0
        length_idx = _bucket_array(counts)
        sess_len += np.bincount(length_idx, minlength=12)
        sess_full += np.bincount(
            length_idx, weights=fully.astype(np.float64),
            minlength=12).astype(np.int64)

        turn_idx = _bucket_array(turn_index)
        turn_req += np.bincount(turn_idx, minlength=12)
        # 带权 bincount 返回 float64，先以 float 累加再取整
        turn_deps_t += np.bincount(turn_idx, weights=deps_total,
                                   minlength=12).astype(np.int64)
        turn_deps_o += np.bincount(turn_idx, weights=deps_ok,
                                   minlength=12).astype(np.int64)
        for b in range(12):
            sel = ttft[turn_idx == b]
            if sel.size:
                ttft_by_turn[b].append(sel)
        is_single = counts[inverse] == 1
        ttft_single.append(ttft[is_single])
        ttft_multi.append(ttft[~is_single])

        per_seed.append(_per_run_scalars(run))

    def _seed_band(key: str, b: int) -> tuple[float | None, float | None]:
        vals = [s[key][b] for s in per_seed if not np.isnan(s[key][b])]
        if not vals:
            return (None, None)
        return (float(min(vals)), float(max(vals)))

    by_length = {}
    for b, label in enumerate(BUCKET_LABELS):
        n = int(sess_len[b])
        full = int(sess_full[b])
        smin, smax = _seed_band('by_length_avail', b)
        by_length[label] = {
            'n_sessions': n,
            'n_fully_available': full,
            'availability': (full / n) if n else None,
            'seed_availability_min': smin,
            'seed_availability_max': smax,
        }

    def _pooled_length(mask_buckets: range) -> dict:
        n = int(sess_len[list(mask_buckets)].sum())
        full = int(sess_full[list(mask_buckets)].sum())
        return {
            'n_sessions': n,
            'n_fully_available': full,
            'availability': (full / n) if n else None,
        }

    single_turn = _pooled_length(range(0, 1))   # L==1
    multi_turn = _pooled_length(range(1, 12))   # L>=2

    request_by_turn = {}
    for b, label in enumerate(BUCKET_LABELS):
        total = int(turn_deps_t[b])
        ok = int(turn_deps_o[b])
        smin, smax = _seed_band('by_turn_avail', b)
        request_by_turn[label] = {
            'n_requests': int(turn_req[b]),
            'deps_total': total,
            'deps_ok': ok,
            'availability': (ok / total) if total else None,
            'seed_availability_min': smin,
            'seed_availability_max': smax,
        }

    ttft_turn = {}
    for b, label in enumerate(BUCKET_LABELS):
        samples = (np.concatenate(ttft_by_turn[b])
                   if ttft_by_turn[b] else np.empty(0))
        if samples.size:
            ttft_turn[label] = percentile_stats(samples, quantiles)
        else:
            ttft_turn[label] = None

    def _ttft_pool(parts: list) -> dict | None:
        samples = np.concatenate(parts) if parts else np.empty(0)
        return percentile_stats(samples, quantiles) if samples.size else None

    return {
        'length_buckets': list(BUCKET_LABELS),
        'turn_buckets': list(BUCKET_LABELS),
        'by_length': by_length,
        'single_turn': single_turn,
        'multi_turn': multi_turn,
        'request_by_turn': request_by_turn,
        'ttft_by_turn': ttft_turn,
        'ttft_by_session_type': {
            'single': _ttft_pool(ttft_single),
            'multi': _ttft_pool(ttft_multi),
        },
    }
