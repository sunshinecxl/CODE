"""validation 阈值 (a, b) 网格选择（v2.2：SLA 约束下最小化存储）。

目标函数（与实验主目标一致：可用性优先、存储次之）：
1. 对候选 (a,b)，用解析故障模型估计**期望可用性**：单次故障事件
   （每逻辑小时随机清 2/200 桶）下，一个 r 副本 chunk 丢失全部副本的
   概率为 C(2,r)/C(200,r)（r=1: 1%，r=2: 1/19900，r=3: 0——一次清 2 桶
   不可能清掉 3 个副本所在桶）；正样本（未来 1 小时内确有下一轮、
   会复用本轮 chunk）的期望可用性 = 1 - mean(p_loss)；
2. 可行解 = 期望可用性 >= sla_target（默认 0.999，与实验优秀线一致）；
3. 可行解中选**总副本写入最小**者；平局时取期望可用性更高、a/b 更大者；
4. 无可行解时回退：选期望可用性最高者（尽可能接近 SLA），平局取存储小者；
5. 仍要求 b < a 严格成立：保留三档结构，退化两档由 fixed_2/fixed_3 覆盖；
6. 正负样本任一类缺失时返回 None：无法评估阈值质量，调用方应回退
   fixed_3。

口径说明：解析估计是单次故障事件、正样本粒度的近似，与回放中
“多轮暴露 + chunk 依赖粒度”的实测可用性存在偏差；它用于在
validation 上相对比较候选阈值，不替代 test split 的实测可用性。
"""
from __future__ import annotations

from itertools import product
from math import comb

import numpy as np

# 故障模型参数：与 src.common.config 的 N_BUCKETS / FAIL_BUCKETS_PER_HOUR 一致
_N_BUCKETS = 200
_FAIL_PER_HOUR = 2


def chunk_loss_probability(
    replicas: int,
    n_buckets: int = _N_BUCKETS,
    fail_per_hour: int = _FAIL_PER_HOUR,
) -> float:
    """单次故障事件中，一个 replicas 副本的 chunk 丢失全部副本的概率。

    每小时无放回地清 fail_per_hour 个桶；全副本丢失要求被清桶集合
    覆盖该 chunk 的全部副本所在桶：C(fail, r) / C(n, r)。
    replicas > fail_per_hour 时单次事件不可能清掉全部副本，概率为 0
    （跨多小时多次事件的累积暴露不在此近似内）。
    """
    if replicas <= 0:
        raise ValueError(f'replicas 必须为正数，收到 {replicas}')
    if replicas > fail_per_hour:
        return 0.0
    return comb(fail_per_hour, replicas) / comb(n_buckets, replicas)


# 副本数 -> 单次事件丢失概率的查找表（索引 0 不用，副本数 1~3）
_LOSS_BY_REPLICAS = np.array(
    [0.0] + [chunk_loss_probability(r) for r in (1, 2, 3)], dtype=np.float64)


def _replica_counts(probabilities: np.ndarray, a: float, b: float) -> np.ndarray:
    """按阈值 (a,b) 把概率向量映射为 1/2/3 副本数。"""
    return np.where(probabilities >= a, 3, np.where(probabilities >= b, 2, 1))


def select_thresholds(
    cases: list[dict],
    grid,
    sla_target: float = 0.999,
    loss_by_replicas: dict | None = None,
) -> dict | None:
    """在 validation 上穷举 (a,b) 网格，SLA 约束下选存储最省的阈值对。

    Args:
        cases: [{'probability': p, 'expected': 0/1}, ...]，
            probability 是预测器输出的复用概率，expected 是真实标签。
        grid: 候选阈值集合（同一集合同时用于 a 和 b）。
        sla_target: 期望可用性下限（正样本粒度、单次故障事件口径）。
        loss_by_replicas: {副本数: 丢失概率}。None 时使用单次故障事件的
            解析近似（偏乐观）；生产路径应传入 validation 基线回放的
            实测校准值（见 src/experiments/loss_calibration.py），
            该口径隐式包含多小时多次暴露与修复窗口。

    Returns:
        {'a', 'b', 'availability_estimate', 'sla_feasible',
         'storage_total', 'score', 'positive_replica_sum',
         'negative_extra_replica_sum', 'cases', 'objective'}；
        无正样本或无负样本时返回 None。
    """
    if not cases:
        return None
    probabilities = np.asarray(
        [case['probability'] for case in cases], dtype=np.float64)
    expected = np.asarray(
        [int(case['expected']) for case in cases], dtype=np.uint8)
    positive = expected == 1
    negative = ~positive
    if not positive.any() or not negative.any():
        return None

    # 副本数 -> 丢失概率查找表（索引 0 不用，副本数 1~3）
    if loss_by_replicas is None:
        loss_table = _LOSS_BY_REPLICAS
    else:
        loss_table = np.array(
            [0.0] + [float(loss_by_replicas[r]) for r in (1, 2, 3)],
            dtype=np.float64)

    best_key = None
    best: dict | None = None
    for a, b in product(grid, grid):
        if not b < a:
            continue  # 三档策略要求严格 b < a
        replicas = _replica_counts(probabilities, a, b)
        # 正样本粒度的期望可用性：1 - 平均单 chunk 丢失概率
        availability = float(1.0 - loss_table[replicas[positive]].mean())
        storage = int(replicas.sum())
        feasible = availability >= sla_target
        # 排序键：可行组 > 不可行组；
        # 可行组内 storage 小者优先，平局取可用性高、a/b 大者；
        # 不可行组内可用性高者优先，平局取 storage 小、a/b 大者。
        if feasible:
            key = (1, -storage, availability, float(a), float(b))
        else:
            key = (0, availability, -storage, float(a), float(b))
        if best_key is None or key > best_key:
            best_key = key
            best = {
                'a': float(a),
                'b': float(b),
                'score': availability,
                'availability_estimate': availability,
                'sla_target': float(sla_target),
                'sla_feasible': bool(feasible),
                'storage_total': storage,
                'positive_replica_sum': float(replicas[positive].sum()),
                'negative_extra_replica_sum': float((replicas[negative] - 1).sum()),
                'cases': len(cases),
                'objective': 'min_storage_sla_constrained',
            }
    return best
