"""预测器特征构建与 1 小时复用标签。

四种预测器（LightGBM / MLP / WA / LPC）共用同一套表格特征与标签：

- 标签：当前轮完成后，同一会话在未来 1 小时内是否出现下一轮请求；
- 特征：只使用回放时可获得的元数据（轮次、token 长度、时间、会话历史），
  不使用未来信息，避免标签泄漏。

模块保持纯函数式：输入记录列表，输出 numpy 矩阵/向量，便于单测与缓存。
"""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from math import cos, pi, sin, sqrt

import numpy as np

from src.trace.sessions import parse_time


# 特征名顺序即矩阵列顺序；训练与推理必须使用完全相同的列表。
FEATURE_NAMES = (
    'turn_index',
    'prefix_tokens',
    'prompt_tokens',
    'output_tokens',
    'new_tokens',
    'prefix_ratio',
    'previous_gap_seconds',
    'mean_gap_seconds',
    'max_gap_seconds',
    'min_gap_seconds',
    'std_gap_seconds',
    'session_turns_so_far',
    'session_age_seconds',
    'session_requests_last_hour',
    'previous_output_tokens',
    'hour_sin',
    'hour_cos',
    'weekday_sin',
    'weekday_cos',
)


def _epoch(time_value) -> float:
    """把 request_time 转成 UTC epoch 秒。"""
    moment = parse_time(time_value)
    return moment.timestamp()


def _safe_ratio(numerator: float, denominator: float) -> float:
    """安全比率：分母为 0 时返回 0，避免特征矩阵出现 NaN/Inf。"""
    return numerator / denominator if denominator else 0.0


def build_feature_matrix(records: list[dict]) -> np.ndarray:
    """构建表格特征矩阵。

    Args:
        records: 按 request_time 排序的轮次记录。至少包含
            session_root / request_time / turn_index /
            prefix_tokens / prompt_tokens / output_length。

    Returns:
        shape=(len(records), len(FEATURE_NAMES)) 的 float32 矩阵。
    """
    if not records:
        raise ValueError('records 不能为空')

    matrix = np.empty((len(records), len(FEATURE_NAMES)), dtype=np.float32)
    # 会话历史状态：上一轮时间 / 输出长度 / 请求时间队列 / gap 统计
    state: dict[int, dict] = {}

    for row_index, record in enumerate(records):
        root = int(record['session_root'])
        moment = parse_time(record['request_time'])
        now = moment.timestamp()
        prefix = float(record['prefix_tokens'])
        prompt = float(record['prompt_tokens'])
        output = float(record['output_length'])
        new_tokens = prompt - prefix + output

        history = state.get(root)
        if history is None:
            history = {
                'first_time': now,
                'last_time': now,
                'last_output': 0.0,
                'gaps': deque(maxlen=10),
                'request_times': deque(maxlen=64),
            }
            state[root] = history

        gap = max(0.0, now - history['last_time'])
        gaps = history['gaps']
        if gaps:
            gap_mean = float(np.mean(gaps))
            gap_max = float(np.max(gaps))
            gap_min = float(np.min(gaps))
            gap_std = float(np.std(gaps))
        else:
            gap_mean = gap_max = gap_min = gap_std = 0.0

        # 该会话过去 1 小时内的请求次数（包含当前请求）
        while history['request_times'] and now - history['request_times'][0] > 3600:
            history['request_times'].popleft()
        history['request_times'].append(now)
        requests_last_hour = len(history['request_times'])

        seconds_of_day = moment.timestamp() % 86400  # 已统一为 UTC
        hour_angle = 2 * pi * seconds_of_day / 86400
        weekday = (moment.weekday() + 1) / 7  # 周一=1/7，周日=1
        week_angle = 2 * pi * weekday

        matrix[row_index] = (
            float(record['turn_index']),
            prefix,
            prompt,
            output,
            new_tokens,
            _safe_ratio(prefix, prompt),
            gap,
            gap_mean,
            gap_max,
            gap_min,
            gap_std,
            float(history.get('turns_so_far', 0)) + 1,
            max(0.0, now - history['first_time']),
            float(requests_last_hour),
            float(history['last_output']),
            sin(hour_angle),
            cos(hour_angle),
            sin(week_angle),
            cos(week_angle),
        )

        # 更新会话历史（必须在特征计算之后，避免把当前轮当作历史）
        history['last_time'] = now
        history['last_output'] = output
        history['turns_so_far'] = history.get('turns_so_far', 0) + 1
        if gap > 0:
            gaps.append(gap)

    if not np.isfinite(matrix).all():
        raise ValueError('特征矩阵包含非有限值，请检查输入记录')
    return matrix


def build_labels(records: list[dict], horizon_seconds: int = 3600) -> np.ndarray:
    """构建“未来 horizon 秒内同会话是否有下一轮”的二分类标签。

    Args:
        records: 按 request_time 排序的轮次记录。
        horizon_seconds: 预测视界，默认 3600 秒。

    Returns:
        shape=(len(records),) 的 uint8 标签向量。
    """
    if not records:
        raise ValueError('records 不能为空')

    labels = np.zeros(len(records), dtype=np.uint8)
    # 倒序扫描，维护“每个会话的下一个请求时间”。
    # 不能只看相邻记录：多会话交错时，A 的下一轮可能被 B 的请求隔开。
    next_time_by_root: dict[int, datetime] = {}
    next_time_by_index: dict[int, datetime] = {}
    for index in range(len(records) - 1, -1, -1):
        record = records[index]
        root = int(record['session_root'])
        moment = parse_time(record['request_time'])
        if root in next_time_by_root:
            next_time_by_index[index] = next_time_by_root[root]
        next_time_by_root[root] = moment

    for index, record in enumerate(records):
        next_time = next_time_by_index.get(index)
        if next_time is None:
            continue
        current_time = parse_time(record['request_time'])
        gap = (next_time - current_time).total_seconds()
        labels[index] = int(0 < gap <= horizon_seconds)
    return labels
