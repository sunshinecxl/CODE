"""WA-Predictor：按轮次类别估计“下一轮在 1 小时内到达”的概率。

WA 的核心假设是下一轮到达间隔由当前轮次类别决定。这里按训练数据中
每个 turn_index 类别直接估计 horizon 内到达率；类别缺失时回退全局
到达率，避免个别稀疏类别导致概率为 0 或不可用。
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from src.trace.sessions import parse_time


class WAPredictor:
    """基于轮次类别的到达概率预测器。"""

    def __init__(self, horizon_seconds: int = 3600):
        self.horizon_seconds = int(horizon_seconds)
        self._category_probabilities: dict[int, float] = {}
        self._global_probability = 0.0

    @staticmethod
    def _category(turn_index: int) -> int:
        """把轮次映射到 1~10 的类别（与 WA published profiler 一致）。"""
        return int(np.clip(int(turn_index), 1, 10))

    def fit(self, records: list[dict]) -> 'WAPredictor':
        """从训练轮次中统计各类别在 horizon 内出现下一轮的比例。"""
        next_gap_by_index: dict[int, float] = {}
        next_time_by_root: dict[int, float] = {}
        for index in range(len(records) - 1, -1, -1):
            record = records[index]
            root = int(record['session_root'])
            now = parse_time(record['request_time']).timestamp()
            if root in next_time_by_root:
                next_gap_by_index[index] = next_time_by_root[root] - now
            next_time_by_root[root] = now

        by_category: dict[int, list[int]] = defaultdict(list)
        for index, record in enumerate(records):
            by_category[self._category(record['turn_index'])].append(
                int(next_gap_by_index.get(index, float('inf')) <= self.horizon_seconds))
        for category, values in by_category.items():
            self._category_probabilities[category] = float(np.mean(values))
        all_values = [value for values in by_category.values() for value in values]
        self._global_probability = float(np.mean(all_values)) if all_values else 1.0
        return self

    def predict_proba(self, records: list[dict]) -> np.ndarray:
        """按每条记录的轮次类别输出复用概率。"""
        probabilities = np.empty(len(records), dtype=np.float64)
        default = self._global_probability if self._category_probabilities else 1.0
        for index, record in enumerate(records):
            category = self._category(record['turn_index'])
            probabilities[index] = self._category_probabilities.get(category, default)
        probabilities[~np.isfinite(probabilities)] = 1.0
        return np.clip(probabilities, 0.0, 1.0)
