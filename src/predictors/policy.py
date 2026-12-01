"""预测概率 -> 副本数的桥接策略。

预测器训练脚本会离线输出 test split 每轮的复用概率表；
回放实验通过 turn_identifier 查表，再用统一的阈值策略
（p>=a -> 3 副本；b<=p<a -> 2 副本；p<b -> 1 副本）决定副本数。
未知请求（查不到概率）保守地写 3 副本，避免可用性被低估。
"""
from __future__ import annotations

from src.storage.replica_policy import ThresholdReplicaPolicy


class PrecomputedProbabilityPolicy:
    """用预计算概率表驱动 ThresholdReplicaPolicy。"""

    def __init__(self, probabilities: dict, a: float, b: float):
        """Args:
            probabilities: {turn_identifier: probability}；JSON 反序列化后
                键可能是十进制字符串，这里统一转回 int。
            a / b: 阈值，要求 a >= b（由 ThresholdReplicaPolicy 校验）。
        """
        self._thresholds = ThresholdReplicaPolicy(a, b)
        self.a = self._thresholds.a
        self.b = self._thresholds.b
        self._probabilities: dict[int, float] = {}
        for key, value in probabilities.items():
            try:
                key = int(key)
            except (TypeError, ValueError):
                pass
            self._probabilities[key] = float(value)

    def replica_count(self, context: dict) -> int:
        """按当前轮的预计算概率决定副本数；未知轮保守 3 副本。"""
        turn_id = context.get('turn_identifier')
        probability = self._probabilities.get(turn_id)
        if probability is None:
            return 3
        return self._thresholds.replica_count({'probability': probability})
