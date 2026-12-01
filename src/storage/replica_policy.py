"""副本数决策策略。

统一接口：replica_count(context) -> int
- FixedReplicaPolicy：固定 2/3 副本基线；
- ThresholdReplicaPolicy：预测概率 p 与阈值 a/b 比较：
  p > a 或 p == a（高优先级）-> 3 副本；b <= p < a -> 2 副本；p < b -> 1 副本。
策略与预测器实现解耦：预测器只输出概率，本模块只决定副本数。
"""
from __future__ import annotations

from src.common.config import MAX_REPLICAS


class FixedReplicaPolicy:
    """固定副本数基线策略。"""

    def __init__(self, replicas: int):
        """Args: replicas: 固定副本数（1~MAX_REPLICAS，v3 起为 10）。"""
        if not 1 <= replicas <= MAX_REPLICAS:
            raise ValueError(f'固定副本数必须在 1~{MAX_REPLICAS} 之间')
        self.replicas = int(replicas)

    def replica_count(self, context: dict) -> int:
        """返回固定副本数；context 参数保持接口一致。"""
        return self.replicas


class ThresholdReplicaPolicy:
    """基于预测概率阈值 a/b 的动态副本策略。

    规则（闭区间方向与实验定义一致）：
    - p >= a：3 副本；
    - b <= p < a：2 副本；
    - p < b：1 副本。
    """

    def __init__(self, a: float, b: float):
        """Args: a/b: 概率阈值，要求 a >= b 且都在 [0,1]。"""
        self._validate(a, 'a')
        self._validate(b, 'b')
        if a < b:
            raise ValueError(f'要求 a >= b，收到 a={a}, b={b}')
        self.a = float(a)
        self.b = float(b)

    @staticmethod
    def _validate(value: float, name: str) -> None:
        if value is None or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
            raise ValueError(f'{name} 必须是 [0,1] 内的数字，收到 {value!r}')

    def replica_count(self, context: dict) -> int:
        """按当前轮预测概率决定副本数。"""
        probability = context.get('probability')
        self._validate(probability, 'probability')
        if probability >= self.a:
            return 3
        if probability >= self.b:
            return 2
        return 1
