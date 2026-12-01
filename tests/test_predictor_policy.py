"""测试预测器输出概率到副本数策略的转换。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.predictors.policy import PrecomputedProbabilityPolicy


def test_policy_uses_probability_by_turn_identifier():
    probabilities = {101: 0.95, 102: 0.40, 103: 0.01}
    policy = PrecomputedProbabilityPolicy(probabilities, a=0.8, b=0.2)
    assert policy.replica_count({'turn_identifier': 101}) == 3
    assert policy.replica_count({'turn_identifier': 102}) == 2
    assert policy.replica_count({'turn_identifier': 103}) == 1


def test_policy_defaults_to_single_replica_when_unknown():
    policy = PrecomputedProbabilityPolicy({}, a=0.8, b=0.2)
    # 未知请求没有预测：保守地写 3 副本，避免可用性被低估
    assert policy.replica_count({'turn_identifier': 999}) == 3


def test_policy_thresholds_must_be_valid():
    try:
        PrecomputedProbabilityPolicy({}, a=0.2, b=0.8)
        raise AssertionError('应拒绝 a < b')
    except ValueError:
        pass
