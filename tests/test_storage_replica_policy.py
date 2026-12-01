"""测试副本数决策：固定副本与预测器阈值策略的统一接口。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.storage.replica_policy import FixedReplicaPolicy, ThresholdReplicaPolicy


def test_fixed_policy_returns_constant():
    assert FixedReplicaPolicy(2).replica_count(context={}) == 2
    assert FixedReplicaPolicy(3).replica_count(context={}) == 3


def test_threshold_policy_three_two_one():
    policy = ThresholdReplicaPolicy(a=0.7, b=0.2)
    assert policy.replica_count({'probability': 0.9}) == 3
    assert policy.replica_count({'probability': 0.7}) == 3
    assert policy.replica_count({'probability': 0.5}) == 2
    assert policy.replica_count({'probability': 0.2}) == 2
    assert policy.replica_count({'probability': 0.1}) == 1
    assert policy.replica_count({'probability': 0.0}) == 1


def test_threshold_policy_requires_a_geq_b():
    try:
        ThresholdReplicaPolicy(a=0.2, b=0.7)
        raise AssertionError('应拒绝 a < b')
    except ValueError:
        pass


def test_threshold_policy_probability_validation():
    policy = ThresholdReplicaPolicy(a=0.7, b=0.2)
    for bad in (-0.1, 1.1, None):
        try:
            policy.replica_count({'probability': bad})
            raise AssertionError(f'应拒绝非法概率 {bad}')
        except ValueError:
            pass
