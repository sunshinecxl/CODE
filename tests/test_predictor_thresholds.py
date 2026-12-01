"""测试 validation 阈值网格选择。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.predictors.thresholds import select_thresholds


def _case(probability, expected):
    return {'probability': probability, 'expected': expected}


def test_select_thresholds_minimizes_storage_under_sla():
    """SLA 可行解中选存储最省：正样本全 2 副本 + 负样本全 1 副本最优。

    cases: 正样本 p={0.99,0.81,0.61}，负样本 p={0.59,0.41,0.39,0.01}。
    (a=1.0, b=0.6)：正样本全落 [0.6,1.0) 判 2 副本（期望可用性
    1-1/19900 ≥ 0.999 可行），负样本全判 1 副本，storage=10 为可行解最小值。
    """
    cases = [
        _case(0.99, 1), _case(0.81, 1), _case(0.61, 1),
        _case(0.59, 0), _case(0.41, 0), _case(0.39, 0),
        _case(0.01, 0),
    ]
    result = select_thresholds(cases, grid=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0))
    assert result['a'] == 1.0
    assert result['b'] == 0.6
    assert result['sla_feasible'] is True
    assert result['storage_total'] == 10
    assert result['availability_estimate'] >= 0.999


def test_select_thresholds_falls_back_to_best_availability_when_infeasible():
    """无可行解时回退为期望可用性最高的组合。

    正样本 {0.0005, 0.5}，负样本 {0.4}，grid=(0.001,0.5,1.0)：
    任何 (a,b) 都会把 p=0.0005 的正样本判 1 副本（期望可用性
    最高约 0.995 < 0.999），无可行解；此时选期望可用性最高的
    (a=0.5, b=0.001)（0.0005→1, 0.5→3，均值 1-(0.01+0)/2=0.995）。
    """
    cases = [_case(0.0005, 1), _case(0.5, 1), _case(0.4, 0)]
    result = select_thresholds(cases, grid=(0.001, 0.5, 1.0))
    assert result['a'] == 0.5
    assert result['b'] == 0.001
    assert result['sla_feasible'] is False
    assert abs(result['availability_estimate'] - 0.995) < 1e-9


def test_chunk_loss_probability_matches_failure_model():
    """单次故障事件（200 桶清 2 桶）的 chunk 全副本丢失解析概率。"""
    from src.predictors.thresholds import chunk_loss_probability
    assert chunk_loss_probability(1) == 2 / 200
    assert chunk_loss_probability(2) == 1 / 19900
    # 一次清 2 桶不可能同时清掉 3 个副本所在桶
    assert chunk_loss_probability(3) == 0.0


def test_select_thresholds_returns_none_without_valid_candidate():
    # 所有概率都极低且无正样本时，不应选择出虚假的“完美”阈值
    cases = [_case(0.0, 0), _case(0.001, 0)]
    result = select_thresholds(cases, grid=(0.0, 0.001, 1.0))
    assert result is None


def test_select_thresholds_uses_calibrated_loss_rates():
    """校准丢失率传入后按其评估 SLA：1 副本丢失率高时被判不可行。

    与 test_select_thresholds_minimizes_storage_under_sla 相同的 cases，
    但传入校准丢失率（多小时暴露实测口径）：L1=0.26 使 1 副本不可用
    （最高 1-0.26/3≈0.913）；L2=0.0013 使 2 副本也不可行
    （1-0.0013=0.9987 < 0.999）。最小存储可行解为正样本 [3,3,2] 混合：
    (a=0.8, b=0.6)，期望可用性 1-(0.0008×2+0.0013)/3≈0.999033。
    """
    cases = [
        _case(0.99, 1), _case(0.81, 1), _case(0.61, 1),
        _case(0.59, 0), _case(0.41, 0), _case(0.39, 0),
        _case(0.01, 0),
    ]
    calibrated = {1: 0.26, 2: 0.0013, 3: 0.0008}
    result = select_thresholds(
        cases, grid=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        loss_by_replicas=calibrated)
    assert result['a'] == 0.8
    assert result['b'] == 0.6
    assert result['sla_feasible'] is True
    assert result['storage_total'] == 12
    # 期望可用性 = 1 - (0.0008+0.0008+0.0013)/3
    assert abs(result['availability_estimate'] - (1 - 0.0029 / 3)) < 1e-9


def test_select_thresholds_calibrated_sla_forces_three_replicas():
    """校准 L2 超过 SLA 预算时，正样本必须 3 副本才可行。"""
    cases = [_case(0.9, 1), _case(0.8, 1), _case(0.1, 0)]
    calibrated = {1: 0.26, 2: 0.0013, 3: 0.0008}
    # SLA=0.999：L2=0.0013 使 2 副本不可用（1-0.0013=0.9987<0.999），
    # 只有 3 副本（1-0.0008=0.9992）可行 -> a 必须 <=0.9 让正样本全 3 副本
    result = select_thresholds(
        cases, grid=(0.0, 0.5, 1.0), sla_target=0.999,
        loss_by_replicas=calibrated)
    assert result['a'] == 0.5
    assert result['sla_feasible'] is True
