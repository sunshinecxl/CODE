"""预测器训练流水线：校准集切分与产物（artifact）导出。

职责边界：
- split_calibration 只负责把按时间排序的记录切成拟合集/校准集；
- build_artifact 把训练结果（概率表 + 阈值）组装成 JSON 兼容字典，
  供回放实验通过 PrecomputedProbabilityPolicy 加载。

标签必须在切分之前基于完整 split 构建，避免会话跨切分时
“下一轮”信息丢失；本模块不重复实现标签逻辑。
"""
from __future__ import annotations

from typing import Mapping


def split_calibration(
    records: list[dict],
    fraction: float = 0.05,
) -> tuple[list[dict], list[dict]]:
    """把按时间排序的记录尾部切出校准集。

    Args:
        records: 已按 (request_time, turn_identifier) 排序的记录。
        fraction: 校准集比例，必须在 (0, 1) 开区间内。

    Returns:
        (拟合集, 校准集)，均保持原时间顺序。
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError(f'校准集比例必须在 (0,1) 内，收到 {fraction}')
    if not records:
        raise ValueError('records 不能为空')
    calibration_size = round(len(records) * fraction)
    # 极小数据集保护：至少保留 1 条拟合、1 条校准
    calibration_size = max(1, min(calibration_size, len(records) - 1))
    cut = len(records) - calibration_size
    return records[:cut], records[cut:]


def build_artifact(
    strategy: str,
    probabilities: Mapping,
    thresholds: Mapping,
    train_records: int,
    calibration_records: int,
    validation_records: int,
    test_records: int,
    extra: Mapping | None = None,
) -> dict:
    """构造预测器产物字典。

    Args:
        strategy: 策略名（lightgbm/mlp/wa/lpc）。
        probabilities: {turn_identifier: probability}；导出时键转为字符串，
            保证 JSON 读写后仍可被 PrecomputedProbabilityPolicy 还原。
        thresholds: select_thresholds 的结果；无可行候选时调用方应传入
            {'a': 0.0, 'b': 0.0}（等价固定 3 副本）并说明 fallback。
        train_records / calibration_records / validation_records / test_records:
            各阶段样本数，用于审计产物覆盖范围。
        extra: 附加诊断信息（AUC、训练耗时、fallback 原因等）。

    Returns:
        可直接 json.dump 的 artifact 字典。
    """
    artifact = {
        'strategy': strategy,
        'a': float(thresholds['a']),
        'b': float(thresholds['b']),
        'threshold_score': thresholds.get('score'),
        'probabilities': {
            str(turn_id): float(probability)
            for turn_id, probability in probabilities.items()
        },
        'counts': {
            'train': int(train_records),
            'calibration': int(calibration_records),
            'validation': int(validation_records),
            'test': int(test_records),
        },
    }
    if extra:
        artifact.update(extra)
    return artifact
