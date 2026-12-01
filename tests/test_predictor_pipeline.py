"""测试预测器训练流水线：切分校准集、训练、阈值选择与概率导出。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.predictors.pipeline import (
    build_artifact,
    split_calibration,
)


def _records(n, root_prefix='s', start_hour=0):
    records = []
    for i in range(n):
        root = int(f'{root_prefix}root{i % 10}'.encode().hex()[:6], 16) if False else 100 + (i % 10)
        hour = start_hour + i // 10
        records.append({
            'turn_identifier': 1000 + i,
            'session_root': root,
            'request_time': f'2023-04-01T{hour % 24:02d}:{i % 60:02d}:00+00:00',
            'turn_index': 1 + (i % 3),
            'prefix_tokens': 1 + i,
            'prompt_tokens': 10 + i,
            'output_length': 5 + (i % 7),
        })
    return records


def test_split_calibration_takes_time_tail():
    records = _records(100)
    fit, calibration = split_calibration(records, fraction=0.05)
    # 最后 5 条进入校准集，且时间都不早于训练集
    assert len(calibration) == 5
    assert len(fit) == 95
    assert calibration[0]['request_time'] >= fit[-1]['request_time']


def test_split_calibration_rejects_invalid_fraction():
    records = _records(10)
    for bad in (0.0, -0.1, 1.0):
        try:
            split_calibration(records, fraction=bad)
            raise AssertionError(f'应拒绝非法比例 {bad}')
        except ValueError:
            pass


def test_build_artifact_contains_thresholds_and_probabilities():
    artifact = build_artifact(
        strategy='lightgbm',
        probabilities={101: 0.9, 102: 0.2},
        thresholds={'a': 0.8, 'b': 0.3, 'score': 12.5},
        train_records=100,
        calibration_records=5,
        validation_records=50,
        test_records=2,
    )
    assert artifact['strategy'] == 'lightgbm'
    assert artifact['a'] == 0.8 and artifact['b'] == 0.3
    # JSON 兼容：概率键统一为字符串
    assert set(artifact['probabilities']) == {'101', '102'}
    assert artifact['probabilities']['101'] == 0.9
    assert artifact['counts']['train'] == 100
