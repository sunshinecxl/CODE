"""测试预测器训练脚本的策略构造函数。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_predictor import build_policy


def test_build_policy_fixed_baselines():
    policy = build_policy('fixed_2')
    assert policy.replica_count({}) == 2
    policy = build_policy('fixed_3')
    assert policy.replica_count({}) == 3


def test_build_policy_loads_predictor_artifact(tmp_path, monkeypatch):
    artifact = {
        'strategy': 'lightgbm',
        'a': 0.8,
        'b': 0.2,
        'probabilities': {'101': 0.95, '102': 0.40, '103': 0.01},
    }
    predictor_dir = tmp_path / 'predictors'
    predictor_dir.mkdir()
    (predictor_dir / 'lightgbm.json').write_text(
        json.dumps(artifact), encoding='utf-8')

    from src.common import config
    monkeypatch.setattr(config, 'RESULTS_DIR', tmp_path)

    policy = build_policy('lightgbm')
    assert policy.replica_count({'turn_identifier': 101}) == 3
    assert policy.replica_count({'turn_identifier': 102}) == 2
    assert policy.replica_count({'turn_identifier': 103}) == 1
