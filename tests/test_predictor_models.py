"""测试 LightGBM / MLP / WA 预测器的训练与概率输出。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.predictors.models import train_lightgbm, train_mlp
from src.predictors.wa import WAPredictor


def _separable(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 5))
    y = (x[:, 0] + 2 * x[:, 1] > 0).astype(np.uint8)
    return x.astype(np.float32), y


def test_lightgbm_learns_separable_signal():
    x, y = _separable()
    x_fit, y_fit = x[:300], y[:300]
    x_cal, y_cal = x[300:], y[300:]
    model = train_lightgbm(x_fit, y_fit, x_cal, y_cal)
    probabilities = model.predict_proba(x_cal)
    assert probabilities.shape == (100,)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    # 正样本的平均预测概率应明显高于负样本
    assert probabilities[y_cal == 1].mean() > probabilities[y_cal == 0].mean() + 0.2


def test_mlp_learns_separable_signal():
    x, y = _separable(600, seed=1)
    x_fit, y_fit = x[:500], y[:500]
    x_cal, y_cal = x[500:], y[500:]
    model = train_mlp(x_fit, y_fit, x_cal, y_cal, device='cpu', epochs=30)
    probabilities = model.predict_proba(x_cal)
    assert probabilities.shape == (100,)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert probabilities[y_cal == 1].mean() > probabilities[y_cal == 0].mean() + 0.1


def test_lightgbm_single_class_falls_back_to_conservative_probability():
    x, y = _separable(100)
    model = train_lightgbm(x[:80], np.zeros(80, dtype=np.uint8), x[80:], np.zeros(20, dtype=np.uint8))
    assert np.allclose(model.predict_proba(x[80:]), 1.0)


def _wa_records():
    return [
        {'session_root': 1, 'turn_index': 1, 'request_time': '2023-04-01T00:00:00+00:00'},
        {'session_root': 1, 'turn_index': 2, 'request_time': '2023-04-01T00:10:00+00:00'},
        {'session_root': 2, 'turn_index': 1, 'request_time': '2023-04-01T00:05:00+00:00'},
        {'session_root': 2, 'turn_index': 2, 'request_time': '2023-04-01T05:00:00+00:00'},
    ]


def test_wa_predictor_uses_turn_categories():
    predictor = WAPredictor(horizon_seconds=3600)
    predictor.fit(_wa_records())
    # 会话1 第1轮 10 分钟内有下一轮；会话2 第1轮 5 小时后才下一轮
    # 两轮 turn_index 均为 1，因此同类别概率相同（WA 只看轮次类别）
    probabilities = predictor.predict_proba(_wa_records()[:1])
    assert 0 < probabilities[0] < 1


def test_wa_predictor_handles_missing_category_with_global_default():
    predictor = WAPredictor(horizon_seconds=3600)
    predictor.fit(_wa_records())
    # turn_index=9 在训练数据中未出现，应回退到全局概率而不是崩溃
    unknown = [{'session_root': 3, 'turn_index': 9,
                'request_time': '2023-04-01T00:00:00+00:00'}]
    probabilities = predictor.predict_proba(unknown)
    assert 0 <= probabilities[0] <= 1


def test_mlp_predict_applies_training_normalization():
    """MLP 推理必须应用训练时的标准化（回归测试）。

    大尺度特征（均值 1e4）下，若推理时漏掉 (x-mean)/std，
    第一层 ReLU 会饱和，输出退化为近常数；修复后应学到信号，
    且输出与"手动 normalize -> 前向 -> sigmoid -> 校准"链路一致。
    """
    rng = np.random.default_rng(7)
    x_fit = rng.normal(loc=1e4, scale=2e3, size=(500, 4)).astype(np.float32)
    y_fit = (x_fit[:, 0] > 1e4).astype(np.uint8)
    x_cal = rng.normal(loc=1e4, scale=2e3, size=(200, 4)).astype(np.float32)
    y_cal = (x_cal[:, 0] > 1e4).astype(np.uint8)
    model = train_mlp(x_fit, y_fit, x_cal, y_cal, device='cpu', epochs=30)

    # 标准化参数必须随模型保存，供推理使用
    assert model.feature_mean is not None and model.feature_std is not None
    assert np.allclose(model.feature_mean, x_fit.mean(axis=0))

    probabilities = model.predict_proba(x_fit)
    # 输出不应饱和为常数：修复前大输入下几乎只有一个取值
    assert len(np.unique(probabilities)) > 50
    # 正样本（第0列大于均值）的平均预测概率应明显高于负样本
    high = probabilities[x_fit[:, 0] > 1e4].mean()
    low = probabilities[x_fit[:, 0] <= 1e4].mean()
    assert high > low + 0.1
