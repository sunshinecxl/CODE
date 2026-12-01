"""表格预测器：LightGBM 与 MLP 的统一训练/推理接口。

两种模型都输出“未来 1 小时内同会话是否出现下一轮”的校准概率：
1. 原始分类器先在 train 上拟合；
2. 校准集分数经 Platt scaling（逻辑回归）映射为概率；
3. 单一类别/训练失败时保守输出 1.0，由上层阈值策略自动落到
   3 副本，保证可用性不被低估。

超参数复用 ARRP-1 实验的固定配置，便于与已有基线公平比较。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
import torch


def _logits(probabilities: np.ndarray) -> np.ndarray:
    """把概率压入 (0,1) 后取 logit，供 Platt 校准使用。"""
    clipped = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


@dataclass
class _TablePredictor:
    """统一预测器对象：保存分类器、校准器与特征数。

    feature_mean / feature_std：训练时的标准化参数（仅 MLP 使用）。
    必须随模型保存并在推理时应用，否则大尺度原始特征会使 ReLU
    饱和，输出退化为仅由偏置决定的常数。
    """

    classifier: object
    calibrator: object | None
    feature_count: int
    kind: str
    failure_reason: str = ""
    feature_mean: np.ndarray | None = None
    feature_std: np.ndarray | None = None

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """返回校准后的复用概率；异常时保守输出 1.0。"""
        if x.ndim != 2 or x.shape[1] != self.feature_count:
            raise ValueError(f'特征列数不匹配: 期望 {self.feature_count}, 收到 {x.shape[1]}')
        scores = np.ones(len(x), dtype=np.float64)
        if self.failure_reason or self.classifier is None:
            return scores
        good = np.isfinite(x).all(axis=1)
        if not good.any():
            return scores
        try:
            if self.kind == 'lightgbm':
                raw = self.classifier.predict_proba(x[good])[:, 1]
            else:
                # 与训练时一致的标准化：缺失时视为恒等（兼容旧调用路径）
                normalized = x[good]
                if self.feature_mean is not None and self.feature_std is not None:
                    normalized = (normalized - self.feature_mean) / self.feature_std
                tensor = torch.as_tensor(
                    normalized.astype(np.float32), dtype=torch.float32)
                self.classifier.eval()
                with torch.inference_mode():
                    raw = torch.sigmoid(self.classifier(tensor)[:, 0]).numpy()
            calibrated = (
                self.calibrator.predict_proba(_logits(raw))[:, 1]
                if self.calibrator is not None else raw
            )
            invalid = ~np.isfinite(calibrated) | (calibrated < 0) | (calibrated > 1)
            calibrated[invalid] = 1.0
            scores[good] = calibrated
        except Exception as exc:  # 训练/推理异常一律保守处理
            self.failure_reason = f'{type(exc).__name__}: {exc}'
            scores[:] = 1.0
        return scores


def train_lightgbm(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_calibration: np.ndarray,
    y_calibration: np.ndarray,
) -> _TablePredictor:
    """训练 LightGBM 分类器并用校准集做 Platt scaling。"""
    if len(np.unique(y_fit)) < 2 or len(np.unique(y_calibration)) < 2:
        return _TablePredictor(
            None, None, x_fit.shape[1], 'lightgbm',
            failure_reason='训练/校准集缺少两个类别；保守回退 1.0',
        )
    classifier = LGBMClassifier(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=15,
        max_depth=6,
        min_child_samples=60,
        random_state=42,
        verbosity=-1,
        n_jobs=8,
    )
    classifier.fit(x_fit, y_fit)
    raw = classifier.predict_proba(x_calibration)[:, 1]
    calibrator = LogisticRegression(max_iter=300, random_state=42)
    calibrator.fit(_logits(raw), y_calibration)
    return _TablePredictor(classifier, calibrator, x_fit.shape[1], 'lightgbm')


def _mlp_network(input_size: int) -> torch.nn.Module:
    """ARRP-1 表格 MLP 结构：64-32-ReLU，单输出 logit。"""
    return torch.nn.Sequential(
        torch.nn.Linear(input_size, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 1),
    )


def train_mlp(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_calibration: np.ndarray,
    y_calibration: np.ndarray,
    *,
    device: str = 'cpu',
    epochs: int = 50,
    batch_size: int = 512,
    learning_rate: float = 1e-3,
) -> _TablePredictor:
    """训练表格 MLP 并用校准集做 Platt scaling。

    训练采用 AdamW + BCEWithLogits；输入先标准化，标准差为 0 的列
    不缩放，避免产生 NaN。
    """
    if len(np.unique(y_fit)) < 2 or len(np.unique(y_calibration)) < 2:
        return _TablePredictor(
            None, None, x_fit.shape[1], 'mlp',
            failure_reason='训练/校准集缺少两个类别；保守回退 1.0',
        )
    mean = x_fit.mean(axis=0)
    std = x_fit.std(axis=0)
    std[std == 0] = 1.0

    def normalize(value: np.ndarray) -> np.ndarray:
        return ((value - mean) / std).astype(np.float32)

    torch.manual_seed(42)
    model = _mlp_network(x_fit.shape[1]).to(device)
    x_tensor = torch.from_numpy(normalize(x_fit)).to(device)
    y_tensor = torch.from_numpy(np.asarray(y_fit, dtype=np.float32)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(43)

    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(x_tensor), generator=generator).to(device)
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size]
            logits = model(x_tensor[index])[:, 0]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, y_tensor[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.inference_mode():
        calibration_tensor = torch.from_numpy(normalize(x_calibration)).to(device)
        raw = torch.sigmoid(model(calibration_tensor)[:, 0]).cpu().numpy()
    calibrator = LogisticRegression(max_iter=300, random_state=42)
    calibrator.fit(_logits(raw), y_calibration)
    classifier = model.to('cpu') if device.startswith('cuda') else model
    # 标准化参数随模型保存：推理时必须应用相同变换（见 _TablePredictor）
    return _TablePredictor(
        classifier, calibrator, x_fit.shape[1], 'mlp',
        feature_mean=mean, feature_std=std)
