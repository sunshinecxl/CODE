"""LPC 预测器：E5 语义特征 + 最近五轮用户 prompt 的历史聚合。

实现要点：
1. 语义输入只使用“最近五轮原始用户 prompt”的 E5 嵌入均值；
2. fit / predict 各自只做一次批量编码，避免逐条调用编码器；
3. 训练集与校准集拼接后再构建标签，避免边界处“下一轮”信息丢失；
4. 输出经 Platt 校准的复用概率，异常时保守回退 1.0。
"""
from __future__ import annotations

from collections import deque
from typing import Iterable

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from src.predictors.features import build_labels
from src.trace.sessions import parse_time


def _logits(probabilities: np.ndarray) -> np.ndarray:
    """把概率压入 (0,1) 后取 logit，供 Platt 校准使用。"""
    clipped = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


class E5Encoder:
    """基于 sentence-transformers 的 multilingual-e5-small 编码器。

    该类仅在实际训练 LPC 时使用；测试会注入 FakeEncoder，避免下载模型。
    """

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small",
                 device: str = "cuda:0"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        """批量编码文本，返回 float32 嵌入矩阵。"""
        return self.model.encode(
            list(texts),
            batch_size=256,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)


class LPCPredictor:
    """LPC 语义预测器。"""

    def __init__(self, encoder=None, epochs: int = 50,
                 device: str = "cuda:0"):
        """Args:
            encoder: 提供 encode(texts)->ndarray 的编码器；None 时用 E5Encoder。
            epochs: MLP 训练轮数。
            device: 训练设备。
        """
        self.encoder = encoder
        self.epochs = int(epochs)
        self.device = device
        self._model = None
        self._calibrator = None
        self.failure_reason = ""

    def _features(self, records: list[dict]) -> np.ndarray:
        """构建“最近五轮用户 prompt 嵌入均值”特征矩阵。"""
        if not records:
            raise ValueError("records 不能为空")
        missing = [record for record in records if "user_content" not in record]
        if missing:
            raise KeyError("LPC 记录缺少 user_content 字段")

        # 一次性批量编码全部文本，满足“每个阶段只调用一次编码器”的要求
        texts = [str(record["user_content"]) for record in records]
        embeddings = self.encoder.encode(texts)
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.shape[0] != len(records):
            raise ValueError("编码器返回的嵌入数量与记录数不一致")

        features = np.empty((len(records), embeddings.shape[1]), dtype=np.float32)
        history: dict[int, deque] = {}
        for index, record in enumerate(records):
            root = int(record["session_root"])
            queue = history.setdefault(root, deque(maxlen=5))
            queue.append(embeddings[index])
            features[index] = np.mean(np.stack(queue), axis=0)
        return features

    def fit(self, fit_records: list[dict], calibration_records: list[dict]) -> "LPCPredictor":
        """在拟合集上训练 MLP，并在校准集上做 Platt 校准。

        输入字段校验先于标签检查：缺少 user_content 属于调用方数据错误，
        必须立即抛错，而不是被“单类别回退”吞掉。校准集缺类时只跳过
        Platt 校准（预测使用原始 sigmoid 分数），模型本身仍可训练。
        """
        if not fit_records or not calibration_records:
            raise ValueError("fit_records/calibration_records 不能为空")
        for records in (fit_records, calibration_records):
            missing = [record for record in records if "user_content" not in record]
            if missing:
                raise KeyError("LPC 记录缺少 user_content 字段")
        if self.encoder is None:
            self.encoder = E5Encoder(device=self.device)

        combined = list(fit_records) + list(calibration_records)
        labels = build_labels(combined)
        y_fit = labels[:len(fit_records)]
        y_calibration = labels[len(fit_records):]
        if len(np.unique(y_fit)) < 2:
            self.failure_reason = "训练集缺少两个类别；保守回退 1.0"
            return self

        x_all = self._features(combined)
        x_fit = x_all[:len(fit_records)]
        x_calibration = x_all[len(fit_records):]

        torch.manual_seed(42)
        model = torch.nn.Sequential(
            torch.nn.Linear(x_fit.shape[1], 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 1),
        ).to(self.device)
        x_tensor = torch.from_numpy(x_fit).to(self.device)
        y_tensor = torch.from_numpy(np.asarray(y_fit, dtype=np.float32)).to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        generator = torch.Generator().manual_seed(43)

        for _ in range(self.epochs):
            model.train()
            order = torch.randperm(len(x_tensor), generator=generator).to(self.device)
            for start in range(0, len(order), 512):
                index = order[start:start + 512]
                logits = model(x_tensor[index])[:, 0]
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, y_tensor[index])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.inference_mode():
            calibration_tensor = torch.from_numpy(x_calibration).to(self.device)
            raw = torch.sigmoid(model(calibration_tensor)[:, 0]).cpu().numpy()
        # 校准集两类齐全才做 Platt scaling；否则保留原始 sigmoid 分数。
        if len(np.unique(y_calibration)) >= 2:
            calibrator = LogisticRegression(max_iter=300, random_state=42)
            calibrator.fit(_logits(raw), y_calibration)
        else:
            calibrator = None
        self._model = model
        self._calibrator = calibrator
        return self

    def predict_proba(self, records: list[dict]) -> np.ndarray:
        """返回校准后的复用概率；异常时保守输出 1.0。"""
        scores = np.ones(len(records), dtype=np.float64)
        if self.failure_reason or self._model is None:
            return scores
        try:
            x = self._features(records)
            tensor = torch.from_numpy(x).to(self.device)
            self._model.eval()
            with torch.inference_mode():
                raw = torch.sigmoid(self._model(tensor)[:, 0]).cpu().numpy()
            if self._calibrator is not None:
                calibrated = self._calibrator.predict_proba(_logits(raw))[:, 1]
            else:
                calibrated = raw.astype(np.float64)
            invalid = ~np.isfinite(calibrated) | (calibrated < 0) | (calibrated > 1)
            calibrated[invalid] = 1.0
            scores[:] = calibrated
        except Exception as exc:
            self.failure_reason = f"{type(exc).__name__}: {exc}"
            scores[:] = 1.0
        return scores


def fit_lpc(fit_records: list[dict], calibration_records: list[dict],
            encoder=None, epochs: int = 50,
            device: str = "cuda:0") -> LPCPredictor:
    """训练 LPC 预测器的便捷入口。"""
    return LPCPredictor(encoder=encoder, epochs=epochs, device=device).fit(
        fit_records, calibration_records)
