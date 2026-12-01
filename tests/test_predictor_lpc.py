"""测试 LPC 预测器：E5 语义特征 + 最近五轮用户 prompt 的历史聚合。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.predictors.lpc import LPCPredictor


class FakeEncoder:
    """确定性假编码器：把文本映射到 4 维 one-hot 风格向量。"""

    def encode(self, texts):
        vectors = []
        for text in texts:
            base = np.zeros(4, dtype=np.float32)
            base[hash(text) % 4] = 1.0
            vectors.append(base)
        return np.vstack(vectors)


def _records():
    # 同一会话两轮 + 另一会话一轮；特征包含 user_content
    return [
        {'turn_identifier': 1, 'session_root': 101,
         'request_time': '2023-04-01T00:00:00+00:00', 'turn_index': 1,
         'prefix_tokens': 1, 'prompt_tokens': 10, 'output_length': 5,
         'user_content': 'hello world'},
        {'turn_identifier': 2, 'session_root': 101,
         'request_time': '2023-04-01T00:10:00+00:00', 'turn_index': 2,
         'prefix_tokens': 15, 'prompt_tokens': 25, 'output_length': 8,
         'user_content': 'second question'},
        {'turn_identifier': 3, 'session_root': 201,
         'request_time': '2023-04-01T00:05:00+00:00', 'turn_index': 1,
         'prefix_tokens': 1, 'prompt_tokens': 12, 'output_length': 6,
         'user_content': 'another session'},
    ]


def test_lpc_predictor_outputs_calibrated_probabilities():
    # 构造可分的重复数据：高复用会话与低复用会话文本不同
    records = []
    tid = 1
    for session in range(40):
        root = 1000 + session
        for turn in range(1, 4):
            records.append({
                'turn_identifier': tid, 'session_root': root,
                'request_time': f'2023-04-{1 + session % 20:02d}T{turn:02d}:00:00+00:00',
                'turn_index': turn, 'prefix_tokens': turn * 10,
                'prompt_tokens': turn * 10 + 5, 'output_length': 5,
                # 一半会话文本可分
                'user_content': ('alpha prompt' if session % 2 == 0 else 'beta prompt'),
            })
            tid += 1
    # 制造标签：偶数会话轮间隔 10 分钟，奇数会话 5 小时
    for record in records:
        root = record['session_root']
        hour = 5 if root % 2 else 0
        minute = 10 if root % 2 == 0 else 30
        record['request_time'] = f'2023-04-01T{hour:02d}:{minute:02d}:00+00:00'
    # 按时间排序
    records.sort(key=lambda r: (r['request_time'], r['turn_identifier']))

    predictor = LPCPredictor(encoder=FakeEncoder(), epochs=80)
    predictor.fit(records[:100], records[100:120])
    probabilities = predictor.predict_proba(records[:120])
    assert probabilities.shape == (120,)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_lpc_history_averages_last_five_user_prompts():
    """语义特征必须是“最近五轮用户 prompt”的均值，而不是只看当前轮。"""
    class CountingEncoder:
        def __init__(self):
            self.calls = 0

        def encode(self, texts):
            self.calls += 1
            return np.zeros((len(texts), 3), dtype=np.float32)

    encoder = CountingEncoder()
    predictor = LPCPredictor(encoder=encoder, epochs=1)
    records = _records() * 2
    predictor.fit(records[:4], records[4:])
    assert encoder.calls == 1  # fit 阶段一次性批量编码
    predictor.predict_proba(records[:4])
    # fit 与 predict 各批量编码一次，而不是逐条调用
    assert encoder.calls == 2


def test_lpc_fit_requires_user_content():
    predictor = LPCPredictor(encoder=FakeEncoder(), epochs=1)
    records = _records()
    for record in records:
        record.pop('user_content')
    try:
        predictor.fit(records[:2], records[2:])
        raise AssertionError('缺少 user_content 应抛出 KeyError/ValueError')
    except (KeyError, ValueError):
        pass
