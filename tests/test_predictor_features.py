"""测试预测器特征构建与 1 小时复用标签。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.predictors.features import (
    FEATURE_NAMES,
    build_feature_matrix,
    build_labels,
)


def _rec(tid, root, time, turn, prefix, prompt, output, user_content='hello world'):
    return {
        'turn_identifier': tid,
        'session_root': root,
        'request_time': time,
        'turn_index': turn,
        'prefix_tokens': prefix,
        'prompt_tokens': prompt,
        'output_length': output,
        'user_content': user_content,
    }


def test_labels_mark_next_turn_within_one_hour():
    # 同会话第 1 轮在 30 分钟后有第 2 轮 -> label=1
    # 第 2 轮后没有下一轮 -> label=0
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 10, 5),
        _rec(2, 101, '2023-04-01T00:30:00+00:00', 2, 15, 25, 8),
    ]
    labels = build_labels(records, horizon_seconds=3600)
    assert labels.tolist() == [1, 0]


def test_labels_exclude_next_turn_after_one_hour():
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 10, 5),
        _rec(2, 101, '2023-04-01T02:00:00+00:00', 2, 15, 25, 8),
    ]
    labels = build_labels(records, horizon_seconds=3600)
    assert labels.tolist() == [0, 0]


def test_feature_matrix_shape_and_finiteness():
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 10, 5, 'hello world'),
        _rec(2, 101, '2023-04-01T00:30:00+00:00', 2, 15, 25, 8, 'next question'),
        _rec(3, 201, '2023-04-01T00:10:00+00:00', 1, 1, 12, 6, 'another session'),
    ]
    x = build_feature_matrix(records)
    assert x.shape == (3, len(FEATURE_NAMES))
    assert np.isfinite(x).all()
    # 第 1 列约定为 turn_index
    assert x[0, 0] == 1 and x[1, 0] == 2


def test_labels_handle_interleaved_sessions():
    # 会话 A 的下一轮被会话 B 的请求隔开，仍必须被识别
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 10, 5),
        _rec(2, 201, '2023-04-01T00:10:00+00:00', 1, 1, 10, 5),
        _rec(3, 101, '2023-04-01T00:30:00+00:00', 2, 15, 25, 8),
    ]
    labels = build_labels(records, horizon_seconds=3600)
    assert labels.tolist() == [1, 0, 0]
