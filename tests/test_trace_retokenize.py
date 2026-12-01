"""测试重 tokenize 记录构建逻辑（不依赖真实模型，用假分段器）。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.trace.retokenize import build_turn_records


class FakeSegments:
    """用简单规则模拟 DeepSeek 分段，便于测试记录结构。"""
    BOS = 0
    EOS = 1
    USER_TAG = 2
    ASSISTANT_TAG = 3
    NEWLINE = 4

    def encode_content(self, text: str) -> list[int]:
        return [ord(ch) for ch in text]

    def user_piece(self, user_content: str) -> list[int]:
        return [self.USER_TAG] + self.encode_content(user_content) + [self.ASSISTANT_TAG, self.NEWLINE]

    def output_piece(self, assistant_content: str) -> list[int]:
        return self.encode_content(assistant_content) + [self.EOS]


def _events():
    return [
        dict(turn_identifier=101, parentchatID=None, request_time='2023-04-01T00:10:00+00:00', turn_index=1, source_shard='s.parquet', source_row='r1'),
        dict(turn_identifier=102, parentchatID=101, request_time='2023-04-01T00:20:00+00:00', turn_index=2, source_shard='s.parquet', source_row='r1'),
    ]


def _conversation():
    return [
        {'role': 'user', 'content': 'u1'},
        {'role': 'assistant', 'content': 'a1'},
        {'role': 'user', 'content': 'u2'},
        {'role': 'assistant', 'content': 'a22'},
    ]


def test_build_turn_records_structure_and_prefix_lengths():
    records = build_turn_records(_events(), _conversation(), FakeSegments(), split='train')
    assert len(records) == 2
    first, second = records
    assert first['turn_identifier'] == 101
    assert first['session_root'] == 101
    assert first['split'] == 'train'
    assert first['user_tokens'] == FakeSegments().user_piece('u1')
    assert first['prefix_tokens'] == 1                 # 仅 BOS
    assert first['prompt_tokens'] == 1 + len(FakeSegments().user_piece('u1'))
    assert first['output_length'] == len('a1')        # 不含 EOS
    # 第二轮 prefix = BOS + 第1轮 user_piece + 第1轮原始 assistant_piece
    expected_prefix = 1 + len(FakeSegments().user_piece('u1')) + len(FakeSegments().output_piece('a1'))
    assert second['prefix_tokens'] == expected_prefix
    assert second['prompt_tokens'] == expected_prefix + len(FakeSegments().user_piece('u2'))
    assert second['output_length'] == len('a22')
