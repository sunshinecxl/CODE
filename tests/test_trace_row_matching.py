"""测试会话链与 parquet 行的精确匹配逻辑。"""
import sys
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.trace.retokenize import RowMatcher, build_row_index, row_key


def _event(turn_id, parent, time, shard='s.parquet', row='r1'):
    return {
        'turn_identifier': turn_id,
        'parentchatID': parent,
        'request_time': time,
        'turn_index': 1 if parent is None else 2,
        'source_shard': shard,
        'source_row': row,
    }


def test_row_key_truncates_parquet_microseconds():
    # parquet timestamp 是微秒精度；事件 request_time 是秒级 ISO。
    key = row_key('s.parquet', 'r1', datetime(
        2023, 4, 1, 0, 20, 30, 123456, tzinfo=timezone.utc))
    expected = ('s.parquet', 'r1', datetime(2023, 4, 1, 0, 20, 30, tzinfo=timezone.utc))
    assert key == expected


def test_row_key_accepts_second_precision_datetime():
    key = row_key('s.parquet', 'r1', datetime(2023, 4, 1, 0, 20, tzinfo=timezone.utc))
    assert key[2] == datetime(2023, 4, 1, 0, 20, tzinfo=timezone.utc)


def test_row_index_allows_duplicate_keys_in_file_order():
    # conversation_hash 与时间戳的组合仍可能不唯一。事件文件顺序和
    # parquet 行顺序都保持稳定，因此同键内按出现顺序一一对应。
    sessions = {
        101: [_event(101, None, '2023-04-01T00:10:00+00:00')],
        201: [_event(201, None, '2023-04-01T00:10:00+00:00')],
    }
    index = build_row_index(sessions)
    key = ('s.parquet', 'r1', datetime(2023, 4, 1, 0, 10, tzinfo=timezone.utc))
    assert index == {key: [101, 201]}
    try:
        build_row_index(sessions, strict=True)
        raise AssertionError('strict 模式下重复键应抛出异常')
    except ValueError:
        pass


def test_row_matcher_consumes_duplicate_rows_in_order():
    sessions = {
        101: [_event(101, None, '2023-04-01T00:10:00+00:00')],
        201: [_event(201, None, '2023-04-01T00:10:00+00:00')],
        301: [_event(301, None, '2023-04-01T00:20:00+00:00')],
    }
    matcher = RowMatcher(sessions)
    time_a = datetime(2023, 4, 1, 0, 10, tzinfo=timezone.utc)
    time_b = datetime(2023, 4, 1, 0, 20, tzinfo=timezone.utc)
    assert matcher.match('s.parquet', 'r1', time_a) == 101
    assert matcher.match('s.parquet', 'r1', time_a) == 201
    assert matcher.match('s.parquet', 'r1', time_a) is None
    assert matcher.match('s.parquet', 'r1', time_b) == 301
    assert matcher.match('s.parquet', 'r1', time_b) is None
    assert matcher.ambiguous_keys == [(
        's.parquet', 'r1', datetime(2023, 4, 1, 0, 10, tzinfo=timezone.utc)
    )]
    assert matcher.unconsumed_roots == []
