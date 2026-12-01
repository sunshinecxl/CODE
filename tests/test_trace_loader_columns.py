"""测试 load_split 支持按列读取（回放只加载元数据，避免加载 token 大数组）。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyarrow as pa
import pyarrow.parquet as pq

from src.trace.loader import REPLAY_COLUMNS, load_split
from src.trace.retokenize import SCHEMA


def test_replay_columns_are_metadata_only():
    # 回放不需要 token 内容列；确认列集合不包含大数组字段
    assert 'user_tokens' not in REPLAY_COLUMNS
    assert 'user_content' not in REPLAY_COLUMNS
    assert set(REPLAY_COLUMNS) == {
        'turn_identifier', 'session_root', 'parent_id', 'turn_index',
        'request_time', 'prefix_tokens', 'prompt_tokens', 'output_length',
        'split', 'source_shard', 'source_row',
    }


def test_load_split_with_columns_returns_only_requested_fields(tmp_path):
    row = {
        'turn_identifier': 1, 'session_root': 1, 'parent_id': None,
        'turn_index': 1, 'request_time': '2023-04-01T00:00:00+00:00',
        'source_shard': 's.parquet', 'source_row': 'r1', 'split': 'test',
        'user_tokens': [1, 2, 3], 'prefix_tokens': 1, 'prompt_tokens': 4,
        'output_length': 5, 'user_content': 'x',
    }
    split_dir = tmp_path / 'shard-00000' / 'test'
    split_dir.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([row], schema=SCHEMA),
                   split_dir / 'turns-00000.parquet')
    records = load_split('test', root=tmp_path, columns=REPLAY_COLUMNS)
    assert records[0]['prompt_tokens'] == 4
    assert 'user_tokens' not in records[0]
