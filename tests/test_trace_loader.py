"""测试重 tokenize 结果的统一加载：跨 shard 合并并按时间排序。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyarrow as pa
import pyarrow.parquet as pq

from src.trace.loader import load_split, merge_turn_records
from src.trace.retokenize import SCHEMA


def _row(turn_id, root, request_time, turn_index=1, prefix=1, prompt=10, output=5):
    return {
        'turn_identifier': turn_id,
        'session_root': root,
        'parent_id': None if turn_index == 1 else root,
        'turn_index': turn_index,
        'request_time': request_time,
        'source_shard': 's.parquet',
        'source_row': f'r{root}',
        'split': 'test',
        'user_tokens': [1, 2, 3],
        'prefix_tokens': prefix,
        'prompt_tokens': prompt,
        'output_length': output,
        'user_content': 'x',
    }


def test_merge_turn_records_sorts_by_time_then_id():
    a = [_row(2, 2, '2023-04-01T00:00:02+00:00'), _row(1, 1, '2023-04-01T00:00:01+00:00')]
    b = [_row(3, 3, '2023-04-01T00:00:02+00:00')]
    merged = merge_turn_records([a, b])
    assert [r['turn_identifier'] for r in merged] == [1, 2, 3]


def test_load_split_reads_all_shard_partitions(tmp_path):
    for shard in ('shard-00000', 'shard-00002'):
        split_dir = tmp_path / shard / 'test'
        split_dir.mkdir(parents=True)
        table = pa.Table.from_pylist(
            [_row(1 if shard.endswith('0') else 2, 1 if shard.endswith('0') else 2,
                  '2023-04-01T00:00:01+00:00' if shard.endswith('0')
                  else '2023-04-01T00:00:02+00:00')],
            schema=SCHEMA,
        )
        pq.write_table(table, split_dir / 'turns-00000.parquet')
    records = load_split('test', root=tmp_path)
    assert [r['turn_identifier'] for r in records] == [1, 2]
    assert records[0]['request_time'] <= records[1]['request_time']
