"""重 tokenize 结果的统一加载。

trace 由 7 个并行进程分别写入 trace_ds/shard-*/{split}/ 下；
本模块把同一 split 的所有分片合并，并按 (request_time, turn_identifier)
全局排序，供预测器训练和回放器直接使用。
"""
from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

from src.common.config import TRACE_DIR
from src.trace.retokenize import SCHEMA


# 回放实验只需要这些元数据列；不加载 token 大数组与正文文本，显著降低内存。
REPLAY_COLUMNS = (
    'turn_identifier',
    'session_root',
    'parent_id',
    'turn_index',
    'request_time',
    'prefix_tokens',
    'prompt_tokens',
    'output_length',
    'split',
    'source_shard',
    'source_row',
)


def merge_turn_records(record_groups: list[list[dict]]) -> list[dict]:
    """合并多组轮次记录并按全局时间排序。

    同一时刻可能存在多个请求，次级排序用 turn_identifier 保证结果稳定。
    """
    merged = [record for group in record_groups for record in group]
    merged.sort(key=lambda record: (record['request_time'], record['turn_identifier']))
    return merged


def load_split(
    split: str,
    root: Path = TRACE_DIR,
    columns: tuple[str, ...] | None = None,
) -> list[dict]:
    """读取某个 split 的全部轮次记录（跨所有 shard 子目录）。

    Args:
        split: 'train' / 'validation' / 'test'。
        root: trace 根目录，默认 trace_ds/。
        columns: 需要读取的列；None 表示读取全部列。

    Returns:
        按 (request_time, turn_identifier) 排序的记录列表。
    """
    if split not in ('train', 'validation', 'test'):
        raise ValueError(f'未知 split: {split}')
    files = sorted(Path(root).glob(f'shard-*/{split}/turns-*.parquet'))
    if not files:
        raise FileNotFoundError(f'{root} 下未找到 split={split} 的 parquet 文件')
    # pyarrow 的 columns 参数要求 list；这里统一转换，避免调用方传 tuple 报错
    selected_columns = list(columns) if columns is not None else None
    groups = []
    for path in files:
        table = pq.read_table(path, columns=selected_columns)
        groups.append(table.to_pylist())
    return merge_turn_records(groups)
