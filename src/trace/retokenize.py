"""WildChat-1M 的 DeepSeek 重 tokenize 流水线。

设计要点：
1. 只保存“每轮 user token + 元数据”，不保存完整 prompt：
   - prompt 可由 BOS + 历史 user token + 生成 token 精确重建；
   - 原始 assistant 只用于确定等长生成的 output_length 与前缀长度。
2. parquet 行与会话必须精确匹配：WildChat 的 conversation_hash 可能重复
   （同一 hash 下有多个彼此独立的一轮会话，也可能有一行多轮会话），
   因此匹配键使用 (source_shard, conversation_hash, 会话最后事件时间)；
   parquet 行的 turn 字段等于该会话的总轮数。
3. 输出按 split 分区的 parquet，便于训练预测器和回放器流式读取。
4. 事件流先在内存中构建会话树并切分，保证整条会话只属于一个 split。
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pyarrow as pa
import pyarrow.parquet as pq

from src.common.config import (
    CALIBRATION_FRACTION,
    EVENTS_PATH,
    PARQUET_DIR,
    SPLIT_RATIOS,
    TRACE_DIR,
)
from src.trace.segments import DeepSeekSegments
from src.trace.sessions import (
    assign_split,
    build_sessions,
    extract_turn_contents,
    parse_time,
)

# 输出 schema：所有列显式声明，避免不同批次推断出不同类型
SCHEMA = pa.schema([
    pa.field('turn_identifier', pa.uint64(), nullable=False),
    pa.field('session_root', pa.uint64(), nullable=False),
    pa.field('parent_id', pa.uint64(), nullable=True),
    pa.field('turn_index', pa.uint16(), nullable=False),
    pa.field('request_time', pa.string(), nullable=False),
    pa.field('source_shard', pa.string(), nullable=False),
    pa.field('source_row', pa.string(), nullable=False),
    pa.field('split', pa.string(), nullable=False),
    pa.field('user_tokens', pa.list_(pa.uint32()), nullable=False),
    pa.field('prefix_tokens', pa.uint32(), nullable=False),
    pa.field('prompt_tokens', pa.uint32(), nullable=False),
    pa.field('output_length', pa.uint32(), nullable=False),
    pa.field('user_content', pa.string(), nullable=False),
])

# 批处理规模：一次批量 encode 的轮次数（用户正文 + assistant 正文）
BATCH_TURNS = 5000


def read_events(path: Path = EVENTS_PATH) -> list[dict]:
    """读取全部请求事件；事件文件约 470MB，960GB 内存下可整体加载。"""
    events = []
    with path.open() as handle:
        for line in handle:
            events.append(json.loads(line))
    return events


def build_turn_records(
    events: list[dict],
    conversation: list[dict],
    segments,
    split: str,
) -> list[dict]:
    """把同一 parquet 行的多轮事件转换为逐轮记录。

    Args:
        events: 同一 source_row 的事件，按 turn_index 排序且属于同一会话父链。
        conversation: 该行保存的完整消息数组。
        segments: 提供 user_piece/output_piece 的分段器。
        split: 该会话所属数据集切分。

    Returns:
        逐轮记录列表；只含元数据与 user token，不复制完整上下文。
    """
    records = []
    prefix_length = 1  # BOS
    root_id = events[0].get('session_root', events[0]['turn_identifier'])
    for event in events:
        turn_index = event['turn_index']
        user_content, assistant_content = extract_turn_contents(conversation, turn_index)
        user_piece = segments.user_piece(user_content)
        output_piece = segments.output_piece(assistant_content)
        records.append({
            'turn_identifier': event['turn_identifier'],
            'session_root': root_id,
            'parent_id': event.get('parentchatID'),
            'turn_index': turn_index,
            'request_time': event['request_time'],
            'source_shard': event['source_shard'],
            'source_row': event['source_row'],
            'split': split,
            'user_tokens': user_piece,
            'prefix_tokens': prefix_length,
            'prompt_tokens': prefix_length + len(user_piece),
            # 等长生成 token 数 = 原始 assistant 正文 token 数（不含 EOS）
            'output_length': len(output_piece) - 1,
            'user_content': user_content,
        })
        prefix_length += len(user_piece) + len(output_piece)
    return records


def row_key(source_shard: str, source_row: str, row_time) -> tuple[str, str, object]:
    """构造 parquet 行与会话匹配用的规范化键。

    parquet 的 timestamp 是微秒精度，而事件 request_time 只有秒级精度；
    因此统一截断到秒。同时把时间统一转换成 UTC，避免同一时刻因
    时区表示不同而无法匹配。
    """
    if not isinstance(row_time, datetime):
        raise TypeError(f'row_time 必须是 datetime，收到 {type(row_time).__name__}')
    if row_time.tzinfo is None:
        row_time = row_time.replace(tzinfo=timezone.utc)
    row_time = row_time.astimezone(timezone.utc).replace(microsecond=0)
    return source_shard, source_row, row_time


def build_row_index(
    sessions: dict[int, list[dict]],
    strict: bool = False,
) -> dict[tuple, list[int]]:
    """构建 parquet 行 -> 会话根列表 的匹配索引。

    匹配键为 (source_shard, source_row, 会话最后一个事件的 request_time)。
    实测 WildChat-1M 中有 14 个键仍存在冲突（同一 hash、同一秒内多次提交，
    但 conversation 内容不同）。这类键在事件文件和 parquet 中都保持相同的
    稳定出现顺序，因此默认允许重复键、由 RowMatcher 按出现顺序一一配对；
    strict=True 时保留旧行为：键冲突立即抛错，用于数据完整性审计。

    Returns:
        {匹配键: [会话根 ID, ...]}，列表顺序 = 事件文件出现顺序。
    """
    index: dict[tuple, list[int]] = {}
    for root, chain in sessions.items():
        last_event = chain[-1]
        key = row_key(
            last_event['source_shard'],
            last_event['source_row'],
            parse_time(last_event['request_time']),
        )
        roots = index.setdefault(key, [])
        roots.append(root)
    if strict:
        ambiguous = {key: roots for key, roots in index.items() if len(roots) > 1}
        if ambiguous:
            key = next(iter(ambiguous))
            raise ValueError(f'行键冲突，无法唯一匹配 parquet 行: {key}')
    return index


class RowMatcher:
    """把 parquet 行按出现顺序匹配到同键会话队列。

    对于不存在冲突的键（绝大多数），行为等价于普通 dict 查表；
    对于冲突键，事件文件顺序与 parquet 行顺序一致（已抽样审计），
    因此用队列按顺序消费，保证每行只匹配一个会话、不会重复 tokenize。
    """

    def __init__(self, sessions: dict[int, list[dict]]):
        self._index = build_row_index(sessions)
        self._pending: dict[tuple, deque] = {
            key: deque(roots) for key, roots in self._index.items()
        }
        self.ambiguous_keys = [
            key for key, roots in self._index.items() if len(roots) > 1
        ]

    @property
    def key_count(self) -> int:
        """不同匹配键的数量。"""
        return len(self._index)

    @property
    def unconsumed_roots(self) -> list[int]:
        """扫描结束后仍未匹配到 parquet 行的会话根。"""
        return [root for queue in self._pending.values() for root in queue]

    def match(self, source_shard: str, source_row: str, row_time) -> int | None:
        """按顺序取出一个匹配的会话根；无匹配返回 None。"""
        key = row_key(source_shard, source_row, row_time)
        queue = self._pending.get(key)
        if not queue:
            return None
        return queue.popleft()


class _PrecomputedSegments:
    """用批量编码结果模拟 DeepSeekSegments 接口的轻量适配器。

    encode_contents 已在外层批量完成，这里只做查表，避免重复 tokenize。
    """

    def __init__(self, base: DeepSeekSegments, encoded_user: dict[str, list[int]],
                 encoded_assistant: dict[str, list[int]]):
        self._base = base
        self._encoded_user = encoded_user
        self._encoded_assistant = encoded_assistant
        self.USER_TAG = base.USER_TAG
        self.ASSISTANT_TAG = base.ASSISTANT_TAG
        self.NEWLINE = base.NEWLINE

    def user_piece(self, user_content: str) -> list[int]:
        tokens = self._encoded_user[user_content]
        return [self.USER_TAG] + tokens + [self.ASSISTANT_TAG, self.NEWLINE]

    def output_piece(self, assistant_content: str) -> list[int]:
        return self._encoded_assistant[assistant_content] + [self._base.EOS]


def _annotate_events(events: list[dict]) -> tuple[dict[int, list[dict]], dict[int, str]]:
    """构建会话树并切分；返回 (sessions, split_of_root)。"""
    sessions = build_sessions(events)
    split_of_root = assign_split(list(sessions.values()), SPLIT_RATIOS)
    return sessions, split_of_root


def _iter_parquet_rows(
    limit: int | None,
    shard_indices: set[int] | None = None,
) -> Iterable[tuple[str, str, object, int, list[dict]]]:
    """流式读取 parquet，输出 (shard, row_hash, row_time, turn_field, conversation)。

    使用 row group 迭代，避免一次性把 12GB 原始数据载入内存。
    shard_indices 非 None 时只处理指定索引的分片（并行重 tokenize 用）。
    """
    shards = sorted(PARQUET_DIR.glob('*.parquet'))
    if shard_indices is not None:
        shards = [shard for index, shard in enumerate(shards) if index in shard_indices]
    if not shards:
        raise FileNotFoundError(f'未找到 parquet 分片: {PARQUET_DIR}')
    remaining = limit
    for shard in shards:
        parquet_file = pq.ParquetFile(shard)
        for row_group in range(parquet_file.num_row_groups):
            table = parquet_file.read_row_group(
                row_group,
                columns=['conversation_hash', 'timestamp', 'turn', 'conversation'],
            )
            hashes = table.column('conversation_hash').to_pylist()
            times = table.column('timestamp').to_pylist()
            turns = table.column('turn').to_pylist()
            conversations = table.column('conversation').to_pylist()
            for row_hash, row_time, turn_field, conversation in zip(
                    hashes, times, turns, conversations):
                if remaining is not None:
                    if remaining <= 0:
                        return
                    remaining -= 1
                yield shard.name, row_hash, row_time, turn_field, conversation


def _writers(output_dir: Path):
    """惰性创建每个 split 的 parquet writer。"""
    opened = {}

    def get(split: str):
        if split not in opened:
            path = output_dir / split
            path.mkdir(parents=True, exist_ok=True)
            index = len(list(path.glob('turns-*.parquet')))
            filename = path / f'turns-{index:05d}.parquet'
            opened[split] = pq.ParquetWriter(filename, SCHEMA, compression='zstd')
        return opened[split]

    return get, opened


def main(argv: list[str] | None = None) -> None:
    """命令行入口：重 tokenize 全量 trace 并输出 manifest。"""
    parser = argparse.ArgumentParser(description='使用 DeepSeek tokenizer 重算 WildChat-1M trace')
    parser.add_argument('--limit', type=int, default=None, help='只处理前 N 个 parquet 行（冒烟测试）')
    parser.add_argument('--shards', type=str, default=None,
                        help='只处理指定 parquet 分片索引（逗号分隔，如 "0,1,2"）')
    parser.add_argument('--output', type=Path, default=TRACE_DIR, help='输出目录')
    args = parser.parse_args(argv)

    started = time.time()
    # 分片并行模式：每个进程写独立子目录，避免 parquet writer / manifest 冲突
    shard_indices = None
    if args.shards is not None:
        shard_indices = {int(x) for x in args.shards.split(',') if x.strip() != ''}
        args.output = args.output / f'shard-{min(shard_indices):05d}'
        print(f'只处理分片索引: {sorted(shard_indices)}', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / 'manifest.json'
    if manifest_path.exists():
        raise FileExistsError(f'输出目录已有 manifest，拒绝覆盖: {args.output}')

    print('读取事件流...', flush=True)
    events = read_events()
    sessions, split_of_root = _annotate_events(events)
    matcher = RowMatcher(sessions)
    print(
        f'会话数 {len(sessions)}，行索引键数 {matcher.key_count}，'
        f'冲突键数 {len(matcher.ambiguous_keys)}',
        flush=True,
    )

    segments = DeepSeekSegments()
    get_writer, writers = _writers(args.output)

    # 待处理任务：(会话事件链, conversation, split)
    pending: list[tuple[list[dict], list[dict], str]] = []
    split_buffers: dict[str, list[dict]] = defaultdict(list)
    split_counts: dict[str, int] = defaultdict(int)
    # 用 dict 存计数，避免嵌套函数里大量 nonlocal 声明
    stats = {'rows': 0, 'matched': 0, 'unmatched': 0,
             'turn_mismatch': 0, 'errors': 0, 'turns': 0, 'pending_turns': 0}

    def flush_pending() -> None:
        """批量 tokenize pending 任务并写入 split 缓冲区。"""
        if not pending:
            return
        user_contents = []
        assistant_contents = []
        for chain, conversation, _split in pending:
            for event in chain:
                user_content, assistant_content = extract_turn_contents(
                    conversation, event['turn_index'])
                user_contents.append(user_content)
                assistant_contents.append(assistant_content)
        encoded_user = dict(zip(
            user_contents, segments.encode_contents(user_contents)))
        encoded_assistant = dict(zip(
            assistant_contents, segments.encode_contents(assistant_contents)))
        precomputed = _PrecomputedSegments(segments, encoded_user, encoded_assistant)
        for chain, conversation, split in pending:
            try:
                records = build_turn_records(chain, conversation, precomputed, split)
            except ValueError:
                # 个别会话消息结构异常时跳过并计数，不让整个长任务崩溃
                stats['errors'] += 1
                continue
            split_buffers[split].extend(records)
            stats['turns'] += len(records)
            split_counts[split] += len(records)
        pending.clear()

    def flush_splits() -> None:
        """把超过阈值的 split 缓冲写入 parquet。"""
        for split, buffer in list(split_buffers.items()):
            if len(buffer) >= 20000:
                get_writer(split).write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
                split_buffers[split] = []

    print('开始重 tokenize...', flush=True)
    for shard, row_hash, row_time, turn_field, conversation in _iter_parquet_rows(
            args.limit, shard_indices):
        stats['rows'] += 1
        root = matcher.match(shard, row_hash, row_time)
        if root is None:
            # 没有事件对应（或只是多轮会话的中间快照行），不参与 tokenize
            stats['unmatched'] += 1
            continue
        chain = sessions[root]
        stats['matched'] += 1
        if turn_field != len(chain):
            # turn 字段与会话轮数不一致：数据歧义，跳过并在 manifest 中统计
            stats['turn_mismatch'] += 1
            continue
        pending.append((chain, conversation, split_of_root[root]))
        stats['pending_turns'] += len(chain)

        if stats['pending_turns'] >= BATCH_TURNS:
            flush_pending()
            stats['pending_turns'] = 0
            flush_splits()

        if stats['rows'] % 10000 == 0:
            print(f"已处理 {stats['rows']} 行 / {stats['turns']} 轮，"
                  f'耗时 {time.time()-started:.0f}s', flush=True)

    flush_pending()
    for split, buffer in split_buffers.items():
        if buffer:
            get_writer(split).write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
    for split, writer in writers.items():
        writer.close()

    manifest = {
        'tokenizer': 'DeepSeek-V4.1-Flash',
        'shards': args.shards,
        'ambiguous_row_keys': len(matcher.ambiguous_keys),
        'unmatched_session_roots': len(matcher.unconsumed_roots),
        'row_count': stats['rows'],
        'matched_rows': stats['matched'],
        'unmatched_rows': stats['unmatched'],
        'turn_field_mismatch_rows': stats['turn_mismatch'],
        'conversation_error_sessions': stats['errors'],
        'turn_count': stats['turns'],
        'split_ratios': SPLIT_RATIOS,
        'calibration_fraction': CALIBRATION_FRACTION,
        'split_turn_counts': dict(split_counts),
        'seconds': time.time() - started,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'完成：{manifest}', flush=True)
