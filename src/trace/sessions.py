"""WildChat 事件流到会话树的纯逻辑层。

职责（与 tokenize 解耦）：
1. build_sessions：把带 parentchatID 的事件按父链归并为会话；
2. extract_turn_contents：从 parquet 的 conversation 数组取出第 n 轮 user/assistant 文本；
3. assign_split：按会话根请求时间切分 train/validation/test，整条会话只属一个 split；
4. flatten_turns：输出全局按时间排序的轮次序列，供回放器直接使用。
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime


def parse_time(value):
    """解析 ISO8601 时间戳为可比较的 datetime 对象。"""
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(value)


def build_sessions(events: list[dict]) -> dict[int, list[dict]]:
    """把事件按 parentchatID 父链组织为会话。

    Args:
        events: wildchat_request_events.jsonl 中的对象列表，字段须包含
            turn_identifier / parentchatID / request_time / turn_index。

    Returns:
        {根 turn_identifier: 该会话按时间排序的事件列表}。

    Raises:
        ValueError: 出现未知父、环、轮次不连续或会话内时间倒退时抛出。
    """
    by_id = {}
    for event in events:
        turn_id = event['turn_identifier']
        if turn_id in by_id:
            raise ValueError(f'重复 turn_identifier: {turn_id}')
        by_id[turn_id] = event

    children = defaultdict(list)
    roots = []
    for event in events:
        parent = event['parentchatID']
        if parent is None:
            roots.append(event['turn_identifier'])
        else:
            if parent not in by_id:
                raise ValueError(f"turn {event['turn_identifier']} 的父 {parent} 不存在")
            children[parent].append(event['turn_identifier'])

    sessions = {}
    for root in roots:
        chain = []
        current = root
        seen = set()
        while current is not None:
            if current in seen:
                raise ValueError(f'会话 {root} 存在父链环')
            seen.add(current)
            chain.append(by_id[current])
            child_ids = sorted(
                children[current],
                key=lambda tid: (parse_time(by_id[tid]['request_time']), tid),
            )
            if len(child_ids) > 1:
                # WildChat 每个请求最多一个直接子请求；多个子会破坏轮次语义
                raise ValueError(f'turn {current} 有多个子请求: {child_ids}')
            current = child_ids[0] if child_ids else None

        chain.sort(key=lambda event: parse_time(event['request_time']))
        for expected, event in enumerate(chain, start=1):
            actual = event['turn_index']
            if actual != expected:
                raise ValueError(
                    f"会话 {root} 轮次不连续: 第 {expected} 个事件 turn_index={actual}"
                )
            if event['parentchatID'] is not None and event not in chain:
                pass  # 仅为保留结构检查的可读性；父链已在上面验证
        sessions[root] = chain
    return sessions


def extract_turn_contents(conversation: list[dict], turn_index: int) -> tuple[str, str]:
    """从 parquet 的 conversation 数组抽取指定轮次的 user/assistant 正文。

    Args:
        conversation: 一次请求看到的消息数组，按 user/assistant 交替。
        turn_index: 1 起始的目标轮次。

    Returns:
        (user_content, assistant_content)。

    Raises:
        ValueError: 消息数量不足、角色不匹配或轮次越界。
    """
    pair_offset = (turn_index - 1) * 2
    if pair_offset + 1 >= len(conversation):
        raise ValueError(f'轮次 {turn_index} 超出 conversation 长度 {len(conversation)}')
    user_message = conversation[pair_offset]
    assistant_message = conversation[pair_offset + 1]
    if user_message.get('role') != 'user' or assistant_message.get('role') != 'assistant':
        raise ValueError(f'第 {turn_index} 轮消息角色不是 user/assistant')
    return str(user_message.get('content', '')), str(assistant_message.get('content', ''))


def assign_split(
    session_roots: list[list[dict]],
    ratios: dict[str, float],
) -> dict[int, str]:
    """按会话根请求时间顺序切分数据集（整会话归属，不跨 split 泄漏）。

    Args:
        session_roots: 每个元素是一条会话的事件列表。
        ratios: split 名到比例，如 {'train': 0.5, 'validation': 0.2, 'test': 0.3}。

    Returns:
        {根 turn_identifier: split 名}。
    """
    if sum(ratios.values()) <= 0 or any(value < 0 for value in ratios.values()):
        raise ValueError(f'非法切分比例: {ratios}')

    ordered = sorted(session_roots, key=lambda turns: turns[0]['request_time'])
    total = len(ordered)
    assignment = {}
    boundary = 0
    for split, ratio in ratios.items():
        boundary += ratio
        cut = round(total * boundary)
        for turns in ordered[:cut]:
            root_id = turns[0]['turn_identifier']
            if root_id not in assignment:
                assignment[root_id] = split
    # 兜底：浮点边界误差导致未覆盖时归入最后一个 split
    last_split = list(ratios)[-1]
    for turns in ordered:
        assignment.setdefault(turns[0]['turn_identifier'], last_split)
    return assignment


def flatten_turns(sessions: dict[int, list[dict]]) -> list[dict]:
    """把所有会话轮次合并为全局时间顺序的列表。"""
    turns = [turn for chain in sessions.values() for turn in chain]
    turns.sort(key=lambda event: parse_time(event['request_time']))
    return turns
