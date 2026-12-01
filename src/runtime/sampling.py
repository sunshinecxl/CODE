"""从重 tokenize trace 中抽样多轮会话，用于 TTFT 校准。

只做纯函数式的抽样与过滤：
- 输入是 loader 读出的轮次记录（dict 列表）；
- 输出是“每个会话一轮次列表”的二维列表；
- 不做任何 IO，方便单元测试与替换抽样策略。
"""
from __future__ import annotations

import random
from collections import defaultdict


def sample_sessions(
    records: list[dict],
    n_sessions: int,
    seed: int,
    min_turns: int = 2,
    max_context_tokens: int = 32768,
) -> list[list[dict]]:
    """按会话抽样，并按首轮长度分层，保证冷启动样本长度多样性。

    Args:
        records: 轮次记录列表；需要 session_root / turn_index / prompt_tokens 字段。
        n_sessions: 目标会话数。
        seed: 随机种子；同种子结果完全一致。
        min_turns: 每个会话最少轮数（<2 会被过滤，无法测热命中）。
        max_context_tokens: 任一轮 prompt 超过该值即排除整个会话，
            避免校准请求超出 vLLM max_model_len。

    Returns:
        会话列表；每个元素是该会话按 turn_index 排序的轮次记录列表。
    """
    # 1) 按 session_root 聚合
    groups: dict[int, list[dict]] = defaultdict(list)
    for record in records:
        groups[record['session_root']].append(record)

    candidates: list[list[dict]] = []
    for session_records in groups.values():
        # 排除轮数不足的会话：没有下一轮就无法测 L2 前缀命中
        if len(session_records) < min_turns:
            continue
        # 排除任一轮超过上下文上限的会话（整会话排除，保持轮次完整）
        if any(r['prompt_tokens'] > max_context_tokens for r in session_records):
            continue
        session_records.sort(key=lambda r: r['turn_index'])
        candidates.append(session_records)

    if n_sessions >= len(candidates):
        return candidates

    # 2) 按首轮 prompt_tokens 分层抽样：分 4 个长度档，
    #    每档内随机取 floor/ceil 配额，保证短/长 prompt 都有代表性。
    rng = random.Random(seed)
    rng.shuffle(candidates)
    buckets: list[list[list[dict]]] = [[], [], [], []]
    lengths = [s[0]['prompt_tokens'] for s in candidates]
    if lengths:
        # 用排序位置划分 4 档，避免被极端值拉偏
        ordered = sorted(lengths)
        n = len(ordered)
        cuts = [ordered[(n * i) // 4] for i in range(4)]
        for session in candidates:
            length = session[0]['prompt_tokens']
            for bucket_index in range(3, -1, -1):
                if length >= cuts[bucket_index] or bucket_index == 0:
                    buckets[bucket_index].append(session)
                    break

    selected: list[list[dict]] = []
    base = n_sessions // 4
    extra = n_sessions % 4
    for bucket_index in range(4):
        quota = base + (1 if bucket_index < extra else 0)
        selected.extend(buckets[bucket_index][:quota])
        if len(selected) >= n_sessions:
            break

    # 3) 不足时用剩余候选补齐（分层配额可能为空）
    selected_set = {id(s) for s in selected}
    for session in candidates:
        if len(selected) >= n_sessions:
            break
        if id(session) not in selected_set:
            selected.append(session)
    return selected[:n_sessions]
