"""会话级 KV chunk 归属与读取依赖计算。

LMCache 按 chunk_size 个 token 切分 KV。本模块把每轮请求的 token 边界
映射到 chunk 索引：

- completed_chunks：该轮“完成”的 chunk。跨轮 chunk（上一轮未写满、
  本轮继续增长后写满）归属于使其完成的轮次，本轮按该轮副本数存储；
- required_chunks：下一轮 prompt 到达时，prefix 内完整的 chunk 集合；
  只有这些 chunk 全部可从 L2 读回，才记一次完整前缀命中。
"""
from __future__ import annotations

from src.common.config import (
    BYTES_PER_TOKEN,
    CHUNK_TOKENS,
)


def chunk_bytes(chunk_tokens: int = CHUNK_TOKENS) -> int:
    """返回一个 chunk 的 KV 落盘字节数（全局口径）。

    v2 起使用 LMCache 实测落盘值：chunk token 数 × BYTES_PER_TOKEN。
    BYTES_PER_TOKEN 已包含全部 TP rank 与传输组开销，不再乘 TP。
    """
    if chunk_tokens <= 0:
        raise ValueError('chunk_tokens 必须为正数')
    return chunk_tokens * BYTES_PER_TOKEN


def completed_chunks_between(previous_end: int, context_end: int, chunk_tokens: int) -> list[int]:
    """计算 (previous_end, context_end] 区间内新完成的 chunk 索引。

    chunk c 的覆盖范围是 [c*chunk_tokens, (c+1)*chunk_tokens)，
    当上下文长度 >= (c+1)*chunk_tokens 时该 chunk 完成。
    """
    # c >= previous_end // T 保证 (c+1)*T > previous_end（不会重复归属）
    # c <  context_end // T 保证 (c+1)*T <= context_end（确实已完成）
    return list(range(previous_end // chunk_tokens, context_end // chunk_tokens))


def required_chunks_for_prefix(prefix_tokens: int, chunk_tokens: int) -> list[int]:
    """计算 prefix 内完整 chunk 的索引（完整前缀命中需要读回的依赖）。"""
    return list(range(prefix_tokens // chunk_tokens))


def plan_session_chunks(
    turns: list[dict],
    chunk_tokens: int = CHUNK_TOKENS,
) -> list[dict]:
    """为一列同会话、按轮次排序的请求计算 chunk 计划。

    Args:
        turns: 逐轮记录，须包含 prefix_tokens / prompt_tokens / output_length。
        chunk_tokens: KV chunk 的 token 数，须与 lmcache server 一致。

    Returns:
        每轮一个 dict：
        - required_chunks: 本轮 prompt 前缀内完整 chunk（读取依赖）；
        - completed_chunks: 本轮新完成的 chunk（本轮写入 L2 的对象）；
        - context_end_tokens: 本轮生成结束后会话上下文 token 数。
    """
    if chunk_tokens <= 0:
        raise ValueError('chunk_tokens 必须为正数')

    plan = []
    previous_end = 0  # 上一轮结束时的上下文长度；第一轮从 0 开始
    for turn in turns:
        prefix = int(turn['prefix_tokens'])
        prompt = int(turn['prompt_tokens'])
        output = int(turn['output_length'])
        if prefix < previous_end:
            raise ValueError(
                f"prefix_tokens({prefix}) 小于上一轮上下文末尾({previous_end})，"
                '会话轮次顺序可能错误'
            )
        context_end = prompt + output
        plan.append({
            'required_chunks': required_chunks_for_prefix(prefix, chunk_tokens),
            'completed_chunks': completed_chunks_between(previous_end, context_end, chunk_tokens),
            'context_end_tokens': context_end,
        })
        previous_end = context_end
    return plan
