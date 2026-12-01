"""测试会话级 KV chunk 归属与读取依赖计算。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiments.chunks import chunk_bytes, plan_session_chunks


def _turn(prefix, prompt, output):
    return {'prefix_tokens': prefix, 'prompt_tokens': prompt, 'output_length': output}


def test_chunk_bytes_constant():
    # v2 实测口径：LMCache 落盘 458,240 B/chunk（256 token × 1790 B/token，
    # 全局总量，不再按 rank 拆分；来自 calibration_full 的 bucket_stats）
    assert chunk_bytes() == 256 * 1790


def test_first_turn_owns_completed_chunks_only():
    # prompt=10, output=300 -> 上下文末 310，完成 chunk0(0-256) 与 chunk1(256-512)? 512>310 否
    turns = [_turn(1, 10, 300)]
    plan = plan_session_chunks(turns, chunk_tokens=256)
    assert plan[0]['completed_chunks'] == [0]
    assert plan[0]['required_chunks'] == []   # prefix=1，没有完整 chunk


def test_next_turn_reads_prefix_chunks_and_owns_new_chunks():
    # 轮1: prompt=10, output=300 -> end=310（完成 chunk0）
    # 轮2: prefix=310, prompt=500, output=300 -> end=800
    #   读取：prefix=310 内完整 chunk 只有 chunk0
    #   完成：边界 512 与 768 都 <=800 且 >310，因此 chunk1 与 chunk2 都归轮2
    turns = [_turn(1, 10, 300), _turn(310, 500, 300)]
    plan = plan_session_chunks(turns, chunk_tokens=256)
    assert plan[0]['completed_chunks'] == [0]
    assert plan[1]['required_chunks'] == [0]
    assert plan[1]['completed_chunks'] == [1, 2]


def test_cross_turn_chunk_belongs_to_completing_turn():
    # 轮1 end=100；轮2 end=300 -> chunk0(0-256) 由轮2完成
    turns = [_turn(1, 10, 90), _turn(100, 200, 200)]
    plan = plan_session_chunks(turns, chunk_tokens=256)
    assert plan[0]['completed_chunks'] == []
    assert plan[1]['completed_chunks'] == [0]
    assert plan[1]['required_chunks'] == []
