"""测试 WildChat 事件流 -> 会话树 -> 训练/验证/测试切分的纯逻辑。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.trace.sessions import (
    assign_split,
    build_sessions,
    extract_turn_contents,
    flatten_turns,
)


def _events():
    # 三条会话：A 两轮、B 一轮、C 一轮；时间顺序即事件顺序
    return [
        dict(turn_identifier=101, parentchatID=None, request_time='2023-04-01T00:10:00+00:00', turn_index=1),
        dict(turn_identifier=102, parentchatID=101, request_time='2023-04-01T00:20:00+00:00', turn_index=2),
        dict(turn_identifier=201, parentchatID=None, request_time='2023-04-01T00:30:00+00:00', turn_index=1),
        dict(turn_identifier=301, parentchatID=None, request_time='2023-04-02T00:00:00+00:00', turn_index=1),
    ]


def test_build_sessions_groups_parent_chains():
    sessions = build_sessions(_events())
    assert set(sessions) == {101, 201, 301}      # 根 turn_identifier
    assert [t['turn_identifier'] for t in sessions[101]] == [101, 102]
    assert sessions[201][0]['turn_identifier'] == 201
    # 每条会话内时间必须递增，轮次必须连续
    assert sessions[101][1]['turn_index'] == 2


def test_extract_turn_contents_picks_correct_pair():
    conv = [
        {'role': 'user', 'content': 'u1'},
        {'role': 'assistant', 'content': 'a1'},
        {'role': 'user', 'content': 'u2'},
        {'role': 'assistant', 'content': 'a2'},
    ]
    assert extract_turn_contents(conv, 1) == ('u1', 'a1')
    assert extract_turn_contents(conv, 2) == ('u2', 'a2')


def test_assign_split_by_session_root_time_is_disjoint_and_ordered():
    events = _events()
    sessions = build_sessions(events)
    roots = sorted(sessions.values(), key=lambda turns: turns[0]['request_time'])
    split = assign_split(roots, ratios={'train': 0.5, 'validation': 0.2, 'test': 0.3})
    # 前两条（按根时间）为 train，第三条为 test（0.5 边界后无 validation 会话）
    assert split[101] == 'train'
    assert split[201] == 'train'
    assert split[301] == 'test'
    assert set(split.values()) <= {'train', 'validation', 'test'}


def test_flatten_turns_preserves_global_time_order():
    events = _events()
    sessions = build_sessions(events)
    turns = flatten_turns(sessions)
    assert [t['turn_identifier'] for t in turns] == [101, 102, 201, 301]
    assert all(turns[i]['request_time'] <= turns[i + 1]['request_time'] for i in range(len(turns) - 1))
