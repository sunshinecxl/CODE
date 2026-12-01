"""校准会话抽样测试：只测纯函数，不读取真实 trace。"""
from src.runtime.sampling import sample_sessions


def _rec(turn_id, session, turn_index, tokens):
    return {
        'turn_identifier': turn_id,
        'session_root': session,
        'turn_index': turn_index,
        'prompt_tokens': tokens,
        'output_length': 8,
    }


def test_sample_sessions_returns_sorted_complete_sessions():
    records = [
        _rec(2, 100, 2, 200), _rec(1, 100, 1, 100),
        _rec(3, 200, 1, 150), _rec(4, 300, 1, 99999),
        # 额外一个合格会话，保证有 2 个候选可抽
        _rec(5, 400, 1, 300), _rec(6, 400, 2, 400),
    ]
    sessions = sample_sessions(records, n_sessions=2, seed=42, max_context_tokens=1000)
    assert len(sessions) == 2
    for session in sessions:
        ids = [r['turn_index'] for r in session]
        assert ids == sorted(ids)
    # 单轮与超上下文会话被排除
    roots = {s[0]['session_root'] for s in sessions}
    assert 300 not in roots


def test_sample_sessions_deterministic():
    records = [_rec(i, i, 1, 10 + i) for i in range(100)]
    a = sample_sessions(records, 5, seed=42, min_turns=1)
    b = sample_sessions(records, 5, seed=42, min_turns=1)
    assert a == b


def test_sample_sessions_stratifies_by_first_turn_length():
    """首轮长度应有分层：短/长会话都可能被选中。"""
    records = []
    for i in range(60):
        length = 100 if i % 2 == 0 else 10000
        records.append(_rec(i, i, 1, length))
        records.append(_rec(1000 + i, i, 2, length + 10))
    sessions = sample_sessions(records, n_sessions=10, seed=42, min_turns=2,
                               max_context_tokens=20000)
    assert len(sessions) == 10
    lengths = [s[0]['prompt_tokens'] for s in sessions]
    assert min(lengths) < 1000 and max(lengths) > 1000
