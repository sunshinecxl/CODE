"""校准 CLI 的纯函数测试：不启动服务、不访问网络。"""
from scripts.calibrate_ttft import build_arg_parser, resolve_profile_sessions


def test_profile_accepts_smoke_and_full():
    parser = build_arg_parser()
    args = parser.parse_args(['--profile', 'smoke'])
    assert args.profile == 'smoke'
    args = parser.parse_args(['--profile', 'full'])
    assert args.profile == 'full'


def test_profile_rejects_unknown():
    parser = build_arg_parser()
    try:
        parser.parse_args(['--profile', 'unknown'])
    except SystemExit:
        return
    raise AssertionError('未知 profile 应导致参数错误')


def test_resolve_profile_sessions_uses_config():
    assert resolve_profile_sessions('smoke') == 50
    assert resolve_profile_sessions('full') == 300


def test_service_flags_default_false():
    args = build_arg_parser().parse_args(['--profile', 'smoke'])
    assert not args.service_only
    assert not args.reuse_service
    assert not args.stop_service


def test_measure_session_clears_gpu_and_l1_each_turn(monkeypatch=None):
    """每轮请求前必须同时清 GPU 前缀缓存与 LMCache L1，隔离 L2 命中。"""
    from types import SimpleNamespace
    from scripts.calibrate_ttft import measure_session

    class FakeClient:
        def __init__(self):
            self.reset_calls = 0
            self.clear_l1_calls = 0

        def reset_prefix_cache(self):
            self.reset_calls += 1
            return True

        def clear_l1_cache(self):
            self.clear_l1_calls += 1
            return True

        def measure_turn(self, messages, max_tokens, turn_index, prompt_tokens,
                         temperature, top_p):
            return SimpleNamespace(
                ttft_seconds=0.1,
                total_seconds=0.2,
                reply_text=f'reply-{turn_index}',
                usage_prompt_tokens=prompt_tokens + 1,
                usage_completion_tokens=5,
                generated_tokens=5,
            )

    records = [
        {'turn_index': 1, 'prompt_tokens': 10, 'user_content': 'u1'},
        {'turn_index': 2, 'prompt_tokens': 20, 'user_content': 'u2'},
        {'turn_index': 3, 'prompt_tokens': 30, 'user_content': 'u3'},
    ]
    client = FakeClient()
    rows = measure_session(client, records, max_tokens=8)

    assert client.reset_calls == 3
    assert client.clear_l1_calls == 3
    assert len(rows) == 3
    assert rows[0]['is_cold'] is True
    assert rows[1]['is_cold'] is False
