"""runtime 流式客户端测试：只测消息构造与计时逻辑，不发真实请求。"""
from src.runtime.client import TurnMeasurement, build_messages, parse_stream_event, parse_usage


def test_build_messages_interleaves_history():
    records = [
        {'turn_index': 1, 'user_content': '第一问'},
        {'turn_index': 2, 'user_content': '第二问'},
    ]
    messages = build_messages(records, assistant_replies=['回答一'], turn_index=2)
    assert messages == [
        {'role': 'user', 'content': '第一问'},
        {'role': 'assistant', 'content': '回答一'},
        {'role': 'user', 'content': '第二问'},
    ]


def test_build_messages_first_turn():
    records = [{'turn_index': 1, 'user_content': '你好'}]
    messages = build_messages(records, assistant_replies=[], turn_index=1)
    assert messages == [{'role': 'user', 'content': '你好'}]


def test_parse_stream_event_extracts_delta_content():
    event = {'choices': [{'delta': {'content': 'abc'}, 'finish_reason': None}]}
    assert parse_stream_event(event) == 'abc'


def test_parse_stream_event_ignores_empty():
    assert parse_stream_event({'choices': [{'delta': {}}]}) == ''
    assert parse_stream_event({}) == ''


def test_turn_measurement_fields():
    m = TurnMeasurement(
        turn_index=2, prompt_tokens=100, generated_tokens=20,
        ttft_seconds=0.5, total_seconds=2.0, reply_text='hi',
    )
    assert m.generated_tokens == 20 and m.ttft_seconds == 0.5


def test_parse_usage_extracts_token_counts():
    assert parse_usage({'usage': {'prompt_tokens': 123, 'completion_tokens': 45}}) == (123, 45)
    assert parse_usage({'choices': []}) == (None, None)


def test_turn_measurement_usage_defaults_none():
    m = TurnMeasurement(
        turn_index=1, prompt_tokens=10, generated_tokens=1,
        ttft_seconds=0.1, total_seconds=1.0, reply_text='a',
    )
    assert m.usage_prompt_tokens is None
    assert m.usage_completion_tokens is None


def test_clear_l1_cache_posts_to_lmcache_http(monkeypatch):
    """清 L1 必须调用 LMCache HTTP 管理端点 /cache/clear。"""
    from src.runtime import client as client_module
    from src.runtime.client import RuntimeClient

    calls = []

    class FakeResponse:
        status_code = 200

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse()

    monkeypatch.setattr(client_module.requests, 'post', fake_post)
    c = RuntimeClient(base_url='http://127.0.0.1:8000/v1', model='m')
    assert c.clear_l1_cache(port=8080) is True
    assert calls == [('http://127.0.0.1:8080/cache/clear', {'timeout': 10.0})]


def test_clear_l1_cache_returns_false_on_error(monkeypatch):
    from src.runtime import client as client_module
    from src.runtime.client import RuntimeClient

    def fake_post(url, **kwargs):
        raise client_module.requests.RequestException('down')

    monkeypatch.setattr(client_module.requests, 'post', fake_post)
    c = RuntimeClient(base_url='http://127.0.0.1:8000/v1', model='m')
    assert c.clear_l1_cache() is False
