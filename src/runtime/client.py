"""OpenAI 兼容流式客户端：逐轮发送 prompt 并精确记录 TTFT。

设计要点：
- build_messages / parse_stream_event 是纯函数，便于单元测试；
- RuntimeClient 只负责网络 IO（requests 流式请求），不包含业务逻辑。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

import requests


@dataclass
class TurnMeasurement:
    """单轮请求的测量结果。"""

    turn_index: int          # 会话内轮次（从 1 开始）
    prompt_tokens: int       # 该轮 prompt 的 DeepSeek token 数（trace 记录值）
    generated_tokens: int    # 实际收到的生成 token 数（按流式块估算）
    ttft_seconds: float      # 发送请求到收到第一个非空内容块的时间
    total_seconds: float     # 发送请求到流结束的总时间
    reply_text: str          # 生成的 assistant 正文（进入下一轮上下文）
    # vLLM usage 统计（stream_options.include_usage）；缺失时为 None
    usage_prompt_tokens: int | None = None
    usage_completion_tokens: int | None = None


def build_messages(
    session_records: list[dict],
    assistant_replies: list[str],
    turn_index: int,
) -> list[dict]:
    """构造多轮会话的 OpenAI chat messages。

    历史轮次用“原始 user + 真实生成 assistant”逐轮交错；
    本轮 user 追加在末尾。生成文本成为下一轮上下文的一部分。

    Args:
        session_records: 该会话按 turn_index 排序的轮次记录（含 user_content）。
        assistant_replies: 已完成轮次的生成正文；长度应等于 turn_index-1。
        turn_index: 当前要发送的轮次（1 表示首轮，无历史）。

    Returns:
        OpenAI chat 格式的 messages 列表。
    """
    messages: list[dict] = []
    for position, record in enumerate(session_records):
        current_index = record['turn_index']
        if current_index >= turn_index:
            break
        # 历史轮：user 来自 trace，assistant 来自模型真实生成
        messages.append({'role': 'user', 'content': record['user_content']})
        if position < len(assistant_replies):
            messages.append({'role': 'assistant', 'content': assistant_replies[position]})
    # 本轮 user prompt
    current = next(r for r in session_records if r['turn_index'] == turn_index)
    messages.append({'role': 'user', 'content': current['user_content']})
    return messages


def parse_stream_event(event: dict) -> str:
    """从 SSE 解析出的 JSON 对象中提取增量文本；无内容返回空串。"""
    choices = event.get('choices') or []
    if not choices:
        return ''
    delta = choices[0].get('delta') or {}
    content = delta.get('content')
    return content if isinstance(content, str) else ''


def parse_usage(event: dict) -> tuple[int | None, int | None]:
    """从 SSE 事件中提取 usage 的 prompt/completion token 数。

    只有开启 stream_options.include_usage 时，vLLM 才会在流末尾
    发送带 usage 的事件（choices 为空列表）。
    """
    usage = event.get('usage') or {}
    prompt = usage.get('prompt_tokens')
    completion = usage.get('completion_tokens')
    return (
        int(prompt) if isinstance(prompt, int) else None,
        int(completion) if isinstance(completion, int) else None,
    )


class RuntimeClient:
    """vLLM OpenAI 兼容 API 的最小流式客户端。"""

    def __init__(self, base_url: str, model: str, timeout: float = 600.0):
        """Args:
            base_url: 如 http://127.0.0.1:8000/v1。
            model: served-model-name。
            timeout: 单请求超时（秒）。
        """
        self._base_url = base_url.rstrip('/')
        self._model = model
        self._timeout = timeout

    def reset_prefix_cache(self) -> bool:
        """清空 vLLM GPU 前缀缓存，确保下一轮命中来自 LMCache L2。

        vLLM 的管理端点是服务根路径下的 /reset_prefix_cache（不在 /v1 下）。
        返回是否成功；失败时调用方可以继续（只是会记录警告）。
        """
        root = self._base_url.rsplit('/v1', 1)[0] if self._base_url.endswith('/v1') else self._base_url
        try:
            response = requests.post(f'{root}/reset_prefix_cache', timeout=10.0)
            return response.status_code == 200
        except requests.RequestException:
            return False

    def clear_l1_cache(self, port: int = 8080, host: str = '127.0.0.1') -> bool:
        """清空 LMCache server 的 L1（内存）缓存，保留 L2 桶数据。

        LMCache HTTP 管理端点 POST /cache/clear 只支持 tier=l1。
        校准时在每轮请求前调用，与 reset_prefix_cache 一起确保
        热命中测量走 L2（fs adapter）路径，而不是 GPU/L1 命中。

        Args:
            port: LMCache HTTP 管理端口（lmcache server --http-port）。
            host: LMCache HTTP 服务地址。

        Returns:
            是否成功；失败时调用方可继续（只是隔离效果会下降）。
        """
        try:
            response = requests.post(f'http://{host}:{port}/cache/clear', timeout=10.0)
            return response.status_code == 200
        except requests.RequestException:
            return False

    def measure_turn(
        self,
        messages: list[dict],
        max_tokens: int,
        turn_index: int = 1,
        prompt_tokens: int = 0,
        temperature: float = 1.0,
        top_p: float = 0.95,
    ) -> TurnMeasurement:
        """发送一轮流式请求并测量 TTFT。

        TTFT 定义：请求发出到收到第一个包含非空 delta.content 的 SSE 块。
        """
        payload = {
            'model': self._model,
            'messages': messages,
            'max_tokens': max_tokens,
            'temperature': temperature,
            'top_p': top_p,
            'stream': True,
            # 让 vLLM 在流末尾返回真实 token 计数，替代 trace 估算值
            'stream_options': {'include_usage': True},
        }
        start = time.perf_counter()
        ttft: float | None = None
        pieces: list[str] = []
        usage_prompt: int | None = None
        usage_completion: int | None = None
        response = requests.post(
            f'{self._base_url}/chat/completions',
            json=payload,
            stream=True,
            timeout=self._timeout,
        )
        response.raise_for_status()
        # requests 的 iter_lines 已按 SSE 分行；逐行解析 data: {...}
        for raw_line in response.iter_lines(decode_unicode=True):
            if not raw_line or not raw_line.startswith('data:'):
                continue
            data = raw_line[5:].strip()
            if data == '[DONE]':
                break
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue
            usage = parse_usage(event)
            if usage != (None, None):
                usage_prompt, usage_completion = usage
            piece = parse_stream_event(event)
            if not piece:
                continue
            now = time.perf_counter()
            if ttft is None:
                ttft = now - start
            pieces.append(piece)
        total = time.perf_counter() - start
        return TurnMeasurement(
            turn_index=turn_index,
            prompt_tokens=prompt_tokens,
            generated_tokens=len(pieces),
            ttft_seconds=ttft if ttft is not None else total,
            total_seconds=total,
            reply_text=''.join(pieces),
            usage_prompt_tokens=usage_prompt,
            usage_completion_tokens=usage_completion,
        )
