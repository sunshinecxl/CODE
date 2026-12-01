"""DeepSeek chat 模板的精确 token 分段工具。

WildChat 会话按轮次重 tokenize 时，必须保证：
1. 每轮 user prompt 的 token 序列是上一轮完整上下文的严格后缀；
2. 生成 token 可以直接替换原始 assistant 正文，且不破坏模板结构。

经与官方 chat_template.jinja 逐 token 对齐验证：
- prompt_n  = BOS + Σ(user_piece_i + assistant_piece_i) + user_piece_n
- user_piece      = [UserTag] + content + [AssistantTag, Newline]
- assistant_piece = content + [EOS]   （Newline 已属于 user_piece 末尾）
- generated_piece = generated_token_ids + [EOS]
"""
from __future__ import annotations

from typing import Iterable

from transformers import AutoTokenizer

from src.common.config import (
    MODEL_PATH,
    TOKEN_ASSISTANT_TAG,
    TOKEN_BOS,
    TOKEN_EOS,
    TOKEN_NEWLINE,
    TOKEN_USER_TAG,
)


class DeepSeekSegments:
    """封装 DeepSeek V4.1 chat 模板的分段规则。"""

    def __init__(self, model_path: str = str(MODEL_PATH)):
        # trust_remote_code：本地模型自带 tokenizer 实现
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.BOS = TOKEN_BOS
        self.EOS = TOKEN_EOS
        self.USER_TAG = TOKEN_USER_TAG
        self.ASSISTANT_TAG = TOKEN_ASSISTANT_TAG
        self.NEWLINE = TOKEN_NEWLINE

    def encode_contents(self, contents: Iterable[str]) -> list[list[int]]:
        """批量编码正文文本；不添加任何特殊 token。"""
        return [self.tokenizer.encode(text, add_special_tokens=False) for text in contents]

    def encode_content(self, content: str) -> list[int]:
        """编码单个正文文本；不添加任何特殊 token。"""
        return self.tokenizer.encode(content, add_special_tokens=False)

    def user_piece(self, user_content: str) -> list[int]:
        """构造一轮 user prompt 分段：UserTag + 正文 + AssistantTag + Newline。

        Newline 属于本分段末尾，也是生成 prompt 的最后一个 token；
        因此 assistant 分段和生成分段都不能再包含 Newline。
        """
        return (
            [self.USER_TAG]
            + self.encode_content(user_content)
            + [self.ASSISTANT_TAG, self.NEWLINE]
        )

    def output_piece(self, assistant_content: str) -> list[int]:
        """构造原始 assistant 分段：正文 + EOS。"""
        return self.encode_content(assistant_content) + [self.EOS]

    def generated_piece(self, generated_token_ids: list[int]) -> list[int]:
        """把真实生成 token 包装为下一轮上下文的一部分：生成 token + EOS。"""
        return list(generated_token_ids) + [self.EOS]

    def first_prompt(self, user_content: str) -> list[int]:
        """第一轮请求的完整 prompt token。"""
        return [self.BOS] + self.user_piece(user_content)

    def next_prompt(self, previous_context: list[int], user_content: str) -> list[int]:
        """在既有上下文后追加下一轮 user prompt（严格前缀继承）。"""
        return list(previous_context) + self.user_piece(user_content)

    def verify_template(self, messages: list[dict]) -> None:
        """用官方模板渲染校验分段拼接是否完全一致（测试/审计用）。"""
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            thinking_mode='chat',
        )['input_ids']
        built = [self.BOS]
        for index in range(len(messages) // 2):
            built += self.user_piece(messages[2 * index]['content'])
            built += self.output_piece(messages[2 * index + 1]['content'])
        if built != rendered:
            raise AssertionError(f'token segment mismatch: built={built}, rendered={rendered}')
