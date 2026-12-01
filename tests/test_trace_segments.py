"""测试 DeepSeek 逐轮 token 分段是否与官方 chat 模板完全一致。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.trace.segments import DeepSeekSegments


def _messages():
    return [
        {'role': 'user', 'content': '你好'},
        {'role': 'assistant', 'content': '你好！有什么可以帮你？'},
        {'role': 'user', 'content': '第二回合问题'},
        {'role': 'assistant', 'content': '第二回合回答'},
    ]


def test_user_piece_and_output_piece_structure():
    seg = DeepSeekSegments()
    msgs = _messages()
    # 第 1 轮 prompt = BOS + user_piece(第1轮)
    prompt1 = [seg.BOS] + seg.user_piece(msgs[0]['content'])
    expected1 = seg.tokenizer.apply_chat_template(
        msgs[:1], tokenize=True, add_generation_prompt=True, thinking_mode='chat')['input_ids']
    assert prompt1 == expected1
    # 完整上下文 = BOS + (user_piece + output_piece) 逐轮拼接
    full = [seg.BOS]
    for i in range(2):
        full += seg.user_piece(msgs[2 * i]['content'])
        full += seg.output_piece(msgs[2 * i + 1]['content'])
    expected_full = seg.tokenizer.apply_chat_template(
        msgs, tokenize=True, thinking_mode='chat')['input_ids']
    assert full == expected_full


def test_runtime_replacement_keeps_prefix_structure():
    """生成的 token 替换原始 assistant 内容后，下一轮 prompt 结构仍精确。"""
    seg = DeepSeekSegments()
    msgs = _messages()
    prompt1 = [seg.BOS] + seg.user_piece(msgs[0]['content'])
    generated = [7, 8, 9, 10]          # 假设模型生成 4 个 token
    next_context = prompt1 + generated + [seg.EOS]
    prompt2 = next_context + seg.user_piece(msgs[2]['content'])
    # 与“原始 assistant 内容”结构对照：只允许内容 token 不同，结构 token 必须一致
    original = prompt1 + seg.output_piece(msgs[1]['content']) + seg.user_piece(msgs[2]['content'])
    assert prompt2[:3] == original[:3]          # BOS + UserTag + 内容起点
    assert prompt2[-3:] == original[-3:]        # 内容末 token + AssistantTag + Newline
    # 原始 assistant 分段 = 内容 token + EOS；生成分段 = 生成 token + EOS
    original_assistant_tokens = len(seg.encode_content(msgs[1]['content'])) + 1
    generated_tokens = len(generated) + 1
    assert len(prompt2) == len(original) - original_assistant_tokens + generated_tokens


def test_batch_contents_roundtrip():
    seg = DeepSeekSegments()
    ids = seg.encode_contents(['你好', '第二回合问题'])
    assert ids == [seg.tokenizer.encode(x, add_special_tokens=False) for x in ['你好', '第二回合问题']]
