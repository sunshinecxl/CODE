"""TTFT 校准：最小二乘拟合 + L2 桶字节数统计。

设计要点：
- fit_ttft_model / measure_bucket / recalibrate_strategy_ttft 都是纯函数；
- 拟合模型与 README 中的解析模型保持一致：
    ttft = intercept + new_tokens / prefill_rate + cached_chunks * per_chunk
  其中 new_tokens = prompt_tokens - prefix_tokens，cached_chunks = prefix_tokens / 256。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

# 与实验配置一致的 chunk token 数（避免循环导入，这里复制常量）
CHUNK_TOKENS = 256


def fit_ttft_model(measurements: list[dict]) -> dict:
    """用最小二乘拟合 TTFT 解析模型参数。

    模型：ttft = b0 + new_tokens * beta_new + cached_tokens * beta_cached
      - prefill_tokens_per_second = 1 / beta_new
      - load_seconds_per_chunk = CHUNK_TOKENS * beta_cached

    Args:
        measurements: 每条记录需要包含
            prompt_tokens / prefix_tokens / ttft_seconds 字段；
            is_cold 只用于诊断统计，不参与回归变量。

    Returns:
        dict：拟合参数与样本数；样本不足时抛 ValueError。
    """
    if len(measurements) < 3:
        raise ValueError('至少需要 3 条测量记录才能拟合两个斜率')

    x = []
    y = []
    for row in measurements:
        prompt = float(row['prompt_tokens'])
        prefix = float(row['prefix_tokens'])
        new_tokens = prompt - prefix
        cached_tokens = prefix
        x.append([new_tokens, cached_tokens])
        y.append(float(row['ttft_seconds']))

    design = np.column_stack([np.ones(len(x)), np.asarray(x)])
    target = np.asarray(y)
    # 最小二乘：beta = (X^T X)^-1 X^T y
    beta, *_ = np.linalg.lstsq(design, target, rcond=None)
    intercept, beta_new, beta_cached = beta
    predicted = design @ beta
    ss_res = float(np.sum((target - predicted) ** 2))
    ss_tot = float(np.sum((target - target.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {
        'prefill_tokens_per_second': float(1.0 / beta_new) if beta_new > 0 else float('inf'),
        'load_seconds_per_chunk': float(CHUNK_TOKENS * beta_cached),
        'intercept_seconds': float(intercept),
        'r_squared': float(r_squared),
        'samples': len(measurements),
    }


# LMCache fs 落盘文件名模式：{model路径编码}@{flags}@{传输组号}@{chunk哈希}.data
# v1 实测每个 256-token chunk 由 4 个传输组文件组成；0.5.8 分组数以实测为准。
_CHUNK_KEY_RE = re.compile(r'@([^@]+)\.data$')


def _chunk_key(path: Path) -> str:
    """提取落盘文件所属的 chunk 分组键；不符合模式时按文件名独立成组。"""
    match = _CHUNK_KEY_RE.search(path.name)
    if match and path.name.count('@') >= 3:
        return match.group(1)
    return path.name


def measure_bucket(bucket: Path) -> dict:
    """统计 L2 桶内实际落盘文件的字节数（用于校准 KV chunk 大小估算）。

    注意 LMCache 会把一个 chunk 拆成多个传输组文件，bytes_per_chunk
    必须按 chunk 分组求和，不能按文件数均摊。

    Args:
        bucket: LMCache fs adapter 的根目录。

    Returns:
        dict：file_count / chunk_count / total_bytes / bytes_per_chunk /
        bytes_per_token。
    """
    file_count = 0
    total_bytes = 0
    chunk_keys: set[str] = set()
    if bucket.exists():
        for path in bucket.rglob('*'):
            if path.is_file():
                file_count += 1
                total_bytes += path.stat().st_size
                chunk_keys.add(_chunk_key(path))
    chunk_count = len(chunk_keys)
    bytes_per_chunk = total_bytes / chunk_count if chunk_count else 0.0
    return {
        'file_count': file_count,
        'chunk_count': chunk_count,
        'total_bytes': total_bytes,
        'bytes_per_chunk': bytes_per_chunk,
        'bytes_per_token': bytes_per_chunk / CHUNK_TOKENS,
    }


def recalibrate_strategy_ttft(result_json: dict, fitted: dict) -> float:
    """用实测参数重算某个策略结果的平均 TTFT。

    Args:
        result_json: run_strategy 输出的聚合摘要；
            需要 computed_prompt_tokens_mean / loaded_tokens_mean。
        fitted: fit_ttft_model 的输出。

    Returns:
        重算后的 TTFT 均值（秒）。
    """
    rate = float(fitted['prefill_tokens_per_second'])
    per_chunk = float(fitted['load_seconds_per_chunk'])
    computed = float(result_json['computed_prompt_tokens_mean'])
    loaded = float(result_json['loaded_tokens_mean'])
    return computed / rate + (loaded / CHUNK_TOKENS) * per_chunk
