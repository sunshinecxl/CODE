"""TTFT 校准回归与 L2 chunk 字节统计测试：全部使用内存/临时目录数据。"""
from pathlib import Path

from src.runtime.calibrate import (
    fit_ttft_model,
    measure_bucket,
    recalibrate_strategy_ttft,
)


def test_fit_ttft_model_recovers_rates():
    rate = 20000.0
    per_chunk = 0.01
    rows = []
    for i in range(6):
        new_tokens = 1000 * (i + 1)
        rows.append({'is_cold': True, 'prompt_tokens': new_tokens, 'prefix_tokens': 0,
                     'ttft_seconds': 0.05 + new_tokens / rate})
    for i in range(6):
        cached = 512 * (i + 1)
        new_tokens = 100
        rows.append({'is_cold': False, 'prompt_tokens': cached + new_tokens, 'prefix_tokens': cached,
                     'ttft_seconds': 0.05 + new_tokens / rate + (cached / 256) * per_chunk})
    fitted = fit_ttft_model(rows)
    assert abs(fitted['prefill_tokens_per_second'] - rate) / rate < 0.01
    assert abs(fitted['load_seconds_per_chunk'] - per_chunk) / per_chunk < 0.01
    assert fitted['r_squared'] > 0.99
    assert fitted['samples'] == 12


def test_measure_bucket_counts_bytes_and_chunks(tmp_path: Path):
    for i in range(3):
        (tmp_path / f'chunk-{i:03d}.bin').write_bytes(b'x' * 1000)
    stats = measure_bucket(tmp_path)
    assert stats['file_count'] == 3
    assert stats['total_bytes'] == 3000
    assert stats['bytes_per_chunk'] == 1000
    assert stats['bytes_per_token'] == 1000 / 256


def test_measure_bucket_empty(tmp_path: Path):
    stats = measure_bucket(tmp_path)
    assert stats == {
        'file_count': 0,
        'chunk_count': 0,
        'total_bytes': 0,
        'bytes_per_chunk': 0.0,
        'bytes_per_token': 0.0,
    }


def test_recalibrate_strategy_ttft():
    fitted = {'prefill_tokens_per_second': 20000.0, 'load_seconds_per_chunk': 0.01}
    result = {'computed_prompt_tokens_mean': 10000.0, 'loaded_tokens_mean': 5120.0}
    ttft = recalibrate_strategy_ttft(result, fitted)
    assert abs(ttft - (10000 / 20000 + (5120 / 256) * 0.01)) < 1e-9


def test_measure_bucket_groups_transfer_group_files(tmp_path: Path):
    """LMCache 落盘每个 chunk 由多个传输组文件组成（@group@hash.data）。

    v1 实测：4 个文件共享同一 hash、组号 0~3；bytes_per_chunk 应为
    4 个文件字节之和，而非单文件均值。
    """
    # 模拟两个 chunk：chunk A 有 4 个传输组文件，chunk B 有 2 个
    for group in range(4):
        (tmp_path / f'model@0x0100@{group}@aaaabbbb.data').write_bytes(b'x' * 1000)
    for group in range(2):
        (tmp_path / f'model@0x0100@{group}@ccccdddd.data').write_bytes(b'y' * 500)
    stats = measure_bucket(tmp_path)
    assert stats['file_count'] == 6
    assert stats['total_bytes'] == 4 * 1000 + 2 * 500
    assert stats['chunk_count'] == 2
    # 5000 字节 / 2 chunk = 2500 B/chunk
    assert stats['bytes_per_chunk'] == 2500
    assert stats['bytes_per_token'] == 2500 / 256


def test_measure_bucket_non_lmcache_files_fall_back_to_per_file(tmp_path: Path):
    """不符合 LMCache 命名模式的文件按每文件一个 chunk 处理（向后兼容）。"""
    (tmp_path / 'plain-0.bin').write_bytes(b'x' * 300)
    (tmp_path / 'plain-1.bin').write_bytes(b'x' * 700)
    stats = measure_bucket(tmp_path)
    assert stats['chunk_count'] == 2
    assert stats['bytes_per_chunk'] == 500
