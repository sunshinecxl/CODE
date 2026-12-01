"""构建 LMCache / vLLM 真实服务启动命令。

本模块只负责"生成命令行参数"，不负责启动进程：
- 与 service.py 解耦，便于单元测试；
- 中文注释说明每个旗标的用途，方便后续调整。
"""
from __future__ import annotations

import json
from pathlib import Path


def build_lmcache_command(l2_path: Path, port: int, chunk_tokens: int = 256) -> list[str]:
    """生成 LMCache server 启动命令。

    Args:
        l2_path: L2 文件系统后端根目录（真实桶目录）。
        port: ZMQ 服务端口。
        chunk_tokens: KV chunk 的 token 数，与实验配置保持一致。

    Returns:
        命令列表，可直接传给 subprocess。
    """
    # fs adapter：以目录为 L2 存储，base_path 指向真实桶
    adapter = {
        'type': 'fs',
        'base_path': str(l2_path),
    }
    return [
        'lmcache',
        'server',
        '--host', '127.0.0.1',
        '--port', str(port),
        '--http-port', '8080',
        '--chunk-size', str(chunk_tokens),
        # LMCache 0.5.7 要求显式配置 L1（legacy 模式需要这两个参数）。
        # 校准只需要 L2 真实桶；L1 设为 5GB 并用 LRU，避免占用过多内存。
        '--l1-size-gb', '5',
        '--eviction-policy', 'LRU',
        '--l2-adapter', json.dumps(adapter, separators=(',', ':')),
        # v2 新栈说明：v1 曾显式指定 --supported-transfer-mode engine_driven
        # 绕开 lmcache.cuda_ops 与 torch 2.13 的 ABI 不兼容；LMCache 0.5.8
        # 与 torch 2.14 已兼容，默认 auto 即可（test_dsv41flash 已验证落盘）。
    ]


def build_vllm_command(
    model_path: Path,
    port: int,
    lmcache_port: int,
    max_model_len: int,
    tensor_parallel_size: int = 8,
) -> list[str]:
    """生成 vLLM serve 启动命令，并通过 LMCacheConnectorV1 接 LMCache。

    Args:
        model_path: 本地 DeepSeek-V4.1-Flash 目录。
        port: OpenAI 兼容 API 端口。
        lmcache_port: LMCache MP server 端口。
        max_model_len: 单请求上下文上限。
        tensor_parallel_size: 张量并行数（8 张 H20）。

    Returns:
        命令列表，可直接传给 subprocess。
    """
    # 必须使用 LMCache 侧的 MP connector（kv_connector_module_path 指向
    # lmcache 包）：只有 LMCacheMPConnector 声明了 SupportsHMA，vLLM 才
    # 会保持 hybrid KV cache manager。若使用 vLLM 内置 LMCacheConnectorV1，
    # vLLM 0.31.0 会在 DeepSeek-V4.1 的混合 KV spec 统一阶段崩溃。
    # kv_both 表示同一实例既负责存也负责取。
    kv_transfer = {
        'kv_connector': 'LMCacheMPConnector',
        'kv_connector_module_path': 'lmcache.integration.vllm.lmcache_mp_connector',
        'kv_role': 'kv_both',
        'kv_connector_extra_config': {
            'lmcache.mp.host': 'tcp://127.0.0.1',
            'lmcache.mp.port': lmcache_port,
            # v2 新栈：不传 lmcache.mp.mp_transfer_mode，走 0.5.8 默认 auto；
            # v1 的 engine_driven workaround 仅用于 torch 2.13 ABI 不兼容时期。
        },
    }
    return [
        'vllm',
        'serve',
        str(model_path),
        '--served-model-name', 'DeepSeek-V4.1-Flash',
        '--host', '127.0.0.1',
        '--port', str(port),
        '--tensor-parallel-size', str(tensor_parallel_size),
        '--max-model-len', str(max_model_len),
        # 校准阶段使用较短上下文，禁用超长上下文相关优化以降低显存占用
        '--kv-transfer-config', json.dumps(kv_transfer, separators=(',', ':')),
    ]
