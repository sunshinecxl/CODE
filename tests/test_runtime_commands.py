"""runtime 命令构建测试：不启动真实服务。"""
from pathlib import Path

from src.runtime.commands import build_lmcache_command, build_vllm_command


def test_build_lmcache_command_uses_real_bucket():
    cmd = build_lmcache_command(Path('/tmp/L2_storage/bucket-00000'), port=5555)
    assert cmd[0] == 'lmcache'
    assert cmd[1] == 'server'
    assert '--port' in cmd and '5555' in cmd
    assert '--http-port' in cmd and '8080' in cmd
    assert '--chunk-size' in cmd and '256' in cmd
    # LMCache 0.5.7 强制要求 L1 配置：legacy 需要 --l1-size-gb + --eviction-policy
    assert '--l1-size-gb' in cmd
    assert '--eviction-policy' in cmd
    # 校准 L1 使用 5GB / LRU，保持服务轻量
    assert cmd[cmd.index('--l1-size-gb') + 1] == '5'
    assert cmd[cmd.index('--eviction-policy') + 1] == 'LRU'
    # L2 adapter 必须指向真实桶目录
    idx = cmd.index('--l2-adapter')
    assert 'bucket-00000' in cmd[idx + 1]
    assert '"type":"fs"' in cmd[idx + 1]

    # v2 新栈（LMCache 0.5.8 + torch 2.14）：cuda_ops 已兼容，默认 auto 传输
    # 模式已验证可落盘（test_dsv41flash），不再需要 v1 的 engine_driven workaround。
    assert '--supported-transfer-mode' not in cmd


def test_build_vllm_command_connects_lmcache():
    cmd = build_vllm_command(Path('/models/DeepSeek-V4.1-Flash'), port=8000, lmcache_port=5555, max_model_len=131072)
    assert cmd[0] == 'vllm'
    assert cmd[1] == 'serve'
    assert '--tensor-parallel-size' in cmd and '8' in cmd
    idx = cmd.index('--kv-transfer-config')
    assert 'LMCacheMPConnector' in cmd[idx + 1]
    assert '5555' in cmd[idx + 1]


def test_vllm_command_json_is_valid():
    import json
    cmd = build_vllm_command(Path('/m'), port=8000, lmcache_port=5555, max_model_len=4096)
    cfg = json.loads(cmd[cmd.index('--kv-transfer-config') + 1])
    # 必须走 LMCache 侧 MP connector：只有它声明 SupportsHMA，
    # 否则 vLLM 会关闭 hybrid KV cache manager 并在 spec 统一阶段崩溃。
    assert cfg['kv_connector'] == 'LMCacheMPConnector'
    assert cfg['kv_connector_module_path'] == 'lmcache.integration.vllm.lmcache_mp_connector'
    assert cfg['kv_role'] == 'kv_both'
    # v2 新栈：kv_connector_extra_config 只保留 host/port，不传 mp_transfer_mode
    # （LMCache 0.5.8 默认 auto 即可；test_dsv41flash 生产配置已验证）。
    assert 'lmcache.mp.mp_transfer_mode' not in cfg['kv_connector_extra_config']
