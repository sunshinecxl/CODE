"""服务生命周期测试：只测命令组装与端口探测，不启动真实服务。"""
from pathlib import Path

from src.runtime.service import ServiceSpec, build_specs


def test_build_specs_order_and_ports(tmp_path: Path):
    specs = build_specs(
        model_path=tmp_path / 'model',
        l2_path=tmp_path / 'bucket-00000',
        log_dir=tmp_path,
        vllm_port=8000,
        lmcache_port=5555,
        max_model_len=32768,
    )
    assert specs[0].name == 'lmcache'
    assert specs[1].name == 'vllm'
    assert all(spec.log_path.parent == tmp_path for spec in specs)
    assert specs[0].command[0] == 'lmcache'
    assert specs[1].command[0] == 'vllm'
    # 日志文件名包含服务名，便于排查
    assert specs[0].log_path.name == 'runtime_lmcache.log'
    assert specs[1].log_path.name == 'runtime_vllm.log'


def test_build_specs_creates_log_dir(tmp_path: Path):
    log_dir = tmp_path / 'logs' / 'nested'
    build_specs(
        model_path=tmp_path / 'model',
        l2_path=tmp_path / 'bucket-00000',
        log_dir=log_dir,
    )
    assert log_dir.exists()


def test_service_spec_is_dataclass_like():
    spec = ServiceSpec(
        name='x',
        command=['x', '--flag'],
        log_path=Path('/tmp/x.log'),
        ready_url=None,
    )
    assert spec.name == 'x'
    assert spec.command == ['x', '--flag']


def test_build_specs_enables_dev_router_for_vllm(tmp_path: Path):
    """校准需要 /reset_prefix_cache 清 GPU 前缀缓存；该端点在 vLLM dev router 下。"""
    specs = build_specs(
        model_path=tmp_path / 'model',
        l2_path=tmp_path / 'bucket-00000',
        log_dir=tmp_path,
    )
    assert specs[1].name == 'vllm'
    assert specs[1].env == {'VLLM_SERVER_DEV_MODE': '1'}
    # LMCache 不需要 dev router
    assert specs[0].env is None
