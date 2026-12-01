"""真实 vLLM + LMCache 服务的进程生命周期管理。

设计要点：
- build_specs 只负责“生成服务描述”（命令、日志、就绪探测），不启动进程；
- RuntimeService 负责 Popen/健康检查/停止，两个服务按依赖顺序启动：
  先 LMCache server（L2 后端），后 vLLM serve（依赖 LMCache 端口）；
- 停止顺序与启动相反：先停 vLLM，再停 LMCache，避免 connector 报错。
"""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import requests

from src.runtime.commands import build_lmcache_command, build_vllm_command


@dataclass
class ServiceSpec:
    """单个服务的启动描述。

    Attributes:
        name: 服务名（lmcache / vllm），用于日志与错误提示。
        command: 完整命令行（可直接传给 subprocess）。
        log_path: 日志文件路径；stdout/stderr 都会写入该文件。
        ready_url: 就绪探测 URL；None 表示用 TCP 端口探测。
        ready_port: TCP 就绪端口；ready_url 为 None 时使用。
    """

    name: str
    command: list[str]
    log_path: Path
    ready_url: str | None
    ready_port: int | None = None
    # 传给子进程的额外环境变量；None 表示不额外覆盖。
    env: dict[str, str] | None = None


def build_specs(
    model_path: Path,
    l2_path: Path,
    log_dir: Path,
    vllm_port: int = 8000,
    lmcache_port: int = 5555,
    max_model_len: int = 32768,
) -> list[ServiceSpec]:
    """构建 LMCache 与 vLLM 两个服务的启动描述。

    Args:
        model_path: DeepSeek-V4.1-Flash 本地目录。
        l2_path: 校准使用的真实 L2 桶目录（bucket-00000）。
        log_dir: 日志目录；不存在会自动创建。
        vllm_port: OpenAI API 端口。
        lmcache_port: LMCache server 端口。
        max_model_len: vLLM 单请求上下文上限。

    Returns:
        [lmcache_spec, vllm_spec]；顺序即启动顺序。
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    lmcache_cmd = build_lmcache_command(l2_path, port=lmcache_port)
    vllm_cmd = build_vllm_command(
        model_path,
        port=vllm_port,
        lmcache_port=lmcache_port,
        max_model_len=max_model_len,
    )
    return [
        ServiceSpec(
            name='lmcache',
            command=lmcache_cmd,
            log_path=log_dir / 'runtime_lmcache.log',
            ready_url=None,
            ready_port=lmcache_port,
        ),
        ServiceSpec(
            name='vllm',
            command=vllm_cmd,
            log_path=log_dir / 'runtime_vllm.log',
            ready_url=f'http://127.0.0.1:{vllm_port}/health',
            # dev router 提供 /reset_prefix_cache；校准用它清 GPU 前缀缓存，
            # 隔离 GPU 缓存命中，确保热命中测量走 LMCache L2 路径。
            env={'VLLM_SERVER_DEV_MODE': '1'},
        ),
    ]


def wait_port(port: int, timeout: float, interval: float = 2.0) -> bool:
    """等待本地 TCP 端口可连接（LMCache server 就绪判断）。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=1.0):
                return True
        except OSError:
            time.sleep(interval)
    return False


def wait_health(url: str, timeout: float, interval: float = 2.0) -> bool:
    """等待 HTTP 健康检查返回 200（vLLM serve 就绪判断）。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            response = requests.get(url, timeout=2.0)
            if response.status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(interval)
    return False


def _terminate(process: subprocess.Popen, timeout: float = 30.0) -> None:
    """先 SIGTERM 等待优雅退出，超时再 SIGKILL，保证 GPU/端口释放。"""
    if process.poll() is not None:
        return
    try:
        process.terminate()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10.0)
    except ProcessLookupError:
        pass


class RuntimeService:
    """管理 LMCache 与 vLLM 两个子进程的启动、就绪等待与停止。

    使用方式::

        service = RuntimeService(specs)
        service.start(timeout=3600)
        ...
        service.stop()
    """

    def __init__(self, specs: list[ServiceSpec]):
        """Args:
            specs: 按启动顺序排列的服务描述（build_specs 输出）。
        """
        self._specs = specs
        self._processes: dict[str, subprocess.Popen] = {}
        self._log_files: dict[str, object] = {}

    @property
    def processes(self) -> dict[str, subprocess.Popen]:
        """已启动的进程表（只读视图语义：返回内部 dict 引用）。"""
        return self._processes

    def start(self, timeout: float) -> None:
        """按顺序启动所有服务并等待就绪。

        Args:
            timeout: 每个服务的就绪等待超时（秒）；模型 476GB，需要很长。

        Raises:
            RuntimeError: 任一服务启动失败或超时未就绪。
        """
        for spec in self._specs:
            if spec.ready_port is not None:
                spec.log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = open(spec.log_path, 'ab', buffering=0)
            self._log_files[spec.name] = log_file
            # 保证无论从哪个 shell 启动，都能找到 conda infer 环境的 vllm/lmcache
            env = os.environ.copy()
            env['PATH'] = f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"
            # dev router 等服务级环境变量按 spec 注入
            if spec.env:
                env.update(spec.env)
            process = subprocess.Popen(
                spec.command,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
                # vLLM 子进程组：停止时统一向整组发信号
                start_new_session=True,
            )
            self._processes[spec.name] = process

            # vLLM 启动依赖 LMCache 端口先可用
            if spec.ready_url is None:
                ready = wait_port(spec.ready_port, timeout=timeout)
            else:
                ready = wait_health(spec.ready_url, timeout=timeout)
            if not ready:
                self.stop()
                raise RuntimeError(
                    f'服务 {spec.name} 在 {timeout}s 内未就绪，日志见 {spec.log_path}'
                )

    def stop(self) -> None:
        """按启动相反顺序停止所有服务并释放日志句柄。"""
        for spec in reversed(self._specs):
            process = self._processes.get(spec.name)
            if process is not None:
                # start_new_session=True 时进程是组长，杀整组可带起 vLLM worker
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    _terminate(process)
                try:
                    process.wait(timeout=30.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        process.kill()
                    process.wait(timeout=10.0)
            log_file = self._log_files.pop(spec.name, None)
            if log_file is not None:
                log_file.close()
        self._processes.clear()
