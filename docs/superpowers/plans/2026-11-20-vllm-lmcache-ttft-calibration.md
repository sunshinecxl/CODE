# vLLM + LMCache 真实服务 TTFT 校准实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 启动真实 vLLM(DeepSeek-V4.1-Flash, TP=8) + LMCache(L2=CODE/L2_storage 真实桶) 服务，实测冷/热前缀 TTFT 与 L2 chunk 字节数，校准解析模型参数并写回 README。

**Architecture:** 新增 `src/runtime/` 子系统：`commands.py` 生成服务命令、`service.py` 管理进程生命周期、`client.py` 流式测量 TTFT、`sampling.py` 从 test split 抽样多轮会话、`calibrate.py` 回放会话并用最小二乘拟合 prefill 吞吐与 L2 加载速率。校准结果写入 `results/calibration_{profile}.json`，README 增加校准章节并用实测参数重算六策略 TTFT。

**Tech Stack:** vLLM 0.31.0、LMCache 0.5.7.post1、requests、numpy、pyarrow、pytest。

**Spec:** 用户已确认：模型路径 `/home/admin/cxl/DeepSeek-V4.1-Flash`；占用全部 8 张 H20；先 smoke(约 50 会话) 写 README，再 full(约 300 会话)；L2 使用 `CODE/L2_storage/` 真实目录。

## Global Constraints

- 不修改 `/home/admin/cxl/ARRP-1`；所有新代码在 `/home/admin/cxl/CODE/`。
- Python 一律使用 `/home/admin/.conda/envs/infer/bin/python`。
- LMCache L2 adapter 使用 `{"type":"fs","base_path":".../L2_storage/bucket-00000"}`，chunk size 256。
- vLLM 连接 LMCache：`--kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":5555}}'`。
- 未完成实测前不得在 README 写入任何校准数值；smoke 与 full 分开标注。
- 单元测试不启动真实服务，只测纯函数。

---

### Task 1: 运行时配置与命令构建

**Files:**
- Create: `src/runtime/__init__.py`
- Create: `src/runtime/commands.py`
- Modify: `src/common/config.py`
- Test: `tests/test_runtime_commands.py`

**Interfaces:**
- Produces: `build_lmcache_command(l2_path: Path, port: int) -> list[str]`、`build_vllm_command(model_path: Path, port: int, lmcache_port: int, max_model_len: int) -> list[str]`、`wait_url(url: str, timeout: float, interval: float) -> bool`（放 Task 5 前可先只测命令）。

- [ ] **Step 1: 写失败测试**

```python
"""runtime 命令构建测试：不启动真实服务。"""
from pathlib import Path

from src.runtime.commands import build_lmcache_command, build_vllm_command


def test_build_lmcache_command_uses_real_bucket():
    cmd = build_lmcache_command(Path('/tmp/L2_storage/bucket-00000'), port=5555)
    assert cmd[0] == 'lmcache'
    assert 'server' in cmd
    assert '--port' in cmd and '5555' in cmd
    assert '--chunk-size' in cmd and '256' in cmd
    # L2 adapter 必须指向真实桶目录
    idx = cmd.index('--l2-adapter')
    assert 'bucket-00000' in cmd[idx + 1]
    assert '"type":"fs"' in cmd[idx + 1]


def test_build_vllm_command_connects_lmcache():
    cmd = build_vllm_command(Path('/models/DeepSeek-V4.1-Flash'), port=8000, lmcache_port=5555, max_model_len=131072)
    assert cmd[0] == 'vllm'
    assert cmd[1] == 'serve'
    assert '--tensor-parallel-size' in cmd and '8' in cmd
    idx = cmd.index('--kv-transfer-config')
    assert 'LMCacheConnectorV1' in cmd[idx + 1]
    assert '5555' in cmd[idx + 1]
```

- [ ] **Step 2: 运行确认失败**：`pytest tests/test_runtime_commands.py -q`（ModuleNotFoundError）。
- [ ] **Step 3: 实现**：config 增加 `CALIBRATION_BUCKET = L2_STORAGE / 'bucket-00000'`、`CALIBRATION_PROFILES = {'smoke': 50, 'full': 300}`、`CALIBRATION_SAMPLING_SEED = 42`、`CALIBRATION_MAX_OUTPUT_TOKENS = 256`、`CALIBRATION_SERVICE_TIMEOUT_SECONDS = 3600`。`commands.py` 用 `json.dumps(..., separators=(',',':'))` 生成参数，中文注释说明每个旗标。
- [ ] **Step 4: 测试通过**：`pytest tests/test_runtime_commands.py -q`。

### Task 2: 会话抽样

**Files:**
- Create: `src/runtime/sampling.py`
- Test: `tests/test_runtime_sampling.py`

**Interfaces:**
- Produces: `sample_sessions(records: list[dict], n_sessions: int, seed: int, min_turns: int = 2, max_context_tokens: int = 32768) -> list[list[dict]]`；每个元素是一个会话的按 `turn_index` 排序的轮次列表。

- [ ] **Step 1: 写失败测试**

```python
from src.runtime.sampling import sample_sessions


def _rec(turn_id, session, turn_index, tokens):
    return {
        'turn_identifier': turn_id,
        'session_root': session,
        'turn_index': turn_index,
        'prompt_tokens': tokens,
        'output_length': 8,
    }


def test_sample_sessions_returns_sorted_complete_sessions():
    records = [
        _rec(2, 100, 2, 200), _rec(1, 100, 1, 100),
        _rec(3, 200, 1, 150), _rec(4, 300, 1, 99999),
    ]
    sessions = sample_sessions(records, n_sessions=2, seed=42, max_context_tokens=1000)
    assert len(sessions) == 2
    for session in sessions:
        ids = [r['turn_index'] for r in session]
        assert ids == sorted(ids)


def test_sample_sessions_deterministic():
    records = [_rec(i, i, 1, 10 + i) for i in range(100)]
    a = sample_sessions(records, 5, seed=42)
    b = sample_sessions(records, 5, seed=42)
    assert a == b
```

- [ ] **Step 2: 确认失败** → **Step 3: 实现**（按 `session_root` 分组，过滤轮数<2 或任一轮 prompt_tokens 超限的会话，`random.Random(seed).shuffle` 后取前 N；为保证冷启动样本长度多样性，抽样前按首轮 prompt_tokens 分桶分层抽样）→ **Step 4: 测试通过**。

### Task 3: 流式客户端与 TTFT 测量

**Files:**
- Create: `src/runtime/client.py`
- Test: `tests/test_runtime_client.py`

**Interfaces:**
- Produces:
  - `build_messages(session_records: list[dict], assistant_replies: list[str], turn_index: int) -> list[dict]`：构造 OpenAI chat messages（历史 user/assistant + 本轮 user）。
  - `TurnMeasurement` dataclass：`turn_index:int, prompt_tokens:int, generated_tokens:int, ttft_seconds:float, total_seconds:float, reply_text:str`
  - `RuntimeClient.measure_turn(messages, max_tokens) -> TurnMeasurement`：流式请求，记录首 token 时间。

- [ ] **Step 1: 写失败测试**

```python
from src.runtime.client import build_messages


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
```

- [ ] **Step 2: 确认失败** → **Step 3: 实现**（`requests.post(..., stream=True)`，TTFT=收到第一个非空 `delta.content` 的时间；`RuntimeClient` 构造参数 `base_url, model, timeout`；网络代码与消息构造分离，便于单测）→ **Step 4: 测试通过**。

### Task 4: 校准回归与 chunk 字节统计

**Files:**
- Create: `src/runtime/calibrate.py`
- Test: `tests/test_runtime_calibrate.py`

**Interfaces:**
- Produces:
  - `fit_ttft_model(measurements: list[dict]) -> dict`：输入含 `prompt_tokens/prefix_tokens/ttft_seconds/is_cold` 的记录，输出 `{prefill_tokens_per_second, load_seconds_per_chunk, intercept_seconds, r_squared, samples}`。
  - `measure_bucket(bucket: Path) -> dict`：统计文件数、总字节数、bytes/chunk、bytes/token(=bytes/chunk/256)。
  - `recalibrate_strategy_ttft(result_json: dict, fitted: dict) -> float`：用 `computed_prompt_tokens_mean` 与 `loaded_tokens_mean` 重算策略均值 TTFT。

- [ ] **Step 1: 写失败测试**

```python
from src.runtime.calibrate import fit_ttft_model, recalibrate_strategy_ttft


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


def test_recalibrate_strategy_ttft():
    fitted = {'prefill_tokens_per_second': 20000.0, 'load_seconds_per_chunk': 0.01}
    result = {'computed_prompt_tokens_mean': 10000.0, 'loaded_tokens_mean': 5120.0}
    ttft = recalibrate_strategy_ttft(result, fitted)
    assert abs(ttft - (10000 / 20000 + (5120 / 256) * 0.01)) < 1e-9
```

- [ ] **Step 2: 确认失败** → **Step 3: 实现**（最小二乘：`ttft = b0 + new_tokens*beta_new + cached_tokens*beta_cached`；`prefill_tokens_per_second=1/beta_new`，`load_seconds_per_chunk=256*beta_cached`；R² 用残差平方和计算；numpy 实现）→ **Step 4: 测试通过**。

### Task 5: 服务生命周期与 CLI 编排

**Files:**
- Create: `src/runtime/service.py`
- Create: `scripts/calibrate_ttft.py`
- Test: `tests/test_runtime_service.py`

**Interfaces:**
- Produces:
  - `RuntimeService.start(log_dir: Path) -> RuntimeService`：先起 `lmcache server`，等端口 5555 可用；再起 `vllm serve`，等 `http://127.0.0.1:8000/health` 200；`RuntimeService.stop()` 反向清理。
  - CLI：`python scripts/calibrate_ttft.py --profile smoke|full [--reuse-service] [--service-only] [--stop-service]`。

- [ ] **Step 1: 写失败测试**（只测端口探测与进程对象的命令组装，不启动服务）

```python
from src.runtime.service import ServiceSpec, build_specs


def test_build_specs_order_and_ports(tmp_path):
    specs = build_specs(model_path=tmp_path, l2_path=tmp_path / 'bucket', log_dir=tmp_path)
    assert specs[0].name == 'lmcache'
    assert specs[1].name == 'vllm'
    assert all(spec.log_path.parent == tmp_path for spec in specs)
```

- [ ] **Step 2: 确认失败** → **Step 3: 实现**（subprocess.Popen + 日志 tee 到 `logs/runtime_{name}.log`；`wait_port`/`wait_health` 带超时；退出时 SIGTERM→等待→SIGKILL；CLI 支持 `--service-only` 便于先预热服务）→ **Step 4: 测试通过**。

### Task 6: smoke(A) 实测与 README 写入

- [ ] 清空 `L2_storage/bucket-00000`，启动服务（`--service-only` 后台会话，模型加载预计 20~40 分钟）。
- [ ] `python scripts/calibrate_ttft.py --profile smoke --reuse-service`：50 会话逐轮真实 prefill+decode，生成文本进入下一轮上下文；写 `results/calibration_smoke.json`。
- [ ] 检查 JSON 合理性（样本数、R²、参数量级、bucket 字节数）；用实测参数重算六策略 TTFT，写入 README `## TTFT 校准（真实 vLLM + LMCache 实测）` 的 smoke 小节。
- [ ] `pytest tests -q` 全量回归。

### Task 7: full(B) 实测与 README 写入

- [ ] 停止并重启服务（清空 bucket-00000，保证冷启动）。
- [ ] `python scripts/calibrate_ttft.py --profile full --reuse-service`：300 会话；写 `results/calibration_full.json`。
- [ ] 用 full 参数（作为最终校准值）刷新 README 校准章节与六策略 TTFT 对照表；标注 smoke/full 差异。
- [ ] `pytest tests -q` 全量回归。

### Task 8: 最终验证

- [ ] README 与 `results/*.json` 数值一致；未实测的项不出现编造值。
- [ ] `python -m pytest tests -q` 全部通过。
- [ ] 记录服务启动/停止命令与日志路径，确保 GPU 释放（`nvidia-smi` 确认）。
