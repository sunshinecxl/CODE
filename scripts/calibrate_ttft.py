#!/usr/bin/env python
"""真实 vLLM + LMCache 服务的 TTFT 校准入口。

流程：
1. 从 test split 抽样多轮会话（按首轮长度分层）；
2. 启动 LMCache server + vLLM serve（除非 --reuse-service）；
3. 逐轮真实 prefill+decode：生成文本进入下一轮上下文，
   每轮前清空 vLLM GPU 前缀缓存，确保命中来自 L2（LMCache）；
4. 最小二乘拟合 prefill 吞吐与 L2 加载速率；
5. 写 results/calibration_{profile}.json。

用法：
  python scripts/calibrate_ttft.py --profile smoke   # 50 会话
  python scripts/calibrate_ttft.py --profile full    # 300 会话
  python scripts/calibrate_ttft.py --profile smoke --reuse-service
  python scripts/calibrate_ttft.py --profile smoke --service-only
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pyarrow.parquet as pq
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import (
    CALIBRATION_BUCKET,
    CALIBRATION_MAX_OUTPUT_TOKENS,
    CALIBRATION_PROFILES,
    CALIBRATION_SAMPLE_MAX_CONTEXT_TOKENS,
    CALIBRATION_SAMPLING_SEED,
    CALIBRATION_SERVICE_TIMEOUT_SECONDS,
    LOGS_DIR,
    MODEL_PATH,
    RESULTS_DIR,
    TRACE_DIR,
    VLLM_PORT,
    LMCACHE_PORT,
    SAMPLING_TEMPERATURE,
    SAMPLING_TOP_P,
)
from src.runtime.calibrate import fit_ttft_model, measure_bucket
from src.runtime.client import RuntimeClient, build_messages
from src.runtime.sampling import sample_sessions
from src.runtime.service import RuntimeService, build_specs

# 校准用列：trace 元数据 + 本轮 user 正文（构造多轮消息必需）
_CALIBRATION_COLUMNS = (
    'turn_identifier', 'session_root', 'turn_index',
    'prompt_tokens', 'prefix_tokens', 'output_length',
    'user_content',
)


def build_arg_parser() -> argparse.ArgumentParser:
    """构建 CLI 参数解析器。"""
    parser = argparse.ArgumentParser(description='真实 vLLM+LMCache TTFT 校准')
    parser.add_argument('--profile', choices=tuple(CALIBRATION_PROFILES),
                        required=True, help='校准档位：smoke=50 会话，full=300 会话')
    parser.add_argument('--service-only', action='store_true',
                        help='只启动服务并保持运行（预热用），不执行校准')
    parser.add_argument('--reuse-service', action='store_true',
                        help='复用已在运行的外部服务，不启动/停止进程')
    parser.add_argument('--stop-service', action='store_true',
                        help='校准结束后停止服务（默认行为即停止，用于显式声明）')
    parser.add_argument('--max-shards', type=int, default=1,
                        help='加载的 test 分片数（控制内存；每片轮次足够抽样）')
    parser.add_argument('--timeout', type=float,
                        default=CALIBRATION_SERVICE_TIMEOUT_SECONDS,
                        help='服务启动就绪超时秒数')
    return parser


def resolve_profile_sessions(profile: str) -> int:
    """返回某档位应抽样的会话数。"""
    return CALIBRATION_PROFILES[profile]


def load_calibration_records(max_shards: int) -> list[dict]:
    """从 test split 的前 max_shards 个分片加载轮次记录（控制内存）。"""
    files = sorted(Path(TRACE_DIR).glob('shard-*/test/turns-*.parquet'))
    if not files:
        raise FileNotFoundError(f'{TRACE_DIR} 下未找到 test parquet')
    selected = files[:max_shards]
    records: list[dict] = []
    for path in selected:
        table = pq.read_table(path, columns=list(_CALIBRATION_COLUMNS))
        records.extend(table.to_pylist())
    # 全局排序，保证会话内轮次顺序稳定
    records.sort(key=lambda r: (r['turn_identifier']))
    return records


def measure_session(
    client: RuntimeClient,
    session: list[dict],
    max_tokens: int,
) -> list[dict]:
    """逐轮回放一个会话，返回用于回归的测量记录。

    每轮请求前调用 /reset_prefix_cache 清空 GPU 前缀缓存：
    这样下一轮的命中必须走 LMCache L2 路径，隔离 GPU 缓存干扰。
    """
    replies: list[str] = []
    rows: list[dict] = []
    prev_prompt_tokens: int | None = None
    prev_completion_tokens: int | None = None
    for record in session:
        turn_index = int(record['turn_index'])
        # 清 GPU 前缀缓存与 LMCache L1；两者都成功时，
        # 后续轮次的前缀命中才能归因于 L2（fs adapter）读取。
        client.reset_prefix_cache()
        client.clear_l1_cache()
        messages = build_messages(session, replies, turn_index)
        measurement = client.measure_turn(
            messages,
            max_tokens=max_tokens,
            turn_index=turn_index,
            prompt_tokens=int(record['prompt_tokens']),
            temperature=SAMPLING_TEMPERATURE,
            top_p=SAMPLING_TOP_P,
        )
        # 实际 token 数优先用 vLLM usage；缺失时回退 trace 记录
        actual_prompt = measurement.usage_prompt_tokens
        actual_completion = measurement.usage_completion_tokens
        if actual_prompt is None:
            actual_prompt = int(record['prompt_tokens'])
        if actual_completion is None:
            actual_completion = int(measurement.generated_tokens)
        # 第 1 轮只有 BOS 可视为前缀；后续轮的缓存前缀 =
        # 上一轮实际 prompt + 上一轮实际生成 token（chat 模板逐 token 对齐）
        prefix_tokens = 1 if turn_index == 1 else (prev_prompt_tokens + prev_completion_tokens)
        rows.append({
            'is_cold': turn_index == 1,
            'turn_index': turn_index,
            'prompt_tokens': int(actual_prompt),
            'prefix_tokens': int(prefix_tokens),
            'trace_prompt_tokens': int(record['prompt_tokens']),
            'ttft_seconds': measurement.ttft_seconds,
            'total_seconds': measurement.total_seconds,
        })
        replies.append(measurement.reply_text)
        prev_prompt_tokens = int(actual_prompt)
        prev_completion_tokens = int(actual_completion)
    return rows


def write_result(profile: str, fitted: dict, bucket_stats: dict,
                 rows: list[dict], sessions: int, elapsed: float) -> Path:
    """写校准结果 JSON，返回路径。"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f'calibration_{profile}.json'
    payload = {
        'profile': profile,
        'sessions': sessions,
        'turns': len(rows),
        'elapsed_seconds': elapsed,
        'fitted': fitted,
        'bucket_stats': bucket_stats,
        'rows': rows,
        'model_path': str(MODEL_PATH),
        'bucket_path': str(CALIBRATION_BUCKET),
        'max_output_tokens': CALIBRATION_MAX_OUTPUT_TOKENS,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    return path


def main() -> None:
    args = build_arg_parser().parse_args()
    n_sessions = resolve_profile_sessions(args.profile)
    started = time.perf_counter()

    # 1) 服务生命周期
    service: RuntimeService | None = None
    if args.reuse_service:
        print('复用已运行的外部服务...')
    else:
        specs = build_specs(
            model_path=MODEL_PATH,
            l2_path=CALIBRATION_BUCKET,
            log_dir=LOGS_DIR,
            vllm_port=VLLM_PORT,
            lmcache_port=LMCACHE_PORT,
            max_model_len=CALIBRATION_SAMPLE_MAX_CONTEXT_TOKENS,
        )
        service = RuntimeService(specs)
        print('启动 LMCache + vLLM 服务（模型加载可能需要 20~40 分钟）...')
        service.start(timeout=args.timeout)
        print('服务就绪')
        if args.service_only:
            print(f'--service-only：保持运行，日志在 {LOGS_DIR}/runtime_*.log，Ctrl+C 停止')
            try:
                while True:
                    time.sleep(3600)
            except KeyboardInterrupt:
                service.stop()
                print('服务已停止')
            return

    try:
        # 2) 抽样会话
        print('加载 test split 校准记录...')
        records = load_calibration_records(args.max_shards)
        print(f'候选轮次 {len(records)}')
        sessions = sample_sessions(
            records,
            n_sessions=n_sessions,
            seed=CALIBRATION_SAMPLING_SEED,
            max_context_tokens=CALIBRATION_SAMPLE_MAX_CONTEXT_TOKENS,
        )
        print(f'抽样会话 {len(sessions)} 个（目标 {n_sessions}）')

        # 3) 逐轮实测
        client = RuntimeClient(
            base_url=f'http://127.0.0.1:{VLLM_PORT}/v1',
            model='DeepSeek-V4.1-Flash',
        )
        rows: list[dict] = []
        for i, session in enumerate(sessions, 1):
            session_rows = measure_session(client, session, CALIBRATION_MAX_OUTPUT_TOKENS)
            rows.extend(session_rows)
            print(f'[{i}/{len(sessions)}] 会话 {session[0]["session_root"]} '
                  f'{len(session_rows)} 轮，累计 {len(rows)} 条测量')

        # 4) 拟合 + 桶统计
        fitted = fit_ttft_model(rows)
        bucket_stats = measure_bucket(CALIBRATION_BUCKET)
        elapsed = time.perf_counter() - started

        # 5) 写结果
        path = write_result(args.profile, fitted, bucket_stats, rows, len(sessions), elapsed)
        print(json.dumps({
            'profile': args.profile,
            'sessions': len(sessions),
            'turns': len(rows),
            'prefill_tokens_per_second': fitted['prefill_tokens_per_second'],
            'load_seconds_per_chunk': fitted['load_seconds_per_chunk'],
            'r_squared': fitted['r_squared'],
            'bucket_bytes_per_chunk': bucket_stats['bytes_per_chunk'],
            'elapsed_seconds': elapsed,
        }, ensure_ascii=False, indent=2))
        print(f'结果已写入 {path}')
    finally:
        # 默认校准后停止服务；--stop-service 显式声明时也走这里
        if service is not None and (args.stop_service or not args.service_only):
            service.stop()
            print('服务已停止')


if __name__ == '__main__':
    main()
