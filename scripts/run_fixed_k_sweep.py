#!/usr/bin/env python
"""固定副本数-可用性研究：k=1..10 扫描、消融与敏感性实验入口（conda env: infer）。

用法:
  python scripts/run_fixed_k_sweep.py --mode main               # 主扫描 k=1..10 × 10 种子
  python scripts/run_fixed_k_sweep.py --mode random-placement   # 消融：随机放置 × 3 种子
  python scripts/run_fixed_k_sweep.py --mode no-repair          # 消融：无修复 × 3 种子
  python scripts/run_fixed_k_sweep.py --mode sensitivity        # 敏感性：k∈{2,3,5} × 故障率{0.5%,2%} × 3 种子
  python scripts/run_fixed_k_sweep.py --mode ttft               # TTFT 分布：k=1..10 × 10 种子逐请求采样
  python scripts/run_fixed_k_sweep.py --mode session            # 会话级：单轮/多轮可用性与轮次拆分 TTFT（k=1..10 × 10 种子埋点回放）
  python scripts/run_fixed_k_sweep.py --mode all                # 依次跑以上全部
  python scripts/run_fixed_k_sweep.py --mode report             # 由 results/fixed_k/*.json 渲染 README 章节与曲线图

产物全部写入 results/fixed_k/ 子目录（与主表 results/*.json 隔离）；
README 新章节由 <!-- FIXED_K_SWEEP_START/END --> 标记包裹，重复渲染幂等。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import (
    ABLATION_SEEDS,
    FAIL_BUCKETS_PER_HOUR,
    FIXED_K_RANGE,
    FIXED_K_SEEDS,
    LOAD_SECONDS_PER_CHUNK,
    N_BUCKETS,
    PREFILL_TOKENS_PER_SECOND,
    RESULTS_DIR,
    SENSITIVITY_FAIL_PER_HOUR,
    SENSITIVITY_K,
    TTFT_INTERCEPT_SECONDS,
)
from src.experiments.runner import aggregate_results, run_experiment
from src.experiments.session_availability import (
    BUCKET_LABELS,
    summarize_session_runs,
)
from src.experiments.ttft import DEFAULT_QUANTILES, summarize_ttft_runs
from src.storage.replica_policy import FixedReplicaPolicy
from src.trace.loader import REPLAY_COLUMNS, load_split

FIXED_K_DIR = RESULTS_DIR / 'fixed_k'
README_PATH = Path(__file__).resolve().parents[1] / 'README.md'
MARKER_START = '<!-- FIXED_K_SWEEP_START -->'
MARKER_END = '<!-- FIXED_K_SWEEP_END -->'


# ----------------------------------------------------------------------
# 实验执行
# ----------------------------------------------------------------------

def _load_records() -> list[dict]:
    from src.trace.loader import load_split as _load
    return _load('test', columns=REPLAY_COLUMNS)


def _run_grid(records, configs: list[dict]) -> dict:
    """对配置网格逐配置跑多故障种子，返回 {标签: 结果包}。

    配置字段：k（副本数）、seeds、placement、repair_on_miss、
    failure_per_hour。标签自动生成为 fixed_{k}[_后缀]。
    """
    outcomes = {}
    for config in configs:
        k = config['k']
        label = config['label']
        started = time.time()
        results = run_experiment(
            records,
            FixedReplicaPolicy(k),
            seeds=config['seeds'],
            failure_per_hour=config.get('failure_per_hour', FAIL_BUCKETS_PER_HOUR),
            placement=config.get('placement', 'greedy'),
            repair_on_miss=config.get('repair_on_miss', True),
        )
        summary = aggregate_results(results)
        summary['chunk_byte_size'] = results[0]['chunk_byte_size']
        outcomes[label] = {
            'k': k,
            'seeds': list(config['seeds']),
            'placement': config.get('placement', 'greedy'),
            'repair_on_miss': config.get('repair_on_miss', True),
            'failure_per_hour': config.get('failure_per_hour', FAIL_BUCKETS_PER_HOUR),
            'elapsed_seconds': time.time() - started,
            'summary': summary,
            'runs': results,
        }
        print(f"  {label}: availability={summary['availability_mean']:.6f} "
              f"(min {summary['availability_min']:.6f} / max {summary['availability_max']:.6f}) "
              f"hit={summary['prefix_hit_rate_mean']:.5f} "
              f"修复={summary['repaired_chunks_mean']:.1f} "
              f"耗时 {outcomes[label]['elapsed_seconds']:.1f}s", flush=True)
    return outcomes


def _save(mode: str, outcomes: dict) -> Path:
    FIXED_K_DIR.mkdir(parents=True, exist_ok=True)
    path = FIXED_K_DIR / f'{mode}.json'
    payload = {'mode': mode, 'outcomes': outcomes}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'已写入 {path}', flush=True)
    return path


def run_main(records) -> None:
    configs = [
        {'k': k, 'seeds': FIXED_K_SEEDS, 'label': f'fixed_{k}'}
        for k in FIXED_K_RANGE
    ]
    _save('sweep', _run_grid(records, configs))


def run_random_placement(records) -> None:
    configs = [
        {'k': k, 'seeds': ABLATION_SEEDS, 'placement': 'random',
         'label': f'fixed_{k}_random'}
        for k in FIXED_K_RANGE
    ]
    _save('ablation_random_placement', _run_grid(records, configs))


def run_no_repair(records) -> None:
    configs = [
        {'k': k, 'seeds': ABLATION_SEEDS, 'repair_on_miss': False,
         'label': f'fixed_{k}_norepair'}
        for k in FIXED_K_RANGE
    ]
    _save('ablation_no_repair', _run_grid(records, configs))


def run_sensitivity(records) -> None:
    configs = []
    for fail_per_hour in SENSITIVITY_FAIL_PER_HOUR:
        for k in SENSITIVITY_K:
            configs.append({
                'k': k,
                'seeds': ABLATION_SEEDS,
                'failure_per_hour': fail_per_hour,
                'label': f'fixed_{k}_fail{fail_per_hour}ph',
            })
    _save('sensitivity', _run_grid(records, configs))


def run_ttft(records) -> None:
    """TTFT 分布扫描：k=1..10 × 10 种子，逐请求采样后池化统计。

    与主扫描同网格、同 TTFT 模型参数，差别仅在逐请求记录 TTFT 样本；
    样本（每 k 约 588 万条）池化后只落盘统计量，不写原始样本。
    """
    outcomes = {}
    for k in FIXED_K_RANGE:
        label = f'fixed_{k}'
        started = time.time()
        results = run_experiment(
            records,
            FixedReplicaPolicy(k),
            seeds=FIXED_K_SEEDS,
            failure_per_hour=FAIL_BUCKETS_PER_HOUR,
            collect_ttft_samples=True,
        )
        stats = summarize_ttft_runs(results)
        outcomes[label] = {
            'k': k,
            'seeds': list(FIXED_K_SEEDS),
            'elapsed_seconds': time.time() - started,
            'ttft': stats,
        }
        print(f"  {label}: mean={stats['mean_seconds'] * 1e3:.1f}ms "
              f"P50={stats['p50_seconds'] * 1e3:.1f}ms "
              f"P90={stats['p90_seconds'] * 1e3:.1f}ms "
              f"P99={stats['p99_seconds'] * 1e3:.1f}ms "
              f"(n={stats['n']:,}) "
              f"耗时 {outcomes[label]['elapsed_seconds']:.1f}s", flush=True)
        del results  # 释放逐请求样本
    payload = {
        'mode': 'ttft',
        'params': {
            'prefill_tokens_per_second': PREFILL_TOKENS_PER_SECOND,
            'load_seconds_per_chunk': LOAD_SECONDS_PER_CHUNK,
            'ttft_intercept_seconds': TTFT_INTERCEPT_SECONDS,
            'failure_per_hour': FAIL_BUCKETS_PER_HOUR,
            'placement': 'greedy',
            'repair_on_miss': True,
            'quantiles': list(DEFAULT_QUANTILES),
        },
        'outcomes': outcomes,
    }
    FIXED_K_DIR.mkdir(parents=True, exist_ok=True)
    path = FIXED_K_DIR / 'ttft.json'
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'已写入 {path}', flush=True)


def run_session(records) -> None:
    """会话级研究：k=1..10 × 10 种子，逐请求埋点后池化统计。

    与主扫描同网格、同故障调度；差别仅在 collect_turn_records=True
    （逐请求记录 session_root/turn_index/deps/ttft 五元组）。
    池化统计量落盘，不写原始埋点（每 k 约 588 万条）。
    """
    outcomes = {}
    for k in FIXED_K_RANGE:
        label = f'fixed_{k}'
        started = time.time()
        results = run_experiment(
            records,
            FixedReplicaPolicy(k),
            seeds=FIXED_K_SEEDS,
            failure_per_hour=FAIL_BUCKETS_PER_HOUR,
            collect_turn_records=True,
        )
        stats = summarize_session_runs(results)
        outcomes[label] = {
            'k': k,
            'seeds': list(FIXED_K_SEEDS),
            'elapsed_seconds': time.time() - started,
            'session': stats,
        }
        mt = stats['multi_turn']
        l10 = stats['by_length']['10']
        print(f"  {label}: A_sess(多轮)={mt['availability']:.6f} "
              f"(n={mt['n_sessions']:,}) "
              f"A_sess(L=10)={l10['availability']:.6f} "
              f"耗时 {outcomes[label]['elapsed_seconds']:.1f}s", flush=True)
        del results  # 释放逐请求埋点
    payload = {
        'mode': 'session',
        'params': {
            'prefill_tokens_per_second': PREFILL_TOKENS_PER_SECOND,
            'load_seconds_per_chunk': LOAD_SECONDS_PER_CHUNK,
            'ttft_intercept_seconds': TTFT_INTERCEPT_SECONDS,
            'failure_per_hour': FAIL_BUCKETS_PER_HOUR,
            'placement': 'greedy',
            'repair_on_miss': True,
            'quantiles': list(DEFAULT_QUANTILES),
        },
        'outcomes': outcomes,
    }
    FIXED_K_DIR.mkdir(parents=True, exist_ok=True)
    path = FIXED_K_DIR / 'session.json'
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding='utf-8')
    print(f'已写入 {path}', flush=True)


# ----------------------------------------------------------------------
# 统计与渲染
# ----------------------------------------------------------------------

def _poisson_ci(count: float, n: int) -> tuple[float, float]:
    """损失计数的 Garwood（精确卡方）95% 置信区间，返回率的形式（除以 n）。"""
    from scipy.stats import chi2
    if count <= 0:
        return (0.0, 3.0 / n)  # 零观测的近似上界（~95% 规则）
    lower = 0.5 * chi2.ppf(0.025, 2 * count) / n
    upper = 0.5 * chi2.ppf(0.975, 2 * (count + 1)) / n
    return (lower, upper)


def _load_json(name: str) -> dict | None:
    path = FIXED_K_DIR / f'{name}.json'
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def render_report() -> None:
    """由 results/fixed_k/*.json 渲染 README 章节（幂等）与曲线图。"""
    sweep = _load_json('sweep')
    theory = _load_json('theory')
    no_repair = _load_json('ablation_no_repair')
    random_pl = _load_json('ablation_random_placement')
    sensitivity = _load_json('sensitivity')
    ttft = _load_json('ttft')
    session = _load_json('session')
    session_theory = _load_json('session_theory')
    session_mc = _load_json('session_mc')
    if sweep is None or theory is None:
        raise SystemExit('缺少 sweep.json 或 theory.json，请先运行主扫描与理论分析')

    predictions = theory['predictions']
    lines = []
    lines.append(MARKER_START)
    lines.append('')

    # ---- 主结果表 ----
    lines.append('#### 主扫描结果（k=1..10 × 10 故障种子，test split 58.8 万轮）')
    lines.append('')
    lines.append('| k | 可用性(依赖粒度,均值±半距) | 理论预测 | 损失相对偏差 | 请求粒度可用性 | 独立模型预测 | 修复块数(均值) | 副本写入(均值) | 终态存活GB | 存储(vs fixed_3) |')
    lines.append('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    base3 = sweep['outcomes']['fixed_3']['summary']['replica_writes_mean']
    deviations = []
    for k in FIXED_K_RANGE:
        outcome = sweep['outcomes'][f'fixed_{k}']
        s = outcome['summary']
        pred = predictions[str(k)]
        sim_loss = 1.0 - s['availability_mean']
        theo_loss = pred['loss_repair_aware']
        rel_dev = (theo_loss - sim_loss) / sim_loss if sim_loss > 0 else 0.0
        deviations.append(rel_dev)
        # 终态存活字节：逐 run 的 cluster 快照取均值
        alive = [r['cluster']['used_bytes'] for r in outcome['runs']]
        alive_gb = sum(alive) / len(alive) / 1e9
        storage_rel = s['replica_writes_mean'] / base3
        lines.append(
            f"| {k} | {s['availability_mean'] * 100:.4f}%±{(s['availability_max']-s['availability_min']) / 2 * 100:.4f} "
            f"| {pred['availability_repair_aware'] * 100:.4f}% | {rel_dev * 100:+.1f}% "
            f"| {s['prefix_hit_rate_mean'] * 100:.3f}% | {pred['request_hit_pred'] * 100:.3f}% "
            f"| {s['repaired_chunks_mean']:.0f} | {s['replica_writes_mean'] / 1e6:.3f}M "
            f"| {alive_gb:.0f} | {storage_rel:.3f}× |"
        )
    lines.append('')
    max_dev = max(abs(d) for d in deviations)
    lines.append(
        f'> 损失相对偏差 = (理论损失 − 实测损失) / 实测损失，全 k 最大绝对值 {max_dev * 100:.1f}%'
        f'（收敛判据 ≤10%）；理论列为修复感知马尔可夫模型，整体略偏保守（正号）或贴线。'
        f'实测列为 10 种子均值，±为种子 min~max 半距。'
    )
    lines.append('')

    # ---- TTFT 分布表 ----
    if ttft is not None:
        params = ttft['params']
        lines.append('#### TTFT 分布（毫秒；k=1..10 × 10 种子池化）')
        lines.append('')
        lines.append('| k | 均值 | P50 | P80 | P90 | P95 | P99 | 种子均值 min~max | 冷请求均值 | 热请求均值 | 前缀命中率 |')
        lines.append('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
        for k in FIXED_K_RANGE:
            t = ttft['outcomes'][f'fixed_{k}']['ttft']
            hit = sweep['outcomes'][f'fixed_{k}']['summary']['prefix_hit_rate_mean']
            lines.append(
                f"| {k} | {t['mean_seconds'] * 1e3:.1f} "
                f"| {t['p50_seconds'] * 1e3:.1f} "
                f"| {t['p80_seconds'] * 1e3:.1f} "
                f"| {t['p90_seconds'] * 1e3:.1f} "
                f"| {t['p95_seconds'] * 1e3:.1f} "
                f"| {t['p99_seconds'] * 1e3:.1f} "
                f"| {t['seed_mean_min_seconds'] * 1e3:.1f}~{t['seed_mean_max_seconds'] * 1e3:.1f} "
                f"| {t['cold_mean_seconds'] * 1e3:.1f} "
                f"| {t['hot_mean_seconds'] * 1e3:.1f} "
                f"| {hit * 100:.2f}% |"
            )
        lines.append('')
        sample_n = ttft['outcomes']['fixed_1']['ttft']['n']
        lines.append(
            f'> 口径：每个 k 池化 10 个种子的全部已处理请求（约 {sample_n / 1e6:.1f}M 条/k）后取经验分位数'
            f'（线性插值），均值为池化均值；冷请求 = 会话首轮（必然全量 prefill），热请求 = 其余轮次。'
        )
        lines.append(
            f'> TTFT 模型：TTFT = 固定开销 + 未命中token数 ÷ prefill吞吐 + 命中chunk数 × 单chunk读取耗时；'
            f'参数为 v2 真实服务校准值：intercept={params["ttft_intercept_seconds"] * 1e3:.1f}ms、'
            f'prefill={params["prefill_tokens_per_second"]:.0f} tok/s、'
            f'load={params["load_seconds_per_chunk"] * 1e3:.2f} ms/chunk；'
            f'故障与放置参数同主扫描（每小时清 {params["failure_per_hour"]} 桶、贪心放置、读时修复）。'
        )
        lines.append('')
        ttft_fig = _render_ttft_figure(ttft)
        lines.append(f'![TTFT~副本数曲线]({ttft_fig.relative_to(README_PATH.parent)})')
        lines.append('')

    # ---- 理论界表 ----
    lines.append('#### 理论界与渐近分析（q=0.01/桶/小时；主预测 = 修复感知精确模型）')
    lines.append('')
    lines.append('| k | 矩下界 A≥ | 无修复预测 | 修复感知预测 A(k) | 分位上界 A≤ | 实测均值 | 衰减比 ρ(k→k+1) |')
    lines.append('| --- | --- | --- | --- | --- | --- | --- |')
    ra_losses = {k: predictions[str(k)]['loss_repair_aware'] for k in FIXED_K_RANGE}
    ra_decay = {k: (ra_losses[k + 1] / ra_losses[k] if ra_losses[k] > 0 else None)
                for k in range(1, len(FIXED_K_RANGE))}
    ra_knee = next(
        (k + 1 for k in range(1, len(FIXED_K_RANGE))
         if ra_losses[k] - ra_losses[k + 1] < 1e-4),
        None)
    for k in FIXED_K_RANGE:
        pred = predictions[str(k)]
        sim = sweep['outcomes'][f'fixed_{k}']['summary']['availability_mean']
        rho = ra_decay.get(k)
        lines.append(
            f"| {k} | {pred['availability_lower_moment'] * 100:.4f}% "
            f"| {pred['availability'] * 100:.4f}% "
            f"| {pred['availability_repair_aware'] * 100:.4f}% "
            f"| {pred['availability_upper_quantile'] * 100:.4f}% "
            f"| {sim * 100:.4f}% "
            f"| {(f'{rho:.3f}' if rho is not None else '—')} |"
        )
    lines.append('')
    lines.append(
        f"暴露分布（逻辑小时，共 {theory['dep_total']:,} 条依赖）："
        f"p50={theory['exposure_quantiles_hours']['0.5']}、"
        f"p90={theory['exposure_quantiles_hours']['0.9']}、"
        f"p99={theory['exposure_quantiles_hours']['0.99']}、"
        f"max={theory['exposure_max_hour']}；"
        f"修复感知模型的理论膝点（预测边际收益 <0.01pp 的首个 k）= {ra_knee}。"
    )
    lines.append('')

    # ---- 消融表 ----
    if no_repair is not None or random_pl is not None:
        lines.append('#### 消融：机制贡献分解（3 种子）')
        lines.append('')
        lines.append('| k | 主扫描可用性 | 无修复可用性 | 修复贡献(pp) | 随机放置可用性 | 请求粒度：贪心 | 请求粒度：随机 | 桶组共享模型 | 逐chunk独立模型 |')
        lines.append('| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
        for k in FIXED_K_RANGE:
            main_s = sweep['outcomes'][f'fixed_{k}']['summary']
            row = f"| {k} | {main_s['availability_mean'] * 100:.4f}% "
            if no_repair is not None:
                nr = no_repair['outcomes'][f'fixed_{k}_norepair']['summary']
                contrib = (main_s['availability_mean'] - nr['availability_mean']) * 100
                row += f"| {nr['availability_mean'] * 100:.4f}% | {contrib:+.4f} "
            else:
                row += '| — | — '
            if random_pl is not None:
                rp = random_pl['outcomes'][f'fixed_{k}_random']['summary']
                row += f"| {rp['availability_mean'] * 100:.4f}% "
                row += f"| {main_s['prefix_hit_rate_mean'] * 100:.3f}% | {rp['prefix_hit_rate_mean'] * 100:.3f}% "
            else:
                row += '| — | — | — '
            grouped = theory.get('request_hit_grouped', {})
            row += f"| {grouped.get(str(k), 0.0) * 100:.3f}% "
            row += f"| {predictions[str(k)]['request_hit_pred'] * 100:.3f}% |"
            lines.append(row)
        lines.append('')

    # ---- 敏感性表 ----
    if sensitivity is not None:
        lines.append('#### 故障率敏感性（3 种子；理论按 q\'=fail/200 重算）')
        lines.append('')
        lines.append('| 每小时清桶数 | q | k | 理论预测 | 实测均值 | 损失相对偏差 |')
        lines.append('| --- | --- | --- | --- | --- | --- |')
        ra_by_q = theory.get('repair_aware_by_q', {})
        for fail_per_hour in SENSITIVITY_FAIL_PER_HOUR:
            q2 = fail_per_hour / N_BUCKETS
            for k in SENSITIVITY_K:
                outcome = sensitivity['outcomes'][f'fixed_{k}_fail{fail_per_hour}ph']
                sim = outcome['summary']['availability_mean']
                pred = ra_by_q[str(q2)][str(k)]
                sim_loss = 1.0 - sim
                theo_loss = 1.0 - pred
                rel_dev = (theo_loss - sim_loss) / sim_loss if sim_loss > 0 else 0.0
                lines.append(
                    f'| {fail_per_hour} | {q2:.3f} | {k} | {pred * 100:.4f}% '
                    f'| {sim * 100:.4f}% | {rel_dev * 100:+.1f}% |'
                )
        lines.append('')

    # ---- 会话级研究（单轮 vs 多轮 × k）----
    if session is not None:
        _render_session_section(lines, session, session_theory, session_mc)

    # ---- 曲线图 ----
    figure_path = _render_figure(sweep, theory, no_repair, random_pl)
    lines.append('#### 曲线图')
    lines.append('')
    rel = figure_path.relative_to(README_PATH.parent)
    lines.append(f'![固定副本数-可用性曲线]({rel})')
    lines.append('')
    lines.append(MARKER_END)

    section = '\n'.join(lines)
    text = README_PATH.read_text(encoding='utf-8') if README_PATH.exists() else ''
    if MARKER_START in text and MARKER_END in text:
        before = text.split(MARKER_START, 1)[0]
        after = text.split(MARKER_END, 1)[1]
        text = before + section + after
    else:
        text = text.rstrip() + '\n\n## 固定副本数—可用性研究（v3）\n\n' + section + '\n'
    README_PATH.write_text(text, encoding='utf-8')
    print(f'README 章节已刷新（{README_PATH}）', flush=True)


def _render_ttft_figure(ttft) -> Path:
    """TTFT~副本数曲线：均值 + P50/P90/P99（英文标签，环境无 CJK 字体）。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ks = list(FIXED_K_RANGE)
    series = {
        'mean': [ttft['outcomes'][f'fixed_{k}']['ttft']['mean_seconds'] * 1e3 for k in ks],
        'P50': [ttft['outcomes'][f'fixed_{k}']['ttft']['p50_seconds'] * 1e3 for k in ks],
        'P90': [ttft['outcomes'][f'fixed_{k}']['ttft']['p90_seconds'] * 1e3 for k in ks],
        'P99': [ttft['outcomes'][f'fixed_{k}']['ttft']['p99_seconds'] * 1e3 for k in ks],
    }
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    styles = {'mean': ('o-', '#d62728'), 'P50': ('s-', '#1f77b4'),
              'P90': ('^--', '#9467bd'), 'P99': ('d--', '#2ca02c')}
    for name, values in series.items():
        fmt, color = styles[name]
        ax.plot(ks, values, fmt, label=name, color=color, markersize=5)
    ax.set_yscale('log')
    ax.set_xlabel('replicas k')
    ax.set_ylabel('TTFT (ms, log scale)')
    ax.set_title('TTFT vs fixed replica count (pooled over 10 failure seeds)')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=9)
    ax.set_xticks(ks)
    ax.set_xlim(0.6, 10.4)
    fig.tight_layout()
    FIXED_K_DIR.mkdir(parents=True, exist_ok=True)
    path = FIXED_K_DIR / 'ttft_vs_replicas.png'
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'TTFT 曲线图已写入 {path}', flush=True)
    return path


def _render_figure(sweep, theory, no_repair, random_pl) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ks = list(FIXED_K_RANGE)
    predictions = theory['predictions']
    sim_loss = [1.0 - sweep['outcomes'][f'fixed_{k}']['summary']['availability_mean'] for k in ks]
    sim_loss_min = [1.0 - sweep['outcomes'][f'fixed_{k}']['summary']['availability_max'] for k in ks]
    sim_loss_max = [1.0 - sweep['outcomes'][f'fixed_{k}']['summary']['availability_min'] for k in ks]
    theo_loss = [predictions[str(k)]['loss_repair_aware'] for k in ks]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    ax = axes[0]
    err_low = [max(a - b, 1e-12) for a, b in zip(sim_loss, sim_loss_min)]
    err_high = [max(a - b, 1e-12) for a, b in zip(sim_loss_max, sim_loss)]
    ax.errorbar(ks, sim_loss, yerr=[err_low, err_high], fmt='o', capsize=3,
                label='Simulation greedy (10 seeds, min/max)', color='#d62728')
    ax.plot(ks, theo_loss, 's-', label='Theory repair-aware Markov',
            color='#1f77b4', markersize=5)
    theo_norepair = [predictions[str(k)]['loss'] for k in ks]
    ax.plot(ks, theo_norepair, 'x:', label='Theory no-repair (pessimistic bound)',
            color='#9467bd', markersize=5)
    if no_repair is not None:
        nr_loss = [1.0 - no_repair['outcomes'][f'fixed_{k}_norepair']['summary']['availability_mean'] for k in ks]
        ax.plot(ks, nr_loss, '^--', label='Sim w/o repair (3 seeds)', color='#2ca02c',
                markersize=5)
    ax.axhline(1e-3, color='gray', ls='-.', lw=1, alpha=0.7)
    ax.text(10.1, 1e-3, '99.9% SLA', va='center', fontsize=8, color='gray')
    ax.set_yscale('log')
    ax.set_xlabel('replicas k')
    ax.set_ylabel('dependency-granular loss rate 1-A(k)')
    ax.set_title('(a) Dependency-granular availability vs replicas')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=8)
    ax.set_xticks(ks)
    ax.set_xlim(0.6, 10.6)

    ax = axes[1]
    req_sim = [1.0 - sweep['outcomes'][f'fixed_{k}']['summary']['prefix_hit_rate_mean'] for k in ks]
    req_pred = [1.0 - predictions[str(k)]['request_hit_pred'] for k in ks]
    ax.plot(ks, req_sim, 'o-', label='Simulation greedy (10 seeds)', color='#d62728')
    ax.plot(ks, req_pred, 's--', label='Independent-chunk model', color='#1f77b4')
    grouped = theory.get('request_hit_grouped')
    if grouped:
        req_grouped = [1.0 - grouped[str(k)] for k in ks]
        ax.plot(ks, req_grouped, 'd-.', label='Bucket-set sharing model',
                color='#9467bd', markersize=5)
    if random_pl is not None:
        req_rand = [1.0 - random_pl['outcomes'][f'fixed_{k}_random']['summary']['prefix_hit_rate_mean'] for k in ks]
        ax.plot(ks, req_rand, '^--', label='Simulation random placement (3 seeds)',
                color='#2ca02c')
    ax.set_yscale('log')
    ax.set_xlabel('replicas k')
    ax.set_ylabel('request-granular loss (1 - full-prefix hit rate)')
    ax.set_title('(b) Request-granular availability vs replicas')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=8)
    ax.set_xticks(ks)

    fig.tight_layout()
    FIXED_K_DIR.mkdir(parents=True, exist_ok=True)
    path = FIXED_K_DIR / 'availability_vs_replicas.png'
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'曲线图已写入 {path}', flush=True)
    return path


def _fmt_pct(value, digits=4) -> str:
    """可用性格式化：None -> '—'，否则百分比。"""
    if value is None:
        return '—'
    return f'{value * 100:.{digits}f}%'


def _render_session_section(lines: list, session: dict,
                            session_theory: dict | None,
                            session_mc: dict | None) -> None:
    """渲染会话级研究小节：仿真表 + 理论对账 + 轮次拆分 + 图。"""
    outcomes = session['outcomes']
    ks = list(FIXED_K_RANGE)

    lines.append('#### 会话级可用性：单轮 vs 多轮（10 种子池化，会话等权）')
    lines.append('')
    # ---- T1: 按长度桶的仿真可用性 ----
    lines.append('**按会话长度分桶的联合可用性（仿真）** —— 会话等权；'
                 'L=1（单轮）零依赖、恒 100%，为基线平线：')
    lines.append('')
    lines.append('| 会话长度 L | 会话数/k |'
                 + ''.join(f' k={k} |' for k in ks))
    lines.append('| --- | --- |' + ' --- |' * len(ks))
    for label in BUCKET_LABELS:
        n = outcomes['fixed_1']['session']['by_length'][label]['n_sessions']
        row = f'| {label} | {n:,} |'
        for k in ks:
            cell = outcomes[f'fixed_{k}']['session']['by_length'][label]
            row += f' {_fmt_pct(cell["availability"])} |'
        lines.append(row)
    lines.append('')

    # ---- T2: 多轮整体：仿真 vs 理论 ----
    if session_theory is not None:
        th = session_theory['multi_turn']
        lines.append('**多轮会话整体：仿真 vs 理论模型族（含解析上下界与'
                     '放置感知 MC）**')
        lines.append('')
        lines.append('| k | 仿真 A_sess | 小时分组模型(上估计) | '
                     'naive逐chunk独立(下估计) | 放置感知MC | union下界 | '
                     '最弱组上界 | MC损失相对偏差 |')
        lines.append('| --- | --- | --- | --- | --- | --- | --- | --- |')
        deviations = []
        for k in ks:
            sim = outcomes[f'fixed_{k}']['session']['multi_turn']['availability']
            refined = th['refined'][str(k)]
            naive = th['naive'][str(k)]
            lower = th['union_lower'][str(k)]
            upper = th['upper'][str(k)]
            mc = (session_mc['outcomes'][f'fixed_{k}']['multi_turn']['availability']
                  if session_mc is not None else None)
            sim_loss = 1.0 - sim
            mc_loss = (1.0 - mc) if mc is not None else None
            dev = ((mc_loss - sim_loss) / sim_loss
                   if sim_loss > 0 and mc_loss is not None else None)
            if dev is not None:
                deviations.append(abs(dev))
            lines.append(
                f'| {k} | {_fmt_pct(sim)} | {_fmt_pct(refined)} '
                f'| {_fmt_pct(naive)} | {_fmt_pct(mc)} '
                f'| {_fmt_pct(lower)} | {_fmt_pct(upper)} '
                f'| {(f"{dev * 100:+.1f}%" if dev is not None else "—")} |')
        lines.append('')
        if deviations:
            lines.append(f'> 放置感知 MC 的损失相对偏差：最大 '
                         f'{max(deviations) * 100:.1f}%、均值 '
                         f'{sum(deviations) / len(deviations) * 100:.1f}%'
                         f'（k=1..10，多轮会话整体口径）。小时分组/naive '
                         f'模型把仿真值夹在中间（相关性夹逼），MC 通过冻结'
                         f'真实放置结构闭合偏差链。')
            lines.append('')

    # ---- T3: 请求级可用性按轮次（仿真 vs DP 理论）----
    lines.append('**请求级可用性按轮次位置（仿真'
                 + (' vs 修复感知DP理论' if session_theory is not None else '')
                 + '）** —— t=1 冷启动无依赖，不参与：')
    lines.append('')
    show_k = (1, 2, 3, 5, 10)
    if session_theory is not None:
        lines.append('| 轮次 t | 请求数/k |'
                     + ''.join(f' 仿真k={k} |' for k in show_k)
                     + ''.join(f' 理论k={k} |' for k in show_k))
        lines.append('| --- | --- |' + ' --- |' * (2 * len(show_k)))
    else:
        lines.append('| 轮次 t | 请求数/k |'
                     + ''.join(f' 仿真k={k} |' for k in show_k))
        lines.append('| --- | --- |' + ' --- |' * len(show_k))
    for label in BUCKET_LABELS:
        cell1 = outcomes['fixed_1']['session']['request_by_turn'][label]
        row = f'| {label} | {cell1["n_requests"]:,} |'
        for k in show_k:
            cell = outcomes[f'fixed_{k}']['session']['request_by_turn'][label]
            row += f' {_fmt_pct(cell["availability"])} |'
        if session_theory is not None:
            th_turn = session_theory['by_turn'].get(label, {})
            th_avail = th_turn.get('availability')
            for k in show_k:
                row += (f' {_fmt_pct(th_avail[str(k)])} |'
                        if th_avail else ' — |')
        lines.append(row)
    lines.append('')

    # ---- T4: TTFT 按轮次（k=3 全分位数）+ 单轮/多轮 ----
    lines.append('**TTFT 按轮次位置拆分**（毫秒；每格为 10 种子池化的'
                 '经验分位数）：k 对 TTFT 影响极弱（见上节），此处展示 '
                 'k=3；末两行为单轮/多轮聚合：')
    lines.append('')
    lines.append('| 轮次 t | 请求数/k | 均值 | P50 | P80 | P90 | P95 | P99 |')
    lines.append('| --- | --- | --- | --- | --- | --- | --- | --- |')
    k_ref = 3
    sess3 = outcomes[f'fixed_{k_ref}']['session']
    for label in BUCKET_LABELS:
        t = sess3['ttft_by_turn'][label]
        n = sess3['request_by_turn'][label]['n_requests']
        if t is None:
            lines.append(f'| {label} | {n:,} | — | — | — | — | — | — |')
            continue
        lines.append(
            f"| {label} | {n:,} "
            f"| {t['mean_seconds'] * 1e3:.1f} | {t['p50_seconds'] * 1e3:.1f} "
            f"| {t['p80_seconds'] * 1e3:.1f} | {t['p90_seconds'] * 1e3:.1f} "
            f"| {t['p95_seconds'] * 1e3:.1f} | {t['p99_seconds'] * 1e3:.1f} |")
    for kind, name in (('single', '单轮会话'), ('multi', '多轮会话')):
        t = sess3['ttft_by_session_type'][kind]
        if t is None:
            continue
        lines.append(
            f"| **{name}** | {t['n']:,} "
            f"| {t['mean_seconds'] * 1e3:.1f} | {t['p50_seconds'] * 1e3:.1f} "
            f"| {t['p80_seconds'] * 1e3:.1f} | {t['p90_seconds'] * 1e3:.1f} "
            f"| {t['p95_seconds'] * 1e3:.1f} | {t['p99_seconds'] * 1e3:.1f} |")
    lines.append('')
    lines.append('> 口径：会话级可用性 = 会话全部已处理轮次的完整前缀依赖'
                 '在各自请求时刻均在场的比例（会话等权）；max_context 超限'
                 '会话按截断前缀计长度（剔除集合与 k 无关，跨 k 无偏）。'
                 '轮次 t 的 TTFT 含冷启动首轮（t=1 必然全量 prefill）。')
    lines.append('')

    # ---- 图 ----
    fig = _render_session_figure(session, session_theory, session_mc)
    lines.append(
        f'![单轮多轮会话可用性~副本数]({fig.relative_to(README_PATH.parent)})')
    lines.append('')


def _render_session_figure(session: dict, session_theory: dict | None,
                           session_mc: dict | None) -> Path:
    """会话级研究曲线图（英文标签，环境无 CJK 字体）。

    (a) 会话级损失率 1-A_sess 随 k：仿真（实线）vs 分组精确模型（虚线），
        按会话长度代表桶；
    (b) TTFT（均值/P99）随轮次位置（k=1/3/10）。
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    outcomes = session['outcomes']
    ks = list(FIXED_K_RANGE)
    show_lengths = ['2', '3', '5', '10', '21+']
    colors = {'2': '#1f77b4', '3': '#9467bd', '5': '#2ca02c',
              '10': '#d62728', '21+': '#7f7f7f'}

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    ax = axes[0]
    for label in show_lengths:
        sim_loss = [
            1.0 - outcomes[f'fixed_{k}']['session']['by_length'][label]['availability']
            for k in ks
        ]
        ax.plot(ks, sim_loss, 'o-', color=colors[label], markersize=4,
                label=f'Sim L={label}')
        if session_mc is not None:
            mc_loss = [
                1.0 - session_mc['outcomes'][f'fixed_{k}']['by_length'][label]['availability']
                for k in ks
            ]
            ax.plot(ks, mc_loss, 'd-.', color=colors[label], markersize=3,
                    alpha=0.9, label=f'MC L={label}')
        if session_theory is not None:
            th = session_theory['by_length'][label]['refined']
            theo_loss = [1.0 - th[str(k)] for k in ks]
            ax.plot(ks, theo_loss, '--', color=colors[label], alpha=0.45,
                    label=f'HourGroup L={label}')
    ax.axhline(1e-3, color='gray', ls='-.', lw=1, alpha=0.7)
    ax.text(10.15, 1e-3, '99.9% SLA', va='center', fontsize=8, color='gray')
    ax.set_yscale('log')
    ax.set_xlabel('replicas k')
    ax.set_ylabel('session loss rate 1-A_sess (log scale)')
    ax.set_title('(a) Session-level joint availability vs replicas')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=7.5, ncol=2)
    ax.set_xticks(ks)
    ax.set_xlim(0.6, 10.6)

    ax = axes[1]
    x = np.arange(len(BUCKET_LABELS))
    styles = {1: ('o-', '#1f77b4'), 3: ('s-', '#2ca02c'), 10: ('^--', '#d62728')}
    for k, (fmt, color) in styles.items():
        sess = outcomes[f'fixed_{k}']['session']
        means = [sess['ttft_by_turn'][label]['mean_seconds'] * 1e3
                 if sess['ttft_by_turn'][label] else float('nan')
                 for label in BUCKET_LABELS]
        p99 = [sess['ttft_by_turn'][label]['p99_seconds'] * 1e3
               if sess['ttft_by_turn'][label] else float('nan')
               for label in BUCKET_LABELS]
        ax.plot(x, means, fmt, color=color, markersize=4, label=f'mean k={k}')
        ax.plot(x, p99, linestyle=':', marker=fmt[0], color=color,
                markersize=3, alpha=0.7, label=f'P99 k={k}')
    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels(BUCKET_LABELS, fontsize=8)
    ax.set_xlabel('turn index t')
    ax.set_ylabel('TTFT (ms, log scale)')
    ax.set_title('(b) TTFT vs turn position (pooled 10 seeds)')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=7.5, ncol=2)

    fig.tight_layout()
    FIXED_K_DIR.mkdir(parents=True, exist_ok=True)
    path = FIXED_K_DIR / 'session_availability_vs_replicas.png'
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'会话级曲线图已写入 {path}', flush=True)
    return path


# ----------------------------------------------------------------------

def main(argv=None) -> None:

    parser = argparse.ArgumentParser(description='固定副本数-可用性研究实验')
    parser.add_argument(
        '--mode', required=True,
        choices=['main', 'random-placement', 'no-repair', 'sensitivity', 'ttft',
                 'session', 'all', 'report'])
    args = parser.parse_args(argv)

    if args.mode == 'report':
        render_report()
        return

    print('加载 test split 元数据...', flush=True)
    records = _load_records()
    print(f'共 {len(records):,} 条请求', flush=True)

    if args.mode in ('main', 'all'):
        print('[主扫描] k=1..10 × 10 种子', flush=True)
        run_main(records)
    if args.mode in ('random-placement', 'all'):
        print('[消融] 随机放置 k=1..10 × 3 种子', flush=True)
        run_random_placement(records)
    if args.mode in ('no-repair', 'all'):
        print('[消融] 无修复 k=1..10 × 3 种子', flush=True)
        run_no_repair(records)
    if args.mode in ('sensitivity', 'all'):
        print('[敏感性] k∈{2,3,5} × 每小时清 1/4 桶 × 3 种子', flush=True)
        run_sensitivity(records)
    if args.mode in ('ttft', 'all'):
        print('[TTFT] k=1..10 × 10 种子逐请求采样', flush=True)
        run_ttft(records)
    if args.mode in ('session', 'all'):
        print('[会话级] k=1..10 × 10 种子逐请求埋点', flush=True)
        run_session(records)


if __name__ == '__main__':
    main()
