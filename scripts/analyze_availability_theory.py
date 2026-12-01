#!/usr/bin/env python
"""固定副本数-可用性研究的理论分析入口（Stage A，conda env: infer）。

用法:
  python scripts/analyze_availability_theory.py

产出：
1. 从 test split 精确扫描全部逐依赖暴露（不抽样），与既有仿真结果
   对账（依赖总数 / reads_total 必须与 fixed_3.json 逐位一致）；
2. k=1..10 的依赖粒度可用性解析预测、矩下界、分位数上界、衰减比；
3. 请求粒度（完整前缀命中）独立模型预测；
4. C0 关卡：k=2/3 预测与既有 3 种子实测并排输出，供收敛判据核对；
5. 全部结果写入 results/fixed_k/theory.json。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import (
    CHUNK_TOKENS,
    FAIL_BUCKETS_PER_HOUR,
    FIXED_K_RANGE,
    MAX_CONTEXT_TOKENS,
    N_BUCKETS,
    RESULTS_DIR,
    SENSITIVITY_FAIL_PER_HOUR,
)
from src.experiments.exposure import (
    chunk_read_sequences,
    dependency_exposures,
    loss_moment_bound,
    predict_availability,
    predict_loss,
    quantile_availability_upper,
    repair_aware_expected_losses,
    request_hit_grouped,
    weighted_quantile,
)
from src.trace.loader import REPLAY_COLUMNS, load_split

Q = FAIL_BUCKETS_PER_HOUR / N_BUCKETS  # 0.01


def main() -> None:
    started = time.time()
    print('加载 test split 元数据...', flush=True)
    records = load_split('test', columns=REPLAY_COLUMNS)
    print(f'共 {len(records):,} 条请求，开始扫描逐依赖暴露...', flush=True)

    exposure = dependency_exposures(
        records, CHUNK_TOKENS, MAX_CONTEXT_TOKENS, q=Q)
    hist = exposure['histogram']
    dep_total = exposure['dep_total']
    reads_total = exposure['reads_total']
    print(f'依赖总数 {dep_total:,} / 有依赖热轮 {reads_total:,}，'
          f'耗时 {time.time()-started:.1f}s', flush=True)

    # ---- 口径对账：必须与既有回放结果逐位一致 ----
    reconciliation = {}
    ref_path = RESULTS_DIR / 'fixed_3.json'
    if ref_path.exists():
        ref = json.loads(ref_path.read_text(encoding='utf-8'))
        ref_run = ref['runs'][0]
        reconciliation = {
            'dep_total_matches_fixed_3': (
                dep_total == ref_run['availability_dependency_total']),
            'reads_total_matches_fixed_3': reads_total == ref_run['reads_total'],
            'expected_dep_total': ref_run['availability_dependency_total'],
            'expected_reads_total': ref_run['reads_total'],
        }
        assert reconciliation['dep_total_matches_fixed_3'], (
            f"依赖总数对账失败: {dep_total} != {ref_run['availability_dependency_total']}")
        assert reconciliation['reads_total_matches_fixed_3'], (
            f"reads 对账失败: {reads_total} != {ref_run['reads_total']}")
        print('口径对账通过（与 fixed_3.json 逐位一致）', flush=True)
    else:
        print('警告：缺少 fixed_3.json，跳过口径对账', flush=True)

    # ---- 修复感知精确模型（理论 v2：incarnation 更新 DP） ----
    print('提取逐 chunk 读取序列...', flush=True)
    sequences = chunk_read_sequences(records, CHUNK_TOKENS, MAX_CONTEXT_TOKENS)
    print(f'被读 chunk {len(sequences):,} 个，运行修复感知 DP...', flush=True)
    dp_started = time.time()
    repair_losses = repair_aware_expected_losses(
        sequences, k_max=max(FIXED_K_RANGE), q=Q)
    print(f'DP 耗时 {time.time()-dp_started:.1f}s', flush=True)
    repair_aware = {
        k: 1.0 - repair_losses[k] / dep_total for k in FIXED_K_RANGE}

    # 敏感性档位的修复感知预测（q' = 0.5% / 2%），供报告脚本对照
    repair_aware_by_q = {'0.01': {str(k): repair_aware[k] for k in FIXED_K_RANGE}}
    for fail_per_hour in SENSITIVITY_FAIL_PER_HOUR:
        q2 = fail_per_hour / N_BUCKETS
        losses_q = repair_aware_expected_losses(
            sequences, k_max=max(FIXED_K_RANGE), q=q2)
        repair_aware_by_q[str(q2)] = {
            str(k): 1.0 - losses_q[k] / dep_total for k in FIXED_K_RANGE}
        print(f'q={q2} 的修复感知 DP 完成', flush=True)

    # ---- 请求粒度桶组共享模型（v2） ----
    grouped_hit = request_hit_grouped(
        records, CHUNK_TOKENS, MAX_CONTEXT_TOKENS, q=Q, k_max=max(FIXED_K_RANGE))

    # ---- 暴露分布概要 ----
    quantiles = {str(qq): weighted_quantile(hist, qq)
                 for qq in (0.5, 0.9, 0.99, 0.999, 1.0)}
    h_max = max(hist)
    print('暴露分位数(逻辑小时):', quantiles, flush=True)

    # ---- k=1..10 解析预测与界 ----
    predictions = {}
    h_stars = [quantiles['0.9'], quantiles['0.99'], quantiles['0.999']]
    for k in FIXED_K_RANGE:
        avail = predict_availability(hist, k, Q)
        loss = 1.0 - avail
        upper_bounds = {
            f'h>={h}': quantile_availability_upper(hist, k, h, Q)
            for h in h_stars
        }
        predictions[str(k)] = {
            'availability': avail,
            'loss': loss,
            'availability_repair_aware': repair_aware[k],
            'loss_repair_aware': 1.0 - repair_aware[k],
            # 可用性的矩下界 = 1 - 损失矩上界
            'availability_lower_moment': 1.0 - loss_moment_bound(hist, k, Q),
            # 一族分位上界中最紧者
            'availability_upper_quantile': min(upper_bounds.values()),
            'availability_upper_by_hstar': upper_bounds,
            'request_hit_pred': exposure['request_hit_pred'][k],
        }

    losses = {k: predictions[str(k)]['loss'] for k in FIXED_K_RANGE}
    decay = {f'{k}->{k+1}': (losses[k + 1] / losses[k] if losses[k] > 0 else None)
             for k in range(1, len(FIXED_K_RANGE))}
    marginal_gain = {f'{k}->{k+1}': losses[k] - losses[k + 1]
                     for k in range(1, len(FIXED_K_RANGE))}
    # 理论膝点：预测边际收益首次低于 0.01pp 的 k
    knee = next(
        (k + 1 for k in range(1, len(FIXED_K_RANGE))
         if marginal_gain[f'{k}->{k+1}'] < 1e-4),
        None)

    # ---- C0 关卡：k=2/3 预测 vs 既有实测 ----
    c0 = {}
    for k, name in ((2, 'fixed_2'), (3, 'fixed_3')):
        path = RESULTS_DIR / f'{name}.json'
        if not path.exists():
            continue
        measured = json.loads(path.read_text(encoding='utf-8'))
        measured_loss = 1.0 - measured['summary']['availability_mean']
        pred_loss = predictions[str(k)]['loss']
        repair_loss = predictions[str(k)]['loss_repair_aware']
        c0[name] = {
            'predicted_loss_no_repair': pred_loss,
            'predicted_loss_repair_aware': repair_loss,
            'measured_loss_mean': measured_loss,
            'measured_availability_mean': measured['summary']['availability_mean'],
            'ratio_measured_over_no_repair': (
                measured_loss / pred_loss if pred_loss > 0 else None),
            'ratio_measured_over_repair_aware': (
                measured_loss / repair_loss if repair_loss > 0 else None),
            'rel_dev_repair_aware': (
                (repair_loss - measured_loss) / measured_loss
                if measured_loss > 0 else None),
        }

    payload = {
        'split': 'test',
        'q_per_bucket_per_hour': Q,
        'dep_total': dep_total,
        'reads_total': reads_total,
        'skipped_over_context': exposure['skipped_over_context'],
        'reconciliation': reconciliation,
        'exposure_histogram': {str(h): c for h, c in sorted(hist.items())},
        'exposure_quantiles_hours': quantiles,
        'exposure_max_hour': h_max,
        'repair_aware_by_q': repair_aware_by_q,
        'request_hit_grouped': {str(k): v for k, v in grouped_hit.items()},
        'predictions': predictions,
        'decay_ratio': decay,
        'marginal_gain': marginal_gain,
        'theory_knee_k': knee,
        'c0_checkpoint': c0,
        'elapsed_seconds': time.time() - started,
    }
    out_dir = RESULTS_DIR / 'fixed_k'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'theory.json'
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'结果写入 {out_path}', flush=True)

    print('\nk | 无修复预测 | 修复感知预测 | 矩下界 | 分位上界 | 请求命中预测')
    for k in FIXED_K_RANGE:
        row = predictions[str(k)]
        print(f"{k:2d} | {row['loss']:.3e} | {row['loss_repair_aware']:.3e} | "
              f"{row['availability_lower_moment']:.6f} | "
              f"{min(row['availability_upper_by_hstar'].values()):.6f} | "
              f"{row['request_hit_pred']:.6f}", flush=True)
    print('\nC0 关卡（预测损失 vs 实测损失）:')
    for name, row in c0.items():
        print(f"  {name}: 无修复 {row['predicted_loss_no_repair']:.5e} / "
              f"修复感知 {row['predicted_loss_repair_aware']:.5e} vs 实测 "
              f"{row['measured_loss_mean']:.5e} "
              f"(实测/修复感知={row['ratio_measured_over_repair_aware']:.3f})",
              flush=True)
    print('\n衰减比 ρ_k:', {kk: (f'{v:.3f}' if v is not None else None)
                          for kk, v in decay.items()}, flush=True)
    print(f'理论膝点 k={knee}', flush=True)


if __name__ == '__main__':
    main()
