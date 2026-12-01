#!/usr/bin/env python
"""预测器诊断脚本（只读，不修改任何实验结果）。

回答三类问题：
1. 预测次数与质量：每个预测器在 test split 上输出了多少条概率，
   与真实标签（未来 1 小时内同会话是否有下一轮）对比的
   准确率/AUC/logloss/Brier；
2. 副本分档分布：按 validation 选出的阈值 (a,b)，test 轮次落入
   3/2/1 副本档各多少（查不到概率的轮次按策略回退 3 副本）；
3. 存储节省验证：按回放写入侧口径（每轮新完成 chunk 数 × 该轮副本数，
   超上下文会话跳过，不含修复写入）独立重算 replica_writes，
   与 results/{strategy}.json 中仿真实测值逐策略对比。

用法:
  python scripts/diagnose_predictors.py          # 打印表格并写 results/predictor_diagnostics.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import (
    CHUNK_TOKENS,
    FIXED_REPLICAS,
    MAX_CONTEXT_TOKENS,
    RESULTS_DIR,
    STRATEGIES,
)
from src.experiments.chunks import completed_chunks_between
from src.predictors.features import build_labels
from src.predictors.policy import PrecomputedProbabilityPolicy
from src.trace.loader import REPLAY_COLUMNS, load_split

PREDICTOR_STRATEGIES = ('lightgbm', 'mlp', 'lpc', 'wa')


def _classification_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    """计算二分类质量指标（accuracy@0.5 / AUC / logloss / Brier）。"""
    from sklearn.metrics import (
        accuracy_score,
        brier_score_loss,
        log_loss,
        roc_auc_score,
    )
    predicted = (probabilities >= 0.5).astype(np.uint8)
    return {
        'accuracy_at_0.5': float(accuracy_score(labels, predicted)),
        'auc': float(roc_auc_score(labels, probabilities)),
        'logloss': float(log_loss(labels, np.clip(probabilities, 1e-7, 1 - 1e-7))),
        'brier': float(brier_score_loss(labels, probabilities)),
        'positive_rate_label': float(labels.mean()),
        'positive_rate_predicted': float(predicted.mean()),
        'probability_mean': float(probabilities.mean()),
    }


def _expected_replica_writes(records: list[dict], policy) -> int:
    """按回放写入侧口径独立重算 replica_writes（不含修复写入）。

    与 ReplayExperiment 的写入路径保持一致：逐轮计算新完成 chunk，
    每个 chunk 调用一次 replica_count（同一轮内结果相同），
    超上下文会话从超限轮起跳过。故障不影响写入侧，故 3 种子相同。
    """
    session_end: dict[int, int] = {}
    excluded: set[int] = set()
    total = 0
    for record in records:
        root = int(record['session_root'])
        if root in excluded:
            continue
        prompt = int(record['prompt_tokens'])
        output = int(record['output_length'])
        if prompt + output > MAX_CONTEXT_TOKENS:
            excluded.add(root)
            continue
        previous_end = session_end.get(root, 0)
        completed = completed_chunks_between(previous_end, prompt + output, CHUNK_TOKENS)
        if completed:
            replicas = policy.replica_count(
                {'turn_identifier': record.get('turn_identifier'),
                 'session_root': root,
                 'turn_index': record.get('turn_index')})
            total += len(completed) * replicas
        session_end[root] = prompt + output
    return total


def _replica_band_counts(records: list[dict], policy) -> dict:
    """统计 test 轮次落入 3/2/1 副本档的数量（含超上下文跳过的轮次）。

    分母为全部 test 记录；策略对每条记录都会做一次副本决策，
    与被跳过的 1 条超上下文请求的差异在输出中单独体现。
    """
    bands = Counter()
    for record in records:
        replicas = policy.replica_count(
            {'turn_identifier': record.get('turn_identifier'),
             'session_root': int(record['session_root']),
             'turn_index': record.get('turn_index')})
        bands[replicas] += 1
    return {str(k): bands.get(k, 0) for k in (3, 2, 1)}


def diagnose() -> dict:
    """执行诊断并返回结果字典。"""
    print('加载 test split ...', flush=True)
    records = load_split('test', columns=REPLAY_COLUMNS)
    labels = build_labels(records)
    print(f'test 记录数={len(records):,}，正例率={labels.mean():.4f}', flush=True)

    diagnostics: dict = {
        'test_records': len(records),
        'label_positive_rate': float(labels.mean()),
        'strategies': {},
    }

    for strategy in PREDICTOR_STRATEGIES:
        artifact_path = RESULTS_DIR / 'predictors' / f'{strategy}.json'
        artifact = json.loads(artifact_path.read_text(encoding='utf-8'))
        probabilities = artifact['probabilities']
        policy = PrecomputedProbabilityPolicy(
            probabilities, artifact['a'], artifact['b'])

        # 概率与标签按 turn_identifier 对齐
        aligned_p = np.empty(len(records), dtype=np.float64)
        missing = 0
        for index, record in enumerate(records):
            value = probabilities.get(str(int(record['turn_identifier'])))
            if value is None:
                missing += 1
                aligned_p[index] = np.nan
            else:
                aligned_p[index] = float(value)
        known = ~np.isnan(aligned_p)

        entry: dict = {
            'a': artifact['a'],
            'b': artifact['b'],
            'predictions_total': len(probabilities),
            'test_coverage': float(known.mean()),
            'missing_predictions': int(missing),
            'replica_bands': _replica_band_counts(records, policy),
            'expected_replica_writes': _expected_replica_writes(records, policy),
        }
        if known.any():
            entry['metrics'] = _classification_metrics(
                labels[known], aligned_p[known])
        # 输出值分布 Top5：验证是否存在饱和常数输出
        top_values = Counter(
            round(float(v), 12) for v in probabilities.values()).most_common(5)
        entry['top_probability_values'] = [
            {'value': value, 'count': count} for value, count in top_values]
        entry['distinct_probability_values'] = len(
            set(probabilities.values()))

        diagnostics['strategies'][strategy] = entry

    # 固定副本基线的 replica_writes 验证
    from src.storage.replica_policy import FixedReplicaPolicy
    for strategy, replicas in FIXED_REPLICAS.items():
        diagnostics['strategies'][strategy] = {
            'expected_replica_writes': _expected_replica_writes(
                records, FixedReplicaPolicy(replicas)),
        }

    # 与仿真实测值对比
    print('对比仿真实测 replica_writes ...', flush=True)
    for strategy in STRATEGIES:
        result_path = RESULTS_DIR / f'{strategy}.json'
        if not result_path.exists():
            continue
        payload = json.loads(result_path.read_text(encoding='utf-8'))
        actual = payload['summary'].get('replica_writes_mean')
        expected = diagnostics['strategies'].get(strategy, {}).get(
            'expected_replica_writes')
        if actual is None or expected is None:
            continue
        diagnostics['strategies'][strategy]['simulated_replica_writes_mean'] = actual
        diagnostics['strategies'][strategy]['replica_writes_match'] = (
            abs(actual - expected) < 1e-6)

    return diagnostics


def main() -> None:
    diagnostics = diagnose()
    output_path = RESULTS_DIR / 'predictor_diagnostics.json'
    output_path.write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding='utf-8')

    print('\n===== 预测器诊断 =====')
    header = ('策略', '预测次数', '覆盖率', 'acc@0.5', 'AUC',
              'logloss', '3副本', '2副本', '1副本', '期望写入', '实测写入', '一致')
    print('%-9s %10s %7s %8s %7s %8s %9s %9s %8s %12s %12s %5s' % header)
    for strategy in STRATEGIES:
        entry = diagnostics['strategies'].get(strategy, {})
        bands = entry.get('replica_bands', {})
        metrics = entry.get('metrics', {})
        actual = entry.get('simulated_replica_writes_mean')
        print('%-9s %10s %6s %8s %7s %8s %9s %9s %8s %12s %12s %5s' % (
            strategy,
            f"{entry.get('predictions_total', 0):,}",
            f"{entry.get('test_coverage', 0) * 100:.1f}%" if 'test_coverage' in entry else '-',
            f"{metrics.get('accuracy_at_0.5', 0):.4f}" if metrics else '-',
            f"{metrics.get('auc', 0):.4f}" if metrics else '-',
            f"{metrics.get('logloss', 0):.4f}" if metrics else '-',
            f"{int(bands.get('3', 0)):,}" if bands else '-',
            f"{int(bands.get('2', 0)):,}" if bands else '-',
            f"{int(bands.get('1', 0)):,}" if bands else '-',
            f"{entry.get('expected_replica_writes', 0):,}",
            f"{actual:,.0f}" if actual is not None else '-',
            'OK' if entry.get('replica_writes_match') else (
                'MISMATCH' if 'replica_writes_match' in entry else '-'),
        ))
    print(f'\n诊断结果已写入 {output_path}')


if __name__ == '__main__':
    main()
