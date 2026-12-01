#!/usr/bin/env python
"""预测器训练与阈值选择入口（conda env: infer）。

用法:
  python scripts/train_predictor.py --strategy lightgbm
  python scripts/train_predictor.py --strategy mlp
  python scripts/train_predictor.py --strategy lpc
  python scripts/train_predictor.py --strategy wa

流程（与实验方案一致）:
1. 加载 train / validation / test 三个 split；
2. train 尾部 5% 切作 calibration（用于 Platt 校准）；
3. 在 train(fit) 上训练预测器；
4. 在 validation 上网格搜索阈值 (a,b)；
5. 导出 test split 每轮的概率表与阈值到
   results/predictors/{strategy}.json，供 run_strategy.py 回放使用。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import config
from src.common.config import (
    BUCKET_CAPACITY_BYTES,
    CALIBRATION_FRACTION,
    CHUNK_TOKENS,
    FAILURE_SEEDS,
    FAIL_BUCKETS_PER_HOUR,
    FIXED_REPLICAS,
    MAX_CONTEXT_TOKENS,
    N_BUCKETS,
    RESULTS_DIR,
    SLA_TARGET,
    THRESHOLD_GRID,
)
from src.experiments.chunks import chunk_bytes
from src.experiments.loss_calibration import calibrate_loss_rates
from src.predictors.features import build_feature_matrix, build_labels
from src.predictors.models import train_lightgbm, train_mlp
from src.predictors.pipeline import build_artifact, split_calibration
from src.predictors.policy import PrecomputedProbabilityPolicy
from src.predictors.thresholds import select_thresholds
from src.predictors.wa import WAPredictor
from src.storage.replica_policy import FixedReplicaPolicy
from src.trace.loader import load_split

# 训练与推理所需列：表格特征只要元数据；LPC 需要额外读取正文文本。
BASE_COLUMNS = (
    'turn_identifier', 'session_root', 'request_time', 'turn_index',
    'prefix_tokens', 'prompt_tokens', 'output_length',
)
LPC_COLUMNS = BASE_COLUMNS + ('user_content',)


def build_policy(strategy: str):
    """根据策略名构造副本策略对象。

    - fixed_2 / fixed_3：固定副本基线；
    - 预测器策略：读取 results/predictors/{strategy}.json 中的
      概率表与 validation 选出的阈值 (a,b)。
    """
    if strategy in FIXED_REPLICAS:
        return FixedReplicaPolicy(FIXED_REPLICAS[strategy])

    artifact_path = Path(config.RESULTS_DIR) / 'predictors' / f'{strategy}.json'
    if not artifact_path.exists():
        raise FileNotFoundError(
            f'策略 {strategy} 缺少预测器 artifact: {artifact_path}；请先运行 '
            'scripts/train_predictor.py'
        )
    artifact = json.loads(artifact_path.read_text(encoding='utf-8'))
    return PrecomputedProbabilityPolicy(
        artifact['probabilities'], artifact['a'], artifact['b'])


def _fit_table_predictor(kind: str, train_records, fit_count: int):
    """训练 lightgbm / mlp 表格预测器。

    特征与标签都在完整 train split 上一次性构建，再按时间尾部切出
    calibration：既避免 fit/calibration 边界处“下一轮”标签丢失，
    也避免对同一份记录重复构建特征矩阵。
    """
    x_train = build_feature_matrix(train_records)
    y_train = build_labels(train_records)
    x_fit, x_cal = x_train[:fit_count], x_train[fit_count:]
    y_fit, y_cal = y_train[:fit_count], y_train[fit_count:]
    if kind == 'lightgbm':
        return train_lightgbm(x_fit, y_fit, x_cal, y_cal)
    if kind == 'mlp':
        return train_mlp(x_fit, y_fit, x_cal, y_cal, device='cuda:0', epochs=50)
    raise ValueError(f'未知表格预测器: {kind}')


def _probabilities_by_turn(records, probabilities) -> dict:
    """把概率数组映射为 {turn_identifier: probability}。"""
    return {
        int(record['turn_identifier']): float(probability)
        for record, probability in zip(records, probabilities)
    }


def _load_or_calibrate_loss_rates(validation_records: list[dict]) -> dict:
    """加载（或计算并缓存）validation 基线回放的副本级丢失率。

    结果缓存到 results/loss_calibration_validation.json：与策略无关，
    四个预测器训练共享同一份校准；删除该文件可强制重算。
    """
    cache_path = Path(config.RESULTS_DIR) / 'loss_calibration_validation.json'
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding='utf-8'))
        return {int(k): float(v)
                for k, v in cached['loss_by_replicas'].items()}
    print('校准副本级丢失率（validation 基线回放 fixed_1/2/3 × 3 种子）...',
          flush=True)
    started = time.time()
    calibration = calibrate_loss_rates(
        validation_records,
        FAILURE_SEEDS,
        n_buckets=N_BUCKETS,
        bucket_capacity_bytes=BUCKET_CAPACITY_BYTES,
        chunk_tokens=CHUNK_TOKENS,
        chunk_byte_size=chunk_bytes(CHUNK_TOKENS),
        failure_per_hour=FAIL_BUCKETS_PER_HOUR,
        max_context_tokens=MAX_CONTEXT_TOKENS,
    )
    payload = {
        'split': 'validation',
        'seeds': list(FAILURE_SEEDS),
        'loss_by_replicas': calibration['loss_by_replicas'],
        'availability_by_replicas': calibration['availability_by_replicas'],
        'elapsed_seconds': time.time() - started,
    }
    cache_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'校准完成: {payload["loss_by_replicas"]} '
          f'耗时 {payload["elapsed_seconds"]:.1f}s', flush=True)
    return calibration['loss_by_replicas']


def train_strategy(strategy: str) -> dict:
    """训练指定策略并返回导出的 artifact。"""
    columns = LPC_COLUMNS if strategy == 'lpc' else BASE_COLUMNS
    print('加载 split 数据...', flush=True)
    train = load_split('train', columns=columns)
    validation = load_split('validation', columns=columns)
    test = load_split('test', columns=columns)
    print(f'train={len(train):,} validation={len(validation):,} test={len(test):,}', flush=True)

    fit_records, calibration_records = split_calibration(train, CALIBRATION_FRACTION)
    fit_count = len(fit_records)
    print(f'fit={len(fit_records):,} calibration={len(calibration_records):,}', flush=True)

    started = time.time()
    if strategy in ('lightgbm', 'mlp'):
        predictor = _fit_table_predictor(strategy, train, fit_count)
        val_probabilities = predictor.predict_proba(build_feature_matrix(validation))
        test_probabilities = predictor.predict_proba(build_feature_matrix(test))
    elif strategy == 'wa':
        predictor = WAPredictor().fit(fit_records)
        val_probabilities = predictor.predict_proba(validation)
        test_probabilities = predictor.predict_proba(test)
    elif strategy == 'lpc':
        from src.predictors.lpc import fit_lpc
        predictor = fit_lpc(fit_records, calibration_records)
        val_probabilities = predictor.predict_proba(validation)
        test_probabilities = predictor.predict_proba(test)
    else:
        raise ValueError(f'未知策略: {strategy}')
    training_seconds = time.time() - started
    print(f'训练/推理完成，耗时 {training_seconds:.1f}s', flush=True)

    # validation 阈值选择：真实标签 + 预测概率 + 基线回放校准的丢失率
    val_labels = build_labels(validation)
    cases = [
        {'probability': float(probability), 'expected': int(label)}
        for probability, label in zip(val_probabilities, val_labels)
    ]
    loss_rates = _load_or_calibrate_loss_rates(validation)
    thresholds = select_thresholds(cases, grid=THRESHOLD_GRID,
                                   sla_target=SLA_TARGET,
                                   loss_by_replicas=loss_rates)
    if thresholds is None:
        # 无可行候选（缺正/负样本）：退化为固定 3 副本
        thresholds = {'a': 0.0, 'b': 0.0, 'score': None,
                      'fallback': 'no_valid_threshold_candidate; fixed_3'}
    feasible = thresholds.get('sla_feasible', '-')
    estimate = thresholds.get('availability_estimate')
    print(f'选中阈值: a={thresholds["a"]}, b={thresholds["b"]} '
          f'期望可用性={estimate:.6f} 满足SLA={feasible}'
          if estimate is not None else
          f'选中阈值: a={thresholds["a"]}, b={thresholds["b"]}', flush=True)

    artifact = build_artifact(
        strategy=strategy,
        probabilities=_probabilities_by_turn(test, test_probabilities),
        thresholds=thresholds,
        train_records=len(fit_records),
        calibration_records=len(calibration_records),
        validation_records=len(validation),
        test_records=len(test),
        extra={
            'training_seconds': training_seconds,
            'failure_reason': getattr(predictor, 'failure_reason', ''),
            'threshold_selection': thresholds,
        },
    )
    output_dir = Path(config.RESULTS_DIR) / 'predictors'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f'{strategy}.json'
    output_path.write_text(
        json.dumps(artifact, ensure_ascii=False), encoding='utf-8')
    print(f'artifact 已写入 {output_path}', flush=True)
    return artifact


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description='训练预测器并选择阈值')
    parser.add_argument('--strategy', required=True,
                        choices=('lightgbm', 'mlp', 'lpc', 'wa'))
    args = parser.parse_args(argv)
    train_strategy(args.strategy)


if __name__ == '__main__':
    main()
