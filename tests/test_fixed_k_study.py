"""固定副本数-可用性研究（v3）的单元测试。

覆盖：
1. FixedReplicaPolicy 副本数上限扩展至 1~10；
2. BucketCluster 随机放置消融模式（确定性、互异、容量约束）；
3. ReplayExperiment 的无修复消融开关（repair_on_miss=False）；
4. v3 可用性口径修正：从未写入的跨界 chunk 不进可用性分母、不触发重建；
5. src/experiments/exposure.py 暴露分布与解析模型的小样本手工对账。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiments.exposure import (
    dependency_exposures,
    loss_moment_bound,
    predict_availability,
    quantile_availability_upper,
    weighted_quantile,
)
from src.experiments.replay import ReplayExperiment
from src.storage.cluster import BucketCluster
from src.storage.replica_policy import FixedReplicaPolicy


# ----------------------------------------------------------------------
# 1. 固定副本数上限
# ----------------------------------------------------------------------

def test_fixed_policy_allows_up_to_10():
    for k in (1, 2, 3, 9, 10):
        assert FixedReplicaPolicy(k).replica_count(context={}) == k


def test_fixed_policy_rejects_out_of_range():
    for bad in (0, 11, -1):
        try:
            FixedReplicaPolicy(bad)
            raise AssertionError(f'应拒绝副本数 {bad}')
        except ValueError:
            pass


# ----------------------------------------------------------------------
# 2. 随机放置消融模式
# ----------------------------------------------------------------------

def test_random_placement_is_deterministic_and_distinct():
    cluster_a = BucketCluster(200, 10**9, placement='random', placement_seed=42)
    cluster_b = BucketCluster(200, 10**9, placement='random', placement_seed=42)
    decision_a = cluster_a.place_chunk('c1', 1000, 5)
    decision_b = cluster_b.place_chunk('c1', 1000, 5)
    assert decision_a.success and decision_b.success
    assert decision_a.buckets == decision_b.buckets
    assert len(set(decision_a.buckets)) == 5  # 互不相同


def test_random_placement_differs_across_seeds():
    cluster_a = BucketCluster(200, 10**9, placement='random', placement_seed=1)
    cluster_b = BucketCluster(200, 10**9, placement='random', placement_seed=2)
    buckets_a = [cluster_a.place_chunk(f'c{i}', 1000, 3).buckets for i in range(20)]
    buckets_b = [cluster_b.place_chunk(f'c{i}', 1000, 3).buckets for i in range(20)]
    assert buckets_a != buckets_b


def test_random_placement_respects_capacity():
    # 2 桶各 100B，chunk 60B -> 每桶至多 1 个；放 3 个 chunk 后第 4 个失败
    cluster = BucketCluster(2, 100, placement='random', placement_seed=42)
    assert cluster.place_chunk('c1', 60, 1).success
    assert cluster.place_chunk('c2', 60, 1).success
    decision = cluster.place_chunk('c3', 60, 1)
    assert not decision.success


def test_greedy_placement_is_default():
    cluster = BucketCluster(4, 100)
    assert cluster.placement == 'greedy'
    decision = cluster.place_chunk('c1', 60, 2)
    assert decision.success
    assert decision.buckets == [0, 1]  # 贪心：同容量时桶号升序取前 k 个


# ----------------------------------------------------------------------
# 3. 无修复消融开关
# ----------------------------------------------------------------------

def _rec(tid, root, time, turn, prefix, prompt, output):
    return {
        'turn_identifier': tid,
        'session_root': root,
        'request_time': time,
        'turn_index': turn,
        'prefix_tokens': prefix,
        'prompt_tokens': prompt,
        'output_length': output,
    }


def _run(records, policy, **overrides):
    params = dict(
        n_buckets=4,
        bucket_capacity_bytes=100,
        chunk_tokens=4,
        chunk_byte_size=10,
        failure_per_hour=0,
        failure_seed=42,
        max_context_tokens=1000,
        prefill_tokens_per_second=100.0,
        load_seconds_per_chunk=0.01,
    )
    params.update(overrides)
    return ReplayExperiment(records, policy, **params).run()


def test_no_repair_mode_keeps_chunk_lost():
    """无修复消融：丢失的 chunk 不重建，后续读取持续计损。"""
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5),
        _rec(2, 101, '2023-04-01T01:00:00+00:00', 2, 8, 10, 4),
        _rec(3, 101, '2023-04-01T02:00:00+00:00', 3, 12, 14, 2),
    ]
    result = _run(
        records, FixedReplicaPolicy(1),
        failure_per_hour=4, repair_on_miss=False,
    )
    # 每小时清全部 4 桶：轮2 读 chunk0/1 丢失（计损不重建）；
    # 轮2 写入的 chunk2 在小时 2 故障中再次丢失，轮3 依赖 chunk0/1/2 全丢
    assert result['repaired_chunks'] == 0
    assert result['repair_replica_writes'] == 0
    assert result['reads_total'] == 2
    assert result['full_prefix_hits'] == 0
    assert result['availability_dependency_total'] == 2 + 3
    assert result['availability_dependency_ok'] == 0
    assert result['availability'] == 0.0
    # 写入照常：轮1 chunk0/1，轮2 chunk2（end=14 -> range(2,3)），轮3 chunk3
    assert result['new_chunks_stored'] == 4


def test_repair_mode_default_unchanged():
    """默认（有修复）行为：丢失后按原副本数重建。"""
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5),
        _rec(2, 101, '2023-04-01T01:00:00+00:00', 2, 8, 10, 4),
    ]
    result = _run(records, FixedReplicaPolicy(1), failure_per_hour=4)
    assert result['repaired_chunks'] == 2
    assert result['availability'] == 0.0


# ----------------------------------------------------------------------
# 4. v3 口径修正：跨界未写入 chunk 不进可用性分母
# ----------------------------------------------------------------------

def test_boundary_unwritten_chunk_excluded_from_availability():
    """prefix 末尾跨界 chunk（上一轮 EOS 才补全、尚未写入）：
    - 计入命中率分母（真实缓存未命中，本轮 hits=0）；
    - 不进可用性分母、不触发重建；
    - 本轮写入阶段正常完成后，后续轮次才把它计入可用性。
    """
    # chunk_tokens=4。轮1: end=8，写入 chunk0/1。
    # 轮2: prefix=12（跨界：chunk2 未写入），end=16，写入 chunk2/3。
    # 轮3: prefix=16，依赖 chunk0..3（全部已写入）。
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5),
        _rec(2, 101, '2023-04-01T00:01:00+00:00', 2, 12, 14, 2),
        _rec(3, 101, '2023-04-01T00:02:00+00:00', 3, 16, 18, 2),
    ]
    result = _run(records, FixedReplicaPolicy(1))
    assert result['reads_total'] == 2
    assert result['full_prefix_hits'] == 1       # 轮2 未命中，轮3 命中
    assert result['boundary_unwritten_deps'] == 1
    assert result['repaired_chunks'] == 0        # 无幻影重建
    # 可用性分母：轮2 只计 chunk0/1（2 条），轮3 计 4 条，共 6 条全 ok
    assert result['availability_dependency_total'] == 6
    assert result['availability_dependency_ok'] == 6
    assert result['availability'] == 1.0


# ----------------------------------------------------------------------
# 5. 暴露分布与解析模型（小样本手工对账）
# ----------------------------------------------------------------------

def test_dependency_exposures_hand_computed():
    """三轮会话的暴露直方图手工对账（chunk_tokens=4）。

    轮1 (h0): end=8  -> 写 chunk0/1 @h0
    轮2 (h1): prefix=12（跨界 chunk2）-> 已写入依赖 chunk0/1，暴露 1h ×2；
              end=16 -> 写 chunk2/3 @h1
    轮3 (h3): prefix=16 -> 依赖 chunk0/1（暴露 3h）与 chunk2/3（暴露 2h）
    """
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5),
        _rec(2, 101, '2023-04-01T01:01:00+00:00', 2, 12, 14, 2),
        _rec(3, 101, '2023-04-01T03:02:00+00:00', 3, 16, 18, 2),
    ]
    result = dependency_exposures(records, chunk_tokens=4, max_context_tokens=1000)
    assert result['reads_total'] == 2
    assert result['dep_total'] == 6
    assert result['boundary_unwritten'] == 1
    assert dict(result['histogram']) == {1: 2, 2: 2, 3: 2}
    # 轮2 含跨界 chunk -> 必然未命中（预测命中=0）；轮3 独立模型命中：
    q = 0.01
    x2 = 1 - (1 - q) ** 2
    x3 = 1 - (1 - q) ** 3
    hit1 = (1 - x3) ** 2 * (1 - x2) ** 2
    assert abs(result['request_hit_pred'][1] - (0.0 + hit1) / 2) < 1e-12
    # k=2：轮3 命中 = (1-x3^2)^2 (1-x2^2)^2
    hit2 = (1 - x3 ** 2) ** 2 * (1 - x2 ** 2) ** 2
    assert abs(result['request_hit_pred'][2] - hit2 / 2) < 1e-12


def test_predict_availability_matches_brute_force():
    q = 0.01
    hist = {1: 2, 2: 2, 3: 2}
    for k in (1, 2, 3, 10):
        expected = 1 - sum(
            2 * (1 - (1 - q) ** h) ** k for h in (1, 2, 3)) / 6
        assert abs(predict_availability(hist, k, q) - expected) < 1e-15


def test_availability_monotone_in_k():
    hist = {1: 10, 5: 5, 20: 1}
    values = [predict_availability(hist, k) for k in range(1, 11)]
    assert all(b >= a for a, b in zip(values, values[1:]))


def test_moment_and_quantile_bounds_sandwich_exact():
    q = 0.01
    hist = {1: 100, 2: 50, 5: 10, 30: 2}
    for k in (1, 2, 3):
        exact = predict_availability(hist, k, q)
        lower = 1 - loss_moment_bound(hist, k, q)
        upper = quantile_availability_upper(hist, k, 2, q)
        assert lower <= exact + 1e-12, f'k={k}: 矩下界 {lower} > 精确值 {exact}'
        assert exact <= upper + 1e-12, f'k={k}: 精确值 {exact} > 分位上界 {upper}'


def test_weighted_quantile():
    # CDF(0)=0.5, CDF(1)=0.8, CDF(5)=1.0；取满足 CDF(h)>=q 的最小 h
    hist = {0: 50, 1: 30, 5: 20}
    assert weighted_quantile(hist, 0.5) == 0
    assert weighted_quantile(hist, 0.51) == 1
    assert weighted_quantile(hist, 0.8) == 1
    assert weighted_quantile(hist, 0.81) == 5
    assert weighted_quantile(hist, 1.0) == 5


# ----------------------------------------------------------------------
# 6. 修复感知精确模型（incarnation 更新 DP）
# ----------------------------------------------------------------------

def test_repair_aware_dp_k1_is_memoryless():
    """k=1 时存活函数 S(a)=(1-q)^a 无记忆，条件丢失概率只取决于
    距上次读取的间隔：读于 [1,2,3]（间隔全为 1）总期望丢失 = 3·x(1)。"""
    from src.experiments.exposure import repair_aware_expected_losses
    losses = repair_aware_expected_losses({(1, 0): [0, [1, 2, 3]]}, k_max=1, q=0.01)
    assert abs(losses[1] - 3 * 0.01) < 1e-15
    # 间隔 4 的读取：p = x(1) + x(4)
    losses = repair_aware_expected_losses({(1, 0): [0, [1, 5]]}, k_max=1, q=0.01)
    x = lambda h: 1 - 0.99 ** h
    assert abs(losses[1] - (x(1) + x(4))) < 1e-15


def test_repair_aware_dp_matches_monte_carlo():
    """DP 与建模过程的蒙特卡洛一致（确定性种子，容差按 MC 噪声设定）。"""
    import numpy as np
    from src.experiments.exposure import repair_aware_expected_losses

    rng = np.random.default_rng(7)

    def mc(write_hour, read_hours, k, q, n_trials):
        total = 0.0
        for _ in range(n_trials):
            deaths = rng.geometric(q, size=k) + write_hour
            count = 0
            for r in read_hours:
                if np.all(deaths <= r):
                    count += 1
                    deaths = rng.geometric(q, size=k) + r
            total += count
        return total / n_trials

    read_hours = [1, 5, 10, 20]
    for k in (1, 2, 3):
        dp = repair_aware_expected_losses(
            {(1, 0): [0, read_hours]}, k_max=k, q=0.01)[k]
        mc_value = mc(0, read_hours, k, 0.01, 5000)
        assert abs(dp - mc_value) <= max(0.15 * dp, 3 * (dp / 5000) ** 0.5), \
            f'k={k}: DP={dp} MC={mc_value}'
    # k 越大期望损失越小
    losses = repair_aware_expected_losses({(1, 0): [0, [1, 2, 3]]}, k_max=3, q=0.01)
    assert losses[3] < losses[2] < losses[1]



def test_repair_aware_zero_exposure_reads_are_free():
    """同一逻辑小时内的读取（暴露 0）不产生任何丢失。"""
    from src.experiments.exposure import repair_aware_expected_losses
    seqs = {(1, 0): [0, [0, 0, 0]]}
    losses = repair_aware_expected_losses(seqs, k_max=5, q=0.01)
    assert all(loss == 0.0 for loss in losses)


def test_repair_aware_leq_no_repair_model():
    """修复模型的期望损失必然不超过无修复模型（读时重建只会减少后续暴露）。"""
    from src.experiments.exposure import repair_aware_expected_losses
    seqs = {(1, 0): [0, [1, 5, 10, 20]]}
    losses = repair_aware_expected_losses(seqs, k_max=3, q=0.01)
    x = lambda h: 1 - 0.99 ** h
    for k in (1, 2, 3):
        no_repair = sum(x(h) ** k for h in (1, 5, 10, 20))
        assert losses[k] <= no_repair + 1e-15


def test_request_hit_grouped_shares_bucket_set_event():
    """桶组共享模型：同一写入小时完成的 chunk 共享一次存活判定。

    轮1(h0) 写 chunk0/1；轮2(h1) prefix=12 含跨界 chunk2 -> 必然未命中；
    轮3(h3) 依赖 chunk0..3，分两组（h0 组、h1 组）：
    hit_pred(k) = (1-x(3)^k)(1-x(2)^k) / 2（轮2 贡献 0）。
    """
    from src.experiments.exposure import request_hit_grouped
    recs = [
        {'turn_identifier': 1, 'session_root': 101,
         'request_time': '2023-04-01T00:00:00+00:00', 'turn_index': 1,
         'prefix_tokens': 1, 'prompt_tokens': 3, 'output_length': 5},
        {'turn_identifier': 2, 'session_root': 101,
         'request_time': '2023-04-01T01:01:00+00:00', 'turn_index': 2,
         'prefix_tokens': 12, 'prompt_tokens': 14, 'output_length': 2},
        {'turn_identifier': 3, 'session_root': 101,
         'request_time': '2023-04-01T03:02:00+00:00', 'turn_index': 3,
         'prefix_tokens': 16, 'prompt_tokens': 18, 'output_length': 2},
    ]
    pred = request_hit_grouped(recs, chunk_tokens=4, max_context_tokens=1000, q=0.01)
    x = lambda h: 1 - 0.99 ** h
    assert abs(pred[1] - (1 - x(3)) * (1 - x(2)) / 2) < 1e-12
    assert abs(pred[2] - (1 - x(3) ** 2) * (1 - x(2) ** 2) / 2) < 1e-12


# ----------------------------------------------------------------------
# 6. TTFT 逐请求采样与分位数统计
# ----------------------------------------------------------------------

from src.experiments.ttft import DEFAULT_QUANTILES, percentile_stats, summarize_ttft_runs


def test_percentile_stats_hand_computed():
    """1..100 的线性插值分位数手工对账（与 numpy 默认 method 一致）。"""
    stats = percentile_stats(list(range(1, 101)))
    assert stats['n'] == 100
    assert abs(stats['mean_seconds'] - 50.5) < 1e-12
    assert abs(stats['p50_seconds'] - 50.5) < 1e-9    # (100-1)*0.50=49.5 -> 50.5
    assert abs(stats['p80_seconds'] - 80.2) < 1e-9    # (100-1)*0.80=79.2 -> 80.2
    assert abs(stats['p90_seconds'] - 90.1) < 1e-9
    assert abs(stats['p95_seconds'] - 95.05) < 1e-9
    assert abs(stats['p99_seconds'] - 99.01) < 1e-9


def test_percentile_stats_default_quantiles_cover_required_set():
    """默认分位点集合 = 研究要求的 P50/P80/P90/P95/P99。"""
    assert DEFAULT_QUANTILES == (50, 80, 90, 95, 99)
    stats = percentile_stats([0.1, 0.2, 0.3])
    for q in (50, 80, 90, 95, 99):
        assert f'p{q}_seconds' in stats


def test_percentile_stats_rejects_empty():
    try:
        percentile_stats([])
        raise AssertionError('空样本应抛 ValueError')
    except ValueError:
        pass


def test_ttft_sampling_off_by_default():
    """默认不采样：结果不带逐请求样本键（其他实验零开销）。"""
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5),
        _rec(2, 101, '2023-04-01T00:01:00+00:00', 2, 8, 10, 4),
    ]
    result = _run(records, FixedReplicaPolicy(1))
    assert 'ttft_samples' not in result
    assert 'cold_ttft_samples' not in result
    assert 'hot_ttft_samples' not in result


def test_ttft_sampling_hand_computed():
    """逐请求 TTFT 样本手工对账（prefill=100 tok/s、load=0.01s/chunk、
    intercept 默认 0）：

    轮1（冷）：prefix=1 无完整 chunk 依赖，computed=3 -> 3/100 = 0.03；
    轮2（热）：prefix=12 依赖 chunk0/1/2，chunk2 跨界未写入 -> 未命中，
               computed=14 -> 0.14；
    轮3（热）：prefix=16 依赖 chunk0..3 全部命中，loaded=16、4 chunks，
               computed=2 -> 2/100 + 4*0.01 = 0.06。
    """
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5),
        _rec(2, 101, '2023-04-01T00:01:00+00:00', 2, 12, 14, 2),
        _rec(3, 101, '2023-04-01T00:02:00+00:00', 3, 16, 18, 2),
    ]
    result = _run(records, FixedReplicaPolicy(1), collect_ttft_samples=True)
    samples = list(result['ttft_samples'])
    assert len(samples) == result['processed_requests'] == 3
    assert abs(samples[0] - 0.03) < 1e-12
    assert abs(samples[1] - 0.14) < 1e-12
    assert abs(samples[2] - 0.06) < 1e-12
    assert list(result['cold_ttft_samples']) == [samples[0]]
    assert list(result['hot_ttft_samples']) == samples[1:]
    # 样本均值与标量口径一致
    assert abs(sum(samples) / 3 - result['ttft_mean_seconds']) < 1e-15
    assert abs(samples[0] - result['cold_ttft_mean_seconds']) < 1e-15
    assert abs(sum(samples[1:]) / 2 - result['hot_ttft_mean_seconds']) < 1e-15


def test_ttft_sampling_preserves_scalar_metrics():
    """采样开关不改变仿真语义：开/关的标量指标完全一致。"""
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5),
        _rec(2, 101, '2023-04-01T01:00:00+00:00', 2, 8, 10, 4),
        _rec(3, 101, '2023-04-01T02:00:00+00:00', 3, 12, 14, 2),
    ]
    on = _run(records, FixedReplicaPolicy(2), failure_per_hour=4,
              collect_ttft_samples=True)
    off = _run(records, FixedReplicaPolicy(2), failure_per_hour=4)
    sample_keys = {'ttft_samples', 'cold_ttft_samples', 'hot_ttft_samples'}
    assert sample_keys <= set(on) and not (sample_keys & set(off))
    for key, value in off.items():
        assert on[key] == value, key


def test_summarize_ttft_runs_pools_samples():
    """池化聚合：分位数在合并样本上计算；冷/热与种子 min/max 正确。"""
    runs = [
        {'ttft_samples': [1.0, 2.0, 3.0],
         'cold_ttft_samples': [1.0], 'hot_ttft_samples': [2.0, 3.0],
         'ttft_mean_seconds': 2.0},
        {'ttft_samples': [4.0, 5.0],
         'cold_ttft_samples': [], 'hot_ttft_samples': [4.0, 5.0],
         'ttft_mean_seconds': 4.5},
    ]
    stats = summarize_ttft_runs(runs)
    assert stats['n'] == 5
    assert abs(stats['mean_seconds'] - 3.0) < 1e-12
    assert abs(stats['p50_seconds'] - 3.0) < 1e-12   # [1,2,3,4,5] 中位数
    assert abs(stats['p80_seconds'] - 4.2) < 1e-12   # (5-1)*0.8=3.2 -> 4+0.2
    assert stats['seed_mean_min_seconds'] == 2.0
    assert stats['seed_mean_max_seconds'] == 4.5
    assert stats['cold_requests'] == 1
    assert stats['hot_requests'] == 4
    assert stats['cold_mean_seconds'] == 1.0
    assert abs(stats['hot_mean_seconds'] - 3.5) < 1e-12


def test_summarize_ttft_runs_single_run_consistent_with_replay():
    """单 run 聚合：池化均值等于回放的 ttft_mean_seconds。"""
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5),
        _rec(2, 101, '2023-04-01T00:01:00+00:00', 2, 12, 14, 2),
        _rec(3, 101, '2023-04-01T00:02:00+00:00', 3, 16, 18, 2),
    ]
    result = _run(records, FixedReplicaPolicy(1), collect_ttft_samples=True)
    stats = summarize_ttft_runs([result])
    assert stats['n'] == 3
    assert abs(stats['mean_seconds'] - result['ttft_mean_seconds']) < 1e-15
    assert stats['seed_mean_min_seconds'] == stats['seed_mean_max_seconds']
    assert stats['cold_requests'] == 1
    assert stats['hot_requests'] == 2
