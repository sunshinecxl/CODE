"""会话级可用性研究（单轮 vs 多轮 × 固定副本数 k）的单元测试。

覆盖：
1. 分桶函数边界（1..10 逐值 + {11-20, 21+}）；
2. ReplayExperiment 逐请求埋点（collect_turn_records）与标量指标对账；
3. summarize_session_runs 的会话级/请求级/TTFT 聚合与逐种子 min/max 带；
4. session_chunk_table 的会话结构提取（含超上下文剔除）；
5. session_level_theory 的手工对账与界的大小关系；
6. repair_aware_chunk_read_loss_probs 与既有 DP 总量对账；
7. request_level_by_turn_theory 的读取→轮次映射。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.experiments.exposure import repair_aware_expected_losses
from src.experiments.replay import ReplayExperiment
from src.experiments.session_availability import (
    BUCKET_LABELS,
    bucket_index,
    summarize_session_runs,
)
from src.experiments.session_theory import (
    repair_aware_chunk_read_loss_probs,
    request_level_by_turn_theory,
    session_chunk_table,
    session_level_theory,
    survival_table,
)
from src.storage.replica_policy import FixedReplicaPolicy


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


# ----------------------------------------------------------------------
# 1. 分桶
# ----------------------------------------------------------------------

def test_bucket_index_edges():
    assert [bucket_index(i) for i in range(1, 11)] == list(range(10))
    assert bucket_index(11) == 10
    assert bucket_index(20) == 10
    assert bucket_index(21) == 11
    assert bucket_index(249) == 11
    assert BUCKET_LABELS == ('1', '2', '3', '4', '5', '6', '7', '8', '9',
                             '10', '11-20', '21+')
    try:
        bucket_index(0)
        raise AssertionError('应拒绝 n<1')
    except ValueError:
        pass


# ----------------------------------------------------------------------
# 2. 回放埋点与标量指标对账
# ----------------------------------------------------------------------

def test_turn_records_reconcile_with_scalar_metrics():
    """埋点条数=已处理请求数；deps 合计=可用性分母/分子；冷轮 deps=0。"""
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5),
        _rec(2, 101, '2023-04-01T01:00:00+00:00', 2, 8, 10, 4),
        _rec(3, 101, '2023-04-01T02:00:00+00:00', 3, 12, 14, 2),
        _rec(4, 202, '2023-04-01T00:30:00+00:00', 1, 1, 3, 5),  # 单轮会话
    ]
    result = _run(records, FixedReplicaPolicy(1), failure_per_hour=4,
                  collect_turn_records=True)
    tr = result['turn_records']
    n = result['processed_requests']
    assert len(tr['session_root']) == n == 4
    assert sum(tr['deps_total']) == result['availability_dependency_total']
    assert sum(tr['deps_ok']) == result['availability_dependency_ok']
    # 两个会话的首轮（turn_index=1）均无依赖
    for root, turn, deps in zip(tr['session_root'], tr['turn_index'],
                                tr['deps_total']):
        if turn == 1:
            assert deps == 0
    # 会话 101 的第 2/3 轮每小时全故障下依赖全丢
    assert result['availability_dependency_total'] == 2 + 3
    assert result['availability_dependency_ok'] == 0
    # TTFT 样本均值与标量口径一致
    assert abs(np.mean(tr['ttft_seconds'])
               - result['ttft_mean_seconds']) < 1e-12


def test_turn_records_off_by_default():
    records = [_rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5)]
    result = _run(records, FixedReplicaPolicy(1))
    assert 'turn_records' not in result


# ----------------------------------------------------------------------
# 3. 聚合
# ----------------------------------------------------------------------

def _fake_run(rows, seed=0):
    """rows: iterable of (root, turn_index, deps_total, deps_ok, ttft)。"""
    from array import array
    roots, turns, dt, dk, tt = zip(*rows) if rows else ([], [], [], [], [])
    return {
        'failure_seed': seed,
        'turn_records': {
            'session_root': array('Q', roots),
            'turn_index': array('I', turns),
            'deps_total': array('I', dt),
            'deps_ok': array('I', dk),
            'ttft_seconds': array('d', tt),
        },
    }


def test_summarize_single_turn_sessions_always_available():
    runs = [_fake_run([
        (11, 1, 0, 0, 0.1),
        (12, 1, 0, 0, 0.2),
    ])]
    out = summarize_session_runs(runs)
    assert out['by_length']['1']['n_sessions'] == 2
    assert out['by_length']['1']['availability'] == 1.0
    assert out['single_turn']['availability'] == 1.0
    assert out['multi_turn']['n_sessions'] == 0
    assert out['multi_turn']['availability'] is None


def test_summarize_session_level_joint_availability():
    """会话级：任一轮 deps_ok<deps_total 则该会话不全程可用。"""
    runs = [_fake_run([
        (21, 1, 0, 0, 0.1), (21, 2, 2, 2, 0.2), (21, 3, 3, 3, 0.3),  # L=3 全好
        (22, 1, 0, 0, 0.1), (22, 2, 2, 1, 0.2),                      # L=2 坏
        (23, 1, 0, 0, 0.1), (23, 2, 1, 1, 0.2),                      # L=2 好
    ])]
    out = summarize_session_runs(runs)
    assert out['by_length']['3']['availability'] == 1.0
    assert out['by_length']['2']['n_sessions'] == 2
    assert out['by_length']['2']['n_fully_available'] == 1
    assert out['by_length']['2']['availability'] == 0.5
    assert out['multi_turn']['n_sessions'] == 3
    assert abs(out['multi_turn']['availability'] - 2 / 3) < 1e-12
    # 请求级：t=2 共 2+2+1=5 依赖，ok 2+1+1=4；t=3 共 3 依赖全 ok
    assert out['request_by_turn']['2']['deps_total'] == 5
    assert out['request_by_turn']['2']['deps_ok'] == 4
    assert abs(out['request_by_turn']['2']['availability'] - 4 / 5) < 1e-12
    assert out['request_by_turn']['3']['deps_total'] == 3
    assert out['request_by_turn']['3']['availability'] == 1.0
    # t=1 无依赖 -> None
    assert out['request_by_turn']['1']['availability'] is None


def test_summarize_seed_band_and_ttft_buckets():
    run_a = _fake_run([(31, 1, 0, 0, 0.10), (31, 2, 2, 2, 0.20)], seed=1)
    run_b = _fake_run([(31, 1, 0, 0, 0.30), (31, 2, 2, 0, 0.40)], seed=2)
    out = summarize_session_runs([run_a, run_b])
    b2 = out['by_length']['2']
    assert b2['n_sessions'] == 2
    assert b2['availability'] == 0.5
    assert b2['seed_availability_min'] == 0.0
    assert b2['seed_availability_max'] == 1.0
    # TTFT 按轮次分桶池化
    t1 = out['ttft_by_turn']['1']
    assert t1['n'] == 2
    assert abs(t1['mean_seconds'] - 0.20) < 1e-12
    t2 = out['ttft_by_turn']['2']
    assert abs(t2['mean_seconds'] - 0.30) < 1e-12
    # 单轮/多轮聚合：会话 31 是 L=2（多轮），其两轮 TTFT 都进 multi
    assert out['ttft_by_session_type']['multi']['n'] == 4
    assert out['ttft_by_session_type']['single'] is None


def test_summarize_empty_run_list_rejected():
    try:
        summarize_session_runs([])
        raise AssertionError('应拒绝空 runs')
    except ValueError:
        pass


# ----------------------------------------------------------------------
# 4. 会话结构提取
# ----------------------------------------------------------------------

def test_session_chunk_table_structure_and_exclusion():
    ct = 4
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5),   # end=8 -> chunk0/1
        _rec(2, 101, '2023-04-01T01:00:00+00:00', 2, 8, 10, 4),  # end=14 -> chunk2
        _rec(3, 101, '2023-04-01T03:00:00+00:00', 3, 14, 16, 2), # end=18 -> chunk3/4
        _rec(4, 202, '2023-04-01T00:30:00+00:00', 1, 1, 3, 5),   # 单轮
        _rec(5, 303, '2023-04-01T00:40:00+00:00', 1, 1, 3, 5),
        _rec(6, 303, '2023-04-01T00:50:00+00:00', 2, 8, 2000, 4),  # 超上下文剔除
    ]
    table = {s['root']: s for s in session_chunk_table(records, ct, 1000)}
    s101 = table[101]
    assert s101['turn_hours'] == [0, 1, 3]
    # chunk0/1 完成于轮1(小时0)，chunk2 轮2(小时1)，chunk3 轮3(小时3)
    # （轮3 end=18 -> range(14//4, 18//4) = [3]，只有 chunk3）
    assert s101['chunks'] == [(1, 0), (1, 0), (2, 1), (3, 3)]
    assert table[202]['turn_hours'] == [0]
    assert table[202]['chunks'] == [(1, 0), (1, 0)]
    # 303 只保留第 1 轮（第 2 轮 prompt+output=2004>1000 被剔除）
    assert table[303]['turn_hours'] == [0]
    assert table[303]['chunks'] == [(1, 0), (1, 0)]


# ----------------------------------------------------------------------
# 5. 会话级理论模型手工对账
# ----------------------------------------------------------------------

def test_session_level_theory_hand_computed():
    q = 0.01
    # 会话 A：单轮（无依赖）-> 全部估计量恒 1
    # 会话 B：轮1(h=0) 写 2 chunk，轮2(h=2) 读取 -> 单组 S(2)
    # 会话 C：轮1(h=0)、轮2(h=1) 各写 1 chunk，轮3(h=3) 读取 ->
    #         两组 {0,1}，refined=S(3)*S(2)，naive=S(3)*S(2)（各组 1 chunk 时相等）
    table = [
        {'root': 1, 'turn_hours': [0], 'chunks': [(1, 0), (1, 0)]},
        {'root': 2, 'turn_hours': [0, 2], 'chunks': [(1, 0), (1, 0)]},
        {'root': 3, 'turn_hours': [0, 1, 3], 'chunks': [(1, 0), (2, 1), (3, 3)]},
    ]
    out = {s['root']: s for s in session_level_theory(table, k_max=10, q=q)}

    assert out[1]['n_turns'] == 1
    for key in ('refined', 'naive', 'union_lower', 'upper'):
        assert np.allclose(out[1][key][1:], 1.0)

    s2 = lambda age, k: 1.0 - (1.0 - (1.0 - q) ** age) ** k
    for k in (1, 3, 10):
        assert abs(out[2]['refined'][k] - s2(2, k)) < 1e-15
        assert abs(out[2]['naive'][k] - s2(2, k) ** 2) < 1e-15  # 2 chunk 同组
        assert abs(out[2]['union_lower'][k] - s2(2, k)) < 1e-15  # 单组 union 精确
        assert abs(out[2]['upper'][k] - s2(2, k)) < 1e-15

    # 会话 C：第 3 轮完成的 chunk (3,3) 不是依赖（pos == n_turns）
    expect = {k: s2(3, k) * s2(2, k) for k in (1, 3, 10)}
    for k, v in expect.items():
        assert abs(out[3]['refined'][k] - v) < 1e-15
        assert abs(out[3]['naive'][k] - v) < 1e-15  # 每组 1 chunk -> 与 refined 相等
        assert abs(out[3]['union_lower'][k]
                   - (1 - (1 - s2(3, k)) - (1 - s2(2, k)))) < 1e-15
        assert abs(out[3]['upper'][k] - min(s2(3, k), s2(2, k))) < 1e-15


def test_session_level_theory_bound_ordering():
    """任意会话：union_lower <= refined <= upper；naive <= refined。"""
    q = 0.01
    table = [
        {'root': 1, 'turn_hours': [0, 1, 2, 5, 9],
         'chunks': [(1, 0), (1, 0), (2, 1), (3, 2), (3, 2), (4, 5)]},
        {'root': 2, 'turn_hours': [0, 0, 0],  # 同小时多轮
         'chunks': [(1, 0), (2, 0)]},
    ]
    for sess in session_level_theory(table, k_max=10, q=q):
        for k in range(1, 11):
            assert sess['union_lower'][k] <= sess['refined'][k] + 1e-15
            assert sess['refined'][k] <= sess['upper'][k] + 1e-15
            assert sess['naive'][k] <= sess['refined'][k] + 1e-15
    # 同小时多轮：两组同小时 -> refined = S(0)*S(0)... age=0 -> S=1
    sess2 = [s for s in session_level_theory(table, k_max=10, q=q)
             if s['root'] == 2][0]
    assert np.allclose(sess2['refined'][1:], 1.0)


# ----------------------------------------------------------------------
# 6. 逐 chunk DP 与既有总量对账
# ----------------------------------------------------------------------

def test_chunk_read_loss_probs_match_expected_losses():
    """逐读边际丢失概率之和 = repair_aware_expected_losses 的总量。"""
    q = 0.05
    k_max = 10
    sequences = {
        (1, 0): [0, [1, 2, 5]],
        (1, 1): [2, [5, 5]],   # 同小时重复读取：第二次 ratio=1 -> p=0
        (2, 0): [3, [4, 9, 20]],
    }
    max_age = 20
    S_tab = survival_table(max_age, k_max, q)
    totals = np.zeros(k_max + 1)
    for (root, idx), (w, reads) in sequences.items():
        probs = repair_aware_chunk_read_loss_probs(w, reads, k_max, S_tab)
        assert probs.shape == (k_max, len(reads))
        totals[1:] += probs.sum(axis=1)
        # 同小时重复读取第二次丢失概率为 0
        if (root, idx) == (1, 1):
            assert probs[:, 1].max() == 0.0
    ref = repair_aware_expected_losses(sequences, k_max=k_max, q=q)
    for k in range(1, k_max + 1):
        assert abs(totals[k] - ref[k]) < 1e-12


def test_chunk_read_loss_probs_hand_computed():
    """单 chunk 单次读取：p = [1-(1-q)^h]^k。"""
    q = 0.1
    S_tab = survival_table(10, 4, q)
    probs = repair_aware_chunk_read_loss_probs(0, [3], 4, S_tab)
    for k in range(1, 5):
        expect = (1.0 - (1.0 - q) ** 3) ** k
        assert abs(probs[k - 1, 0] - expect) < 1e-15


# ----------------------------------------------------------------------
# 7. 请求级按轮次理论的读取→轮次映射
# ----------------------------------------------------------------------

def test_request_level_by_turn_theory_turn_mapping():
    q = 0.01
    # 会话：轮1(h=0) 写 chunk0/1，轮2(h=1) 写 chunk2，轮3(h=3)
    # chunk0/1：读于轮2(h=1)、轮3(h=3)；chunk2：读于轮3(h=3)
    table = [
        {'root': 1, 'turn_hours': [0, 1, 3],
         'chunks': [(1, 0), (1, 0), (2, 1), (3, 3)]},  # (3,3) 末轮完成无读取
    ]
    out = request_level_by_turn_theory(table, k_max=10, q=q)
    assert out['read_counts'] == {2: 2, 3: 3}
    # 轮2：2 条依赖各龄 1 小时、首次读取 -> p = [1-(1-q)^1]^k = q^k
    for k in (1, 3, 10):
        expect2 = 2 * q ** k
        assert abs(out['loss_sums'][2][k] - expect2) < 1e-15
    # 轮3 的期望丢失 > 0 且逐 k 递减
    assert out['loss_sums'][3][1] > out['loss_sums'][3][10] > 0


# ----------------------------------------------------------------------
# 8. 放置埋点与放置感知 MC 模型
# ----------------------------------------------------------------------

from src.experiments.session_theory import placement_aware_session_mc


def test_collect_placements_alignment_and_counts():
    """放置埋点：条数=new_chunks_stored；buckets 拉平长度=副本数之和；
    与 session_chunk_table 的全局 chunk 序 1:1 对齐。"""
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5),
        _rec(2, 101, '2023-04-01T01:00:00+00:00', 2, 8, 10, 4),
        _rec(3, 202, '2023-04-01T00:30:00+00:00', 1, 1, 3, 5),
    ]
    result = _run(records, FixedReplicaPolicy(2), collect_placements=True)
    pl = result['placements']
    # 轮1(101): chunk0/1；轮2(101): chunk2；轮1(202): chunk0/1 -> 共 5 个
    assert len(pl['session_root']) == result['new_chunks_stored'] == 5
    assert sum(pl['replicas']) == len(pl['buckets']) == 10
    table = session_chunk_table(records, 4, 1000)
    n_table = sum(len(s['chunks']) for s in table)
    assert n_table == len(pl['session_root'])
    # 写入小时一致（对齐不变量）
    expected_hours = [h for s in table for (_pos, h) in s['chunks']]
    assert list(pl['write_hour']) == expected_hours


def test_collect_placements_off_by_default():
    records = [_rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5)]
    result = _run(records, FixedReplicaPolicy(1))
    assert 'placements' not in result


def test_mc_model_hand_computed_single_bucket():
    """k=1、4 桶、每小时清 2 桶、窗口 1 小时：
    P(存活) = C(3,2)/C(4,2) = 0.5（MC 均值应收敛到附近）。"""
    from array import array
    table = [{'root': 1, 'turn_hours': [0, 1], 'chunks': [(1, 0)]}]
    placements = {
        'session_root': array('Q', [1]),
        'chunk_index': array('I', [0]),
        'write_hour': array('I', [0]),
        'replicas': array('H', [1]),
        'buckets': array('H', [2]),
    }
    probs = placement_aware_session_mc(
        table, placements, n_buckets=4, fail_per_hour=2,
        n_schedules=512, seed=7)
    assert abs(probs[0] - 0.5) < 0.08


def test_mc_model_hand_computed_two_buckets():
    """k=2（桶 {0,1}）、4 桶、每小时清 2 桶、窗口 1 小时：
    P(全丢) = 1/C(4,2) = 1/6 -> P(存活) = 5/6。"""
    from array import array
    table = [{'root': 1, 'turn_hours': [0, 1], 'chunks': [(1, 0)]}]
    placements = {
        'session_root': array('Q', [1]),
        'chunk_index': array('I', [0]),
        'write_hour': array('I', [0]),
        'replicas': array('H', [2]),
        'buckets': array('H', [0, 1]),
    }
    probs = placement_aware_session_mc(
        table, placements, n_buckets=4, fail_per_hour=2,
        n_schedules=512, seed=7)
    assert abs(probs[0] - 5 / 6) < 0.06


def test_mc_model_alignment_guard():
    """placements 与 table 的写入小时不一致时必须报错。"""
    from array import array
    table = [{'root': 1, 'turn_hours': [0, 1], 'chunks': [(1, 0)]}]
    placements = {
        'session_root': array('Q', [1]),
        'chunk_index': array('I', [0]),
        'write_hour': array('I', [5]),  # 不一致
        'replicas': array('H', [1]),
        'buckets': array('H', [2]),
    }
    try:
        placement_aware_session_mc(
            table, placements, n_buckets=4, fail_per_hour=2,
            n_schedules=4, seed=7)
        raise AssertionError('应对齐校验失败')
    except ValueError:
        pass


def test_mc_model_interleaved_sessions_alignment():
    """全局时间序交错的两个会话：桶分配必须按会话内序归位。

    会话 A 的 chunk 放桶 {0}（k=1，窗口1h -> P=1/2）；
    会话 B 的 chunk 放桶 {1,2}（k=2，窗口1h -> P=5/6）。
    placements 按全局交错序 [A, B] 给出，若错配则概率对不上。
    """
    from array import array
    table = [
        {'root': 10, 'turn_hours': [0, 1], 'chunks': [(1, 0)]},
        {'root': 20, 'turn_hours': [0, 1], 'chunks': [(1, 0)]},
    ]
    placements = {
        'session_root': array('Q', [20, 10]),  # 交错：B 的 chunk 先出现
        'chunk_index': array('I', [0, 0]),
        'write_hour': array('I', [0, 0]),
        'replicas': array('H', [2, 1]),
        'buckets': array('H', [1, 2, 0]),
    }
    probs = placement_aware_session_mc(
        table, placements, n_buckets=4, fail_per_hour=2,
        n_schedules=1024, seed=11)
    # table[0] 是会话 A（k=1 -> 0.5），table[1] 是会话 B（k=2 -> 5/6）
    assert abs(probs[0] - 0.5) < 0.06
    assert abs(probs[1] - 5 / 6) < 0.05
