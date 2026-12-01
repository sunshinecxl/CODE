"""会话级联合可用性的理论模型（固定副本数研究的会话级扩展）。

核心结构（已在 trace 上验证的前提）：
- 会话内前缀严格继承（prefix_{t+1} = end_t + 1），因此写入于第 j 轮的
  chunk 会被第 j+1..L 轮的每一轮读取，其读取序列 = 会话轮次小时的后缀。
- "会话全程可用"（所有轮的完整前缀依赖在各自请求时刻全部满足）当且仅当
  每个依赖 chunk 的**原始 incarnation** 存活到会话最后一轮：任何中途丢失
  都会使当轮计损（修复只影响后续轮与依赖粒度指标，对已发生的会话级
  失败不可撤销）。因此会话级模型无需修复感知 DP，逐组存活连乘即精确。
- 贪心 top-k 放置使同一写入小时完成的 chunk 共享同一组 k 个桶
  （同生共死），精确模型按【写入小时分组】连乘：

      A_grouped(s, k) = Π_{g ∈ 写入小时组} [ 1 - (1-(1-q)^{r_L-w_g})^k ]

  其中 r_L = 会话最后处理轮的小时，w_g = 组 g 的写入小时，
  q = 每桶每小时清空概率。模型假设：逐小时桶清空独立、跨组桶组近似
  独立（残余偏差来源：每小时恰好清 N*q 个互异桶的弱负相关、同小时
  不同轮写入的桶组可能翻转）。
- 对比基线与界：
  * naive（逐 chunk 独立）：Π_c S(r_L - w_c)，组内相关被忽略，下偏；
  * 组级 union 下界：max(0, 1 - Σ_g [1 - S_g])，对任意相关结构有效；
  * 上界：min_g S_g（会话须每组都存活）。
- 请求级按轮次 A_req(k|t) 的理论仍用修复感知逐 chunk DP（修复在
  依赖粒度可见），逐读边际丢失概率按轮次位置聚合。

口径与 replay.py / chunk_read_sequences 一致：超上下文会话从超限轮
起剔除（观测长度 L 为截断前缀，剔除与 k 无关）；从未写入的跨界
chunk 不是依赖。
"""
from __future__ import annotations

import numpy as np

from src.experiments.exposure import THEORY_K_MAX
from src.trace.sessions import parse_time


def session_chunk_table(
    records: list[dict],
    chunk_tokens: int,
    max_context_tokens: int,
) -> list[dict]:
    """逐会话提取理论建模所需的最小结构（单遍扫描）。

    返回 [{'root', 'turn_hours': list[int], 'chunks': [(pos, hour)]}]
    turn_hours[t] = 第 t+1 个已处理轮的逻辑小时（0 起，相对 trace 起点）；
    chunks 元素 (pos, hour)：chunk 完成轮次（1 起）与写入小时。
    轮内完成的 chunk 区间与 replay.py 的 completed_chunks_between 一致：
    range(previous_end // ct, context_end // ct)。
    """
    if not records:
        raise ValueError('records 不能为空')
    trace_start = parse_time(records[0]['request_time'])
    session_end: dict[int, int] = {}
    excluded: set[int] = set()
    table: dict[int, dict] = {}

    for record in records:
        root = record['session_root']
        if root in excluded:
            continue
        prompt = int(record['prompt_tokens'])
        output = int(record['output_length'])
        if prompt + output > max_context_tokens:
            excluded.add(root)
            continue
        hour = int(
            (parse_time(record['request_time']) - trace_start).total_seconds() // 3600
        )
        sess = table.get(root)
        if sess is None:
            sess = table[root] = {'root': root, 'turn_hours': [], 'chunks': []}
        sess['turn_hours'].append(hour)
        previous_end = session_end.get(root, 0)
        context_end = prompt + output
        turn_pos = len(sess['turn_hours'])
        first = previous_end // chunk_tokens
        last = context_end // chunk_tokens
        for _index in range(first, last):
            sess['chunks'].append((turn_pos, hour))
        session_end[root] = context_end

    return list(table.values())


def _survival(age: int, k: int, q: float) -> float:
    """单 incarnation（k 副本、不同桶）存活到年龄 a 的概率。"""
    return 1.0 - (1.0 - (1.0 - q) ** age) ** k


def session_level_theory(
    table: list[dict],
    k_max: int = THEORY_K_MAX,
    q: float = 0.01,
) -> list[dict]:
    """逐会话计算联合可用性的精确分组模型、naive 基线与上下界。

    返回与 table 等长的列表，每项增加：
      n_turns / refined(grouped) / naive(chunk 独立) /
      union_lower / upper —— 均为长度 k_max+1 的数组（下标即 k，0 占位）。
    实现对每会话的依赖年龄向量查预计算存活表（log 域连乘），
    避免逐 chunk 构造小数组的开销。
    """
    max_hour = max(sess['turn_hours'][-1] for sess in table)
    S_tab = survival_table(max_hour, k_max, q)      # (max_age+1, k_max)
    log_S = np.log(S_tab)
    out = []
    for sess in table:
        turn_hours = sess['turn_hours']
        n_turns = len(turn_hours)
        r_last = turn_hours[-1]
        # 依赖 chunk = 完成轮次 < L（会被其后轮次读取；第 L 轮完成的
        # chunk 在会话内从未被读，不进可用性口径）
        dep_ages = np.fromiter(
            (r_last - hour for pos, hour in sess['chunks'] if pos < n_turns),
            dtype=np.int64, count=max(0, sum(1 for pos, _ in sess['chunks']
                                             if pos < n_turns)))
        refined = np.ones(k_max + 1)
        naive = np.ones(k_max + 1)
        union_lower = np.ones(k_max + 1)
        upper = np.ones(k_max + 1)
        if dep_ages.size:
            naive[1:] = np.exp(log_S[dep_ages].sum(axis=0))
            uniq_ages = np.unique(dep_ages)
            S_g = S_tab[uniq_ages]                  # (n_groups, k_max)
            refined[1:] = np.exp(np.log(S_g).sum(axis=0))
            union_lower[1:] = np.clip(1.0 - (1.0 - S_g).sum(axis=0), 0.0, 1.0)
            upper[1:] = S_g.min(axis=0)
        out.append({
            'root': sess['root'],
            'n_turns': n_turns,
            'refined': refined,
            'naive': naive,
            'union_lower': union_lower,
            'upper': upper,
        })
    return out


def survival_table(max_age: int, k_max: int, q: float) -> np.ndarray:
    """S_tab[a, k-1] = 1 - [1-(1-q)^a]^k（与 repair_aware DP 共用）。"""
    ages = np.arange(max_age + 1, dtype=np.float64)
    base = 1.0 - (1.0 - q) ** ages
    return np.stack([1.0 - base ** k for k in range(1, k_max + 1)], axis=1)


def repair_aware_chunk_read_loss_probs(
    write_hour: int,
    read_hours,
    k_max: int,
    S_tab: np.ndarray,
) -> np.ndarray:
    """逐 chunk 修复感知 DP：每次读取的边际丢失概率。

    与 exposure.repair_aware_expected_losses 相同的离散马氏更新
    （incarnation 状态、读时重建），差别在按读取输出 (k_max, n_reads)
    的边际丢失概率，供按轮次位置聚合请求级可用性。
    """
    n_reads = len(read_hours)
    out = np.zeros((k_max, n_reads))
    state_hours = [write_hour]
    W = np.ones((k_max, 1))
    r_prev = write_hour
    for i, r in enumerate(read_hours):
        age_now = r - np.asarray(state_hours, dtype=np.int64)
        age_prev = r_prev - np.asarray(state_hours, dtype=np.int64)
        S_now = S_tab[age_now].T
        S_prev = S_tab[age_prev].T
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(S_prev > 0,
                             S_now / np.maximum(S_prev, 1e-300), 0.0)
        p = (W * (1.0 - ratio)).sum(axis=1)
        out[:, i] = p
        W = W * ratio
        state_hours.append(r)
        W = np.column_stack([W, p])
        r_prev = r
    return out


def request_level_by_turn_theory(
    table: list[dict],
    k_max: int = THEORY_K_MAX,
    q: float = 0.01,
) -> dict:
    """请求级按轮次位置的理论可用性（修复感知 DP，逐读聚合）。

    chunk 写入于第 j 轮 -> 其读取序列为第 j+1..L 轮（前缀严格继承，
    已在 trace 上 100% 验证），第 i 次读取对应轮次位置 j+i（1 起）。

    返回 {'loss_sums': {turn_pos: np.ndarray(k_max+1)},
          'read_counts': {turn_pos: int}}；
    理论 A_req(k|t) = 1 - loss_sums[t][k] / read_counts[t]。
    """
    max_hour = 0
    for sess in table:
        if sess['turn_hours'] and sess['turn_hours'][-1] > max_hour:
            max_hour = sess['turn_hours'][-1]
    S_tab = survival_table(max_hour, k_max, q)

    loss_sums: dict[int, np.ndarray] = {}
    read_counts: dict[int, int] = {}
    for sess in table:
        turn_hours = sess['turn_hours']
        n_turns = len(turn_hours)
        for pos, hour in sess['chunks']:
            if pos >= n_turns:
                continue  # 最后一轮完成的 chunk 在会话内无读取
            reads = turn_hours[pos:]  # 第 pos+1..L 轮（1 起）的小时
            probs = repair_aware_chunk_read_loss_probs(hour, reads, k_max, S_tab)
            for i in range(len(reads)):
                turn_pos = pos + 1 + i
                acc = loss_sums.get(turn_pos)
                if acc is None:
                    acc = loss_sums[turn_pos] = np.zeros(k_max + 1)
                acc[1:] += probs[:, i]
                read_counts[turn_pos] = read_counts.get(turn_pos, 0) + 1
    return {'loss_sums': loss_sums, 'read_counts': read_counts}


def placement_aware_session_mc(
    table: list[dict],
    placements: dict,
    *,
    n_buckets: int,
    fail_per_hour: int,
    n_schedules: int = 64,
    seed: int = 913_000,
) -> np.ndarray:
    """放置感知的会话级蒙特卡洛模型（半经验理论）。

    给定一次真实埋点回放的**初始放置**（贪心 top-k 的桶相关结构原样
    保留），对 n_schedules 个独立合成故障调度逐会话评估"全部依赖
    chunk 的原始 incarnation 存活到会话最后一轮"，得到逐会话的
    P(全程可用 | 放置)。与完整仿真的差异仅在于：放置是在某一个故障
    种子下协同演化出来的，而 MC 在冻结放置上用独立调度评估——
    残余偏差已在 k=1 子集对账中验证为约 0.3pp（远小于 naive /
    小时分组模型的偏差）。

    对齐不变量：placements 与 table 由同一份 records 的同序遍历产生，
    chunk 的全局序列 1:1 对齐（排除会话不进入写入阶段，两边一致）。

    返回与 table 等长的 float 数组（逐会话 MC 平均可用概率）。
    """
    from src.experiments.failures import FailureSchedule

    roots = np.asarray(placements['session_root'], dtype=np.uint64)
    write_hours = np.asarray(placements['write_hour'], dtype=np.int64)
    replicas = np.asarray(placements['replicas'], dtype=np.int64)
    buckets_flat = np.asarray(placements['buckets'], dtype=np.int64)
    n_chunks = len(roots)
    if n_chunks == 0:
        raise ValueError('placements 不能为空')
    if int(replicas.sum()) != len(buckets_flat):
        raise ValueError('placements.buckets 长度与 replicas 之和不符')

    # ---- 与 table 对齐：placements 是全局时间序（会话交错），table 按
    # 会话分组；两边在同一会话内都按 chunk 完成顺序追加，因此正确的对齐
    # 粒度是"会话内保序"：先按会话分组 placements（保序），再逐会话
    # 1:1 对齐并校验写入小时。
    chunk_total = sum(len(s['chunks']) for s in table)
    if chunk_total != n_chunks:
        raise ValueError(
            f'placements 与 table 的 chunk 总数不符: {n_chunks} != {chunk_total}')

    # 展开逐 chunk 桶列表的游标（placements 全局序）
    k_max = int(replicas.max())
    bucket_span_end = np.cumsum(replicas)  # 每个 chunk 在 buckets_flat 的右端

    # 按会话分组 placements（保序）
    from collections import defaultdict
    per_session_rows: dict[int, list[int]] = defaultdict(list)
    for i in range(n_chunks):
        per_session_rows[int(roots[i])].append(i)

    sess_idx = np.empty(n_chunks, dtype=np.int64)
    dep_flag = np.empty(n_chunks, dtype=bool)
    r_last = np.empty(n_chunks, dtype=np.int64)
    chunk_buckets = np.full((n_chunks, k_max), -1, dtype=np.int64)
    for si, sess in enumerate(table):
        if not sess['chunks']:
            continue  # 无完成 chunk 的会话（短轮）不产生放置记录
        rows = per_session_rows.get(sess['root'])
        if rows is None or len(rows) != len(sess['chunks']):
            raise ValueError(
                f'会话 {sess["root"]} 的 chunk 数不符: '
                f'{len(rows) if rows else 0} != {len(sess["chunks"])}')
        L = len(sess['turn_hours'])
        rL = sess['turn_hours'][-1]
        for j, (pos, hour) in enumerate(sess['chunks']):
            i = rows[j]
            if hour != int(write_hours[i]):
                raise ValueError(
                    f'对齐失败: 会话 {sess["root"]} 第 {j} 个 chunk 写入小时 '
                    f'{hour} != {int(write_hours[i])}')
            sess_idx[i] = si
            dep_flag[i] = pos < L
            r_last[i] = rL
            start = int(bucket_span_end[i] - replicas[i])
            chunk_buckets[i, :replicas[i]] = buckets_flat[start:int(bucket_span_end[i])]

    dep = np.nonzero(dep_flag)[0]
    dep_sess = sess_idx[dep]
    dep_w = write_hours[dep]
    dep_r = r_last[dep]
    max_hour = int(r_last.max())

    # ---- 蒙特卡洛：逐调度评估 ----
    n_sessions = len(table)
    ok_counts = np.zeros(n_sessions, dtype=np.int64)
    for m in range(n_schedules):
        sched = FailureSchedule(n_buckets, fail_per_hour, seed + m)
        # cum[:, h] = 桶在小时 1..h 的累计清空次数（小时 0 的清空发生在
        # 任何写入之前，不进入任何曝光窗口，与 replay 的故障时序一致）
        cum = np.zeros((n_buckets, max_hour + 1), dtype=np.int32)
        for h in range(1, max_hour + 1):
            cum[:, h] = cum[:, h - 1]
            for b in sched.buckets_for_hour(h):
                cum[b, h] += 1
        # chunk 在窗口 (w, rL] 内存活 ⟺ ∃桶: cum[b, rL] == cum[b, w]
        alive = np.zeros(len(dep), dtype=bool)
        cb = chunk_buckets[dep]
        for slot in range(k_max):
            b = cb[:, slot]
            valid = b >= 0
            bv = np.clip(b, 0, n_buckets - 1)
            clean = (cum[bv, dep_r] == cum[bv, dep_w])
            alive |= valid & clean
        # 会话 OK ⟺ 其全部 dep chunk 存活
        lost = np.bincount(dep_sess, weights=(~alive).astype(np.float64),
                           minlength=n_sessions)
        ok_counts += (lost == 0)
    return ok_counts / n_schedules
