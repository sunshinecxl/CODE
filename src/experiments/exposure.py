"""逐依赖暴露分布与固定副本可用性解析模型（v3 固定副本数研究）。

理论框架：
- 每条「热轮依赖」（本轮所需的历史 chunk）从写入到读取跨越若干故障轮次。
  回放器中故障按逻辑小时边界施加：小时 h 的故障在该小时请求之前清空。
  chunk 在小时 h_w 写入（晚于 h_w 的故障）、在小时 h_r 读取（晚于 h_r 的
  故障），其间经历恰好 h = h_r - h_w 轮故障，每轮以 q = FAIL/N 概率清掉
  任一指定桶。因此单副本存活率 = (1-q)^h，k 副本（不同桶）丢失概率
  = [1-(1-q)^h]^k。
- 依赖粒度可用性解析预测（无修复、放置-故障独立模型）：
      A_theory(k) = 1 - (1/D) * Σ_d [1-(1-q)^{h_d}]^k
  其中 h_d 为第 d 条依赖的暴露，D 为依赖总数。读时重建与「每小时恰好
  清 2 桶」的桶间弱负相关均使实测可用性偏高，故该公式同时是实测的
  悲观下界（待验证假设 H1）。
- 请求粒度独立模型（一轮全部依赖健在的概率，chunk 间独立假设）：
      hit_pred(k) = (1/R) * Σ_t Π_{d∈t} (1 - [1-(1-q)^{h_d}]^k)
  贪心 top-k 放置使同轮 chunk 同桶（正相关），由 Jensen 不等式实测
  命中应高于该预测（H2），由随机放置消融验证。
- 界：
  * 损失的矩上界（可用性下界）：L(k) ≤ [ln(1/(1-q))]^k · E[h^k]
    （由 1-(1-q)^h ≤ h·ln(1/(1-q))，h≥0）；
  * 可用性上界：对任意 h*，A(k) ≤ 1 - P(h≥h*)·[1-(1-q)^{h*}]^k
    （X(h)=1-(1-q)^h 单调增，截尾取矩）。
- 渐近：L(k) = E[X^k] 为 X=1-(1-q)^h 的 k 阶矩，k→∞ 时衰减比
  ρ_k = L(k+1)/L(k) → ess sup X = 1-(1-q)^{h_max}，即最长暴露主导，
  收益结构性递减（膝点分析的理论基础）。

本模块全部为纯函数，供 scripts/analyze_availability_theory.py 与单元测试
复用；口径与 src/experiments/replay.py 严格一致（超上下文跳过规则、
required/completed chunk 定义、逻辑小时差）。
"""
from __future__ import annotations

from collections import Counter

from src.trace.sessions import parse_time

# 解析模型覆盖的副本数上限（主研究 k=1..10）
THEORY_K_MAX = 10


def dependency_exposures(
    records: list[dict],
    chunk_tokens: int,
    max_context_tokens: int,
    q: float = 0.01,
    k_max: int = THEORY_K_MAX,
) -> dict:
    """一遍扫描回放记录，产出逐依赖暴露直方图与请求粒度预测累加器。

    口径与 ReplayExperiment.run 完全一致：
    - 超上下文会话从超限轮起整条跳过；
    - 依赖 = 热轮 prefix 内全部完整 chunk（required_chunks_for_prefix）；
    - 暴露 h = 读取轮逻辑小时 - chunk 完成轮逻辑小时（逻辑小时 = 相对
      trace 首条记录的整小时下取整差）。

    Args:
        records: 按 request_time 排序的逐轮记录。
        chunk_tokens: chunk token 数。
        max_context_tokens: 单请求上下文上限。
        q: 每桶每逻辑小时被清概率（主研究 0.01=2/200）。请求粒度累加器
            按此 q 计算；依赖粒度预测可用直方图对任意 q 重算。
        k_max: 请求粒度累加器覆盖的最大副本数。

    Returns:
        dict:
        - histogram: {暴露小时: 依赖条数}（Counter，h>=0，只含已写入依赖）
        - reads_total / dep_total: 有依赖的热轮数 / 已写入依赖总条数
        - request_hit_pred: {k: 独立模型预测完整前缀命中率}（q 参数下；
            含跨界 chunk 的轮次按必然未命中处理）
        - skipped_over_context: 被跳过的超上下文请求数
        - boundary_unwritten: 从未写入的跨界 chunk 依赖条数（v3 口径：
            只影响命中率，不进可用性分母）
    """
    if not records:
        raise ValueError('records 不能为空')
    trace_start = parse_time(records[0]['request_time'])

    session_end: dict[int, int] = {}
    chunk_hour: dict[int, dict[int, int]] = {}
    excluded: set[int] = set()
    hist: Counter[int] = Counter()
    reads_total = 0
    dep_total = 0
    skipped = 0
    boundary_unwritten = 0

    # 暴露小时 -> 单副本丢失率 x = 1-(1-q)^h 的查表（h 为有限整数）
    x_tab: dict[int, float] = {}
    # x_tab 的 k 次幂缓存：xpow[h][k] = x^k
    xpow_tab: dict[int, list[float]] = {}

    def _tables(h: int) -> list[float]:
        row = xpow_tab.get(h)
        if row is None:
            x = 1.0 - (1.0 - q) ** h
            x_tab[h] = x
            row = [1.0]  # k=0 占位
            power = 1.0
            for _k in range(1, k_max + 1):
                power *= x
                row.append(power)
            xpow_tab[h] = row
        return row

    req_product_sum = [0.0] * (k_max + 1)  # 下标即 k

    for record in records:
        root = record['session_root']
        if root in excluded:
            skipped += 1
            continue
        prompt = int(record['prompt_tokens'])
        output = int(record['output_length'])
        if prompt + output > max_context_tokens:
            excluded.add(root)
            skipped += 1
            continue
        hour = int(
            (parse_time(record['request_time']) - trace_start).total_seconds() // 3600
        )
        prefix = int(record['prefix_tokens'])
        previous_end = session_end.get(root, 0)
        context_end = prompt + output

        n_required = prefix // chunk_tokens
        if n_required:
            reads_total += 1
            writes = chunk_hour.get(root, {})
            prods = [1.0] * (k_max + 1)
            for index in range(n_required):
                write_hour = writes.get(index)
                if write_hour is None:
                    # 从未写入的跨界 chunk（v3 口径修正）：真实缓存未命中
                    # （整轮命中概率乘 0），但不是故障损失，不进暴露直方图。
                    boundary_unwritten += 1
                    for k in range(1, k_max + 1):
                        prods[k] = 0.0
                    continue
                h = hour - write_hour
                hist[h] += 1
                dep_total += 1
                row = _tables(h)
                # 该依赖在 k 副本下存活概率 1 - x^k，累乘得整轮命中概率
                for k in range(1, k_max + 1):
                    prods[k] *= 1.0 - row[k]
            for k in range(1, k_max + 1):
                req_product_sum[k] += prods[k]

        # 写入阶段：本轮新完成的 chunk 记录完成小时
        first = previous_end // chunk_tokens
        last = context_end // chunk_tokens
        if last > first:
            writes = chunk_hour.setdefault(root, {})
            for index in range(first, last):
                writes[index] = hour
        session_end[root] = context_end

    request_hit_pred = {
        k: (req_product_sum[k] / reads_total if reads_total else 0.0)
        for k in range(1, k_max + 1)
    }
    return {
        'histogram': hist,
        'reads_total': reads_total,
        'dep_total': dep_total,
        'request_hit_pred': request_hit_pred,
        'skipped_over_context': skipped,
        'boundary_unwritten': boundary_unwritten,
    }


def predict_availability(hist: dict[int, int], k: int, q: float = 0.01) -> float:
    """依赖粒度可用性解析预测：A(k) = 1 - E_h[[1-(1-q)^h]^k]。"""
    total = sum(hist.values())
    if total <= 0:
        raise ValueError('暴露直方图为空')
    if not 1 <= k:
        raise ValueError('k 必须为正整数')
    loss = sum(count * (1.0 - (1.0 - q) ** h) ** k for h, count in hist.items())
    return 1.0 - loss / total


def predict_loss(hist: dict[int, int], k: int, q: float = 0.01) -> float:
    """依赖粒度损失率预测 L(k) = 1 - A(k)。"""
    return 1.0 - predict_availability(hist, k, q)


def loss_moment_bound(hist: dict[int, int], k: int, q: float = 0.01) -> float:
    """损失率的矩上界：L(k) ≤ [ln(1/(1-q))]^k · E[h^k]（>1 时截断为 1）。

    由 1-(1-q)^h ≤ h·ln(1/(1-q))（h≥0，凹性）得。该界在 h 长尾下随 k
    增大迅速变得空洞（E[h^k] 爆炸），仅在小 k 区间有信息量；作为
    分布自由的可用性下界使用。
    """
    import math

    total = sum(hist.values())
    if total <= 0:
        raise ValueError('暴露直方图为空')
    c = math.log(1.0 / (1.0 - q))
    moment = sum(count * (h ** k) for h, count in hist.items()) / total
    return min(1.0, (c ** k) * moment)


def quantile_availability_upper(
    hist: dict[int, int],
    k: int,
    h_star: int,
    q: float = 0.01,
) -> float:
    """可用性上界：A(k) ≤ 1 - P(h≥h*)·[1-(1-q)^{h*}]^k。

    X(h)=1-(1-q)^h 关于 h 单调增，故 L(k)=E[X^k] ≥ X(h*)^k·P(h≥h*)。
    h* 越大界越贴近尾部分位贡献；取多个 h* 可得一族上界，最紧者为准。
    """
    total = sum(hist.values())
    if total <= 0:
        raise ValueError('暴露直方图为空')
    tail = sum(count for h, count in hist.items() if h >= h_star) / total
    x_star = 1.0 - (1.0 - q) ** h_star
    return 1.0 - tail * (x_star ** k)


def weighted_quantile(hist: dict[int, int], quantile: float) -> int:
    """暴露直方图的加权分位数（小时，整数）。"""
    if not 0.0 <= quantile <= 1.0:
        raise ValueError('quantile 必须在 [0,1]')
    total = sum(hist.values())
    if total <= 0:
        raise ValueError('暴露直方图为空')
    threshold = quantile * total
    cumulative = 0
    for h in sorted(hist):
        cumulative += hist[h]
        if cumulative >= threshold:
            return h
    return max(hist)


# ----------------------------------------------------------------------
# 修复感知的精确模型（理论 v2：读时缺失即重建 = incarnation 更新过程）
# ----------------------------------------------------------------------

def chunk_read_sequences(
    records: list[dict],
    chunk_tokens: int,
    max_context_tokens: int,
) -> dict:
    """提取每个已写入 chunk 的（写入小时, 读取小时序列）。

    口径与 replay.py / dependency_exposures 一致：超上下文会话跳过、
    只计已写入依赖（跨界未写入 chunk 不在此序列中）。返回 dict 的值为
    (write_hour, sorted_read_hours)，小时为相对 trace 起点的逻辑小时。
    """
    if not records:
        raise ValueError('records 不能为空')
    trace_start = parse_time(records[0]['request_time'])
    session_end: dict[int, int] = {}
    chunk_hour: dict[int, dict[int, int]] = {}
    excluded: set[int] = set()
    sequences: dict[tuple[int, int], list] = {}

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
        prefix = int(record['prefix_tokens'])
        previous_end = session_end.get(root, 0)
        context_end = prompt + output

        n_required = prefix // chunk_tokens
        if n_required:
            writes = chunk_hour.get(root, {})
            for index in range(n_required):
                if index in writes:
                    key = (root, index)
                    entry = sequences.get(key)
                    if entry is None:
                        sequences[key] = [writes[index], [hour]]
                    else:
                        entry[1].append(hour)

        first = previous_end // chunk_tokens
        last = context_end // chunk_tokens
        if last > first:
            writes = chunk_hour.setdefault(root, {})
            for index in range(first, last):
                writes[index] = hour
        session_end[root] = context_end

    return sequences


def repair_aware_expected_losses(
    sequences: dict,
    k_max: int = THEORY_K_MAX,
    q: float = 0.01,
) -> list[float]:
    """逐 chunk 精确计算 k=1..k_max 下的期望丢失依赖数（含读时重建语义）。

    模型（与回放器逐条对应的离散马氏更新）：
    - 每个 chunk 的当前 incarnation 起始时刻是如下随机变量：写入时刻
      s_0，或上一次"读时发现全副本丢失并重建"的时刻 s_j；
    - 读取发生在 r_1<=r_2<=...。存活函数 S(a) = 1 - [1-(1-q)^a]^k =
      单 incarnation 存活到年龄 a 的概率。读取只发生在 r_i，因此
      "起于 s_j 且在 r_{i-1} 仍存活"的状态下，r_i 时丢失的条件概率为
          1 - S(r_i - s_j) / S(r_{i-1} - s_j)
      （上一次读取若发现丢失必然已重建，所以存活路径不含"早已死亡"），
      这是与朴素"无条件 x(age)^k"模型的关键区别（后者重复计入
      上一次读取之前就已死亡的路径，系统性高估 20%~45%，已被蒙特卡洛
      对账证实）；
    - 若丢失则重建：状态 j=i 以概率 p_i 新增；既有状态 j 按存活比
      S(r_i - s_j)/S(r_{i-1} - s_j) 继续存活。

    返回长度为 k_max+1 的列表（下标即 k，0 占位），值为全部 chunk 的
    期望丢失依赖数之和。假设：各桶逐小时独立以概率 q 被清、放置与未来
    故障独立（逐小时无记忆性保证）；与仿真的残余偏差来源是「每小时
    恰好清 2 个不同桶」的桶间弱相关与贪心放置的边际非均匀性。
    """
    import numpy as np

    if not sequences:
        raise ValueError('sequences 不能为空')
    max_hour = 0
    for write_hour, read_hours in sequences.values():
        if read_hours and read_hours[-1] > max_hour:
            max_hour = read_hours[-1]
    # S_tab[a, k-1] = 1 - [1-(1-q)^a]^k（单 incarnation 存活到年龄 a 的概率）
    ages = np.arange(max_hour + 1, dtype=np.float64)
    base = 1.0 - (1.0 - q) ** ages  # 单副本丢失率
    S_tab = np.stack([1.0 - base ** k for k in range(1, k_max + 1)], axis=1)

    losses = np.zeros(k_max + 1, dtype=np.float64)
    for write_hour, read_hours in sequences.values():
        if not read_hours:
            continue
        # 状态小时：s_0 = write_hour，随后每个读取时刻可能加入
        state_hours = [write_hour]
        # W[k-1, j]：incarnation 起于第 j 个状态时刻且存活到上一次读取的概率
        W = np.ones((k_max, 1), dtype=np.float64)
        r_prev = write_hour  # 上一次读取（或写入）时刻
        for r in read_hours:
            age_now = r - np.asarray(state_hours, dtype=np.int64)
            age_prev = r_prev - np.asarray(state_hours, dtype=np.int64)
            S_now = S_tab[age_now].T    # (k_max, n_states)
            S_prev = S_tab[age_prev].T  # 同形状；年龄 0 时 S=1
            # 条件丢失概率：1 - S(now)/S(prev)
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.where(S_prev > 0, S_now / np.maximum(S_prev, 1e-300), 0.0)
            p = (W * (1.0 - ratio)).sum(axis=1)
            losses[1:] += p
            W = W * ratio
            state_hours.append(r)
            W = np.column_stack([W, p])
            r_prev = r
    return list(losses)


def repair_aware_availability(
    sequences: dict,
    dep_total: int,
    k_max: int = THEORY_K_MAX,
    q: float = 0.01,
) -> dict[int, float]:
    """修复感知的依赖粒度可用性：A(k) = 1 - 期望丢失依赖数 / 依赖总数。"""
    losses = repair_aware_expected_losses(sequences, k_max=k_max, q=q)
    return {k: 1.0 - losses[k] / dep_total for k in range(1, k_max + 1)}


def request_hit_grouped(
    records: list[dict],
    chunk_tokens: int,
    max_context_tokens: int,
    q: float = 0.01,
    k_max: int = THEORY_K_MAX,
) -> dict[int, float]:
    """请求粒度命中的桶组共享模型（request-granular v2）。

    动机：贪心 top-k 放置使同一写入时刻完成的 chunk 共享同一组 k 个桶，
    它们"同生共死"——整组存活是同一个随机事件，而不是逐 chunk 独立。
    因此对一轮的依赖按【写入小时】分组，组内共享一次存活判定，
    组间近似独立：

        hit_pred_grouped(k) = (1/R) Σ_t Π_{g∈t 的写入小时组} (1 - x(h_g)^k)

    含跨界未写入 chunk 的轮次必然未命中（因子 0），与回放器口径一致。
    对比对象：逐 chunk 独立模型（dependency_exposures 的 request_hit_pred）
    显著高估损失；本模型应贴近贪心放置的实测；随机放置消融则应回落至
    逐 chunk 独立模型附近（假设 H2 的完整验证链）。
    """
    if not records:
        raise ValueError('records 不能为空')
    trace_start = parse_time(records[0]['request_time'])
    session_end: dict[int, int] = {}
    chunk_hour: dict[int, dict[int, int]] = {}
    excluded: set[int] = set()
    reads_total = 0
    product_sum = [0.0] * (k_max + 1)

    x_cache: dict[int, float] = {}

    def _x(h: int) -> float:
        v = x_cache.get(h)
        if v is None:
            v = 1.0 - (1.0 - q) ** h
            x_cache[h] = v
        return v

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
        prefix = int(record['prefix_tokens'])
        previous_end = session_end.get(root, 0)
        context_end = prompt + output

        n_required = prefix // chunk_tokens
        if n_required:
            reads_total += 1
            writes = chunk_hour.get(root, {})
            groups: set[int] = set()
            has_boundary = False
            for index in range(n_required):
                write_hour = writes.get(index)
                if write_hour is None:
                    has_boundary = True
                else:
                    groups.add(write_hour)
            if has_boundary:
                pass  # 整轮必然未命中，各 k 累加 0
            else:
                for k in range(1, k_max + 1):
                    prod = 1.0
                    for w_hour in groups:
                        prod *= 1.0 - _x(hour - w_hour) ** k
                    product_sum[k] += prod

        first = previous_end // chunk_tokens
        last = context_end // chunk_tokens
        if last > first:
            writes = chunk_hour.setdefault(root, {})
            for index in range(first, last):
                writes[index] = hour
        session_end[root] = context_end

    return {
        k: (product_sum[k] / reads_total if reads_total else 0.0)
        for k in range(1, k_max + 1)
    }
