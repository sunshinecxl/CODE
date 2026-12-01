"""单策略回放实验的核心逻辑（与真实推理服务解耦的可测仿真层）。

本模块回答的问题是：给定一份逐轮请求记录与副本策略，在 200 桶 L2、
贪心 top-k 放置、每小时故障 2 桶的条件下，系统会处理多少请求、
命中率/TTFT/可用性如何。真实 vLLM+LMCache 运行层负责产生同样的
chunk 事件与 KV 字节数，本层只做确定性的编排与指标统计。

关键语义（与已确认的实验方案一致）：
1. 每个逻辑小时先清空故障桶，再处理该小时的请求；
2. 完整前缀命中 = 本轮依赖的历史 chunk 全部仍至少存在一个副本；
3. 命中失败时，因故障丢失的历史 chunk 按其原属轮次的副本数立即重建；
4. 某个新 chunk 无法按既定副本数写入 -> 实验停止；该轮的读取/命中
   指标也不计入（“该轮不计成功”），但已写数据保留在桶中供审计；
5. 超过上下文上限的会话，从超限那一轮起整条跳过（共享排除清单）；
6. 可用性口径（v3 修正）：分母只含“此前已成功写入”的依赖。prefix 末尾
   的跨界 chunk（其最后一个 token 是上一轮 EOS，该位置的 KV 要等本轮
   prefill 把它作为输入计算后才存在，LMCache 此刻必然未存）从未被写入，
   是真实的缓存未命中（照常计入命中率分母），但不是故障损失：不计入
   可用性分母、不触发重建，待其在写入阶段正常完成后才进入后续轮次的
   可用性统计。v2 及之前把它误计为可用性损失并触发一次零写入“幻影
   重建”（test split 共 1,179 条此类依赖，占分母 0.0244%）。
"""
from __future__ import annotations

from array import array

from src.experiments.chunks import (
    completed_chunks_between,
    required_chunks_for_prefix,
)
from src.experiments.failures import FailureSchedule
from src.storage.cluster import BucketCluster
from src.trace.sessions import parse_time


class ReplayExperiment:
    """按时间顺序回放一份 trace，并输出单策略的完整指标。"""

    def __init__(
        self,
        records: list[dict],
        replica_policy,
        *,
        n_buckets: int,
        bucket_capacity_bytes: int,
        chunk_tokens: int,
        chunk_byte_size: int,
        failure_per_hour: int,
        failure_seed: int,
        max_context_tokens: int,
        prefill_tokens_per_second: float,
        load_seconds_per_chunk: float,
        ttft_intercept_seconds: float = 0.0,
        placement: str = 'greedy',
        repair_on_miss: bool = True,
        collect_ttft_samples: bool = False,
        collect_turn_records: bool = False,
        collect_placements: bool = False,
    ):
        """初始化回放状态。

        Args:
            records: 按 request_time 排序的逐轮记录，字段须包含
                session_root / request_time / prefix_tokens /
                prompt_tokens / output_length。
            replica_policy: replica_count(context) -> int 的副本策略。
            n_buckets / bucket_capacity_bytes: L2 桶数量与单桶容量。
            chunk_tokens: LMCache chunk 的 token 数。
            chunk_byte_size: 单个 chunk 的 KV 序列化字节数。
            failure_per_hour: 每逻辑小时清空的桶数（0 表示无故障）。
            failure_seed: 故障随机种子（六策略共享，保证可比）。
            max_context_tokens: 单请求上下文上限，超过则跳过该会话。
            prefill_tokens_per_second: prefill 吞吐，用于估算 TTFT。
            load_seconds_per_chunk: 命中时从 L2 读一个 chunk 的耗时。
            ttft_intercept_seconds: 每请求固定开销（调度/RPC/LMCache lookup
                地板延迟），来自真实服务最小二乘拟合的 intercept。
            placement: 桶放置模式（'greedy' 默认 / 'random' 消融），
                透传给 BucketCluster；random 模式以 failure_seed 派生
                确定性随机序列。
            repair_on_miss: True（默认）时读缺失 chunk 立即按原副本数重建；
                False 为无修复消融：缺失计入可用性损失但不重建，
                chunk 保持丢失态，后续读取持续计损——与无修复解析模型
                精确对应，用于量化修复机制的贡献。
            collect_ttft_samples: True 时逐请求记录 TTFT 样本（秒），
                结果附带 ttft_samples / cold_ttft_samples /
                hot_ttft_samples（array('d')，紧凑存储），供池化后
                计算 P50/P80/P90/P95/P99 等分位数；默认关闭，不影响
                其他实验的内存与标量指标口径。
            collect_turn_records: True 时逐请求记录
                (session_root, turn_index, deps_total, deps_ok, ttft)
                五元组（紧凑 array，结果附带 turn_records 字典），
                供会话级联合可用性与轮次拆分 TTFT 的离线聚合
                （src/experiments/session_availability.py）；
                默认关闭。deps_total/deps_ok 即 v3 口径的
                availability_total/availability_ok（只含已写入依赖）。
            collect_placements: True 时逐 chunk 记录初始放置
                (session_root, chunk_index, write_hour, replicas, buckets)，
                结果附带 placements 字典（buckets 为按 replicas 拉平的
                紧凑 array）。只记录 place_chunk 初始放置，不记录修复
                topup——会话级"原始 incarnation 存活"语义只需要初始放置。
                供放置感知的蒙特卡洛理论模型使用；默认关闭。
        """
        if not records:
            raise ValueError('records 不能为空')
        self.records = records
        self.replica_policy = replica_policy
        self.repair_on_miss = bool(repair_on_miss)
        self.cluster = BucketCluster(
            n_buckets, bucket_capacity_bytes,
            placement=placement, placement_seed=failure_seed)
        self.chunk_tokens = chunk_tokens
        self.chunk_byte_size = chunk_byte_size
        self.max_context_tokens = max_context_tokens
        self.prefill_tokens_per_second = prefill_tokens_per_second
        self.load_seconds_per_chunk = load_seconds_per_chunk
        self.ttft_intercept_seconds = ttft_intercept_seconds
        # failure_per_hour=0 时不创建调度器，避免非法参数
        self.failures = (
            FailureSchedule(n_buckets, failure_per_hour, failure_seed)
            if failure_per_hour > 0 else None
        )
        # 会话状态：上下文末尾 / 排除清单
        self._session_end: dict[int, int] = {}
        self._excluded_sessions: set[int] = set()
        # TTFT 逐请求采样（可选）：全量 / 冷请求 / 热请求
        self.collect_ttft_samples = bool(collect_ttft_samples)
        self._ttft_samples: list[float] = []
        self._ttft_cold_samples: list[float] = []
        self._ttft_hot_samples: list[float] = []
        # 逐请求埋点（可选）：会话级/轮次级离线聚合
        self.collect_turn_records = bool(collect_turn_records)
        self._tr_root = array('Q')      # session_root（uint64）
        self._tr_turn = array('I')      # turn_index
        self._tr_deps_total = array('I')
        self._tr_deps_ok = array('I')
        self._tr_ttft = array('d')      # TTFT（秒）
        # 逐 chunk 初始放置埋点（可选）：放置感知 MC 理论模型用
        self.collect_placements = bool(collect_placements)
        self._pl_root = array('Q')
        self._pl_index = array('I')
        self._pl_hour = array('I')
        self._pl_replicas = array('H')
        self._pl_buckets = array('H')   # 按 replicas 拉平

    def _chunk_id(self, session_root: int, chunk_index: int) -> str:
        """构造全局唯一 chunk 标识：会话根 + chunk 序号。"""
        return f'{session_root}:{chunk_index}'

    def _apply_failures(self, hour: int) -> None:
        """清空该逻辑小时命中的故障桶（桶可复用）。"""
        if self.failures is None:
            return
        for bucket in self.failures.buckets_for_hour(hour):
            self.cluster.clear_bucket(bucket)

    def run(self) -> dict:
        """执行完整回放并返回指标字典。"""
        trace_start = parse_time(self.records[0]['request_time'])
        metrics = {
            'stop_reason': 'trace_exhausted',
            'trace_exhausted': True,
            'processed_requests': 0,
            'skipped_over_context_requests': 0,
            'reads_total': 0,
            'full_prefix_hits': 0,
            'availability_dependency_total': 0,
            'availability_dependency_ok': 0,
            'new_chunks_stored': 0,
            'replica_writes': 0,
            'repaired_chunks': 0,
            'repair_replica_writes': 0,
            # v3：从未写入的跨界 chunk 依赖数（只进命中率分母，不进可用性分母）
            'boundary_unwritten_deps': 0,
            'loaded_tokens': 0,
            'computed_prompt_tokens': 0,
            'ttft_sum_seconds': 0.0,
            # 冷/热请求分项：冷请求=会话首个被处理的轮次（previous_end==0）
            'cold_requests': 0,
            'hot_requests': 0,
            'hot_reads': 0,
            'hot_prefix_hits': 0,
            'cold_ttft_sum_seconds': 0.0,
            'hot_ttft_sum_seconds': 0.0,
        }
        current_hour = None

        for record in self.records:
            # ---- 1) 逻辑小时边界：先故障，再处理本小时请求 ----
            request_hour = int(
                (parse_time(record['request_time']) - trace_start).total_seconds() // 3600
            )
            if current_hour is None:
                self._apply_failures(0)
                current_hour = 0
            while request_hour > current_hour:
                current_hour += 1
                self._apply_failures(current_hour)

            root = record['session_root']

            # ---- 2) 超上下文上限的会话：从超限轮起整条跳过 ----
            if root in self._excluded_sessions:
                metrics['skipped_over_context_requests'] += 1
                continue
            prompt = int(record['prompt_tokens'])
            output = int(record['output_length'])
            if prompt + output > self.max_context_tokens:
                self._excluded_sessions.add(root)
                metrics['skipped_over_context_requests'] += 1
                continue

            prefix = int(record['prefix_tokens'])
            previous_end = self._session_end.get(root, 0)
            context_end = prompt + output
            required = required_chunks_for_prefix(prefix, self.chunk_tokens)
            completed = completed_chunks_between(
                previous_end, context_end, self.chunk_tokens)

            # ---- 3) 读取阶段（临时记账，写入成功后才提交） ----
            turn = {
                'reads': 0,
                'hits': 0,
                'availability_total': 0,
                'availability_ok': 0,
                'loaded_tokens': 0,
                'loaded_chunks': 0,
                'repaired': 0,
                'repair_writes': 0,
                'boundary_unwritten': 0,
            }
            if required:
                turn['reads'] = 1
                missing = [
                    index for index in required
                    if not self.cluster.chunk_exists(self._chunk_id(root, index))
                ]
                # v3 口径修正：把 missing 分成“故障丢失”与“从未写入”两类。
                # 后者是 prefix 末尾的跨界 chunk（无既定副本数 ->
                # chunk_replicas 返回 0），只影响命中率，不进可用性分母。
                lost = [
                    index for index in missing
                    if self.cluster.chunk_replicas(self._chunk_id(root, index)) > 0
                ]
                never_written = len(missing) - len(lost)
                turn['availability_total'] = len(required) - never_written
                turn['availability_ok'] = turn['availability_total'] - len(lost)
                turn['boundary_unwritten'] = never_written
                if not missing:
                    turn['hits'] = 1
                    turn['loaded_chunks'] = len(required)
                    turn['loaded_tokens'] = len(required) * self.chunk_tokens
                elif self.repair_on_miss:
                    # 因故障丢失的历史 chunk 立即按原属轮次副本数重建
                    for index in lost:
                        chunk_id = self._chunk_id(root, index)
                        target = self.cluster.chunk_replicas(chunk_id)
                        decision = self.cluster.topup_chunk(
                            chunk_id, self.chunk_byte_size, target)
                        if not decision.success:
                            raise RuntimeError(f'历史 chunk 重建失败: {chunk_id}')
                        turn['repaired'] += 1
                        turn['repair_writes'] += len(decision.buckets)
                # repair_on_miss=False（无修复消融）：丢失只计入可用性损失，
                # 不重建、不命中，chunk 保持丢失态供后续持续计损。

            # ---- 4) 写入阶段：本轮新完成的 chunk 按策略副本数贪心放置 ----
            for index in completed:
                chunk_id = self._chunk_id(root, index)
                replicas = self.replica_policy.replica_count(
                    {'turn_identifier': record.get('turn_identifier'),
                     'session_root': root,
                     'turn_index': record.get('turn_index')})
                decision = self.cluster.place_chunk(
                    chunk_id, self.chunk_byte_size, replicas)
                if decision.success and self.collect_placements:
                    self._pl_root.append(root)
                    self._pl_index.append(index)
                    self._pl_hour.append(request_hour)
                    self._pl_replicas.append(len(decision.buckets))
                    self._pl_buckets.extend(decision.buckets)
                if not decision.success:
                    # 停止条件：本轮不计成功，读取/命中指标不提交
                    metrics['stop_reason'] = 'placement_failed'
                    metrics['trace_exhausted'] = False
                    return self._finalize(metrics)

            # ---- 5) 提交本轮指标 ----
            is_cold = previous_end == 0  # 会话首个被处理的轮次
            metrics['processed_requests'] += 1
            metrics['reads_total'] += turn['reads']
            metrics['full_prefix_hits'] += turn['hits']
            if is_cold:
                metrics['cold_requests'] += 1
            else:
                metrics['hot_requests'] += 1
                metrics['hot_reads'] += turn['reads']
                metrics['hot_prefix_hits'] += turn['hits']
            metrics['availability_dependency_total'] += turn['availability_total']
            metrics['availability_dependency_ok'] += turn['availability_ok']
            metrics['repaired_chunks'] += turn['repaired']
            metrics['repair_replica_writes'] += turn['repair_writes']
            metrics['boundary_unwritten_deps'] += turn['boundary_unwritten']
            metrics['loaded_tokens'] += turn['loaded_tokens']
            computed_tokens = prompt - turn['loaded_tokens']
            metrics['computed_prompt_tokens'] += computed_tokens
            # TTFT = 固定开销 + 未命中 token 的 prefill + 命中 chunk 的 L2 读取
            ttft = (
                self.ttft_intercept_seconds
                + computed_tokens / self.prefill_tokens_per_second
                + turn['loaded_chunks'] * self.load_seconds_per_chunk
            )
            metrics['ttft_sum_seconds'] += ttft
            if is_cold:
                metrics['cold_ttft_sum_seconds'] += ttft
            else:
                metrics['hot_ttft_sum_seconds'] += ttft
            if self.collect_ttft_samples:
                self._ttft_samples.append(ttft)
                if is_cold:
                    self._ttft_cold_samples.append(ttft)
                else:
                    self._ttft_hot_samples.append(ttft)
            if self.collect_turn_records:
                self._tr_root.append(root)
                self._tr_turn.append(int(record.get('turn_index') or 0))
                self._tr_deps_total.append(turn['availability_total'])
                self._tr_deps_ok.append(turn['availability_ok'])
                self._tr_ttft.append(ttft)
            for index in completed:
                metrics['new_chunks_stored'] += 1
                metrics['replica_writes'] += self.cluster.chunk_replicas(
                    self._chunk_id(root, index))
            self._session_end[root] = context_end

        return self._finalize(metrics)

    def _finalize(self, metrics: dict) -> dict:
        """派生比率指标并附带桶快照。"""
        result = dict(metrics)
        result['prefix_hit_rate'] = (
            result['full_prefix_hits'] / result['reads_total']
            if result['reads_total'] else 0.0
        )
        # 可用性分母只包含“此前已写入且本轮应复用”的依赖；冷启动不计。
        # 没有任何依赖时视为满分（无损失发生）。
        result['availability'] = (
            result['availability_dependency_ok'] / result['availability_dependency_total']
            if result['availability_dependency_total'] else 1.0
        )
        result['ttft_mean_seconds'] = (
            result['ttft_sum_seconds'] / result['processed_requests']
            if result['processed_requests'] else 0.0
        )
        # 冷/热请求派生指标：分母为 0 时记 0（无观测）
        result['cold_ttft_mean_seconds'] = (
            result['cold_ttft_sum_seconds'] / result['cold_requests']
            if result['cold_requests'] else 0.0
        )
        result['hot_ttft_mean_seconds'] = (
            result['hot_ttft_sum_seconds'] / result['hot_requests']
            if result['hot_requests'] else 0.0
        )
        result['hot_prefix_hit_rate'] = (
            result['hot_prefix_hits'] / result['hot_reads']
            if result['hot_reads'] else 0.0
        )
        if self.collect_ttft_samples:
            result['ttft_samples'] = array('d', self._ttft_samples)
            result['cold_ttft_samples'] = array('d', self._ttft_cold_samples)
            result['hot_ttft_samples'] = array('d', self._ttft_hot_samples)
        if self.collect_placements:
            result['placements'] = {
                'session_root': self._pl_root,
                'chunk_index': self._pl_index,
                'write_hour': self._pl_hour,
                'replicas': self._pl_replicas,
                'buckets': self._pl_buckets,
            }
        if self.collect_turn_records:
            result['turn_records'] = {
                'session_root': self._tr_root,
                'turn_index': self._tr_turn,
                'deps_total': self._tr_deps_total,
                'deps_ok': self._tr_deps_ok,
                'ttft_seconds': self._tr_ttft,
            }
        snapshot = self.cluster.snapshot()
        result['cluster'] = {
            key: value for key, value in snapshot.items()
            if key != 'bucket_used_bytes'
        }
        result['cluster']['bucket_used_bytes'] = snapshot['bucket_used_bytes']
        return result
