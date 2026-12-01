"""实验结果汇总与 README 表格渲染。

该模块只做“纯函数式”的结果格式化：
- 输入是 runner 产出的策略级聚合摘要；
- 输出是可直接写入 README 的 Markdown 表格。
不在模块内做任何 IO，方便单测与后续扩展（例如生成 CSV/HTML）。
"""
from __future__ import annotations

from typing import Mapping

from src.common.config import CHUNK_TOKENS
from src.experiments.chunks import chunk_bytes


# README 主表的表头顺序；新增指标时在这里追加列即可。
_TABLE_COLUMNS = (
    '策略',
    '运行次数',
    '处理请求数(均值)',
    '前缀命中率',
    '可用性',
    'TTFT(s,均值)',
    '修复块数(均值)',
    '存储节省(vs fixed_3)',
    '停止原因',
)

# 冷/热请求明细表的表头顺序
_COLD_HOT_COLUMNS = (
    '策略',
    '冷请求数(均值)',
    '热请求数(均值)',
    '热请求命中率',
    '冷TTFT(s)',
    '热TTFT(s)',
)


def _fmt_percent(value: float) -> str:
    """把 0~1 的比例格式化为百分数字符串。"""
    return f'{value * 100:.2f}%'


def strategy_summary_row(
    strategy: str,
    summary: Mapping[str, object],
    baseline: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """把一个策略的聚合摘要转换成 README 表格行。

    Args:
        strategy: 策略名，如 fixed_2 / lightgbm。
        summary: aggregate_results() 的输出。
        baseline: 用于计算存储节省的基线摘要；通常为 fixed_3。
            传 None 时不计算节省，值为 None。

    Returns:
        表格行字典；键与 _TABLE_COLUMNS 一致。
    """
    availability = float(summary['availability_mean'])
    row = {
        '策略': strategy,
        '运行次数': int(summary['runs']),
        '处理请求数(均值)': f"{float(summary['processed_requests_mean']):.1f}",
        '前缀命中率': _fmt_percent(float(summary['prefix_hit_rate_mean'])),
        '可用性': _fmt_percent(availability),
        'TTFT(s,均值)': f"{float(summary['ttft_mean_seconds_mean']):.6f}",
        # 旧结果文件可能缺少该字段：None 在渲染时显示为 N/A
        '修复块数(均值)': (
            f"{float(summary['repaired_chunks_mean']):.1f}"
            if 'repaired_chunks_mean' in summary else None),
        '存储节省(vs fixed_3)': None,
        '停止原因': ', '.join(map(str, summary.get('stop_reasons', []))),
    }
    if baseline is not None:
        # storage_saving 需要 replica_writes 和 chunk_byte_size。
        from src.experiments.runner import storage_saving
        result = {
            'replica_writes': summary['replica_writes_mean'],
            'chunk_byte_size': summary.get('chunk_byte_size', chunk_bytes(CHUNK_TOKENS)),
        }
        baseline_result = {
            'replica_writes': baseline['replica_writes_mean'],
            'chunk_byte_size': baseline.get('chunk_byte_size', chunk_bytes(CHUNK_TOKENS)),
        }
        row['存储节省(vs fixed_3)'] = storage_saving(result, baseline_result)
    return row


def apply_ttft_calibration(
    results: Mapping[str, Mapping[str, object]],
    fitted: Mapping[str, float],
    *,
    chunk_tokens: int = CHUNK_TOKENS,
) -> dict[str, dict[str, object]]:
    """用实测校准参数重算各策略的平均 TTFT（不修改入参，返回新字典）。

    公式与回放中的解析模型一致：
        ttft = computed_prompt_tokens / prefill_rate
               + (loaded_tokens / chunk_tokens) * load_seconds_per_chunk

    Args:
        results: {策略名: 聚合摘要}，摘要须含 computed_prompt_tokens_mean /
            loaded_tokens_mean / ttft_mean_seconds_mean。
        fitted: fit_ttft_model 的输出（prefill_tokens_per_second /
            load_seconds_per_chunk）。
        chunk_tokens: chunk 的 token 数，默认取全局配置。

    Returns:
        新字典；每个摘要的 ttft_mean_seconds_mean 被重算值替换，
        其余字段原样保留。缺少必要字段的策略原样跳过。
    """
    rate = float(fitted['prefill_tokens_per_second'])
    per_chunk = float(fitted['load_seconds_per_chunk'])
    intercept = float(fitted.get('intercept_seconds', 0.0))
    calibrated: dict[str, dict[str, object]] = {}
    for strategy, summary in results.items():
        if not all(k in summary for k in (
            'computed_prompt_tokens_mean', 'loaded_tokens_mean')):
            calibrated[strategy] = dict(summary)
            continue
        computed = float(summary['computed_prompt_tokens_mean'])
        loaded = float(summary['loaded_tokens_mean'])
        new_summary = dict(summary)
        new_summary['ttft_mean_seconds_mean'] = (
            intercept + computed / rate + (loaded / chunk_tokens) * per_chunk
        )
        calibrated[strategy] = new_summary
    return calibrated


def render_readme_table(
    results: Mapping[str, Mapping[str, object]],
    strategies: tuple[str, ...],
) -> str:
    """渲染策略结果 Markdown 表格；缺失策略标记为“未运行”。

    Args:
        results: {策略名: 聚合摘要}。只包含已经真实运行过的策略。
        strategies: 需要在表格中出现的策略顺序，通常为 config.STRATEGIES。

    Returns:
        Markdown 文本，包含表头与每个策略一行。
    """
    baseline = results.get('fixed_3')
    lines = [
        '| ' + ' | '.join(_TABLE_COLUMNS) + ' |',
        '| ' + ' | '.join(['---'] * len(_TABLE_COLUMNS)) + ' |',
    ]
    for strategy in strategies:
        summary = results.get(strategy)
        if summary is None:
            lines.append(
                '| ' + ' | '.join(
                    [strategy, '未运行'] + [''] * (len(_TABLE_COLUMNS) - 2)) + ' |'
            )
            continue
        row = strategy_summary_row(strategy, summary, baseline=baseline)
        cells = []
        for column in _TABLE_COLUMNS:
            value = row[column]
            if value is None:
                cells.append('N/A')
            elif isinstance(value, float):
                cells.append(f'{value:.4f}')
            else:
                cells.append(str(value))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def render_cold_hot_table(
    results: Mapping[str, Mapping[str, object]],
    strategies: tuple[str, ...],
) -> str:
    """渲染冷/热请求明细 Markdown 表格；缺失策略标记为“未运行”。

    冷请求 = 会话首个被处理的轮次；热请求 = 后续轮次。
    热请求命中率的分母是热请求中实际产生 prefix 读取的轮数
    （热请求 prefix 不足一个 chunk 时不产生读取）。

    Args:
        results: {策略名: 聚合摘要}，摘要须含 cold/hot 相关 *_mean 字段。
        strategies: 需要在表格中出现的策略顺序。

    Returns:
        Markdown 文本；缺少冷/热字段的策略显示为“无数据”（例如旧版
        结果文件）。
    """
    lines = [
        '| ' + ' | '.join(_COLD_HOT_COLUMNS) + ' |',
        '| ' + ' | '.join(['---'] * len(_COLD_HOT_COLUMNS)) + ' |',
    ]
    required = (
        'cold_requests_mean', 'hot_requests_mean', 'hot_prefix_hit_rate_mean',
        'cold_ttft_mean_seconds_mean', 'hot_ttft_mean_seconds_mean',
    )
    for strategy in strategies:
        summary = results.get(strategy)
        if summary is None:
            lines.append('| ' + ' | '.join(
                [strategy, '未运行'] + [''] * (len(_COLD_HOT_COLUMNS) - 2)) + ' |')
            continue
        if any(field not in summary for field in required):
            lines.append('| ' + ' | '.join(
                [strategy, '无数据'] + [''] * (len(_COLD_HOT_COLUMNS) - 2)) + ' |')
            continue
        cells = [
            strategy,
            f"{float(summary['cold_requests_mean']):.1f}",
            f"{float(summary['hot_requests_mean']):.1f}",
            _fmt_percent(float(summary['hot_prefix_hit_rate_mean'])),
            f"{float(summary['cold_ttft_mean_seconds_mean']):.6f}",
            f"{float(summary['hot_ttft_mean_seconds_mean']):.6f}",
        ]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)
