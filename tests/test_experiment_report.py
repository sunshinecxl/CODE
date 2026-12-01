"""测试 README 报告生成：真实结果表格 + 未运行策略标记。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments.report import render_readme_table, strategy_summary_row


def _summary(**overrides):
    base = {
        'runs': 3, 'processed_requests_mean': 100.0,
        'prefix_hit_rate_mean': 0.5, 'availability_mean': 0.9995,
        'ttft_mean_seconds_mean': 0.123, 'replica_writes_mean': 200.0,
        'chunk_byte_size': 1081344,
        'stop_reasons': ['trace_exhausted'] * 3,
    }
    base.update(overrides)
    return base


def test_strategy_summary_row_formats_metrics():
    fixed3 = _summary(replica_writes_mean=300.0)
    fixed2 = _summary(replica_writes_mean=200.0)
    row = strategy_summary_row('fixed_2', fixed2, baseline=fixed3)
    assert row['策略'] == 'fixed_2'
    assert row['运行次数'] == 3
    assert row['处理请求数(均值)'] == '100.0'
    assert row['前缀命中率'] == '50.00%'
    assert row['可用性'] == '99.95%'
    assert abs(row['存储节省(vs fixed_3)'] - 1/3) < 1e-9


def test_render_readme_table_marks_missing_strategies_as_not_run():
    results = {'fixed_2': _summary()}
    text = render_readme_table(results, strategies=('fixed_2', 'fixed_3', 'lightgbm'))
    assert '| fixed_2 |' in text
    assert '| fixed_3 | 未运行 |' in text
    assert '| lightgbm | 未运行 |' in text
    assert '前缀命中率' in text and '可用性' in text
    assert 'TTFT' in text and '存储节省' in text


def test_apply_ttft_calibration_recomputes_mean_ttft_without_mutation():
    """主表 TTFT 应能用 full 校准参数重算，且不修改原摘要。"""
    from src.experiments.report import apply_ttft_calibration

    summaries = {
        'fixed_2': {
            'ttft_mean_seconds_mean': 0.182597,
            'computed_prompt_tokens_mean': 296026461.0,
            'loaded_tokens_mean': 1223907328.0,
        },
        'fixed_3': {
            'ttft_mean_seconds_mean': 0.182856,
            'computed_prompt_tokens_mean': 292028509.0,
            'loaded_tokens_mean': 1227905280.0,
        },
    }
    fitted = {
        'prefill_tokens_per_second': 5622.774000394831,
        'load_seconds_per_chunk': 0.04500734517722026,
    }
    calibrated = apply_ttft_calibration(summaries, fitted)

    for strategy, summary in summaries.items():
        expected = (
            summary['computed_prompt_tokens_mean'] / fitted['prefill_tokens_per_second']
            + (summary['loaded_tokens_mean'] / 256) * fitted['load_seconds_per_chunk']
        )
        assert abs(calibrated[strategy]['ttft_mean_seconds_mean'] - expected) < 1e-9
    # 原始摘要不能被原地修改，保证可追溯
    assert summaries['fixed_2']['ttft_mean_seconds_mean'] == 0.182597
    assert summaries['fixed_3']['ttft_mean_seconds_mean'] == 0.182856


def test_apply_ttft_calibration_preserves_other_fields():
    from src.experiments.report import apply_ttft_calibration

    summaries = {
        'fixed_2': {
            'runs': 3,
            'availability_mean': 0.9987,
            'ttft_mean_seconds_mean': 0.18,
            'computed_prompt_tokens_mean': 100000.0,
            'loaded_tokens_mean': 5120.0,
        },
    }
    fitted = {'prefill_tokens_per_second': 20000.0, 'load_seconds_per_chunk': 0.01}
    calibrated = apply_ttft_calibration(summaries, fitted)
    assert calibrated['fixed_2']['runs'] == 3
    assert calibrated['fixed_2']['availability_mean'] == 0.9987
    assert calibrated['fixed_2']['ttft_mean_seconds_mean'] != 0.18


def test_strategy_summary_row_includes_repaired_chunks():
    """主表行应包含修复块数（均值，向下取整展示为带 1 位小数的数值）。"""
    summary = _summary(repaired_chunks_mean=6277.0)
    row = strategy_summary_row('fixed_2', summary)
    assert row['修复块数(均值)'] == '6277.0'


def test_render_readme_table_missing_strategy_row_matches_column_count():
    """未运行策略行的空单元格数量应与表头列数一致。"""
    text = render_readme_table({}, strategies=('fixed_2',))
    header = text.splitlines()[0]
    missing_row = text.splitlines()[2]
    assert header.count('|') == missing_row.count('|')


def test_render_cold_hot_table_formats_per_strategy_rows():
    """冷/热明细表：冷/热请求数、热请求命中率、冷/热 TTFT。"""
    from src.experiments.report import render_cold_hot_table
    results = {
        'fixed_2': _summary(
            cold_requests_mean=100.0, hot_requests_mean=900.0,
            hot_reads_mean=850.0, hot_prefix_hits_mean=800.0,
            hot_prefix_hit_rate_mean=0.9412,
            cold_ttft_mean_seconds_mean=0.5, hot_ttft_mean_seconds_mean=0.1,
        ),
    }
    text = render_cold_hot_table(results, strategies=('fixed_2', 'fixed_3'))
    lines = text.splitlines()
    assert '冷请求数(均值)' in lines[0]
    assert '热请求命中率' in lines[0]
    assert '冷TTFT(s)' in lines[0] and '热TTFT(s)' in lines[0]
    assert '| fixed_2 | 100.0 | 900.0 | 94.12% | 0.500000 | 0.100000 |' in text
    assert '| fixed_3 | 未运行 |' in text
