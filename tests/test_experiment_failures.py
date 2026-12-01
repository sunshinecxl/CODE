"""测试每小时随机清空 2 个桶的确定性故障调度。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiments.failures import FailureSchedule


def test_failure_schedule_is_deterministic_and_distinct():
    a = FailureSchedule(n_buckets=200, per_hour=2, seed=42)
    b = FailureSchedule(n_buckets=200, per_hour=2, seed=42)
    for hour in (0, 5, 100):
        buckets_a = a.buckets_for_hour(hour)
        assert buckets_a == b.buckets_for_hour(hour)
        assert len(set(buckets_a)) == 2
        assert all(0 <= x < 200 for x in buckets_a)


def test_failure_schedule_changes_with_hour_and_seed():
    schedule = FailureSchedule(n_buckets=200, per_hour=2, seed=42)
    assert schedule.buckets_for_hour(0) != schedule.buckets_for_hour(1)
    other = FailureSchedule(n_buckets=200, per_hour=2, seed=1042)
    assert other.buckets_for_hour(0) != schedule.buckets_for_hour(0)
