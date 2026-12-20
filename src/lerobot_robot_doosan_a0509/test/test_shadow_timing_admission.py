from __future__ import annotations

import pytest

from lerobot_robot_doosan_a0509.task_c_handoff.shadow_timing_admission import (
    BOUNDED_SHADOW_TIMING_ADMISSION_PROFILE_ID,
    STRICT_SHADOW_TIMING_ADMISSION_PROFILE_ID,
    evaluate_shadow_control_timing,
)


def _timing(
    *,
    samples: int = 120,
    misses: int = 3,
    p95_ms: float = 30.0,
    max_ms: float = 36.75,
):
    return {
        "samples": samples,
        "deadline_miss_count": misses,
        "p50_ms": 0.2,
        "p95_ms": p95_ms,
        "p99_ms": 35.0,
        "max_ms": max_ms,
    }


def test_bounded_profile_accepts_observed_scheduler_jitter():
    result = evaluate_shadow_control_timing(
        _timing(),
        profile_id=BOUNDED_SHADOW_TIMING_ADMISSION_PROFILE_ID,
    )
    assert result.valid
    assert result.deadline_miss_fraction == pytest.approx(0.025)
    assert result.reasons == ()


def test_legacy_profile_still_requires_zero_deadline_misses():
    result = evaluate_shadow_control_timing(
        _timing(misses=1),
        profile_id=STRICT_SHADOW_TIMING_ADMISSION_PROFILE_ID,
    )
    assert not result.valid
    assert result.reasons == ("deadline_miss_count_exceeded",)


@pytest.mark.parametrize(
    ("timing", "reason"),
    (
        (_timing(samples=99), "timing_sample_count_below_minimum"),
        (_timing(misses=4), "deadline_miss_count_exceeded"),
        (_timing(samples=100, misses=4), "deadline_miss_fraction_exceeded"),
        (_timing(p95_ms=33.34), "p95_tick_duration_exceeded"),
        (_timing(max_ms=37.51), "max_tick_duration_exceeded"),
    ),
)
def test_bounded_profile_remains_fail_closed_outside_envelope(timing, reason):
    result = evaluate_shadow_control_timing(
        timing,
        profile_id=BOUNDED_SHADOW_TIMING_ADMISSION_PROFILE_ID,
    )
    assert not result.valid
    assert reason in result.reasons
