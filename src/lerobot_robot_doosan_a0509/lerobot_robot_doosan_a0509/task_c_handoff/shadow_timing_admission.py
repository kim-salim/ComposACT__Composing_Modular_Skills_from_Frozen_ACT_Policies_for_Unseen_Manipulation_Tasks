"""Versioned timing admission for command-free Task-C policy shadows.

The timing profile only classifies host-side scheduler jitter measured while a
recorded-observation policy shadow executes.  It never relaxes Bridge geometry,
fresh-prefix compatibility, command increments, ACK spans, or velocity limits.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping


STRICT_SHADOW_TIMING_ADMISSION_PROFILE_ID = (
    "a0509_shadow_zero_deadline_miss_v1"
)
BOUNDED_SHADOW_TIMING_ADMISSION_PROFILE_ID = (
    "a0509_shadow_bounded_jitter_30hz_v1"
)


@dataclass(frozen=True)
class ShadowTimingAdmissionProfile:
    profile_id: str
    control_hz: float
    minimum_samples: int
    max_deadline_miss_count: int
    max_deadline_miss_fraction: float
    max_tick_duration_ms: float | None
    max_p95_period_ratio: float | None

    def __post_init__(self) -> None:
        if not self.profile_id:
            raise ValueError("shadow timing profile_id must not be empty")
        if not math.isfinite(self.control_hz) or self.control_hz <= 0.0:
            raise ValueError("shadow timing control_hz must be finite and positive")
        if self.minimum_samples < 0:
            raise ValueError("shadow timing minimum_samples must be non-negative")
        if self.max_deadline_miss_count < 0:
            raise ValueError(
                "shadow timing max_deadline_miss_count must be non-negative"
            )
        if (
            not math.isfinite(self.max_deadline_miss_fraction)
            or not 0.0 <= self.max_deadline_miss_fraction <= 1.0
        ):
            raise ValueError(
                "shadow timing max_deadline_miss_fraction must be in [0, 1]"
            )
        for name, value in (
            ("max_tick_duration_ms", self.max_tick_duration_ms),
            ("max_p95_period_ratio", self.max_p95_period_ratio),
        ):
            if value is not None and (
                not math.isfinite(value) or value <= 0.0
            ):
                raise ValueError(f"shadow timing {name} must be positive")

    @property
    def period_ms(self) -> float:
        return 1000.0 / self.control_hz

    def to_record(self) -> dict[str, Any]:
        return {
            "schema_version": "a0509.shadow_timing_admission_profile.v1",
            **asdict(self),
            "period_ms": self.period_ms,
            "physical_validation_performed": False,
        }


@dataclass(frozen=True)
class ShadowTimingAdmissionResult:
    valid: bool
    reasons: tuple[str, ...]
    profile_id: str
    samples: int | None
    deadline_miss_count: int | None
    deadline_miss_fraction: float | None
    p95_ms: float | None
    max_ms: float | None

    def to_record(self) -> dict[str, Any]:
        value = asdict(self)
        value["reasons"] = list(self.reasons)
        return value


_PROFILES = {
    STRICT_SHADOW_TIMING_ADMISSION_PROFILE_ID: ShadowTimingAdmissionProfile(
        profile_id=STRICT_SHADOW_TIMING_ADMISSION_PROFILE_ID,
        control_hz=30.0,
        minimum_samples=0,
        max_deadline_miss_count=0,
        max_deadline_miss_fraction=0.0,
        max_tick_duration_ms=None,
        max_p95_period_ratio=None,
    ),
    BOUNDED_SHADOW_TIMING_ADMISSION_PROFILE_ID: ShadowTimingAdmissionProfile(
        profile_id=BOUNDED_SHADOW_TIMING_ADMISSION_PROFILE_ID,
        control_hz=30.0,
        minimum_samples=100,
        max_deadline_miss_count=3,
        max_deadline_miss_fraction=0.03,
        max_tick_duration_ms=37.5,
        max_p95_period_ratio=1.0,
    ),
}

SUPPORTED_SHADOW_TIMING_ADMISSION_PROFILE_IDS = frozenset(_PROFILES)


def get_shadow_timing_admission_profile(
    profile_id: str,
) -> ShadowTimingAdmissionProfile:
    try:
        return _PROFILES[str(profile_id)]
    except KeyError as exc:
        raise ValueError(
            f"unsupported shadow timing admission profile: {profile_id!r}"
        ) from exc


def _finite_number(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) and result >= 0.0 else None


def evaluate_shadow_control_timing(
    timing: object,
    *,
    profile_id: str = STRICT_SHADOW_TIMING_ADMISSION_PROFILE_ID,
) -> ShadowTimingAdmissionResult:
    """Evaluate a saved shadow timing summary without running a policy."""

    profile = get_shadow_timing_admission_profile(profile_id)
    if not isinstance(timing, Mapping):
        return ShadowTimingAdmissionResult(
            False,
            ("control_timing_missing",),
            profile.profile_id,
            None,
            None,
            None,
            None,
            None,
        )

    try:
        misses = int(timing.get("deadline_miss_count", -1))
    except (TypeError, ValueError):
        misses = -1
    if misses < 0:
        return ShadowTimingAdmissionResult(
            False,
            ("deadline_miss_count_invalid",),
            profile.profile_id,
            None,
            None,
            None,
            None,
            None,
        )

    # Legacy registries intentionally preserve their historical zero-miss
    # contract, including support for old summaries that only stored the count.
    if profile.profile_id == STRICT_SHADOW_TIMING_ADMISSION_PROFILE_ID:
        reasons = () if misses == 0 else ("deadline_miss_count_exceeded",)
        return ShadowTimingAdmissionResult(
            not reasons,
            reasons,
            profile.profile_id,
            None,
            misses,
            0.0 if misses == 0 else None,
            None,
            None,
        )

    try:
        samples = int(timing.get("samples", -1))
    except (TypeError, ValueError):
        samples = -1
    p95_ms = _finite_number(timing.get("p95_ms"))
    max_ms = _finite_number(timing.get("max_ms"))
    reasons_list: list[str] = []
    if samples < profile.minimum_samples:
        reasons_list.append("timing_sample_count_below_minimum")
    if samples >= 0 and misses > samples:
        reasons_list.append("deadline_miss_count_exceeds_samples")
    if misses > profile.max_deadline_miss_count:
        reasons_list.append("deadline_miss_count_exceeded")
    miss_fraction = None if samples <= 0 else misses / samples
    if (
        miss_fraction is None
        or miss_fraction > profile.max_deadline_miss_fraction + 1.0e-12
    ):
        reasons_list.append("deadline_miss_fraction_exceeded")
    if p95_ms is None:
        reasons_list.append("p95_ms_invalid")
    elif (
        profile.max_p95_period_ratio is not None
        and p95_ms
        > profile.period_ms * profile.max_p95_period_ratio + 1.0e-9
    ):
        reasons_list.append("p95_tick_duration_exceeded")
    if max_ms is None:
        reasons_list.append("max_ms_invalid")
    elif (
        profile.max_tick_duration_ms is not None
        and max_ms > profile.max_tick_duration_ms + 1.0e-9
    ):
        reasons_list.append("max_tick_duration_exceeded")

    reasons = tuple(reasons_list)
    return ShadowTimingAdmissionResult(
        not reasons,
        reasons,
        profile.profile_id,
        samples if samples >= 0 else None,
        misses,
        miss_fraction,
        p95_ms,
        max_ms,
    )
