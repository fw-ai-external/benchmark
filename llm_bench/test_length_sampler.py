from __future__ import annotations

import pytest

from load_test import LengthSampler


def test_uniform_cap_inside_the_range_truncates_it():
    sampler = LengthSampler("uniform", 1000, 1100, 0.3)
    samples = [sampler.sample() for _ in range(2000)]
    assert min(samples) >= 700 and max(samples) <= 1100


def test_uniform_cap_below_the_range_fails_at_construction():
    # [700, 1300] capped at 600 is empty: fail once at startup, not on every request
    with pytest.raises(ValueError, match="--max-tokens-cap 600 is below"):
        LengthSampler("uniform", 1000, 600, 0.3)
