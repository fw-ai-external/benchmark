from __future__ import annotations

import argparse
import json
import os

import pytest
from locust.stats import RequestStats

from load_test import (
    FireworksProvider,
    SystemOneDataset,
    parse_systemone_state_tokens_mix,
    systemone_option_key,
    systemone_summary_entries,
    validate_systemone_response,
)

LIMERICKS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "limericks.txt")
MODEL = "accounts/pyroworks/deployments/pkrpl2xp"


class RoundTripWordTokenizer:
    """Offline stand-in for a HF tokenizer: one token per whitespace-separated word."""

    def __init__(self) -> None:
        self._vocab: list[str] = []

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = []
        for word in text.split():
            self._vocab.append(word)
            ids.append(len(self._vocab) - 1)
        return ids

    def decode(self, ids: list[int]) -> str:
        return " ".join(self._vocab[i] for i in ids)


def _dataset(tokenizer=None, **overrides) -> SystemOneDataset:
    kwargs = dict(
        path=LIMERICKS,
        tokenizer=tokenizer,
        num_questions=3,
        num_options=5,
        state_tokens=768,
        question_tokens=48,
        unique_state=True,
        seed=0,
    )
    kwargs.update(overrides)
    return SystemOneDataset(**kwargs)


def _options(**overrides) -> argparse.Namespace:
    values = dict(
        systemone=True,
        rerank=False,
        embeddings=False,
        chat=True,
        stream=True,
        acceptance_probs_override=None,
        forced_generation_file=None,
        forced_generation_from_dataset=False,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def _response(question_ids: list[str], output_tokens: int = 0) -> dict:
    return {
        "model": MODEL,
        "answers": {
            qid: {"type": "choice", "choice": "option_a", "probabilities": {"option_a": 0.9, "option_b": 0.1}}
            for qid in question_ids
        },
        "usage": {"input_tokens": 812, "cached_input_tokens": 0, "output_tokens": output_tokens},
    }


def test_option_keys() -> None:
    assert [systemone_option_key(i) for i in (0, 1, 25, 26, 27)] == [
        "option_a",
        "option_b",
        "option_z",
        "option_aa",
        "option_ab",
    ]


@pytest.mark.parametrize("num_questions,num_options", [(1, 4), (3, 5), (16, 30)])
def test_payload_shape(num_questions: int, num_options: int) -> None:
    ds = _dataset(num_questions=num_questions, num_options=num_options)
    provider = FireworksProvider(MODEL, _options())
    prompt, _ = next(ds)
    payload = provider.format_payload(prompt, 0, None)

    assert provider.get_url() == "/v1/systemone"
    assert set(payload) == {"model", "state", "questions"}
    assert payload["model"] == MODEL
    assert isinstance(payload["state"], dict)
    assert list(payload["questions"]) == [f"q{i}" for i in range(num_questions)]
    for question in payload["questions"].values():
        assert question["type"] == "choice"
        assert isinstance(question["instructions"], str) and question["instructions"]
        assert list(question["criteria"]) == [systemone_option_key(j) for j in range(num_options)]
        assert all(isinstance(v, str) and v for v in question["criteria"].values())
    json.dumps(payload)


def test_heuristic_sizing_without_tokenizer() -> None:
    ds = _dataset(state_tokens=2000, question_tokens=64)
    prompt, reported_tokens = next(ds)
    state_chars = len(json.dumps(prompt["state"]))

    assert reported_tokens == ds.state_tokens
    assert 2000 <= ds.state_tokens <= 2000 * 1.15
    assert abs(state_chars / 4 - ds.state_tokens) <= 1
    for question in prompt["questions"].values():
        assert len(question["instructions"]) == 64 * 4


def test_tokenizer_sizing() -> None:
    tokenizer = RoundTripWordTokenizer()
    ds = _dataset(tokenizer=tokenizer, state_tokens=500, question_tokens=20)
    prompt, _ = next(ds)

    assert ds.state_tokens == len(tokenizer.encode(json.dumps(prompt["state"])))
    assert 500 <= ds.state_tokens <= 500 * 1.15
    for question in prompt["questions"].values():
        assert len(tokenizer.encode(question["instructions"])) == 20
    assert ds.question_tokens == [20, 20, 20]


def test_unique_state_nonce_differs_and_leads() -> None:
    ds = _dataset(unique_state=True)
    first, _ = next(ds)
    second, _ = next(ds)

    assert list(first["state"])[0] == "nonce"
    assert json.dumps(first["state"]).startswith('{"nonce": ')
    assert first["state"]["nonce"] != second["state"]["nonce"]
    first_rest = {k: v for k, v in first["state"].items() if k != "nonce"}
    second_rest = {k: v for k, v in second["state"].items() if k != "nonce"}
    assert first_rest == second_rest
    assert first["questions"] == second["questions"]


def test_fixed_state_reused_and_seeded() -> None:
    ds = _dataset(unique_state=False)
    first, _ = next(ds)
    second, _ = next(ds)

    assert json.dumps(first) == json.dumps(second)
    same_seed, _ = next(_dataset(unique_state=False))
    other_seed, _ = next(_dataset(unique_state=False, seed=1))
    assert json.dumps(same_seed) == json.dumps(first)
    assert json.dumps(other_seed["state"]) != json.dumps(first["state"])


def test_unique_and_fixed_states_same_size() -> None:
    assert _dataset(unique_state=True).state_tokens == _dataset(unique_state=False).state_tokens


def test_validate_and_parse_pass() -> None:
    ids = ["q0", "q1", "q2"]
    data = _response(ids)
    provider = FireworksProvider(MODEL, _options())

    assert validate_systemone_response(data, ids) is None
    out = provider.parse_output_json(data)
    assert out.prompt_tokens == 812
    assert out.completion_tokens == 0
    assert out.cached_tokens == 0
    assert out.text == "q0:option_a, q1:option_a, q2:option_a"


@pytest.mark.parametrize(
    "data",
    [
        _response(["q0", "q1"]),
        _response(["q0", "q1", "q2", "q3"]),
        _response(["q0", "q1", "x"]),
        {"error": {"message": "boom"}},
        {"answers": []},
        [],
    ],
)
def test_validate_fail(data) -> None:
    assert validate_systemone_response(data, ["q0", "q1", "q2"]) is not None


def test_fanout_output_tokens_parsed() -> None:
    out = FireworksProvider(MODEL, _options()).parse_output_json(_response(["q0"], output_tokens=3))

    assert out.completion_tokens == 3


def test_summary_fields_present() -> None:
    stats = RequestStats()
    for latency, packed in [(100, 1), (200, 1), (300, 0)]:
        stats.log_request("POST", "/v1/systemone", latency, 10)
        stats.log_request("METRIC", "total_latency", latency, 0)
        stats.log_request("METRIC", "input_tokens", 800, 0)
        stats.log_request("METRIC", "output_tokens", 0 if packed else 4, 0)
        stats.log_request("METRIC", "packed_fraction", packed, 0)
    stats.log_request("POST", "/v1/systemone", 50, 0)
    stats.log_error("POST", "/v1/systemone", "HTTP 500")

    entries = systemone_summary_entries(stats, num_questions=4)

    for key in ["requests", "failures", "questions_per_s", "total_latency", "input_tokens", "packed_fraction"]:
        assert key in entries
    assert entries["requests"] == 4
    assert entries["failures"] == 1
    assert entries["input_tokens"] == 800
    assert entries["packed_fraction"] == pytest.approx(2 / 3)
    assert entries["questions_per_s"] == pytest.approx(stats.entries[("total_latency", "METRIC")].total_rps * 4)


def test_summary_counts_requests_under_host_base_path() -> None:
    stats = RequestStats()
    stats.log_request("POST", "/inference/v1/systemone", 120, 10)
    stats.log_request("POST", "/inference/v1/systemone", 140, 10)
    stats.log_error("POST", "/inference/v1/systemone", "HTTP 503")
    stats.log_request("METRIC", "total_latency", 120, 0)

    entries = systemone_summary_entries(stats, num_questions=4)

    assert entries["requests"] == 2
    assert entries["failures"] == 1


def test_record_systemone_server_timings(monkeypatch) -> None:
    import load_test

    recorded = []
    monkeypatch.setattr(
        load_test, "add_custom_metric", lambda name, value, length_value=0: recorded.append((name, value))
    )
    load_test.record_systemone_server_timings(
        {"fireworks-prefill-duration": "0.022", "fireworks-prefill-queue-duration": "bad", "fireworks-other": "1"}
    )
    load_test.record_systemone_server_timings({"fireworks-prefill-queue-duration": ""})

    assert recorded == [("server_side_prefill_latency", pytest.approx(22.0))]


# --- --systemone-state-tokens-mix ---

_HISTOGRAM = {
    "source": "ignored extra field",
    "bins": [
        {"lo": 100, "hi": 500, "share": 0.2},
        {"lo": 500, "hi": 1500, "share": 0.5},
        {"lo": 1500, "hi": 3000, "share": 0.3},
        {"lo": 3000, "hi": 9000, "share": 0.0},
    ],
}


def test_state_mix_parse_spreads_bins_and_normalises() -> None:
    mix = parse_systemone_state_tokens_mix(json.dumps(_HISTOGRAM))
    sizes = [s for s, _, _ in mix]
    assert sizes == sorted(sizes)
    assert abs(sum(w for _, w, _ in mix) - 1) < 1e-9
    # 4 evenly spaced points per non-empty bin; the zero-share bin adds nothing
    assert len(mix) == 12
    assert sizes[0] == 150 and sizes[-1] == 2813
    assert max(sizes) < 3000
    # A bin's share is split evenly over its points
    assert abs(sum(w for s, w, _ in mix if 500 <= s < 1500) - 0.5) < 1e-9
    # Each point carries its bin's top as the largest state that stays in the bin
    assert {m for s, _, m in mix if 500 <= s < 1500} == {1500}


def test_state_mix_parse_cap_overhead_and_file(tmp_path) -> None:
    spec = dict(_HISTOGRAM, max_tokens=1000, overhead_tokens=100, points_per_bin=1)
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(spec))
    mix = parse_systemone_state_tokens_mix(f"@{path}")
    # [100,500) -> 300-100; [500,1500) capped to [500,1000) -> 750-100; [1500,3000) starts above the cap
    assert [s for s, _, _ in mix] == [200, 650]
    assert [round(w, 6) for _, w, _ in mix] == [round(0.2 / 0.7, 6), round(0.5 / 0.7, 6)]
    # The bins' tops (500, and the cap 1000) less the overhead
    assert [m for _, _, m in mix] == [400, 900]


def test_state_mix_parse_keeps_targets_below_the_overhead() -> None:
    # The parser doesn't know the smallest state; the dataset raises or rejects these (tests below)
    mix = parse_systemone_state_tokens_mix(
        json.dumps({"bins": [{"lo": 0, "hi": 10, "share": 1}], "overhead_tokens": 50, "points_per_bin": 2})
    )
    assert mix == [(-47, 0.5, -40), (-42, 0.5, -40)]


@pytest.mark.parametrize(
    "spec, message",
    [
        ("not json", "not valid JSON"),
        ({"bins": []}, "non-empty 'bins'"),
        ({"bins": [{"lo": 5, "hi": 5, "share": 1}]}, "0 <= lo < hi"),
        ({"bins": [{"lo": 0, "hi": 5, "share": -1}]}, "share must be >= 0"),
        ({"bins": [{"lo": 0, "hi": 5, "share": 0}]}, "no bin has a positive share"),
        ({"bins": [{"lo": 10, "hi": 20, "share": 1}], "max_tokens": 10}, "no bin has a positive share"),
        ({"bins": [{"lo": 0, "hi": 5, "share": 1}], "points_per_bin": 0}, "points_per_bin"),
        ({"bins": [{"lo": 0, "hi": 5, "share": "1"}]}, "'share' must be a number"),
        ({"bins": [{"lo": 0, "hi": 5, "share": 1}], "overhead_tokens": -1}, "overhead_tokens"),
    ],
)
def test_state_mix_parse_errors(spec, message) -> None:
    text = spec if isinstance(spec, str) else json.dumps(spec)
    with pytest.raises(ValueError, match="--systemone-state-tokens-mix") as e:
        parse_systemone_state_tokens_mix(text)
    assert message in str(e.value)


def _mix(*pairs) -> list[tuple[int, float, int]]:
    """(target, weight) pairs as parser triples, with bins wide enough not to bind."""
    return [(t, w, t * 2) for t, w in pairs]


@pytest.mark.parametrize("word_tokenizer", [False, True])
def test_state_mix_sizes_land_at_or_just_under_targets(word_tokenizer) -> None:
    tokenizer = RoundTripWordTokenizer() if word_tokenizer else None
    mix = _mix((300, 0.25), (1200, 0.5), (4000, 0.25))
    ds = _dataset(tokenizer=tokenizer, state_mix=mix)
    seen = {}
    for _ in range(300):
        payload, tokens = next(ds)
        assert tokens == ds.count_tokens(json.dumps(payload["state"]))
        seen[tokens] = payload
    assert len(seen) == 3
    for (target, _, _), actual in zip(mix, sorted(seen)):
        assert target - 3 <= actual <= target


@pytest.mark.parametrize("word_tokenizer", [False, True])
def test_state_mix_short_bin_stays_in_range(word_tokenizer) -> None:
    # A whole corpus section is ~55 tokens; a 12-20 token bin must not get one
    tokenizer = RoundTripWordTokenizer() if word_tokenizer else None
    probe = _dataset(tokenizer=tokenizer)
    smallest = probe.count_tokens(json.dumps({"nonce": "0" * 32}))
    lo, hi = smallest, smallest + 8
    mix = parse_systemone_state_tokens_mix(
        json.dumps({"bins": [{"lo": lo, "hi": hi, "share": 1}], "max_tokens": hi, "points_per_bin": 1})
    )
    ds = _dataset(tokenizer=tokenizer, state_mix=mix)
    for _ in range(20):
        payload, tokens = next(ds)
        assert tokens == ds.count_tokens(json.dumps(payload["state"]))
        assert lo <= tokens <= hi


def test_state_mix_target_below_smallest_state_is_raised_within_its_bin() -> None:
    probe = _dataset()
    smallest = probe.count_tokens(json.dumps({"nonce": "0" * 32}))
    # The overhead leaves a target of ~0, but the bin's top still has room for the bare nonce state
    mix = parse_systemone_state_tokens_mix(
        json.dumps({"bins": [{"lo": 100, "hi": 150 + smallest + 5, "share": 1}], "overhead_tokens": 150,
                    "points_per_bin": 1})
    )
    ds = _dataset(state_mix=mix)
    _, tokens = next(ds)
    assert smallest <= tokens <= mix[0][2]


def test_state_mix_rejects_bin_below_smallest_state() -> None:
    mix = parse_systemone_state_tokens_mix(
        json.dumps({"bins": [{"lo": 100, "hi": 150, "share": 0.1}, {"lo": 150, "hi": 2000, "share": 0.9}],
                    "overhead_tokens": 150})
    )
    with pytest.raises(ValueError, match="--systemone-state-tokens-mix: a bin allows states of at most 0 tokens"):
        _dataset(state_mix=mix)


def test_state_mix_shares_follow_weights() -> None:
    mix = _mix((200, 0.1), (600, 0.6), (1500, 0.3))
    ds = _dataset(state_mix=mix)
    sizes = {t[1]: target for t, (target, _, _) in zip(ds._mix[0], mix)}
    counts = {target: 0 for target, _, _ in mix}
    n = 10_000
    for _ in range(n):
        _, tokens = next(ds)
        counts[sizes[tokens]] += 1
    for target, weight, _ in mix:
        assert abs(counts[target] / n - weight) < 0.02
    # The mean reported for logs is the weighted mean of the template sizes
    expected = sum(w * t[1] for (_, w, _), t in zip(mix, ds._mix[0]))
    assert ds.state_tokens == round(expected)


def test_state_mix_states_stay_unique_and_lead_with_nonce() -> None:
    ds = _dataset(state_mix=_mix((400, 0.5), (900, 0.5)))
    nonces = set()
    for _ in range(50):
        payload, _ = next(ds)
        assert next(iter(payload["state"])) == "nonce"
        nonces.add(payload["state"]["nonce"])
    assert len(nonces) == 50


def test_state_mix_templates_shared_across_workers() -> None:
    tokenizer = RoundTripWordTokenizer()
    mix = _mix((500, 0.5), (1500, 0.5))
    a = _dataset(tokenizer=tokenizer, state_mix=mix, seed=1)
    b = _dataset(tokenizer=tokenizer, state_mix=mix, seed=2)
    for (sa, ta), (sb, tb) in zip(a._mix[0], b._mix[0]):
        assert sa is sb and ta == tb
    # Seeds still decide each worker's draw order
    draws_a = [next(a)[1] for _ in range(40)]
    draws_b = [next(b)[1] for _ in range(40)]
    assert draws_a != draws_b


def test_state_mix_same_seed_same_draws() -> None:
    mix = _mix((300, 0.3), (700, 0.7))
    a, b = _dataset(state_mix=mix, seed=7), _dataset(state_mix=mix, seed=7)
    assert [next(a)[1] for _ in range(30)] == [next(b)[1] for _ in range(30)]


def test_no_mix_unchanged() -> None:
    plain = _dataset()
    _, tokens = next(plain)
    assert tokens == plain.state_tokens
    assert plain._mix is None


def test_qps_drain_timeout_defaults() -> None:
    from load_test import qps_drain_timeout

    assert qps_drain_timeout(argparse.Namespace(qps_drain_timeout=7.5, request_timeout=60.0)) == 7.5
    assert qps_drain_timeout(argparse.Namespace(qps_drain_timeout=None, request_timeout=60.0)) == 65.0
    assert qps_drain_timeout(argparse.Namespace(qps_drain_timeout=None, request_timeout=0)) == 120.0


def test_timed_qps_end_drains_and_counts_unanswered_requests(monkeypatch) -> None:
    import types

    import gevent
    from load_test import InitTracker, LLMUser, RequestOutcomes

    fired, calls = [], []
    events = types.SimpleNamespace(request=types.SimpleNamespace(fire=lambda **kw: fired.append(kw)))
    runner = types.SimpleNamespace(stop=lambda: calls.append("stop"), quit=lambda: calls.append("quit"))
    options = argparse.Namespace(qps=2.0, replay_schedule=None, qps_drain_timeout=0.3, request_timeout=60.0)
    env = types.SimpleNamespace(parsed_options=options, events=events, runner=runner)
    monkeypatch.setattr(InitTracker, "environment", env)
    monkeypatch.setattr(InitTracker, "qps_closed", False)
    RequestOutcomes.reset()
    answered = LLMUser._paced_sends.spawn(gevent.sleep, 0.05)  # answers during the drain
    stuck = LLMUser._paced_sends.spawn(gevent.sleep, 30)  # never answers
    try:
        InitTracker._finish_timed_qps()
        assert InitTracker.qps_closed
        assert answered.successful() and stuck.dead
        assert RequestOutcomes.counts == {"unfinished": 1}
        assert len(fired) == 1
        assert fired[0]["name"] == "unfinished_at_run_end" and isinstance(fired[0]["exception"], RuntimeError)
        assert calls == ["stop", "quit"]
    finally:
        LLMUser._paced_sends.kill()
        RequestOutcomes.reset()
