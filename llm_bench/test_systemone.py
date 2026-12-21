from __future__ import annotations

import argparse
import json
import math
import os

import pytest
from locust.stats import RequestStats

from load_test import (
    FireworksProvider,
    SystemOneDataset,
    build_systemone_dataset,
    parse_systemone_shape_mix,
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


# --- --systemone-shape-mix ---

# A --shape-mix profile as a production profile builder writes it: extra fields are ignored
_PROFILE = {
    "source": "ignored extra field",
    "seed": 3,
    "classes": [
        {"name": "short", "weight": 0.25, "prompt_tokens": 400},
        {
            "name": "long",
            "weight": 0.75,
            "prompt_tokens": 4000,
            "uncached_tokens_quantiles": {"p10": 1000, "p50": 3000, "p90": 8000},
        },
    ],
}


def test_shape_mix_fixed_class_is_one_size_at_its_weight() -> None:
    mix = parse_systemone_shape_mix(json.dumps({"classes": [{"weight": 2, "prompt_tokens": 900}]}))
    assert mix == [(900, 1.0)]


def test_shape_mix_quantile_class_keeps_its_mean_and_quantiles() -> None:
    mix = parse_systemone_shape_mix(json.dumps(_PROFILE))
    sizes = [s for s, _ in mix]
    assert sizes == sorted(sizes)
    assert abs(sum(w for _, w in mix) - 1) < 1e-9
    # The fixed class keeps its weight at its one size
    assert dict(mix)[400] == pytest.approx(0.25)
    # The quantile class spreads over strata and keeps prompt_tokens as its mean
    long = [(s, w / 0.75) for s, w in mix if s != 400]
    assert len(long) >= 16
    assert sum(s * w for s, w in long) == pytest.approx(4000, rel=0.01)
    # Its given quantiles hold: ~10% below p10, ~50% below p50, ~90% below p90
    for level, value in ((0.1, 1000), (0.5, 3000), (0.9, 8000)):
        assert sum(w for s, w in long if s < value) == pytest.approx(level, abs=0.02)


def test_shape_mix_matches_the_chat_strata() -> None:
    # The same strata and fit --shape-mix-sample-lengths uses for a class's uncached tokens
    from load_test import SHAPE_MIX_TAIL_VARIANTS, LengthQuantiles, sampling_strata

    cls = _PROFILE["classes"][1]
    points = tuple(sorted((float(k[1:]) / 100, float(v)) for k, v in cls["uncached_tokens_quantiles"].items()))
    bounds = sorted(set(sampling_strata(SHAPE_MIX_TAIL_VARIANTS)) | {q for q, _ in points})
    pairs = list(zip(bounds, bounds[1:]))
    dist = LengthQuantiles(points)
    dist.fit_mean(lambda d: sum((b - a) * d.average(a, b) for a, b in pairs) - cls["prompt_tokens"])
    expected = sorted(math.floor(dist.average(a, b) + 0.5) for a, b in pairs)
    mix = parse_systemone_shape_mix(json.dumps({"classes": [cls]}))
    assert [s for s, _ in mix] == sorted(set(expected))


def test_shape_mix_histogram_bins_as_classes(caplog) -> None:
    # A length histogram is one class per bin, each spanning its bin ({p0, p100}) at the bin's midpoint mean:
    # lengths are uniform within a bin and every bin keeps its share
    bins = [(100, 500, 0.2), (500, 1500, 0.5), (1500, 3000, 0.3)]
    spec = {
        "classes": [
            {"weight": w, "prompt_tokens": (lo + hi) // 2, "uncached_tokens_quantiles": {"p0": lo, "p100": hi}}
            for lo, hi, w in bins
        ]
    }
    with caplog.at_level("WARNING"):
        mix = parse_systemone_shape_mix(json.dumps(spec))
    assert "scaled" not in caplog.text
    for lo, hi, w in bins:
        inside = [(s, x) for s, x in mix if lo <= s <= hi]
        assert sum(x for _, x in inside) == pytest.approx(w, abs=1e-6)
        assert sum(s * x for s, x in inside) / w == pytest.approx((lo + hi) / 2, rel=0.01)


def test_shape_mix_overhead_and_file(tmp_path) -> None:
    path = tmp_path / "profile.json"
    path.write_text(
        json.dumps({"classes": [{"weight": 1, "prompt_tokens": 1000}, {"weight": 1, "prompt_tokens": 300}]})
    )
    assert parse_systemone_shape_mix(f"@{path}", overhead_tokens=150) == [(150, 0.5), (850, 0.5)]


def test_shape_mix_keeps_sizes_below_the_overhead() -> None:
    # The parser doesn't know the smallest state; the dataset raises these (test below)
    assert parse_systemone_shape_mix(json.dumps({"classes": [{"weight": 1, "prompt_tokens": 40}]}), 50) == [(-10, 1.0)]


def test_shape_mix_ignores_output_fields(caplog) -> None:
    spec = {
        "classes": [
            {
                "weight": 1,
                "prompt_tokens": 500,
                "generated_tokens": 80,
                "generated_tokens_quantiles": {"p50": 60},
                "reasoning_effort": "low",
            }
        ]
    }
    with caplog.at_level("WARNING"):
        assert parse_systemone_shape_mix(json.dumps(spec)) == [(500, 1.0)]
    assert "ignoring ['generated_tokens', 'generated_tokens_quantiles', 'reasoning_effort']" in caplog.text


@pytest.mark.parametrize(
    "spec, overhead, message",
    [
        ("not json", 0, "--systemone-shape-mix: not valid JSON"),
        ({"bins": [{"lo": 0, "hi": 5, "share": 1}]}, 0, "non-empty 'classes' list"),
        ({"classes": []}, 0, "non-empty 'classes' list"),
        ({"classes": [{"weight": 1, "prompt_tokens": 900, "cached_prompt_tokens": 100}]}, 0, "cached_prompt_tokens"),
        ({"classes": [{"weight": 1, "prompt_tokens": 900, "prefix_pool_size": 4}]}, 0, "share no prefix"),
        ({"classes": [{"weight": 1, "prompt_tokens": 900, "prefix_popularity": {"zipf": 1}}]}, 0, "share no prefix"),
        ({"classes": [{"weight": 0, "prompt_tokens": 900}]}, 0, "--systemone-shape-mix class weights must sum"),
        ({"classes": [{"weight": 1}]}, 0, "prompt_tokens"),
        ({"classes": [{"weight": 1, "prompt_tokens": 900}]}, -1, "--systemone-prompt-overhead-tokens"),
    ],
)
def test_shape_mix_errors(spec, overhead, message) -> None:
    text = spec if isinstance(spec, str) else json.dumps(spec)
    with pytest.raises(ValueError) as e:
        parse_systemone_shape_mix(text, overhead)
    assert message in str(e.value)


def _mix(*pairs) -> list[tuple[int, float]]:
    """(state size, weight) pairs, as the parser returns them."""
    return list(pairs)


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
    for (target, _), actual in zip(mix, sorted(seen)):
        assert target - 3 <= actual <= target


@pytest.mark.parametrize("word_tokenizer", [False, True])
def test_state_mix_short_size_gets_no_whole_section(word_tokenizer) -> None:
    # A whole corpus section is ~55 tokens; a state a few tokens over the bare nonce must not get one
    tokenizer = RoundTripWordTokenizer() if word_tokenizer else None
    probe = _dataset(tokenizer=tokenizer)
    smallest = probe.count_tokens(json.dumps({"nonce": "0" * 32}))
    ds = _dataset(tokenizer=tokenizer, state_mix=_mix((smallest + 8, 1.0)))
    for _ in range(20):
        payload, tokens = next(ds)
        assert tokens == ds.count_tokens(json.dumps(payload["state"]))
        assert smallest <= tokens <= smallest + 8


def test_state_mix_size_below_smallest_state_is_raised(caplog) -> None:
    probe = _dataset()
    smallest = probe.count_tokens(json.dumps({"nonce": "0" * 32}))
    with caplog.at_level("WARNING"):
        ds = _dataset(state_mix=_mix((-10, 0.1), (2000, 0.9)))
    assert "10.00% of requests draw a state under the smallest one" in caplog.text
    assert ds._mix[0][0][1] == smallest


def test_state_mix_shares_follow_weights() -> None:
    mix = _mix((200, 0.1), (600, 0.6), (1500, 0.3))
    ds = _dataset(state_mix=mix)
    sizes = {t[1]: target for t, (target, _) in zip(ds._mix[0], mix)}
    counts = {target: 0 for target, _ in mix}
    n = 10_000
    for _ in range(n):
        _, tokens = next(ds)
        counts[sizes[tokens]] += 1
    for target, weight in mix:
        assert abs(counts[target] / n - weight) < 0.02
    # The mean reported for logs is the weighted mean of the template sizes
    expected = sum(w * t[1] for (_, w), t in zip(mix, ds._mix[0]))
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


def test_state_mix_realized_mean_tracks_the_profile_at_small_n() -> None:
    # A heavy-tailed mix: 1% of requests are 50x the rest. Stratified draws cover every 1/1024 of the quantile range
    # once per 1024 requests, so their mean stays within ~2% of the design (i.i.d. draws: ~10% sd)
    mix = parse_systemone_shape_mix(
        json.dumps(
            {
                "classes": [
                    {"weight": 0.99, "prompt_tokens": 200, "uncached_tokens_quantiles": {"p0": 100, "p100": 300}},
                    {"weight": 0.01, "prompt_tokens": 10000, "uncached_tokens_quantiles": {"p0": 8000, "p100": 12000}},
                ]
            }
        )
    )
    for seed in range(5):
        ds = _dataset(state_mix=mix, seed=seed)
        sizes = [next(ds)[1] for _ in range(1024)]
        assert sum(sizes) / len(sizes) == pytest.approx(ds.state_tokens, rel=0.03)


def _mix_options(mix: dict, **overrides) -> argparse.Namespace:
    values = dict(
        tokenizer=None,
        systemone_shape_mix=json.dumps(mix),
        systemone_prompt_overhead_tokens=0,
        systemone_num_questions=2,
        systemone_num_options=3,
        systemone_state_tokens=768,
        systemone_question_tokens=48,
        systemone_unique_state=True,
        request_seed=None,
        shape_mix=None,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def test_state_mix_users_of_a_process_share_one_draw_stream() -> None:
    # Users send a few requests each: one stratified stream per process keeps the mix's mean, per-user ones don't
    options = _mix_options({"classes": [{"weight": 1, "prompt_tokens": 900, "uncached_tokens_quantiles": {"p0": 300}}]})
    a, b = build_systemone_dataset(options, seed=1), build_systemone_dataset(options, seed=2)
    assert a._mix_draws is b._mix_draws
    assert build_systemone_dataset(options, seed=1, worker_index=1)._mix_draws is not a._mix_draws
    assert build_systemone_dataset(_mix_options({"classes": [{"weight": 1, "prompt_tokens": 900}]}), 3)._mix_draws
    assert build_systemone_dataset(_mix_options({"classes": []}, systemone_shape_mix=None), 4)._mix is None


def test_state_mix_small_state_warning_is_logged_once_per_process(caplog) -> None:
    mix = _mix((-11, 0.2), (1200, 0.8))
    with caplog.at_level("WARNING"):
        for seed in range(3):
            _dataset(state_mix=mix, seed=seed)
    assert caplog.text.count("20.00% of requests draw a state under the smallest one") == 1
