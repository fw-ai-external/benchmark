"""Compare two sets of llm_bench summaries (A = without a change, B = with it) from their --summary-file CSVs.

    python -m llm_bench.compare --a A1.csv [A2.csv ...] --b B1.csv [B2.csv ...] [--min-noise 0.03] \\
        [--min-repeats 3] [--restarted-between-runs] [--expected-difference NAME ...] [--json out.json] \\
        [--markdown out.md]
    python -m llm_bench.compare --recipe A1.csv [A2.csv ...] [--json recipe.json]

--recipe prints, for a baseline's runs, each pair's `--request-seed s_i --warmup-requests N_i` (what every later
variant run must use to be paired with it) and the workload identity it must match; it refuses a baseline with a
repeated or missing seed or count or with runs of different workloads. --restarted-between-runs turns the
same-endpoint warning into a note (below).

The runs are paired: run i uses its own request seed s_i on both sides, A_i warms up to the hit-rate target (and prints
its N_i), B_i is given --request-seed s_i --warmup-requests N_i, and the runs go A1, B1, A2, B2 ... A repeat with
the same seed would resend the first run's exact prompts into the cache the first run left and read as a better hit
rate and TTFT. The rows of --a and of --b (every row is a run, files read in order) are paired in order. Within a pair
the request seed and the warm-up requests must match; across all the runs the workload files' sha256, the options
that change the traffic (replayed pod, retiming, arrival process, -t, corpus, tokenizer, output mode, chat mode ...),
the target rate and the llm_bench version must match; and the seeds must differ from pair to pair. Otherwise this
refuses (exit 2) and says which differ. Rows that are not measured runs (a --prefix-fill step) are ignored, and said so.

--expected-difference NAME (repeatable) declares a difference between A and B so the comparison is of A vs B under it:
a workload option name (e.g. shape_mix_sample_lengths, qps_distribution; run_time_s for -t), `workload` (the workload
files' sha), `rate` (the target rate) or `version`. A declared item must be constant within each side and differ
between them, every other item still matches exactly (an undeclared difference refuses and is named), a declared name
that does not differ is an error, an unknown name is an error listing the valid ones. Under `workload` or an option,
B's warm-up requests differ from A's (the same count, different traffic), which is noted. The output lists each
declared name with A's and B's values (JSON: declared_differences). With --recipe it names what the variant is
expected to differ in.

Else each metric's verdict comes from the paired relative deltas (A_i vs B_i): their mean against a noise floor of
max(--min-noise, the spread (max - min) of the per-pair deltas). Inside the floor it reads "same", unless the floor is
over twice --min-noise, when the pairs are too noisy to say ("inconclusive (noisy pairs)"). --min-noise is a relative
floor for the metrics compared as a relative change and an absolute one (in points) for a fraction such as the hit
rate. --min-repeats (3) counts the pairs a judgement rests on: with fewer, that judgement reads "inconclusive (too few
repeats)", the deltas still reported. Failures are the exception: judged exactly, pair by pair, with no noise floor,
so any increase (or decrease) is reported even with few pairs, labelled "(fact; too few pairs for the noise
judgement)". A pair whose baseline is 0 is set aside: if B is not 0 there it reads "different" (B higher, with its
direction), and the other pairs keep their own judgement ("other pairs: ..."); at 0 in both it is left out of the
statistics ("0 in both"). Each metric's floor and where it came from, and every pair's delta, are reported.
A run that failed its delivery check or its --max-fail-ratio, had failed warm-up requests or never had its delivery
checked (the check was off) makes compare exit 3 and name the run; --allow-flagged compares anyway (the run is flagged
in the output and is still in the figures). --recipe refuses a flagged baseline the same way. Identity (seeds, counts, shas, versions,
option hashes) is compared as exact strings, only the target rate with a tolerance.
A percentile's floor is at least one bin of the response-time rounding Locust applies (1 ms below 100 ms, 10 below
1,000, 100 below 10,000, 1,000 above) over the value: 1,500 vs 1,400 ms is one bin, not a change. If A and B were sent
to the same host (the summaries' Target Host) it warns in every output: B's requests are A's, and they hit the cache
A filled unless the server was restarted between runs, so it is not a valid A/A. Exit 0 compared, 2 refused, 3 flagged runs (without --allow-flagged), 1 error.

For a trustworthy comparison run at least 3 pairs, alternating A and B, not alongside other load; P99 is the noisiest
figure.
"""

import argparse
import csv
import json
import math
import re
import sys
from typing import Any, Optional

# Summary columns (llm_bench's pretty names) that make up a run's workload identity: (column, label)
IDENTITY = [
    ("Workload Sha256", "workload file sha256"),
    ("Workload Options Sha256", "workload options"),
    ("Request Seed", "request seed"),
    ("Warmup Requests", "warm-up requests"),
    ("Target Qps", "rate (target QPS)"),
    ("Llm Bench Version", "llm_bench version"),
]

# (column, higher is better, kind): kind "rel" compares as a relative change, "abs" as a difference (fractions)
METRICS = [
    ("Qps", True, "rel"),
    ("Delivered Qps", True, "rel"),
    ("P50 Time To First Token", False, "rel"),
    ("P90 Time To First Token", False, "rel"),
    ("P99 Time To First Token", False, "rel"),
    ("Latency Per Token", False, "rel"),
    ("P50 Total Latency", False, "rel"),
    ("P90 Total Latency", False, "rel"),
    ("P99 Total Latency", False, "rel"),
    ("Measured Hit Rate", True, "abs"),
    ("Fail Ratio", False, "abs"),
    ("Requests Failed", False, "rel"),
]


def _not_measured(row: dict[str, str]) -> Optional[str]:
    """Why a summary row isn't a measured run (a --prefix-fill step, a --prefix-reuse-probe), else None."""
    if row.get("Mode") == "prefix_fill":
        return "a --prefix-fill step"
    if row.get("Prefix Reuse Probe Points"):
        return "a --prefix-reuse-probe step"
    return None


def read_rows(paths: list[str], ignored: Optional[list[str]] = None) -> list[dict[str, str]]:
    """The measured rows of the summary CSVs; the others are left out and described in `ignored`."""
    rows: list[dict[str, str]] = []
    for path in paths:
        with open(path, newline="") as f:
            for n, row in enumerate(csv.DictReader(f), 1):
                why = _not_measured(row)
                if why is None:
                    rows.append(row)
                elif ignored is not None:
                    ignored.append(f"{path} row {n}: {why}")
    if not rows:
        raise ValueError(f"no measured summary rows in {', '.join(paths)}")
    return rows


def _same(a: str, b: str, column: str = "") -> bool:
    """Whether two identity values agree: exactly, as strings (a seed, a count, a sha, a version, an options hash:
    isclose would call seeds 3000000000 and 3000000002 equal). Only the target rate, a float, takes a tolerance."""
    if column == "Target Qps":
        try:
            return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
        except ValueError:
            pass
    return a.strip() == b.strip()


def _option_differences(a: dict[str, str], b: dict[str, str], ignore: tuple = ()) -> str:
    """Which workload options differ, from the summaries' Workload Options JSON (empty when it isn't there)."""
    try:
        va, vb = json.loads(a.get("Workload Options", "")), json.loads(b.get("Workload Options", ""))
    except ValueError:
        return ""
    return ", ".join(
        f"{k}: A {va.get(k)!r} vs B {vb.get(k)!r}"
        for k in sorted(set(va) | set(vb))
        if va.get(k) != vb.get(k) and k not in ignore
    )


# Identity that must match across every run of both sides, and the columns that must match within a pair
SHARED_IDENTITY = [i for i in IDENTITY if i[0] not in ("Request Seed", "Warmup Requests")]
PAIR_IDENTITY = [i for i in IDENTITY if i[0] in ("Request Seed", "Warmup Requests")]


# What `--expected-difference` takes: the workload options (llm_bench's WORKLOAD_OPTIONS, and -t as run_time_s; a test
# keeps this list equal to llm_bench's) and the names of the other identity items.
WORKLOAD_OPTION_NAMES = (
    "replay_pod replay_pods replay_pod_index replay_retime replay_retime_min_parent_gap replay_template_subtraction "
    "replay_pool_prefix replay_late_rows qps qps_distribution qps_cv2 qps_dispersion qps_modulation_window "
    "qps_max_lateness shape_mix_corpus shape_mix_instruction shape_mix_output_mode shape_mix_sample_lengths "
    "shape_mix_tail_variants tokenizer chat chat_head_tokens prefix_popularity_zipf prefix_restore_boundary "
    "prefix_reuse_overhang served_model_config max_tokens max_tokens_cap max_tokens_distribution max_tokens_range "
    "prompt_tokens reasoning_effort temperature top_k n stream ignore_eos force_min_tokens logprobs cancel_rate "
    "lora_adapters run_time_s"
).split()
# The names of the identity columns: `workload` (the workload files' sha: two mix files or schedules), `rate` (the
# target rate; the `qps` option is the same difference) and `version` (llm_bench's)
IDENTITY_NAMES = {"workload": "Workload Sha256", "rate": "Target Qps", "version": "Llm Bench Version"}
VALID_DIFFERENCE_NAMES = sorted(set(WORKLOAD_OPTION_NAMES) | set(IDENTITY_NAMES))


def unknown_differences(declared: list[str]) -> list[str]:
    return [name for name in declared if name not in VALID_DIFFERENCE_NAMES]


def _declared_column(column: str, declared: set) -> bool:
    """Whether an identity column may differ between A and B because its name was declared."""
    for name, col in IDENTITY_NAMES.items():
        if col == column and (name in declared or (name == "rate" and "qps" in declared)):
            return True
    return False


def _options_of(row: dict[str, str]) -> Optional[dict]:
    try:
        options = json.loads(row.get("Workload Options", ""))
    except ValueError:
        return None
    return options if isinstance(options, dict) else None


def _option_declared(key: str, declared: set) -> bool:
    return key in declared or (key == "qps" and "rate" in declared)


def check_identity(
    a: list[dict[str, str]], b: list[dict[str, str]], declared: tuple = ()
) -> tuple[list[str], list[str]]:
    """(why the runs can't be compared, declared differences that are not there). Both empty when they can: unequal
    counts (they are paired in order), a pair whose seed or warm-up requests differ, a seed repeated across pairs, or a
    workload identity that differs anywhere but in what was declared (`--expected-difference`): a declared item
    must be constant within each side and differ between them, and every other item matches exactly."""
    if len(a) != len(b):
        return [f"A has {len(a)} run(s) and B {len(b)}: runs are paired in order (A_i with B_i)"], []
    declared = set(declared)
    problems, absent = [], []
    for column, label in PAIR_IDENTITY:
        for i, (ra, rb) in enumerate(zip(a, b), 1):
            if not _same(ra.get(column, ""), rb.get(column, ""), column):
                problems.append(
                    f"pair {i}: {label}: A {ra.get(column) or '(none)'} vs B {rb.get(column) or '(none)'}"
                    + (" (give B_i the --warmup-requests N_i that A_i printed)" if column == "Warmup Requests" else "")
                )
    seeds = [r.get("Request Seed", "") for r in a]
    for seed in sorted({s for s in seeds if seeds.count(s) > 1}):
        runs = ", ".join(str(i) for i, s in enumerate(seeds, 1) if s == seed)
        problems.append(
            f"request seed {seed or '(none)'} is the same in pairs {runs}: a repeat with the same seed resends the "
            f"first run's prompts into the cache it left; give each pair its own --request-seed"
        )
    runs = a + b
    declared_options = {name for name in declared if name in WORKLOAD_OPTION_NAMES or name == "rate"} - set(
        IDENTITY_NAMES
    ) | ({"qps"} if "rate" in declared else set())
    for column, label in SHARED_IDENTITY:
        if column == "Workload Options Sha256" and declared_options:
            continue  # checked option by option below
        if _declared_column(column, declared):
            for side, rows in (("A", a), ("B", b)):
                found = [r.get(column, "") for r in rows]
                if not all(_same(found[0], v, column) for v in found):
                    problems.append(
                        f"{label} is declared to differ between A and B but differs within {side}: {sorted(set(found))}"
                    )
            if _same(a[0].get(column, ""), b[0].get(column, ""), column):
                absent.append(_declared_name_of(column, declared))
            continue
        found = [r.get(column, "") for r in runs]
        if not all(_same(found[0], v, column) for v in found):
            detail = ""
            if column == "Workload Options Sha256":
                other = next(r for r in runs if not _same(r.get(column, ""), found[0], column))
                detail = _option_differences(runs[0], other, ("request_seed",))
            problems.append(f"{label} differs between runs: {sorted(set(found))}" + (f" ({detail})" if detail else ""))
        elif not found[0] and column in ("Workload Sha256", "Workload Options Sha256", "Llm Bench Version"):
            problems.append(f"{label} is missing from the summaries: not written by a warm-up-aware llm_bench")
    if declared_options:
        parsed = [_options_of(r) for r in runs]
        if any(o is None for o in parsed):
            problems.append("a summary lacks Workload Options: the declared option differences can't be checked")
        else:
            options_a, options_b = parsed[: len(a)], parsed[len(a) :]
            for key in sorted({k for o in parsed for k in o} - {"request_seed"}):
                values = lambda rows: [json.dumps(o.get(key), sort_keys=True) for o in rows]
                va, vb = values(options_a), values(options_b)
                if _option_declared(key, declared):
                    for side, found in (("A", va), ("B", vb)):
                        if len(set(found)) > 1:
                            problems.append(
                                f"option {key} is declared to differ between A and B but differs within {side}: "
                                f"{sorted(set(found))}"
                            )
                    if set(va) == set(vb) and len(set(va)) == 1 and key in declared:
                        absent.append(key)
                elif len(set(va + vb)) > 1:
                    problems.append(
                        f"workload option {key} differs between runs: A {sorted(set(va))} vs B {sorted(set(vb))}"
                    )
            for name in declared:
                if name in WORKLOAD_OPTION_NAMES and name != "qps" and name not in {k for o in parsed for k in o}:
                    absent.append(name)
    return problems, sorted(set(absent))


def _declared_name_of(column: str, declared: set) -> str:
    for name, col in IDENTITY_NAMES.items():
        if col == column:
            return "qps" if name == "rate" and "rate" not in declared else name
    return column


def identity_differences(a: list[dict[str, str]], b: list[dict[str, str]]) -> list[str]:
    """Why the runs can't be compared, empty when they can (no declared differences)."""
    return check_identity(a, b)[0]


def declared_differences(a: list[dict[str, str]], b: list[dict[str, str]], declared: list[str]) -> list[dict[str, str]]:
    """Each declared name with A's and B's value (the first run's: they are constant within a side)."""
    out = []
    for name in dict.fromkeys(declared):
        if name in IDENTITY_NAMES:
            column = IDENTITY_NAMES[name]
            va, vb = a[0].get(column, ""), b[0].get(column, "")
            if name == "workload":
                va, vb = va[:12], vb[:12]
        else:
            options_a, options_b = _options_of(a[0]) or {}, _options_of(b[0]) or {}
            va, vb = json.dumps(options_a.get(name)), json.dumps(options_b.get(name))
        out.append({"name": name, "a": va, "b": vb})
    return out


def warmup_traffic_note(declared: list[str]) -> list[str]:
    """When what is sent differs between A and B (the workload, or an option that shapes the traffic), B's warm-up
    requests are the same in number as A's (it is given A's count) but not the same requests."""
    if any(name == "workload" or name in WORKLOAD_OPTION_NAMES for name in declared):
        return [
            "B's warm-up requests themselves differ from A's under the declared difference: the same count, but "
            "different traffic"
        ]
    return []


def _number(row: dict[str, str], column: str) -> Optional[float]:
    try:
        value = float(row.get(column, ""))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


MIN_REPEATS = 3  # a verdict needs this many pairs


def bin_width_ms(value_ms: float) -> float:
    """The width of the bin Locust stores a response time of `value_ms` in: it keeps response times rounded, exact below
    100 ms, to 10 below 1,000, to 100 below 10,000 and to 1,000 above (stats.py, StatsEntry._log_response_time), so a
    percentile is only known to a bin."""
    if value_ms < 100:
        return 1.0
    if value_ms < 1000:
        return 10.0
    return 100.0 if value_ms < 10000 else 1000.0


def _is_percentile(column: str) -> bool:
    return bool(re.match(r"P\d", column))


FAILURE_METRICS = ("Fail Ratio", "Requests Failed")  # one rule: any increase is reported, no noise floor
EPSILON = 1e-9  # float noise at a floor: +0.03 (0.60 -> 0.63) is exactly at a 0.03 floor, not above it


def _failure_result(column: str, pairs: list[tuple[float, float]], min_repeats: int) -> dict[str, Any]:
    """Failures are not judged against a noise floor: a run that failed more requests did, whatever --min-noise says.
    Each pair is judged on its own (a pair at 0 is no special case); B up in some pairs and down in others is mixed."""
    deltas = [y - x for x, y in pairs]
    up, down = sum(d > 0 for d in deltas), sum(d < 0 for d in deltas)
    if up and down:
        verdict = f"mixed (failures up in {up} pair(s), down in {down})"
    else:
        verdict = "worse" if up else "better" if down else "same"
    if len(pairs) < min_repeats:
        # A failure count is a fact, reported with any number of pairs; only the noise judgement needs more
        verdict += " (fact; too few pairs for the noise judgement)"
    return {
        "metric": column,
        "a": sum(x for x, _ in pairs) / len(pairs),
        "b": sum(y for _, y in pairs) / len(pairs),
        "delta": sum(deltas) / len(deltas),
        "delta_kind": "abs",
        "pair_deltas": deltas,
        "noise": 0.0,
        "noise_from": "none (failures are exact)",
        "verdict": verdict,
        "pairs": len(pairs),
    }


def compare(
    a: list[dict[str, str]], b: list[dict[str, str]], min_noise: float, min_repeats: int = MIN_REPEATS
) -> list[dict[str, Any]]:
    """Per-metric verdicts from the pairs (a[i], b[i]); the rows are in pair order and as many on each side."""
    results = []
    for column, higher_is_better, kind in METRICS:
        pairs = [(_number(ra, column), _number(rb, column)) for ra, rb in zip(a, b)]
        pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
        if not pairs:
            continue
        if column in FAILURE_METRICS:
            results.append(_failure_result(column, pairs, min_repeats))
            continue
        # A pair whose baseline is 0 has no relative change. If B is not 0 there it is "different" (and B is higher);
        # at 0 in both it says nothing and stays out of the statistics. The other pairs are judged as usual, and the
        # judgement counts only the pairs it judges (--min-repeats of them), not the ones set aside
        from_zero = [i for i, (x, y) in enumerate(pairs) if kind == "rel" and x == 0 and y != 0]
        both_zero = [i for i, (x, y) in enumerate(pairs) if kind == "rel" and x == 0 and y == 0]
        deltas: list[Optional[float]] = [
            None if i in from_zero or i in both_zero else ((y - x) if kind == "abs" else (y - x) / abs(x))
            for i, (x, y) in enumerate(pairs)
        ]
        valid = [d for d in deltas if d is not None]
        delta = sum(valid) / len(valid) if valid else None
        spread = max(valid) - min(valid) if len(valid) > 1 else 0.0
        noise = max(spread, min_noise)
        # A percentile is only known to the bin Locust rounded its response times into (1,500 vs 1,400 ms is one bin),
        # so its floor is at least a bin's width over the value
        statistical, bin_floor, bin_ms = noise, 0.0, 0.0
        mean_a, mean_b = sum(x for x, _ in pairs) / len(pairs), sum(y for _, y in pairs) / len(pairs)
        if _is_percentile(column) and valid:
            # A zero baseline has no relative delta, so it must not shift the bin for the other pairs.
            judged_a = sum(x for x, _ in pairs if x != 0) / len(valid)
            judged_b = sum(y for x, y in pairs if x != 0) / len(valid)
            bin_ms = max(bin_width_ms(judged_a), bin_width_ms(judged_b))
            bin_floor = bin_ms / max(min(judged_a, judged_b), 1.0)
            noise = max(noise, bin_floor)
        if delta is None:
            judged = "n/a"  # no pair has a baseline to judge a change against
        elif len(valid) < min_repeats:
            # Too few judged pairs can't tell a change from run-to-run noise, and "same" is a claim too
            judged = "inconclusive (too few repeats)"
        elif abs(delta) <= noise + EPSILON:
            # (the bin floor is quantization, not noise: it widens "same" but never makes the pairs "noisy")
            judged = "same" if statistical <= 2 * min_noise else "inconclusive (noisy pairs)"
        else:
            judged = "better" if (delta > 0) == higher_is_better else "worse"
        if from_zero:
            # B is above a baseline of 0 there (these metrics are not negative): the direction is said, and the
            # other pairs keep their own judgement
            direction = "better" if higher_is_better else "worse"
            verdict = (
                f"different: {direction} where A was 0 (B higher, pair {', '.join(str(i + 1) for i in from_zero)});"
                f" other pairs: {judged}"
            )
        elif delta is None:
            verdict = "0 in both"
        else:
            verdict = judged
        results.append(
            {
                "metric": column,
                "a": mean_a,
                "b": mean_b,
                "delta": delta,
                "delta_kind": kind,
                "pair_deltas": deltas,
                "noise": noise,
                "noise_from": (
                    f"percentile bin {bin_ms:g} ms"
                    if bin_floor and bin_floor > statistical
                    else "pair spread" if spread > min_noise else "--min-noise"
                ),
                "verdict": verdict,
                "pairs": len(pairs),
                "judged_pairs": len(valid),
                "from_zero_pairs": [i + 1 for i in from_zero],
                "zero_in_both_pairs": [i + 1 for i in both_zero],
            }
        )
    return results


def _format_delta(result: dict[str, Any], delta: Optional[float] = None, pair: bool = False) -> str:
    delta = delta if pair else result["delta"]
    if delta is None:
        return "n/a (A=0)"
    return f"{delta:+.4f}" if result["delta_kind"] == "abs" else f"{100 * delta:+.1f}%"


def flagged_runs(side: str, rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Runs whose figures are not a clean data point: they did not deliver their traffic, failed too many requests or
    warm-up requests, or never had their delivery checked (the check was off, or the summary has none)."""
    flagged = []
    for n, row in enumerate(rows, 1):
        reasons = []
        check = row.get("Delivery Check", "")
        if check == "fail":
            reasons.append(f"delivery check failed ({row.get('Delivery Failures', '')})")
        elif check != "pass":
            reasons.append("delivery unchecked (the run's delivery check was off: run with --fail-on-delivery)")
        warm_failed = _number(row, "Warmup Failed Requests")
        if warm_failed:
            reasons.append(f"{warm_failed:g} warm-up request(s) failed")
        if row.get("Failed") == "1":
            reasons.append(f"exceeded --max-fail-ratio (Fail Ratio {row.get('Fail Ratio', '')})")
        if reasons:
            flagged.append({"side": side, "run": n, "reasons": reasons})
    return flagged


EXIT_FLAGGED = 3  # runs that failed their delivery check or --max-fail-ratio, without --allow-flagged

SAME_ENDPOINT_WARNING = (
    "same endpoint: B reuses A's cache unless the server was restarted between runs; not a valid A/A"
)


def _host(row: dict[str, str]) -> str:
    """The run's target host, normalized (scheme and case ignored, no trailing slash); empty when not recorded."""
    host = row.get("Target Host", "").strip().lower()
    return re.sub(r"^https?://", "", host).rstrip("/")


SAME_ENDPOINT_NOTE = "same endpoint; the operator states the server was restarted before every run"


def warnings_for(
    a: list[dict[str, str]], b: list[dict[str, str]], restarted: bool = False
) -> tuple[list[str], list[str]]:
    """(warnings, notes). Both sides sent to one host: B_i's requests (A_i's exact ones, by design) hit the cache A_i
    filled, a warning, unless the operator states (--restarted-between-runs) the server was restarted before every
    run, which makes it a note."""
    shared = sorted(({_host(r) for r in a} & {_host(r) for r in b}) - {""})
    if not shared:
        return [], []
    where = f" ({', '.join(shared)})"
    return ([], [SAME_ENDPOINT_NOTE + where]) if restarted else ([SAME_ENDPOINT_WARNING + where], [])


def recipe(rows: list[dict[str, str]], declared: tuple = ()) -> dict[str, Any]:
    """What a later variant run must use to be paired with these baseline runs: per pair its `--request-seed s_i
    --warmup-requests N_i`, and the workload identity it must match. Raises ValueError when the rows are not a valid
    baseline (a seed or warm-up count missing, a repeated seed, runs of different workloads). With declared differences
    (--expected-difference) the variant is expected to differ in them: they leave the identity it must match (a
    declared option takes the options hash with it, and the remaining options are listed instead) and are listed as
    expected to differ, with the baseline's value."""
    problems = []
    for i, row in enumerate(rows, 1):
        for column, label in PAIR_IDENTITY:
            if not row.get(column, ""):
                problems.append(f"run {i}: {label} is missing from its summary")
    problems += identity_differences(rows, rows)
    if problems:
        raise ValueError("not a valid baseline:\n  - " + "\n  - ".join(dict.fromkeys(problems)))
    pairs = []
    for i, row in enumerate(rows, 1):
        # A baseline run with no warm-up (mode none) has no count to give: the variant is run with --no-warmup, which
        # is the same run (--warmup-requests 0 is too, but a replay schedule's own warm-up rows are only dropped by an
        # explicit request, and "no flag" would replay them)
        no_warmup = row.get("Warmup Mode") == "none"
        warm = "--no-warmup" if no_warmup else f"--warmup-requests {row['Warmup Requests']}"
        pairs.append(
            {
                "pair": i,
                "request_seed": row["Request Seed"],
                "warmup_requests": None if no_warmup else row["Warmup Requests"],
                "flags": f"--request-seed {row['Request Seed']} {warm}",
            }
        )
    declared_set = set(declared)
    declared_options = {n for n in declared_set if n in WORKLOAD_OPTION_NAMES}
    identity = {
        column: rows[0].get(column, "")
        for column, _ in SHARED_IDENTITY
        if not _declared_column(column, declared_set) and not (declared_options and column == "Workload Options Sha256")
    }
    result: dict[str, Any] = {"pairs": pairs, "identity": identity}
    if declared:
        result["declared_differences"] = [
            {"name": d["name"], "baseline": d["a"]} for d in declared_differences(rows, rows, list(declared))
        ]
        if declared_options:
            options = _options_of(rows[0]) or {}
            result["workload_options"] = {
                k: v for k, v in options.items() if k != "request_seed" and not _option_declared(k, declared_set)
            }
    return result


def recipe_text(result: dict[str, Any]) -> str:
    identity = result["identity"]
    lines = [f"pair {p['pair']}: {p['flags']}" for p in result["pairs"]]
    lines.append(
        "must match: "
        + ", ".join(
            f"{label} {identity[column] or '(none)'}" for column, label in SHARED_IDENTITY if column in identity
        )
        + ("; the other workload options as in the baseline's Workload Options" if "workload_options" in result else "")
    )
    if result.get("declared_differences"):
        lines.append(
            "expected to differ in the variant: "
            + ", ".join(f"{d['name']} (baseline {d['baseline']})" for d in result["declared_differences"])
        )
    return "\n".join(lines)


def _flag_lines(flagged: list[dict[str, Any]]) -> list[str]:
    return [f"!!! {f['side']} run {f['run']}: {'; '.join(f['reasons'])} (it is in the figures above)" for f in flagged]


def markdown(
    results: list[dict[str, Any]],
    a_runs: int,
    b_runs: int,
    flagged: Optional[list] = None,
    warnings: Optional[list] = None,
    notes: Optional[list] = None,
    header: Optional[str] = None,
) -> str:
    lines = (
        ([header] if header else [])
        + [f"!!! WARNING: {w}" for w in warnings or []]
        + [f"NOTE: {n}" for n in notes or []]
        + [
            f"A: {a_runs} run(s), B: {b_runs} run(s), paired in order",
            "",
            "| metric | A | B | mean delta | noise floor (from) | pairs | per-pair deltas | verdict |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for r in results:
        noise = f"{r['noise']:.4f}" if r["delta_kind"] == "abs" else f"{100 * r['noise']:.1f}%"
        per_pair = ", ".join(
            "0 in both" if i + 1 in r.get("zero_in_both_pairs", ()) else _format_delta(r, d, pair=True)
            for i, d in enumerate(r["pair_deltas"])
        )
        lines.append(
            f"| {r['metric']} | {r['a']:.4g} | {r['b']:.4g} | {_format_delta(r)} | {noise} ({r['noise_from']}) "
            f"| {r['pairs']} | {per_pair} | {r['verdict']} |"
        )
    return "\n".join(lines + [""] + _flag_lines(flagged or [])) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", nargs="+", metavar="SUMMARY", help="A's summary CSV(s).")
    parser.add_argument("--b", nargs="+", metavar="SUMMARY", help="B's summary CSV(s).")
    parser.add_argument(
        "--recipe",
        nargs="+",
        metavar="SUMMARY",
        help="Instead of comparing: from a baseline's summary CSV(s), print for each pair the flags a later variant "
        "run must use (--request-seed s_i --warmup-requests N_i) and the workload identity it must match; refuses a "
        "file that is not a valid baseline. With --json, machine-readable.",
    )
    parser.add_argument(
        "--allow-flagged",
        action="store_true",
        help="Compare (or take a --recipe baseline) even when runs failed their delivery check or --max-fail-ratio, "
        "had failed warm-up requests, or never had their delivery checked (they are flagged in the output); without "
        "it such runs make compare exit 3 and name them.",
    )
    parser.add_argument(
        "--restarted-between-runs",
        action="store_true",
        help="You state the server was restarted before every run: A and B sharing a host is then a note, not a "
        "warning.",
    )
    parser.add_argument(
        "--expected-difference",
        action="append",
        default=[],
        metavar="NAME",
        help="A difference between A and B you declare (repeatable), so compare judges A vs B under it instead of "
        "refusing: a workload option name (llm_bench's WORKLOAD_OPTIONS, e.g. shape_mix_sample_lengths, "
        "qps_distribution; run_time_s for -t), or workload (the workload files' sha: two mix files or schedules), "
        "rate (the target rate) or version (llm_bench's). A declared item is constant within each side and differs "
        "between them; every other item must still match exactly, and a declared name that does not differ is an "
        "error. With --recipe it names what the variant is expected to differ in.",
    )
    parser.add_argument("--min-noise", type=float, default=0.03, help="Least noise floor (default 0.03).")
    parser.add_argument(
        "--min-repeats",
        type=int,
        default=MIN_REPEATS,
        help=f"Pairs a judgement needs (default {MIN_REPEATS}); fewer reads inconclusive, except failures, which are "
        "always reported as a fact.",
    )
    parser.add_argument("--json", default=None, help="Write the comparison here as JSON.")
    parser.add_argument("--markdown", default=None, help="Write the comparison here as a markdown table.")
    args = parser.parse_args(argv)
    if args.recipe is None and not (args.a and args.b):
        parser.error("give --a and --b to compare, or --recipe for a baseline's flags")
    if args.recipe is not None and (args.a or args.b):
        parser.error("--recipe goes alone (with --allow-flagged, if the baseline has flagged runs)")
    unknown = unknown_differences(args.expected_difference)
    if unknown:
        print(
            f"compare: unknown --expected-difference name(s) {', '.join(unknown)}; valid: "
            f"{', '.join(VALID_DIFFERENCE_NAMES)}",
            file=sys.stderr,
        )
        return 1
    declared_names = list(dict.fromkeys(args.expected_difference))
    try:
        ignored: list[str] = []
        if args.recipe is not None:
            rows = read_rows(args.recipe, ignored)
            for note in ignored:
                print(f"compare: ignoring {note} (not a measured run)", file=sys.stderr)
            try:
                result = recipe(rows, tuple(declared_names))
            except ValueError as e:
                print(f"compare: {e}", file=sys.stderr)
                return 2
            flagged = flagged_runs("baseline", rows)
            if flagged and not args.allow_flagged:
                print(
                    "compare: not a clean baseline: these runs need a rerun, since a variant is judged against them "
                    "(--allow-flagged takes them anyway):",
                    file=sys.stderr,
                )
                for f in flagged:
                    print(f"  - run {f['run']}: {'; '.join(f['reasons'])}", file=sys.stderr)
                return EXIT_FLAGGED
            if args.json:
                with open(args.json, "w") as f:
                    json.dump(result, f, indent=2)
            print(recipe_text(result))
            return 0
        a, b = read_rows(args.a, ignored), read_rows(args.b, ignored)
        for note in ignored:
            print(f"compare: ignoring {note} (not a measured run)", file=sys.stderr)
        problems, absent = check_identity(a, b, tuple(declared_names))
        if problems:
            print("Refusing to compare: the two sides differ in their workload identity:", file=sys.stderr)
            for problem in problems:
                print(f"  - {problem}", file=sys.stderr)
            return 2
        if absent:
            print(
                f"Refusing to compare: declared difference not present: {', '.join(absent)} (A and B agree there: "
                f"a typo, or the runs do not differ in it)",
                file=sys.stderr,
            )
            return 2
        flagged = flagged_runs("A", a) + flagged_runs("B", b)
        if flagged and not args.allow_flagged:
            print(
                "compare: not comparing: these runs failed their delivery check or --max-fail-ratio, had failed "
                "warm-up requests, or never had their delivery checked, so their figures are not a clean data point "
                "(--allow-flagged compares anyway):",
                file=sys.stderr,
            )
            for f in flagged:
                print(f"  - {f['side']} run {f['run']}: {'; '.join(f['reasons'])}", file=sys.stderr)
            if args.json:
                with open(args.json, "w") as out:
                    json.dump({"compared": False, "flagged_runs": flagged, "ignored": ignored}, out, indent=2)
            return EXIT_FLAGGED
        results = compare(a, b, args.min_noise, args.min_repeats)
        warnings, notes = warnings_for(a, b, args.restarted_between_runs)
        declared = declared_differences(a, b, declared_names)
        header = (
            "Comparing A vs B under declared differences: "
            + ", ".join(f"{d['name']} (A: {d['a']}, B: {d['b']})" for d in declared)
            if declared
            else None
        )
        notes = notes + warmup_traffic_note(declared_names)
        if header:
            print(f"compare: {header}", file=sys.stderr)
        for warning in warnings:
            print(f"compare: !!! WARNING: {warning}", file=sys.stderr)
        for note in notes:
            print(f"compare: NOTE: {note}", file=sys.stderr)
        if args.json:
            with open(args.json, "w") as f:
                json.dump(
                    {
                        "a_runs": len(a),
                        "b_runs": len(b),
                        "metrics": results,
                        "flagged_runs": flagged,
                        "warnings": warnings,
                        "notes": notes,
                        "declared_differences": declared,
                        "ignored": ignored,
                    },
                    f,
                    indent=2,
                )
        table = markdown(results, len(a), len(b), flagged, warnings, notes, header)
        if args.markdown:
            with open(args.markdown, "w") as f:
                f.write(table)
        print(table)
        return 0
    except (OSError, ValueError) as e:
        print(f"compare: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
