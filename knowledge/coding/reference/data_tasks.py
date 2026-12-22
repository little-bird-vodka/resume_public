"""Standard-library reference solutions for D1-D5 in ../DATA_TASKS.md.

Only the Python 3.9 standard library is used. Run the assertions with:

    python reference/test_data_tasks.py -v

Conventions shared by these tasks:

* Inputs are never mutated; outputs are plain dict/list values so they can be
  printed or serialized without extra adapters.
* ``True`` always means "keep" in boolean masks.
* Bad records are counted and skipped rather than raising, unless a task
  explicitly says the whole call is invalid (for example, no valid samples).
* All sample identifiers, addresses and phone numbers are synthetic.
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
import random
import re
from typing import Any, Iterable, Optional, Sequence


# ---------------------------------------------------------------------------
# D1. Streaming JSONL cleaning and per-request aggregation
# ---------------------------------------------------------------------------

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# Deliberately small demo pattern for 3-3-4 style phone numbers (optional +cc
# prefix and optional "(area)" group). It is not a complete PII solution.
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)[\s.-]?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?!\d)"
)


def redact_text(text: str) -> str:
    """Redact emails and common 3-3-4 phone numbers in a short string."""
    if not isinstance(text, str):
        raise TypeError("text must be str")
    return PHONE_RE.sub("[PHONE]", EMAIL_RE.sub("[EMAIL]", text))


def _is_valid_timestamp(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def clean_and_aggregate_jsonl(lines: Iterable[str]) -> dict[str, Any]:
    """Clean request-event JSONL lines and aggregate per-request metrics.

    Required event fields:
      ``request_id``, ``event_id`` (non-empty strings), ``ts_ms`` (finite,
      non-negative int/float; bool is rejected) and ``kind`` (non-empty string).
    Optional fields:
      ``text`` (string; emails/phones are redacted, missing/None becomes ""),
      ``tool_ok`` (bool; any other value makes the row schema-invalid).

    Aggregation:
      * ``request_end_ms`` / ``first_response_ms`` are the earliest ``ts_ms``
        of the matching ``kind`` (input order does not matter).
      * ``e2e_ms = first_response_ms - request_end_ms`` when both exist and the
        difference is non-negative; a negative difference is counted in
        ``stats["negative_latency"]`` and ``e2e_ms`` stays None.
      * ``tool_calls`` counts clean ``kind == "tool"`` events and
        ``tool_failures`` those with ``tool_ok is False``.

    Each line is classified once, in this order: blank, bad JSON, bad schema,
    duplicate. Duplicates use the key ``(request_id, event_id)``; the first
    schema-valid row wins. A bad row never aborts the call. The input is
    consumed line by line, so a file handle can be passed directly.
    """
    stats = {
        "total_lines": 0,
        "blank_lines": 0,
        "bad_json": 0,
        "bad_schema": 0,
        "duplicate": 0,
        "negative_latency": 0,
    }
    seen: set[tuple[str, str]] = set()
    clean_events: list[dict[str, Any]] = []

    for line in lines:
        stats["total_lines"] += 1
        if not isinstance(line, str):
            stats["bad_json"] += 1
            continue
        if not line.strip():
            stats["blank_lines"] += 1
            continue
        try:
            event = json.loads(line)
        except (TypeError, ValueError):
            stats["bad_json"] += 1
            continue
        if not isinstance(event, dict):
            stats["bad_schema"] += 1
            continue

        request_id = event.get("request_id")
        event_id = event.get("event_id")
        ts_ms = event.get("ts_ms")
        kind = event.get("kind")
        text = event.get("text", "")
        tool_ok = event.get("tool_ok")
        if (
            not isinstance(request_id, str)
            or not request_id
            or not isinstance(event_id, str)
            or not event_id
            or not _is_valid_timestamp(ts_ms)
            or not isinstance(kind, str)
            or not kind
            or (text is not None and not isinstance(text, str))
            or (tool_ok is not None and not isinstance(tool_ok, bool))
        ):
            stats["bad_schema"] += 1
            continue

        identity = (request_id, event_id)
        if identity in seen:
            stats["duplicate"] += 1
            continue
        seen.add(identity)

        clean_events.append(
            {
                "request_id": request_id,
                "event_id": event_id,
                "ts_ms": float(ts_ms),
                "kind": kind,
                "text": redact_text(text or ""),
                "tool_ok": tool_ok,
            }
        )

    per_request: dict[str, dict[str, Any]] = {}
    for event in clean_events:
        request_id = event["request_id"]
        rec = per_request.setdefault(
            request_id,
            {
                "request_end_ms": None,
                "first_response_ms": None,
                "tool_calls": 0,
                "tool_failures": 0,
            },
        )
        kind = event["kind"]
        ts_ms = event["ts_ms"]
        if kind == "request_end":
            current = rec["request_end_ms"]
            rec["request_end_ms"] = ts_ms if current is None else min(current, ts_ms)
        elif kind == "first_response":
            current = rec["first_response_ms"]
            rec["first_response_ms"] = ts_ms if current is None else min(current, ts_ms)
        elif kind == "tool":
            rec["tool_calls"] += 1
            if event["tool_ok"] is False:
                rec["tool_failures"] += 1

    requests: list[dict[str, Any]] = []
    for request_id in sorted(per_request):
        rec = per_request[request_id]
        end_ms = rec["request_end_ms"]
        first_ms = rec["first_response_ms"]
        e2e_ms: Optional[float] = None
        if end_ms is not None and first_ms is not None:
            if first_ms < end_ms:
                stats["negative_latency"] += 1
            else:
                e2e_ms = first_ms - end_ms
        requests.append(
            {
                "request_id": request_id,
                "request_end_ms": end_ms,
                "first_response_ms": first_ms,
                "e2e_ms": e2e_ms,
                "tool_calls": rec["tool_calls"],
                "tool_failures": rec["tool_failures"],
            }
        )

    return {"events": clean_events, "requests": requests, "stats": stats}


# ---------------------------------------------------------------------------
# D2. Reproducible stratified sampling
# ---------------------------------------------------------------------------


def _bucket_key(row: dict[str, Any]) -> tuple[str, str, str]:
    def pick(name: str, default: str) -> str:
        value = row.get(name, default)
        return default if value is None else str(value)

    return (
        pick("language", "unknown"),
        pick("device", "unknown"),
        pick("failure_type", "none"),
    )


def stratified_sample(
    rows: Iterable[dict[str, Any]],
    quotas: dict[tuple[str, str, str], int],
    seed: int = 0,
) -> dict[str, Any]:
    """Sample at most ``quota`` rows from each requested slice.

    Bucket key is ``(language, device, failure_type)``; missing or None fields
    fall back to ``unknown``/``unknown``/``none`` and other values are
    stringified.

    Contract:
      * every row must have an ``id``; later rows with a seen id are skipped
        and counted (first occurrence wins);
      * only buckets listed in ``quotas`` are sampled; other buckets are ignored;
      * each bucket is shuffled with one local ``random.Random(seed)`` and
        sliced; a short bucket returns all its rows, with no replacement and
        no silent padding;
      * the same input order + seed gives the same result, independent of the
        insertion order of ``quotas``;
      * quotas must be non-negative integers (bool is rejected).

    Returns ``rows``, a per-bucket report (``key``, ``available``,
    ``requested``, ``selected``, ``shortfall``), and the totals
    ``requested`` / ``selected`` plus ``duplicates_removed``.
    """
    for key, quota in quotas.items():
        if (
            not isinstance(key, tuple)
            or len(key) != 3
            or not all(isinstance(part, str) for part in key)
        ):
            raise ValueError("quota keys must be 3-tuples of strings")
        if isinstance(quota, bool) or not isinstance(quota, int) or quota < 0:
            raise ValueError("quota must be a non-negative integer")

    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    seen_ids: set[Any] = set()
    duplicates = 0
    for row in rows:
        if "id" not in row:
            raise ValueError("every row needs an 'id'")
        row_id = row["id"]
        if row_id in seen_ids:
            duplicates += 1
            continue
        seen_ids.add(row_id)
        buckets[_bucket_key(row)].append(row)

    rng = random.Random(seed)
    selected_rows: list[dict[str, Any]] = []
    bucket_reports: list[dict[str, Any]] = []
    requested_total = 0
    for key in sorted(quotas):
        quota = quotas[key]
        candidates = list(buckets.get(key, []))
        rng.shuffle(candidates)
        chosen = candidates[:quota]
        selected_rows.extend(chosen)
        requested_total += quota
        bucket_reports.append(
            {
                "key": key,
                "available": len(candidates),
                "requested": quota,
                "selected": len(chosen),
                "shortfall": quota - len(chosen),
            }
        )

    return {
        "rows": selected_rows,
        "buckets": bucket_reports,
        "requested": requested_total,
        "selected": len(selected_rows),
        "duplicates_removed": duplicates,
    }


# ---------------------------------------------------------------------------
# D3. Latency quantiles and summary
# ---------------------------------------------------------------------------


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be int or float")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _quantile_sorted(ordered: Sequence[float], q: float) -> Optional[float]:
    if not ordered:
        return None
    position = q * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def quantile_linear(values: Iterable[float], q: float) -> Optional[float]:
    """Linear-interpolated quantile: position ``q * (n - 1)``, then lerp.

    This is the usual "linear" definition (also the default in NumPy).
    Empty input returns None. Negative values are allowed here; use
    ``latency_summary`` when negative latencies must be rejected.
    """
    if isinstance(q, bool) or not isinstance(q, (int, float)):
        raise TypeError("q must be a number in [0, 1]")
    q = float(q)
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    numbers = [_finite_float(value, "value") for value in values]
    if not numbers:
        return None
    numbers.sort()
    return _quantile_sorted(numbers, q)


def latency_summary(values: Iterable[float]) -> dict[str, Any]:
    """Return count, mean and p50/p90/p95/p99 for non-negative latencies.

    An empty input returns count 0 and None for every statistic: "no samples"
    is not "0 ms". Negative, non-numeric or non-finite values raise, so bad
    telemetry cannot silently look like a performance regression. The list is
    sorted once and all quantiles share the same linear interpolation rule.
    """
    numbers = [_finite_float(value, "latency") for value in values]
    if any(value < 0 for value in numbers):
        raise ValueError("latencies must be non-negative")
    if not numbers:
        return {
            "count": 0,
            "mean": None,
            "p50": None,
            "p90": None,
            "p95": None,
            "p99": None,
        }
    numbers.sort()
    return {
        "count": len(numbers),
        "mean": sum(numbers) / len(numbers),
        "p50": _quantile_sorted(numbers, 0.50),
        "p90": _quantile_sorted(numbers, 0.90),
        "p95": _quantile_sorted(numbers, 0.95),
        "p99": _quantile_sorted(numbers, 0.99),
    }


# ---------------------------------------------------------------------------
# D4. Padding / unpadding variable-length feature sequences
# ---------------------------------------------------------------------------


def pad_sequences(
    sequences: Iterable[Sequence[Sequence[float]]],
    pad_value: float = 0.0,
) -> tuple[list[list[list[float]]], list[list[bool]], list[int]]:
    """Pad ``[T_i, D]`` feature sequences into a rectangular batch.

    Returns ``(padded [B][Tmax][D], mask [B][Tmax], lengths [B])`` where the
    mask is True for real timesteps. An empty sequence (``T_i == 0``) is
    allowed and keeps length 0; at least one non-empty feature row must exist
    so that ``D`` can be inferred. Positions beyond a sequence's length store
    ``pad_value`` and mask False. Inputs are not modified.
    """
    sequences = list(sequences)
    if not sequences:
        raise ValueError("sequences must be non-empty")
    pad_value = _finite_float(pad_value, "pad_value")

    lengths: list[int] = []
    feature_dim: Optional[int] = None
    for seq in sequences:
        if not isinstance(seq, (list, tuple)):
            raise TypeError("each sequence must be a list or tuple of rows")
        lengths.append(len(seq))
        for row in seq:
            if not isinstance(row, (list, tuple)):
                raise TypeError("each timestep must be a list or tuple of features")
            if feature_dim is None:
                feature_dim = len(row)
            elif len(row) != feature_dim:
                raise ValueError("all feature rows must share the same width")
    if feature_dim is None or feature_dim == 0:
        raise ValueError("at least one non-empty row is required to infer feature width")

    max_len = max(lengths)
    padded = [
        [[pad_value for _ in range(feature_dim)] for _ in range(max_len)]
        for _ in sequences
    ]
    mask = [[False] * max_len for _ in sequences]
    for i, seq in enumerate(sequences):
        for t, row in enumerate(seq):
            padded[i][t] = [_finite_float(value, "feature") for value in row]
            mask[i][t] = True
    return padded, mask, lengths


def unpad_sequences(
    padded: Sequence[Sequence[Sequence[float]]],
    lengths: Sequence[int],
) -> list[list[list[float]]]:
    """Slice each batch item back to ``lengths[i]`` timesteps.

    Returned rows are fresh lists, so mutating the result cannot corrupt the
    padded batch (and vice versa). A length outside ``[0, T]``, a negative
    length, or a batch-size mismatch raises ValueError.
    """
    if len(padded) != len(lengths):
        raise ValueError("padded and lengths must have the same batch size")
    result: list[list[list[float]]] = []
    for i, (example, length) in enumerate(zip(padded, lengths)):
        if isinstance(length, bool) or not isinstance(length, int):
            raise TypeError("lengths must be integers")
        if length < 0 or length > len(example):
            raise ValueError(f"length {length} is outside [0, {len(example)}] for item {i}")
        rows: list[list[float]] = []
        for row in example[:length]:
            rows.append([_finite_float(value, "feature") for value in row])
        result.append(rows)
    return result


def masked_mean_pool(
    padded: Sequence[Sequence[Sequence[float]]],
    mask: Sequence[Sequence[bool]],
) -> list[list[float]]:
    """Mean-pool valid timesteps per batch item; all-invalid items give zeros.

    ``padded [B][T][D]`` and ``mask [B][T]`` with True = real token. This is
    the point of carrying a mask: padded values must never enter the mean. If
    an item has no valid timestep (or T == 0), its output is all zeros rather
    than ``ZeroDivisionError``; downstream loss must still mask such items if
    they should not contribute.
    """
    if len(padded) != len(mask):
        raise ValueError("padded and mask must have the same batch size")
    if not padded:
        return []
    outputs: list[list[float]] = []
    for i, (example, flags) in enumerate(zip(padded, mask)):
        if len(example) != len(flags):
            raise ValueError(f"item {i}: padded and mask time lengths differ")
        if not example:
            outputs.append([])
            continue
        width = len(example[0])
        totals = [0.0] * width
        count = 0
        for row, keep in zip(example, flags):
            if not isinstance(keep, bool):
                raise TypeError("mask entries must be bool")
            if len(row) != width:
                raise ValueError(f"item {i}: all rows must share the same width")
            if keep:
                count += 1
                for j, value in enumerate(row):
                    totals[j] += _finite_float(value, "feature")
        outputs.append([total / count if count else 0.0 for total in totals])
    return outputs


# ---------------------------------------------------------------------------
# D5. Multi-class evaluation metrics with ignored labels
# ---------------------------------------------------------------------------


def classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    ignore_index: Any = None,
    labels: Optional[Sequence[Any]] = None,
) -> dict[str, Any]:
    """Accuracy, per-class precision/recall/F1 and macro-F1 for single labels.

    Contract:
      * positions where ``y_true == ignore_index`` are removed from both
        arrays (``ignore_index=None`` disables filtering);
      * a remaining position whose ``y_pred == ignore_index`` is invalid and
        raises ValueError;
      * ``labels=None`` uses the sorted union of observed y_true and y_pred;
        an explicit ``labels`` list must contain every observed value;
      * precision/recall/F1 are 0.0 when their denominator is 0;
      * macro-F1 is the unweighted mean over **all reported labels**, including
        labels with zero support whose F1 is 0.0 (the common library default);
      * ValueError is raised when there are no valid samples, lengths differ,
        or ``labels`` cannot be compared/sorted.

    Returned keys: ``count``, ``ignored``, ``accuracy``, ``macro_f1``,
    ``labels`` (sorted) and ``per_class`` (list in label order, each with
    ``label``, ``support``, ``predicted``, ``tp``, ``fp``, ``fn``,
    ``precision``, ``recall``, ``f1``). In single-label multiclass evaluation
    micro-F1 equals accuracy and is not reported separately.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")

    kept_true: list[Any] = []
    kept_pred: list[Any] = []
    ignored = 0
    for truth, pred in zip(y_true, y_pred):
        if ignore_index is not None and truth == ignore_index:
            ignored += 1
            continue
        if ignore_index is not None and pred == ignore_index:
            raise ValueError("y_pred contains ignore_index at a non-ignored position")
        kept_true.append(truth)
        kept_pred.append(pred)
    if not kept_true:
        raise ValueError("no valid samples after removing ignore_index")

    if labels is None:
        try:
            label_list = sorted(set(kept_true) | set(kept_pred))
        except TypeError as exc:
            raise ValueError("labels must be mutually comparable; pass labels explicitly") from exc
    else:
        label_list = list(labels)
        if len(set(label_list)) != len(label_list):
            raise ValueError("labels must not contain duplicates")
        allowed = set(label_list)
        if (set(kept_true) | set(kept_pred)) - allowed:
            raise ValueError("observed labels not present in labels")
        try:
            label_list = sorted(label_list)
        except TypeError as exc:
            raise ValueError("labels must be mutually comparable") from exc

    tp: dict[Any, int] = defaultdict(int)
    fp: dict[Any, int] = defaultdict(int)
    fn: dict[Any, int] = defaultdict(int)
    correct = 0
    for truth, pred in zip(kept_true, kept_pred):
        if truth == pred:
            tp[truth] += 1
            correct += 1
        else:
            fp[pred] += 1
            fn[truth] += 1

    per_class: list[dict[str, Any]] = []
    f1_values: list[float] = []
    for label in label_list:
        true_positive = tp.get(label, 0)
        false_positive = fp.get(label, 0)
        false_negative = fn.get(label, 0)
        support = true_positive + false_negative
        predicted = true_positive + false_positive
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        denominator = 2 * true_positive + false_positive + false_negative
        f1 = (2.0 * true_positive / denominator) if denominator else 0.0
        per_class.append(
            {
                "label": label,
                "support": support,
                "predicted": predicted,
                "tp": true_positive,
                "fp": false_positive,
                "fn": false_negative,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
        f1_values.append(f1)

    total = len(kept_true)
    return {
        "count": total,
        "ignored": ignored,
        "accuracy": correct / total,
        "macro_f1": sum(f1_values) / len(f1_values) if f1_values else 0.0,
        "labels": label_list,
        "per_class": per_class,
    }
