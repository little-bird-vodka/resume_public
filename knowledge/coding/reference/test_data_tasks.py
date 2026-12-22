"""Standard-library tests for reference/data_tasks.py (D1-D5).

Run from the coding pack directory:

    python reference/test_data_tasks.py -v

The suite needs only Python 3.9+ and the standard library.
"""

from __future__ import annotations

import json
import math
import random
import unittest

from data_tasks import (
    classification_metrics,
    clean_and_aggregate_jsonl,
    latency_summary,
    masked_mean_pool,
    pad_sequences,
    quantile_linear,
    redact_text,
    stratified_sample,
    unpad_sequences,
)

_OMIT = object()


def line(**fields):
    """Build one JSONL line from a default valid event plus overrides."""
    row = {"request_id": "r1", "event_id": "e1", "ts_ms": 100, "kind": "request_end"}
    row.update(fields)
    return json.dumps({key: value for key, value in row.items() if value is not _OMIT})


class RedactTextTests(unittest.TestCase):
    def test_email_and_phone(self):
        text = "mail a@example.com or +1 415-555-0100 on 2026-12-22"
        self.assertEqual(redact_text(text), "mail [EMAIL] or [PHONE] on 2026-12-22")

    def test_plain_text_and_type(self):
        self.assertEqual(redact_text("no pii here"), "no pii here")
        with self.assertRaises(TypeError):
            redact_text(123)  # type: ignore[arg-type]


class JsonlCleanAggregateTests(unittest.TestCase):
    def test_full_report(self):
        rows = [
            line(
                request_id="r1",
                event_id="e1",
                ts_ms=100,
                kind="request_end",
                text="mail a@example.com or +1 415-555-0100 on 2026-12-22",
            ),
            line(request_id="r1", event_id="e2", ts_ms=180, kind="first_response"),
            line(request_id="r1", event_id="e3", ts_ms=190, kind="tool", tool_ok=False),
            line(request_id="r1", event_id="e3", ts_ms=190.0, kind="tool", tool_ok=False),
            line(request_id="r1", event_id="e4", ts_ms=200, kind="tool", tool_ok=True),
            line(request_id="r2", event_id="e1", ts_ms=50, kind="request_end"),
            line(request_id="r2", event_id="e2", ts_ms=40, kind="first_response"),
            "not-json",
            "",
        ]
        report = clean_and_aggregate_jsonl(rows)

        self.assertEqual(
            report["stats"],
            {
                "total_lines": 9,
                "blank_lines": 1,
                "bad_json": 1,
                "bad_schema": 0,
                "duplicate": 1,
                "negative_latency": 1,
            },
        )
        self.assertEqual(len(report["events"]), 6)
        self.assertEqual(
            report["events"][0],
            {
                "request_id": "r1",
                "event_id": "e1",
                "ts_ms": 100.0,
                "kind": "request_end",
                "text": "mail [EMAIL] or [PHONE] on 2026-12-22",
                "tool_ok": None,
            },
        )
        self.assertEqual(
            report["requests"],
            [
                {
                    "request_id": "r1",
                    "request_end_ms": 100.0,
                    "first_response_ms": 180.0,
                    "e2e_ms": 80.0,
                    "tool_calls": 2,
                    "tool_failures": 1,
                },
                {
                    "request_id": "r2",
                    "request_end_ms": 50.0,
                    "first_response_ms": 40.0,
                    "e2e_ms": None,
                    "tool_calls": 0,
                    "tool_failures": 0,
                },
            ],
        )

    def test_schema_and_bad_rows_are_isolated(self):
        rows = [
            "not-json",                                                     # bad_json
            "   ",                                                          # blank
            "[]",                                                           # bad_schema
            '"hello"',                                                      # bad_schema
            line(text=123),                                                 # bad_schema
            line(tool_ok="yes"),                                            # bad_schema
            line(request_id=_OMIT),                                         # bad_schema
            line(event_id=_OMIT),                                           # bad_schema
            line(ts_ms=True),                                               # bad_schema (bool)
            line(ts_ms=-1),                                                 # bad_schema
            line(ts_ms=float("nan")),                                       # bad_schema
            line(ts_ms=_OMIT),                                              # bad_schema
            line(kind=_OMIT),                                               # bad_schema
            line(text=None),                                                # valid
        ]
        report = clean_and_aggregate_jsonl(rows)
        self.assertEqual(
            report["stats"],
            {
                "total_lines": 14,
                "blank_lines": 1,
                "bad_json": 1,
                "bad_schema": 11,
                "duplicate": 0,
                "negative_latency": 0,
            },
        )
        self.assertEqual(len(report["events"]), 1)
        self.assertEqual(report["events"][0]["text"], "")
        self.assertEqual([r["request_id"] for r in report["requests"]], ["r1"])

    def test_duplicate_rules(self):
        rows = [
            line(event_id="e1", ts_ms=10, kind="request_end", text="first"),
            line(event_id="e1", ts_ms=999, kind="first_response", text="second"),
            line(event_id="e2", ts_ms=20, kind="first_response", text=123),  # invalid
            line(event_id="e2", ts_ms=30, kind="first_response", text="valid"),  # accepted
            line(request_id="other", event_id="e1", ts_ms=40, kind="request_end"),
        ]
        report = clean_and_aggregate_jsonl(rows)
        self.assertEqual(report["stats"]["bad_schema"], 1)
        self.assertEqual(report["stats"]["duplicate"], 1)
        self.assertEqual([e["event_id"] for e in report["events"]], ["e1", "e2", "e1"])
        self.assertEqual(report["events"][0]["text"], "first")
        self.assertEqual(report["events"][1]["text"], "valid")
        self.assertEqual(
            [request["request_id"] for request in report["requests"]], ["other", "r1"]
        )

    def test_earliest_timestamps_and_zero_latency(self):
        rows = [
            line(request_id="r1", event_id="e1", ts_ms=300, kind="request_end"),
            line(request_id="r1", event_id="e2", ts_ms=100, kind="request_end"),
            line(request_id="r1", event_id="e3", ts_ms=250, kind="first_response"),
            line(request_id="r1", event_id="e4", ts_ms=180, kind="first_response"),
            line(request_id="r1", event_id="e5", ts_ms=100, kind="tool", tool_ok=False),
            line(request_id="r1", event_id="e6", ts_ms=100, kind="tool", tool_ok=True),
            line(request_id="r2", event_id="e1", ts_ms=5, kind="request_end"),
            line(request_id="r2", event_id="e2", ts_ms=5, kind="first_response"),
            line(request_id="r3", event_id="e1", ts_ms=7, kind="first_response"),
        ]
        report = clean_and_aggregate_jsonl(rows)
        by_id = {request["request_id"]: request for request in report["requests"]}
        self.assertEqual(by_id["r1"]["request_end_ms"], 100.0)
        self.assertEqual(by_id["r1"]["first_response_ms"], 180.0)
        self.assertEqual(by_id["r1"]["e2e_ms"], 80.0)
        self.assertEqual(by_id["r1"]["tool_calls"], 2)
        self.assertEqual(by_id["r1"]["tool_failures"], 1)
        self.assertEqual(by_id["r2"]["e2e_ms"], 0.0)
        self.assertIsNone(by_id["r3"]["e2e_ms"])
        self.assertEqual(report["stats"]["negative_latency"], 0)

    def test_missing_optional_fields_and_unknown_kind(self):
        rows = [
            line(event_id="e1", ts_ms=10, kind="heartbeat"),
            line(event_id="e2", ts_ms=20, kind="tool", tool_ok=True),
        ]
        report = clean_and_aggregate_jsonl(rows)
        self.assertEqual(report["events"][0]["text"], "")
        self.assertIsNone(report["events"][0]["tool_ok"])
        self.assertEqual(report["requests"][0]["tool_calls"], 1)
        self.assertEqual(report["requests"][0]["tool_failures"], 0)
        self.assertIsNone(report["requests"][0]["e2e_ms"])
        self.assertEqual(report["stats"]["negative_latency"], 0)

    def test_streaming_generator_input(self):
        def stream():
            yield line(request_id="r", event_id="1", ts_ms=10, kind="request_end")
            yield "oops"
            yield line(request_id="r", event_id="2", ts_ms=30, kind="first_response")

        report = clean_and_aggregate_jsonl(stream())
        self.assertEqual(report["stats"]["bad_json"], 1)
        self.assertEqual(report["requests"][0]["e2e_ms"], 20.0)

    def test_all_bad_lines(self):
        report = clean_and_aggregate_jsonl(["", "x", "{}"])
        self.assertEqual(report["events"], [])
        self.assertEqual(report["requests"], [])
        self.assertEqual(
            report["stats"],
            {
                "total_lines": 3,
                "blank_lines": 1,
                "bad_json": 1,
                "bad_schema": 1,
                "duplicate": 0,
                "negative_latency": 0,
            },
        )


def _row(row_id, language="en", device="web", failure_type="none"):
    return {
        "id": row_id,
        "language": language,
        "device": device,
        "failure_type": failure_type,
    }


class StratifiedSampleTests(unittest.TestCase):
    def test_quota_report_and_shortfall(self):
        rows = (
            [_row(i) for i in range(1, 6)]
            + [_row(i, "zh", "app", "timeout") for i in range(6, 9)]
            + [_row(i, "en", "app", "none") for i in range(9, 12)]
        )
        quotas = {
            ("zh", "app", "timeout"): 5,
            ("en", "web", "none"): 2,
            ("ja", "web", "none"): 4,
            ("en", "app", "none"): 0,
        }
        report = stratified_sample(rows, quotas, seed=7)
        self.assertEqual(report["selected"], 5)
        self.assertEqual(report["requested"], 11)
        self.assertEqual(report["duplicates_removed"], 0)
        self.assertEqual(
            report["buckets"],
            [
                {"key": ("en", "app", "none"), "available": 3, "requested": 0, "selected": 0, "shortfall": 0},
                {"key": ("en", "web", "none"), "available": 5, "requested": 2, "selected": 2, "shortfall": 0},
                {"key": ("ja", "web", "none"), "available": 0, "requested": 4, "selected": 0, "shortfall": 4},
                {"key": ("zh", "app", "timeout"), "available": 3, "requested": 5, "selected": 3, "shortfall": 2},
            ],
        )
        selected_ids = {row["id"] for row in report["rows"]}
        self.assertEqual(len(selected_ids), 5)
        self.assertTrue(selected_ids <= {1, 2, 3, 4, 5, 6, 7, 8})

    def test_deterministic_and_quota_order_independent(self):
        rows = [_row(i) for i in range(6)] + [_row(i, "zh") for i in range(6, 10)]
        quotas = {("en", "web", "none"): 3, ("zh", "web", "none"): 2}
        first = stratified_sample(rows, quotas, seed=11)
        second = stratified_sample(rows, quotas, seed=11)
        reordered = dict(reversed(list(quotas.items())))
        third = stratified_sample(rows, reordered, seed=11)
        self.assertEqual(first["rows"], second["rows"])
        self.assertEqual(first["rows"], third["rows"])
        self.assertEqual(first["buckets"], third["buckets"])

    def test_seed_changes_selection(self):
        rows = [_row(i) for i in range(8)]
        quotas = {("en", "web", "none"): 3}
        chosen_sets = {
            frozenset(row["id"] for row in stratified_sample(rows, quotas, seed=seed)["rows"])
            for seed in range(12)
        }
        self.assertGreater(len(chosen_sets), 1)

    def test_short_bucket_never_repeats_rows(self):
        rows = [_row(1), _row(2)]
        report = stratified_sample(rows, {("en", "web", "none"): 5}, seed=0)
        self.assertEqual([row["id"] for row in report["rows"]], [1, 2])
        self.assertEqual(report["buckets"][0]["shortfall"], 3)
        self.assertEqual(report["buckets"][0]["selected"], 2)

    def test_default_buckets_and_stringification(self):
        rows = [
            {"id": 0},
            {"id": 1, "language": None, "device": 123, "failure_type": None},
        ]
        quotas = {("unknown", "unknown", "none"): 1, ("unknown", "123", "none"): 1}
        report = stratified_sample(rows, quotas, seed=0)
        self.assertEqual(sorted(row["id"] for row in report["rows"]), [0, 1])
        self.assertTrue(all(bucket["shortfall"] == 0 for bucket in report["buckets"]))

    def test_duplicate_ids_removed_first_wins(self):
        rows = [
            _row(1),
            _row(2),
            {"id": 1, "language": "zh", "device": "app", "failure_type": "timeout"},
            _row(3),
        ]
        quotas = {("en", "web", "none"): 3, ("zh", "app", "timeout"): 1}
        report = stratified_sample(rows, quotas, seed=0)
        self.assertEqual(report["duplicates_removed"], 1)
        self.assertEqual(sorted(row["id"] for row in report["rows"]), [1, 2, 3])
        en_bucket = report["buckets"][0]
        zh_bucket = report["buckets"][1]
        self.assertEqual(en_bucket["available"], 3)
        self.assertEqual(zh_bucket["available"], 0)
        self.assertEqual(zh_bucket["shortfall"], 1)

    def test_local_rng_does_not_affect_global_random(self):
        random.seed(12345)
        expected = random.random()
        random.seed(12345)
        stratified_sample([_row(i) for i in range(6)], {("en", "web", "none"): 3}, seed=99)
        actual = random.random()
        self.assertEqual(actual, expected)

    def test_accepts_generator_and_does_not_mutate_rows(self):
        rows = [_row(i) for i in range(4)]
        before = [dict(row) for row in rows]
        report = stratified_sample((row for row in rows), {("en", "web", "none"): 2}, seed=3)
        self.assertEqual(len(report["rows"]), 2)
        self.assertEqual(rows, before)

    def test_invalid_inputs(self):
        rows = [_row(1)]
        with self.assertRaises(ValueError):
            stratified_sample([{"language": "en"}], {("en", "web", "none"): 1}, seed=0)
        with self.assertRaises(ValueError):
            stratified_sample(rows, {("en", "web", "none"): -1}, seed=0)
        with self.assertRaises(ValueError):
            stratified_sample(rows, {("en", "web", "none"): True}, seed=0)
        with self.assertRaises(ValueError):
            stratified_sample(rows, {("en", "web", "none"): 1.5}, seed=0)  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            stratified_sample(rows, {("en", "web"): 1}, seed=0)  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            stratified_sample(rows, {(1, "web", "none"): 1}, seed=0)  # type: ignore[dict-item]


class LatencySummaryTests(unittest.TestCase):
    def test_quantile_known_values(self):
        values = [0, 10, 20, 30]
        self.assertEqual(quantile_linear(values, 0.0), 0)
        self.assertEqual(quantile_linear(values, 1.0), 30)
        self.assertAlmostEqual(quantile_linear(values, 0.25), 7.5)
        self.assertAlmostEqual(quantile_linear(values, 0.5), 15.0)
        self.assertAlmostEqual(quantile_linear(values, 0.9), 27.0)
        self.assertAlmostEqual(quantile_linear(values, 0.95), 28.5)
        self.assertAlmostEqual(quantile_linear(values, 0.99), 29.7)
        self.assertAlmostEqual(quantile_linear([0, 10], 0.5), 5.0)
        self.assertEqual(quantile_linear([7], 0.33), 7.0)

    def test_quantile_order_independent_and_non_mutating(self):
        values = [30, 0, 20, 10]
        before = list(values)
        self.assertAlmostEqual(quantile_linear(values, 0.95), 28.5)
        self.assertEqual(values, before)
        self.assertAlmostEqual(quantile_linear(iter(values), 0.5), 15.0)

    def test_quantile_empty(self):
        self.assertIsNone(quantile_linear([], 0.5))
        self.assertIsNone(quantile_linear(iter(()), 0.95))

    def test_quantile_invalid(self):
        with self.assertRaises(ValueError):
            quantile_linear([1.0], -0.1)
        with self.assertRaises(ValueError):
            quantile_linear([1.0], 1.1)
        with self.assertRaises(ValueError):
            quantile_linear([1.0], float("nan"))
        with self.assertRaises(TypeError):
            quantile_linear([1.0], "0.5")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            quantile_linear([1.0], True)
        with self.assertRaises(ValueError):
            quantile_linear([1.0, float("nan")], 0.5)
        with self.assertRaises(ValueError):
            quantile_linear([1.0, float("inf")], 0.5)
        with self.assertRaises(TypeError):
            quantile_linear(["3"], 0.5)  # type: ignore[list-item]

    def test_latency_summary_known_values(self):
        summary = latency_summary([30, 0, 10, 20])
        self.assertEqual(summary["count"], 4)
        self.assertAlmostEqual(summary["mean"], 15.0)
        self.assertAlmostEqual(summary["p50"], 15.0)
        self.assertAlmostEqual(summary["p90"], 27.0)
        self.assertAlmostEqual(summary["p95"], 28.5)
        self.assertAlmostEqual(summary["p99"], 29.7)

    def test_latency_summary_empty(self):
        self.assertEqual(
            latency_summary([]),
            {"count": 0, "mean": None, "p50": None, "p90": None, "p95": None, "p99": None},
        )
        self.assertIsNone(latency_summary(iter(()))["p95"])

    def test_latency_summary_rejects_bad_telemetry(self):
        with self.assertRaises(ValueError):
            latency_summary([1.0, -1.0])
        with self.assertRaises(ValueError):
            latency_summary([float("nan")])
        with self.assertRaises(ValueError):
            latency_summary([float("inf")])
        with self.assertRaises(TypeError):
            latency_summary([True])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            latency_summary(["3"])  # type: ignore[list-item]

    def test_percentiles_are_monotonic(self):
        values = [5, 1, 9, 3, 7, 2, 8, 4, 6, 10]
        summary = latency_summary(values)
        self.assertLessEqual(summary["p50"], summary["p90"])
        self.assertLessEqual(summary["p90"], summary["p95"])
        self.assertLessEqual(summary["p95"], summary["p99"])
        self.assertGreaterEqual(summary["p50"], min(values))
        self.assertLessEqual(summary["p99"], max(values))
        self.assertAlmostEqual(summary["mean"], 5.5)
        self.assertEqual(quantile_linear(values, 0.0), 1.0)
        self.assertEqual(quantile_linear(values, 1.0), 10.0)


class PaddingTests(unittest.TestCase):
    def setUp(self):
        self.sequences = [
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            [[7.0, 8.0]],
            [],
        ]

    def test_pad_shapes_mask_and_pad_value(self):
        padded, mask, lengths = pad_sequences(self.sequences, pad_value=-1.0)
        self.assertEqual(lengths, [3, 1, 0])
        self.assertEqual(len(padded), 3)
        self.assertTrue(all(len(example) == 3 for example in padded))
        self.assertEqual(padded[0], [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        self.assertEqual(padded[1], [[7.0, 8.0], [-1.0, -1.0], [-1.0, -1.0]])
        self.assertEqual(padded[2], [[-1.0, -1.0], [-1.0, -1.0], [-1.0, -1.0]])
        self.assertEqual(mask, [[True, True, True], [True, False, False], [False, False, False]])
        self.assertEqual(
            self.sequences,
            [[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], [[7.0, 8.0]], []],
        )

    def test_pad_accepts_generator(self):
        padded, mask, lengths = pad_sequences(seq for seq in self.sequences)
        self.assertEqual(len(padded), 3)
        self.assertEqual(lengths, [3, 1, 0])
        self.assertEqual(mask[1], [True, False, False])

    def test_unpad_roundtrip_and_copies(self):
        padded, mask, lengths = pad_sequences(self.sequences, pad_value=-1.0)
        recovered = unpad_sequences(padded, lengths)
        self.assertEqual(recovered, self.sequences)
        recovered[0][0][0] = 999.0
        self.assertEqual(padded[0][0][0], 1.0)
        padded[1][1][0] = 555.0
        again = unpad_sequences(padded, lengths)
        self.assertEqual(again[1], [[7.0, 8.0]])

    def test_masked_mean_pool(self):
        padded, mask, _ = pad_sequences(self.sequences, pad_value=-1.0)
        self.assertEqual(masked_mean_pool(padded, mask), [[3.0, 4.0], [7.0, 8.0], [0.0, 0.0]])
        # Padded positions must not leak into the mean even when they are huge.
        padded[2] = [[100.0, 100.0], [100.0, 100.0], [100.0, 100.0]]
        self.assertEqual(masked_mean_pool(padded, mask)[2], [0.0, 0.0])
        self.assertEqual(masked_mean_pool([], []), [])
        self.assertEqual(masked_mean_pool([[]], [[]]), [[]])

    def test_pad_invalid_inputs(self):
        with self.assertRaises(ValueError):
            pad_sequences([])
        with self.assertRaises(ValueError):
            pad_sequences([[], []])
        with self.assertRaises(ValueError):
            pad_sequences([[[1.0, 2.0]], [[3.0]]])
        with self.assertRaises(ValueError):
            pad_sequences([[[1.0, float("nan")]]])
        with self.assertRaises(ValueError):
            pad_sequences([[[1.0, 2.0]]], pad_value=float("inf"))
        with self.assertRaises(TypeError):
            pad_sequences([[[1.0, 2.0]], "bad"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            pad_sequences([[[True]]])  # bool is not a numeric feature

    def test_unpad_and_pool_invalid_inputs(self):
        padded, mask, lengths = pad_sequences(self.sequences)
        with self.assertRaises(ValueError):
            unpad_sequences(padded, lengths + [0])
        with self.assertRaises(ValueError):
            unpad_sequences(padded, [3, 4, 0])
        with self.assertRaises(ValueError):
            unpad_sequences(padded, [3, -1, 0])
        with self.assertRaises(TypeError):
            unpad_sequences(padded, [3, True, 0])
        with self.assertRaises(ValueError):
            masked_mean_pool(padded, mask[:-1])
        with self.assertRaises(ValueError):
            masked_mean_pool(padded, [mask[0], mask[1][:2], mask[2]])
        with self.assertRaises(TypeError):
            masked_mean_pool(padded, [[1, 1, 1], [True, False, False], [False, False, False]])


class ClassificationMetricsTests(unittest.TestCase):
    def test_known_multiclass_example(self):
        report = classification_metrics([0, 0, 1, 1, 2, 2], [0, 1, 1, 2, 2, 2])
        self.assertEqual(report["count"], 6)
        self.assertEqual(report["ignored"], 0)
        self.assertEqual(report["labels"], [0, 1, 2])
        self.assertAlmostEqual(report["accuracy"], 4 / 6)
        self.assertAlmostEqual(report["macro_f1"], (2 / 3 + 1 / 2 + 4 / 5) / 3)
        expected = [
            (0, 2, 1, 1, 0, 1, 1.0, 0.5, 2 / 3),
            (1, 2, 2, 1, 1, 1, 0.5, 0.5, 0.5),
            (2, 2, 3, 2, 1, 0, 2 / 3, 1.0, 0.8),
        ]
        for row, values in zip(report["per_class"], expected):
            label, support, predicted, tp, fp, fn, precision, recall, f1 = values
            self.assertEqual(row["label"], label)
            self.assertEqual(row["support"], support)
            self.assertEqual(row["predicted"], predicted)
            self.assertEqual(row["tp"], tp)
            self.assertEqual(row["fp"], fp)
            self.assertEqual(row["fn"], fn)
            self.assertAlmostEqual(row["precision"], precision)
            self.assertAlmostEqual(row["recall"], recall)
            self.assertAlmostEqual(row["f1"], f1)

    def test_ignore_index_removes_positions(self):
        y_true = [0, 1, -100, 2, -100]
        y_pred = [0, 2, -100, 2, 5]
        report = classification_metrics(y_true, y_pred, ignore_index=-100)
        self.assertEqual(report["ignored"], 2)
        self.assertEqual(report["count"], 3)
        self.assertEqual(report["labels"], [0, 1, 2])
        self.assertAlmostEqual(report["accuracy"], 2 / 3)
        self.assertAlmostEqual(report["macro_f1"], (1.0 + 0.0 + 2 / 3) / 3)
        per_class = {row["label"]: row for row in report["per_class"]}
        self.assertEqual(per_class[1]["support"], 1)
        self.assertEqual(per_class[1]["predicted"], 0)
        self.assertEqual(per_class[1]["f1"], 0.0)
        self.assertEqual(per_class[2]["tp"], 1)
        self.assertEqual(per_class[2]["fp"], 1)

    def test_ignore_index_in_valid_prediction_raises(self):
        with self.assertRaises(ValueError):
            classification_metrics([0, 1], [0, -100], ignore_index=-100)

    def test_zero_denominators(self):
        report = classification_metrics([0, 1], [0, 0])
        per_class = {row["label"]: row for row in report["per_class"]}
        self.assertAlmostEqual(report["accuracy"], 0.5)
        self.assertEqual(per_class[0]["precision"], 0.5)
        self.assertEqual(per_class[0]["recall"], 1.0)
        self.assertAlmostEqual(per_class[0]["f1"], 2 / 3)
        self.assertEqual(per_class[1]["predicted"], 0)
        self.assertEqual(per_class[1]["precision"], 0.0)
        self.assertEqual(per_class[1]["recall"], 0.0)
        self.assertEqual(per_class[1]["f1"], 0.0)
        self.assertAlmostEqual(report["macro_f1"], (2 / 3 + 0.0) / 2)

    def test_all_correct_and_all_wrong(self):
        good = classification_metrics([0, 1, 2, 2], [0, 1, 2, 2])
        self.assertEqual(good["accuracy"], 1.0)
        self.assertEqual(good["macro_f1"], 1.0)
        bad = classification_metrics([0, 1], [1, 0])
        self.assertEqual(bad["accuracy"], 0.0)
        self.assertEqual(bad["macro_f1"], 0.0)

    def test_string_labels_and_explicit_labels(self):
        report = classification_metrics(["cat", "dog", "cat"], ["cat", "cat", "cat"])
        self.assertEqual(report["labels"], ["cat", "dog"])
        self.assertAlmostEqual(report["accuracy"], 2 / 3)
        self.assertAlmostEqual(report["macro_f1"], 0.4)
        per_class = {row["label"]: row for row in report["per_class"]}
        self.assertAlmostEqual(per_class["cat"]["precision"], 2 / 3)
        self.assertEqual(per_class["cat"]["recall"], 1.0)
        self.assertAlmostEqual(per_class["cat"]["f1"], 0.8)

        explicit = classification_metrics(
            ["cat", "dog", "cat"], ["cat", "cat", "cat"], labels=["cat", "dog", "bird"]
        )
        self.assertEqual(explicit["labels"], ["bird", "cat", "dog"])
        self.assertEqual(explicit["per_class"][0]["support"], 0)
        self.assertEqual(explicit["per_class"][0]["f1"], 0.0)
        self.assertAlmostEqual(explicit["macro_f1"], 0.8 / 3)

        with self.assertRaises(ValueError):
            classification_metrics(["cat"], ["cat"], labels=[])
        with self.assertRaises(ValueError):
            classification_metrics(["cat", "dog"], ["cat", "cat"], labels=["cat"])
        with self.assertRaises(ValueError):
            classification_metrics(["cat"], ["cat"], labels=["cat", "cat"])

    def test_empty_or_invalid_inputs(self):
        with self.assertRaises(ValueError):
            classification_metrics([], [])
        with self.assertRaises(ValueError):
            classification_metrics([-100, -100], [0, 1], ignore_index=-100)
        with self.assertRaises(ValueError):
            classification_metrics([0, 1], [0])
        with self.assertRaises(ValueError):
            classification_metrics(["a", 1], ["a", 1])

    def test_random_against_bruteforce(self):
        rng = random.Random(2024)
        alphabet = ["a", "b", "c", "d"]
        y_true = [rng.choice(alphabet) for _ in range(300)]
        y_pred = [rng.choice(alphabet) for _ in range(300)]
        report = classification_metrics(y_true, y_pred)
        correct = sum(t == p for t, p in zip(y_true, y_pred))
        self.assertAlmostEqual(report["accuracy"], correct / len(y_true))
        f1_values = []
        for label in report["labels"]:
            tp = sum(t == label and p == label for t, p in zip(y_true, y_pred))
            fp = sum(t != label and p == label for t, p in zip(y_true, y_pred))
            fn = sum(t == label and p != label for t, p in zip(y_true, y_pred))
            expected_f1 = 2 * tp / (2 * tp + fp + fn)
            row = report["per_class"][report["labels"].index(label)]
            self.assertEqual(row["tp"], tp)
            self.assertEqual(row["fp"], fp)
            self.assertEqual(row["fn"], fn)
            self.assertAlmostEqual(row["f1"], expected_f1)
            f1_values.append(expected_f1)
        self.assertAlmostEqual(report["macro_f1"], sum(f1_values) / len(f1_values))


if __name__ == "__main__":
    unittest.main(verbosity=2)
