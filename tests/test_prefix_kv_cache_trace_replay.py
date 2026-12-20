"""Tests for metadata-only prefix KV-cache trace calibration and replay."""

from __future__ import annotations

import hashlib
import json

import pytest

from prefix_cache_evolve.evaluators.baselines import baseline_lru_blocks
from prefix_cache_evolve.evaluators.configuration import EvaluatorConfig
from prefix_cache_evolve.evaluators.evaluation import PrefixKVCacheEvaluator
from prefix_cache_evolve.evaluators.trace_replay import (
    calibrate_anonymized_trace,
    iter_trace_records,
    load_anonymized_trace,
)
from prefix_cache_evolve.problems.prefix_kv_cache.incumbents.registry import current_incumbent
from prefix_cache_evolve.problems.prefix_kv_cache.runner import (
    calibrate_trace_report,
    replay_trace_report,
)


@pytest.mark.parametrize("session", [None, "mooncake:unknown"])
def test_unknown_sessions_reach_policy_as_none(tmp_path, session):
    path = tmp_path / "trace.jsonl"
    record = _record(timestamp_ms=0, prefix_path=["root"], prompt_length=4, request_type="agent")
    record["session_hash"] = session
    _write_trace(path, [record, dict(record, timestamp_ms=100)])
    requests = load_anonymized_trace(path, block_size_tokens=4)
    seen = []

    class ObserveSessions:
        def on_request_start(self, request, now):
            seen.append(request.session_id)

        def on_cache_hit(self, block, request, now):
            pass

        def on_cache_miss(self, block, request, now):
            pass

        def score_admission(self, block, now):
            return 1.0

        def score_eviction(self, block, now):
            return 0.0

    PrefixKVCacheEvaluator(
        EvaluatorConfig(block_size_tokens=4, capacity_sweep_blocks=(4,))
    ).evaluate_requests(lambda *args: ObserveSessions(), requests)
    assert seen == [None, None]
    assert all(record.as_dict()["session_hash"] is None for record in iter_trace_records(path))
    calibration = calibrate_anonymized_trace(path)
    assert calibration["session_count"] == 0
    assert calibration["requests_without_session"] == 2


@pytest.mark.parametrize("field", ["tenant_hash", "session_hash", "prefix_path"])
def test_empty_opaque_ids_cannot_alias_unrelated_requests(tmp_path, field):
    path = tmp_path / "trace.jsonl"
    record = _record(timestamp_ms=0, prefix_path=["root"], prompt_length=4, request_type="agent")
    record[field] = [" "] if field == "prefix_path" else " "
    _write_trace(path, [record])
    with pytest.raises(ValueError, match="must not be empty"):
        load_anonymized_trace(path, block_size_tokens=4)


def test_trace_loader_hides_content_and_preserves_opaque_prefix_reuse(tmp_path) -> None:
    trace_path = tmp_path / "trace.jsonl"
    _write_trace(
        trace_path,
        [
            _record(
                timestamp_ms=0,
                prefix_path=["root", "branch-a"],
                prompt_length=8,
                request_type="chat",
            ),
            _record(
                timestamp_ms=20,
                prefix_path=["root", "branch-a"],
                prompt_length=8,
                request_type="chat",
            ),
            _record(
                timestamp_ms=250,
                prefix_path=["root", "branch-b", "tail"],
                prompt_length=9,
                request_type="agent",
            ),
        ],
    )

    requests = load_anonymized_trace(
        trace_path,
        block_size_tokens=4,
        arrival_bucket_ms=100,
    )

    assert [request.arrival_step for request in requests] == [0, 0, 2]
    assert all(request.info.prompt_tokens == () for request in requests)
    assert requests[0].prompt_tokens == requests[1].prompt_tokens
    assert requests[0].prompt_tokens[:4] == requests[2].prompt_tokens[:4]
    assert requests[0].prompt_tokens[4:] != requests[2].prompt_tokens[4:8]

    result = PrefixKVCacheEvaluator(
        EvaluatorConfig(capacity_blocks=4, capacity_sweep_blocks=(4,))
    ).evaluate_requests(baseline_lru_blocks, requests)
    assert result.split_metrics["validation"]["token_hit_rate"] > 0.0


def test_trace_calibration_reports_mix_depth_bursts_and_lengths(tmp_path) -> None:
    trace_path = tmp_path / "trace.jsonl"
    _write_trace(
        trace_path,
        [
            _record(
                timestamp_ms=0,
                prefix_path=["root", "a"],
                prompt_length=8,
                output_length=32,
                request_type="chat",
            ),
            _record(
                timestamp_ms=20,
                prefix_path=["root", "b"],
                prompt_length=7,
                output_length=64,
                request_type="chat",
            ),
            _record(
                timestamp_ms=250,
                prefix_path=["root", "agent", "tail"],
                prompt_length=9,
                output_length=256,
                request_type="agent",
            ),
        ],
    )

    calibration = calibrate_anonymized_trace(trace_path, arrival_bucket_ms=100)

    assert calibration["request_count"] == 3
    assert calibration["workload_mix"]["chat"]["count"] == 2
    assert calibration["prefix_depth_blocks"]["p95"] == 3.0
    assert calibration["output_length_tokens"]["p99"] == 256.0
    assert calibration["arrival_bursts"]["same_bucket_request_fraction"] == pytest.approx(2 / 3)


def test_trace_calibration_report_records_source_hash(tmp_path) -> None:
    trace_path = tmp_path / "trace.jsonl"
    output_path = tmp_path / "calibration.json"
    _write_trace(
        trace_path,
        [
            _record(
                timestamp_ms=0,
                prefix_path=["root", "branch"],
                prompt_length=8,
                request_type="chat",
            )
        ],
    )

    payload = calibrate_trace_report(
        trace_path,
        output_path=output_path,
        arrival_bucket_ms=100,
        request_limit=None,
    )

    assert output_path.exists()
    assert payload["trace_path"] == str(trace_path)
    assert len(payload["trace_sha256"]) == 64


def test_trace_loader_rejects_raw_prompt_content_even_when_nested(tmp_path) -> None:
    trace_path = tmp_path / "trace.jsonl"
    record = _record(
        timestamp_ms=0,
        prefix_path=["root"],
        prompt_length=4,
        request_type="chat",
    )
    record["metadata"] = {"messages": [{"content": "secret prompt"}]}
    _write_trace(trace_path, [record])

    with pytest.raises(ValueError, match="raw-content fields are forbidden"):
        load_anonymized_trace(trace_path, block_size_tokens=4)


def test_trace_loader_rejects_prefix_depth_inconsistent_with_block_size(
    tmp_path,
) -> None:
    trace_path = tmp_path / "trace.jsonl"
    _write_trace(
        trace_path,
        [
            _record(
                timestamp_ms=0,
                prefix_path=["root"],
                prompt_length=8,
                request_type="chat",
            )
        ],
    )

    with pytest.raises(ValueError, match="prefix_path depth"):
        load_anonymized_trace(trace_path, block_size_tokens=4)


def test_trace_loader_rejects_negative_priority(tmp_path) -> None:
    trace_path = tmp_path / "trace.jsonl"
    record = _record(
        timestamp_ms=0,
        prefix_path=["root"],
        prompt_length=4,
        request_type="chat",
    )
    record["priority"] = -1
    _write_trace(trace_path, [record])

    with pytest.raises(ValueError, match="priority must be an integer >= 0"):
        load_anonymized_trace(trace_path, block_size_tokens=4)


def test_replay_report_runs_deployable_baselines_on_fixed_trace(tmp_path) -> None:
    trace_path = tmp_path / "trace.jsonl"
    output_path = tmp_path / "replay.json"
    candidate_path = tmp_path / "candidate.py"
    candidate_path.write_text(
        current_incumbent("production").source_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    _write_trace(
        trace_path,
        [
            _record(
                timestamp_ms=index * 100,
                prefix_path=["root", "branch"],
                prompt_length=8,
                request_type="chat",
            )
            for index in range(3)
        ],
    )

    payload = replay_trace_report(
        trace_path,
        output_path=output_path,
        candidate_program=candidate_path,
        arrival_bucket_ms=100,
        request_limit=None,
        config_file="configs/prefix_kv_cache.yaml",
        capacity_sweep_blocks=(4,),
        block_size_tokens=4,
    )

    assert output_path.exists()
    assert payload["request_count"] == 3
    assert payload["capacity_blocks"] == [4]
    assert len(payload["trace_sha256"]) == 64
    assert len(payload["request_stream_sha256"]) == 64
    assert payload["results"]["candidate"]["success"] is True
    assert payload["results"]["lru"]["split_metrics"]["validation"]["token_hit_rate"] > 0.0


def _record(
    *,
    timestamp_ms: int,
    prefix_path: list[str],
    prompt_length: int,
    request_type: str,
    output_length: int = 64,
) -> dict:
    return {
        "timestamp_ms": timestamp_ms,
        "tenant_hash": "tenant-a",
        "session_hash": "session-a",
        "request_type": request_type,
        "priority": 0,
        "prompt_length": prompt_length,
        "output_length": output_length,
        "predicted_output_length": output_length,
        "prefix_path": prefix_path,
    }


def _write_trace(path, records: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def test_incremental_trace_tokens_match_original_json_encoding(tmp_path):
    path = tmp_path / "trace.jsonl"
    identifiers = ['root"', "雪", "line\nbreak", "a,b"] * 32
    length = len(identifiers) * 4 - 1
    record = _record(
        timestamp_ms=0, prefix_path=identifiers, prompt_length=length, request_type="agent"
    )
    _write_trace(path, [record])
    (request,) = load_anonymized_trace(path, block_size_tokens=4)
    expected = []
    for depth in range(1, len(identifiers) + 1):
        label = json.dumps(identifiers[:depth], separators=(",", ":"), ensure_ascii=True).encode()
        for index in range(4):
            digest = hashlib.sha256(label + b":" + str(index).encode()).digest()
            expected.append(int.from_bytes(digest[:8], "big"))
    assert request.prompt_tokens == tuple(expected[:length])
