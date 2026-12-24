"""Development coverage, conversation generation and frozen replay checks."""

import json
from dataclasses import replace

import pytest
from click.testing import CliRunner

from prefix_cache_evolve.evaluators.contracts import PrefixBlockInfo
from prefix_cache_evolve.evaluators.workload_profile import coverage, profile
from prefix_cache_evolve.evaluators.workloads.conversations import (
    ConversationParameters,
    conversations,
    sample_conversation,
)
from prefix_cache_evolve.evaluators.workloads.shared import _block, _request
from prefix_cache_evolve.tools.adaptive_admission import ReuseHistory, adaptive
from prefix_cache_evolve.tools.cli import main
from prefix_cache_evolve.tools.generalisation import temporal_windows
from prefix_cache_evolve.tools.tune_compact import DEFAULT_PARAMETERS


def test_profile_tracks_partial_blocks_and_separates_tenants():
    row = _request(
        request_id=0,
        tenant_id=1,
        session_id=1,
        request_type="test",
        blocks=[_block("x", 4), _block("tail", 4, 1)],
    )
    other = replace(row, info=replace(row.info, tenant_id=2))
    result = profile([row, other, row], 4, 8)
    assert result["reuse_token_fraction"] == pytest.approx(1 / 3)
    assert result["distinct_blocks_to_capacity"] == 2
    assert result["reuse_distance_p50"] == 2
    assert result["reuse_depth_p95"] == 2
    assert result["requests_per_known_session"] == 1.5
    empty = profile([other], 4, 8)
    assert empty["reuse_depth_p95"] is None
    ranges = coverage(result, {"singleton": empty})
    assert ranges["reuse_depth_p95"]["status"] == "unknown"
    assert ranges["reuse_token_fraction"]["status"] == "above"


def test_conversation_growth_and_randomization_are_repeatable():
    params = ConversationParameters(active_sessions=1, max_turns=10, fork_probability=0)
    stream = conversations(50, 4, 7, params)
    assert stream == conversations(50, 4, 7, params)
    assert stream != conversations(50, 4, 8, params)
    assert sample_conversation(13) == sample_conversation(13)
    assert sample_conversation(13) != sample_conversation(14)
    assert len({r.info.session_id for r in stream}) < len(stream)
    for previous, current in zip(stream, stream[1:]):
        if current.info.session_id == previous.info.session_id:
            assert current.prompt_tokens[: previous.info.prompt_length] == previous.prompt_tokens
            assert (
                current.info.prompt_length
                > previous.info.prompt_length + previous.true_output_length
            )
    assert all(not r.info.prompt_tokens for r in stream)
    with pytest.raises(ValueError):
        ConversationParameters(continuation=2)


def test_temporal_windows_drop_prior_sessions_and_rebase_time():
    raw = conversations(6, 4, 7, ConversationParameters())
    records = tuple(
        replace(r, info=replace(r.info, session_id=s))
        for r, s in zip(raw, (1, 2, 2, 3, 4, 1), strict=True)
    )
    first, second = temporal_windows(records, 2, 2)
    assert [r.info.session_id for r in first + second] == [3, 4]
    assert first[0].arrival_step == second[0].arrival_step == 0
    with pytest.raises(ValueError, match="Insufficient"):
        temporal_windows(records[:-1], 2, 2)
    with pytest.raises(ValueError, match="known"):
        temporal_windows(
            (replace(raw[0], info=replace(raw[0].info, session_id=None)), *records[1:]), 2, 2
        )
    with pytest.raises(ValueError, match="No new"):
        temporal_windows(records[:2] * 2, 2, 1)


def test_online_admission_uses_completed_history_and_forgets_old_events():
    request = conversations(1, 4, 3, ConversationParameters())[0].info
    block = PrefixBlockInfo(
        1, 1, None, 12, 44, 48, 4, request.tenant_id, 0, 0, 0, 0, 0, 4.0, last_access_gap=2
    )
    history = ReuseHistory(window=2)
    history.start(request)
    history.observe(block)
    assert history.reuse_depth == 0
    history.start(replace(request, tenant_id=request.tenant_id + 1))
    assert not history.continuation and history.reuse_depth == 12
    unknown = replace(request, session_id=None)
    history.start(unknown)
    history.start(unknown)
    assert not history.continuation and history.reuse_depth == 0
    factory = adaptive(DEFAULT_PARAMETERS)
    policy = factory(8, 4, 1)
    policy.on_request_start(request, 0)
    policy.on_cache_miss(block, request, 0)
    assert policy.score_admission(block, 0) < 0
    policy.on_request_start(request, 1)
    policy.on_cache_miss(block, request, 1)
    assert policy.score_admission(block, 1) > 0
    assert factory(8, 4, 1).score_admission(block, 1) < 0


def test_generalisation_cli_freezes_before_later_replay(tmp_path):
    trace = tmp_path / "dev.jsonl"
    output = tmp_path / "report.json"
    args = [
        "experiments",
        "generalisation",
        "--trace",
        str(trace),
        "--output",
        str(output),
        "--requests",
        "6",
        "--windows",
        "2",
        "--draws",
        "1",
        "--budget",
        "2",
        "--capacity",
        "32",
        "--capacity",
        "64",
    ]
    rows = [
        dict(
            timestamp_ms=i * 100,
            tenant_hash="t",
            session_hash=str(i // 2),
            request_type="chat",
            priority=0,
            prompt_length=16,
            prefix_path=[str(i // 2)],
            output_length=1,
            predicted_output_length=1,
        )
        for i in range(18)
    ]

    def run(records, extra=()):
        trace.write_text("".join(json.dumps(row) + "\n" for row in records))
        result = CliRunner().invoke(main, [*args, *extra])
        assert result.exit_code == 0, result.exception
        return json.loads(output.read_text())

    profile_only = run(rows[:6], ["--profile-only"])
    assert "searches" not in profile_only
    original = run(rows, ["--replay-seed", "2003"])
    assert len(original["synthetic_replay"]["families"]) == 3
    changed = run(rows[:6] + [dict(r, prefix_path=[str(i)]) for i, r in enumerate(rows[6:])])
    assert original["profiles"] == profile_only["profiles"] == changed["profiles"]
    assert original["searches"] == changed["searches"]
    assert original["evaluation"] != changed["evaluation"]
    assert len(original["evaluation"]) == 4
    for row in original["evaluation"]:
        assert len(row["scores"]) == 9
        assert row["scores"]["lru"]["savings"] == 0
        assert row["scores"]["lru"]["hit_rate"] == 0.5
        assert row["requests"] == 6


def test_consecutive_gate_distinguishes_interleaving_from_continuation():
    history = ReuseHistory(window=4)
    request = conversations(1, 4, 3, ConversationParameters())[0].info
    for session in (1, 2, 1, 2):
        history.start(replace(request, session_id=session))
    assert history.continuation and not history.mostly_consecutive
    for _ in range(2):
        history.start(replace(request, session_id=2))
    assert history.mostly_consecutive
    for _ in range(4):
        history.start(replace(request, session_id=None))
    assert not history.mostly_consecutive
