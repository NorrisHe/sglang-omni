# SPDX-License-Identifier: Apache-2.0
"""Concurrency and preemption tests for the CPU tool Session stage."""

import asyncio
import threading
from collections.abc import Mapping

import pytest

from sglang_omni.models.tools.runner import ToolRunner
from sglang_omni.models.tools.session import ToolHooks
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    SESSION_METADATA_KEY,
    SessionIdentity,
    SessionOperation,
    SessionOperationKind,
    TimedChunk,
)
from sglang_omni.proto.streams import CONTROL, INTERRUPT, SESSION_CONTROL
from sglang_omni.proto.tools import (
    ToolCall,
    ToolResponse,
    tool_call_chunk,
    tool_responses_of,
)
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.session import SessionContext, SessionScheduler


def stage_payload(request_id: str = "req") -> StagePayload:
    return StagePayload(request_id=request_id, request=OmniRequest(None), data={})


def session_payload(
    request_id: str,
    operation: SessionOperationKind,
    session_identity: SessionIdentity,
    chunk: TimedChunk | None = None,
    *,
    should_preempt: bool = False,
) -> StagePayload:
    op = SessionOperation(
        operation=operation,
        session_identity=session_identity,
        stages=["tool"],
        chunk=chunk,
        should_preempt=should_preempt,
    )
    return StagePayload(
        request_id=request_id,
        request=OmniRequest(None, metadata={SESSION_METADATA_KEY: op.to_dict()}),
        data={},
    )


def drain_outbox_streams(scheduler: SessionScheduler) -> list[TimedChunk]:
    chunks: list[TimedChunk] = []
    while not scheduler.outbox.empty():
        message = scheduler.outbox.get_nowait()
        if message.type == "stream":
            chunks.append(TimedChunk.from_dict(message.data))
        else:
            pass
    return chunks


def test_respond_all_runs_sync_and_async_tools_concurrently_in_call_order() -> None:
    sync_barrier = threading.Barrier(2, timeout=2.0)

    def sync_peer(arguments: Mapping[str, object]) -> dict[str, object]:
        sync_barrier.wait()
        return {"sync": arguments["tag"]}

    def failing_tool(arguments: Mapping[str, object]) -> dict[str, object]:
        raise ValueError(f"bad {arguments['tag']}")

    async def exercise() -> list[ToolResponse]:
        first_started = asyncio.Event()
        second_started = asyncio.Event()

        async def async_first(arguments: Mapping[str, object]) -> dict[str, object]:
            first_started.set()
            await asyncio.wait_for(second_started.wait(), timeout=2.0)
            return {"async": arguments["tag"]}

        async def async_second(arguments: Mapping[str, object]) -> dict[str, object]:
            second_started.set()
            await asyncio.wait_for(first_started.wait(), timeout=2.0)
            return {"async": arguments["tag"]}

        runner = ToolRunner(
            {
                "sync_peer": sync_peer,
                "failing": failing_tool,
                "async_first": async_first,
                "async_second": async_second,
            }
        )
        calls = [
            ToolCall(id="c0", name="async_first", arguments={"tag": "a0"}),
            ToolCall(id="c1", name="sync_peer", arguments={"tag": "s0"}),
            ToolCall(id="c2", name="failing", arguments={"tag": "boom"}),
            ToolCall(id="c3", name="async_second", arguments={"tag": "a1"}),
            ToolCall(id="c4", name="sync_peer", arguments={"tag": "s1"}),
        ]
        return await runner.respond_all(calls)

    responses = asyncio.run(exercise())
    assert [(r.id, r.name, r.response) for r in responses] == [
        ("c0", "async_first", {"async": "a0"}),
        ("c1", "sync_peer", {"sync": "s0"}),
        ("c2", "failing", {"error": "bad boom"}),
        ("c3", "async_second", {"async": "a1"}),
        ("c4", "sync_peer", {"sync": "s1"}),
    ]


def test_tool_hooks_skips_execution_when_already_cancelled() -> None:
    invocations: list[Mapping[str, object]] = []

    def side_effect_tool(arguments: Mapping[str, object]) -> dict[str, object]:
        invocations.append(arguments)
        return {"ok": True}

    hooks = ToolHooks(ToolRunner({"side_effect": side_effect_tool}))
    cancelled = threading.Event()
    cancelled.set()
    emitted: list[TimedChunk] = []
    context = SessionContext(
        session_identity=SessionIdentity("session-cancelled"),
        cancelled=cancelled,
        emit=emitted.append,
    )

    with pytest.raises(ValueError, match="tool_call chunks"):
        hooks.append(
            TimedChunk("text", 0, 0, 0, {"text": "wrong"}, format="text"),
            stage_payload(),
            context,
        )

    chunk = tool_call_chunk(
        [ToolCall(id="call_1", name="side_effect", arguments={"x": 1})], turn=1
    )
    result = hooks.append(chunk, stage_payload(), context)
    assert result.data == {}
    assert invocations == []
    assert emitted == []


def test_tool_hooks_reuses_persistent_event_loop_across_turns() -> None:
    loops: list[asyncio.AbstractEventLoop] = []

    async def inspect_loop(arguments: Mapping[str, object]) -> dict[str, object]:
        loops.append(asyncio.get_running_loop())
        return {"turn": arguments["turn"]}

    hooks = ToolHooks(ToolRunner({"inspect_loop": inspect_loop}))
    emitted: list[TimedChunk] = []
    context = SessionContext(
        session_identity=SessionIdentity("session-loop"),
        cancelled=threading.Event(),
        emit=emitted.append,
    )
    for turn in (1, 2):
        hooks.append(
            tool_call_chunk(
                [
                    ToolCall(
                        id=f"c_{turn}", name="inspect_loop", arguments={"turn": turn}
                    )
                ],
                turn=turn,
            ),
            stage_payload(),
            context,
        )
    assert len(loops) == 2
    assert loops[0] is loops[1]
    assert [tool_responses_of(chunk)[0].response for chunk in emitted] == [
        {"turn": 1},
        {"turn": 2},
    ]


def test_preempting_control_cancels_in_flight_tool_append_and_preserves_session() -> (
    None
):
    async_entered = threading.Event()
    async_cancelled = threading.Event()
    sync_entered = threading.Event()
    release_sync = threading.Event()

    async def slow_async(arguments: Mapping[str, object]) -> dict[str, object]:
        async_entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            async_cancelled.set()
            raise
        return {"unexpected": True}

    def slow_sync(arguments: Mapping[str, object]) -> dict[str, object]:
        sync_entered.set()
        release_sync.wait(5.0)
        return {"unexpected": True}

    def fast_echo(arguments: Mapping[str, object]) -> dict[str, object]:
        return {"echo": arguments["value"]}

    hooks = ToolHooks(
        ToolRunner(
            {
                "slow_async": slow_async,
                "slow_sync": slow_sync,
                "fast_echo": fast_echo,
            }
        )
    )
    scheduler = SessionScheduler(hooks, max_concurrency=2)
    identity = SessionIdentity("duplex-tool-session")

    def enqueue_and_start(payload: StagePayload) -> threading.Thread:
        scheduler.inbox.put(IncomingMessage(payload.request_id, "new_request", payload))
        item = scheduler.inbox.get_nowait().data
        thread = threading.Thread(target=scheduler.compute, args=(item,))
        thread.start()
        return thread

    open_msg = session_payload("open-1", "open", identity)
    scheduler.inbox.put(IncomingMessage(open_msg.request_id, "new_request", open_msg))
    scheduler.compute(scheduler.inbox.get_nowait().data)

    try:
        turn1_chunk = tool_call_chunk(
            [
                ToolCall(id="c1_0", name="slow_async", arguments={}),
                ToolCall(id="c1_1", name="slow_sync", arguments={}),
            ],
            turn=1,
        )
        append_thread = enqueue_and_start(
            session_payload("append-1", "append", identity, turn1_chunk)
        )
        assert async_entered.wait(2.0)
        assert sync_entered.wait(2.0)

        interrupt_chunk = TimedChunk(
            CONTROL,
            80,
            0,
            1,
            {"type": INTERRUPT},
            format=SESSION_CONTROL,
            turn=1,
        )
        control_thread = enqueue_and_start(
            session_payload(
                "ctrl-1",
                "control",
                identity,
                interrupt_chunk,
                should_preempt=True,
            )
        )

        append_thread.join(0.5)
        control_thread.join(0.5)
        assert not append_thread.is_alive()
        assert not control_thread.is_alive()
        assert async_cancelled.wait(1.0)
        assert drain_outbox_streams(scheduler) == []
        assert identity in scheduler.open_sessions

        turn2_chunk = tool_call_chunk(
            [ToolCall(id="c2_0", name="fast_echo", arguments={"value": 42})],
            turn=2,
        )
        turn2_msg = session_payload("append-2", "append", identity, turn2_chunk)
        scheduler.inbox.put(
            IncomingMessage(turn2_msg.request_id, "new_request", turn2_msg)
        )
        scheduler.compute(scheduler.inbox.get_nowait().data)
        emitted = drain_outbox_streams(scheduler)
        assert len(emitted) == 1
        assert emitted[0].turn == 2
        assert [r.model_dump() for r in tool_responses_of(emitted[0])] == [
            {"id": "c2_0", "name": "fast_echo", "response": {"echo": 42}}
        ]
    finally:
        release_sync.set()
