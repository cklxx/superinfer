"""DeepSeek-V4.1 on N CPU pipeline ranks: one process per rank, each binding its own shard of the plan.

    group = RankGroup(config, plan, shard_plan(plan, config.pipeline_ranks))  # spawns, loads, meets at the rendezvous
    group.prefill(slot, ids) -> rank 0's logits row
    group.decode(slots, tokens, positions) -> rank 0's logits rows
    group.free(slot); group.close()

The coordinator (the engine process) cuts the plan (`superinfer.mpk.builders.shard`), checks that the shards are the
plan op for op, and starts rank r in its own spawned process with shard r. Each rank maps the checkpoint onto its
shard alone, binds the CPU adapter for it through the port, loads only its own tensors, and
passes a handshake around the ring (r -> r + 1, the last -> 0) before it reports ready. That is the rendezvous: the
coordinator waits for every rank, within `config.rank_start_timeout_s`.

This is a CPU tool (`--mpk-pipeline-ranks`): the device path does not cut the plan into pipeline stages. On cards the
plan is the (N, N, N) tensor- and expert-parallel cut (`--mpk-ranks`, docs/reports/8card-design.md task 10), so a
pipeline rank never binds a device adapter.

Every call goes to every rank over its control pipe. In a step the tensors flow down the ring: rank 0 embeds the
token, each rank runs its ops and sends the stream on, the last rank sends the logits back to rank 0, and rank 0's
reply is the result the engine samples and the HTTP path returns. The coordinator waits on the replies and on every
rank's process sentinel together: a rank that exits, is killed, or raises fails the call with `RankFailure` naming
it, and the group is dead from then on (every rank is stopped, every later call raises the same failure).
"""

from __future__ import annotations

import json
import multiprocessing
import os
import signal
import time
import traceback
from multiprocessing.connection import Connection, wait
from pathlib import Path
from typing import Any

from superinfer.engine._mpk_v41 import V41Backend, map_checkpoint, require_bind, require_builder
from superinfer.engine._safetensors import LoadReport, load_checkpoint, shard_paths
from superinfer.engine.mpk import MPKEngineConfig, _MPKUnavailable
from superinfer.observability import emit

SETTLE_S = 2.0  # after a failure, the longest the other ranks get to report (or exit) before the message is built
QUIET_S = 0.25  # ... and the shortest: the wait ends once this long passes with no new report
CLOSE_S = 10.0


class RankFailure(RuntimeError):
    """A rank died, raised or missed the rendezvous; the message names every rank that did."""


class _Link:
    """One rank's two ring ends: `receive` from the rank before, `send` to the rank after."""

    def __init__(self, before: Connection, after: Connection) -> None:
        self._before, self._after = before, after

    def send(self, tensors: Any) -> None:
        self._after.send(tensors)

    def receive(self) -> Any:
        return self._before.recv()


def host_bytes(field: str) -> int | None:
    """A /proc/self/status memory field (VmRSS, VmHWM) in bytes; None off Linux."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(field + ":"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def reset_peak() -> int | None:
    """Reset this process's peak RSS (VmHWM) to its current RSS through clear_refs; returns that RSS."""
    try:
        Path("/proc/self/clear_refs").write_text("5")
    except OSError:
        return None
    return host_bytes("VmRSS")


def _rank_main(config: MPKEngineConfig, shard: Any, control: Connection, before: Connection,
               after: Connection) -> None:
    """One rank: bind the shard, load its tensors, the ring handshake, then serve control calls until close."""
    try:
        import torch

        torch.set_num_threads(max(1, (os.cpu_count() or 1) // shard.ranks))
        from superinfer.mpk.builders import weights

        root = Path(config.model_path)
        rss_before = reset_peak()
        # this rank's shard only: every other rank's tensors are unused here and streamed past; FP8/FP4 stay packed
        pmap = weights.map_parameters(weights.open_checkpoint(root), shard.plan, packed_weights=True)
        if pmap.unmapped_ops:
            raise RuntimeError(f"rank {shard.rank}: {len(pmap.unmapped_ops)} shard ops have no checkpoint tensor "
                               f"(first: {pmap.unmapped_ops[0]})")
        link = _Link(before, after)
        runner = require_bind()(
            shard.plan, device="cpu", max_batch_size=config.max_batch_size,
            max_model_len=config.max_model_len, weights=pmap,
            config=json.loads((root / "config.json").read_text()), shard=shard, link=link)
        report = load_checkpoint(root, runner.load_weight)
        held = runner.resident_weight_bytes() if hasattr(runner, "resident_weight_bytes") else None  # fuses now
        peak = host_bytes("VmHWM")
        # the ring handshake: every link carries one message before the first step
        if shard.ranks > 1:
            if shard.rank == 0:
                link.send(("ring", 0))
                if link.receive() != ("ring", shard.ranks - 1):
                    raise RuntimeError("rank 0: the ring handshake came back from the wrong rank")
            else:
                came = link.receive()
                if came != ("ring", shard.rank - 1):
                    raise RuntimeError(f"rank {shard.rank}: ring handshake {came!r}, expected rank {shard.rank - 1}")
                link.send(("ring", shard.rank))
        control.send(("ready", {"rank": shard.rank, "pid": os.getpid(), "start": shard.start, "stop": shard.stop,
                                "op_indices": [op.index for op in runner.plan.ops], "receives": shard.receives,
                                "sends": shard.sends, "param_bytes": shard.param_bytes, "load": report,
                                "resident_param_bytes": pmap.resident_bytes(), "packed_tensors": len(pmap.packed),
                                "resident_weight_bytes": held,
                                "peak_host_bytes": None if rss_before is None or peak is None else peak - rss_before},
                      runner.metrics()))
        while True:
            try:
                command, args = control.recv()
            except EOFError:  # the coordinator is gone
                runner.close()
                return
            if command == "close":
                runner.close()
                control.send(("ok", None, runner.metrics()))
                return
            value = getattr(runner, command)(*args)
            if command in ("prefill", "decode") and shard.rank == 0:
                value = value.numpy()
            else:
                value = None
            control.send(("ok", value, runner.metrics()))
    except BaseException:  # noqa: BLE001 - reported to the coordinator, then this rank exits non-zero
        try:
            control.send(("error", traceback.format_exc(), None))
        finally:
            os._exit(1)


class RankGroup:
    """The runner `V41Backend` calls, backed by one process per rank. Calls are synchronous and one at a time."""

    def __init__(self, config: MPKEngineConfig, plan: Any, shards: list[Any]) -> None:
        from superinfer.mpk.builders.shard import check_concatenation

        check_concatenation(plan, shards)
        self.plan = plan
        self.shards = shards
        self.ranks = len(shards)
        self.vocab = plan.derived["vocab_size"][0]
        self._failure: RankFailure | None = None
        self._metrics: list[dict[str, Any] | None] = [None] * self.ranks
        self.ready: list[dict[str, Any]] = []
        context = multiprocessing.get_context("spawn")
        # ring edge r carries rank r -> rank r + 1 (the last edge, rank N - 1 -> rank 0)
        edges = [context.Pipe(duplex=False) for _ in range(self.ranks)]  # (receive end, send end)
        controls = [context.Pipe() for _ in range(self.ranks)]
        self._procs = []
        self._controls = []
        for rank, shard in enumerate(shards):
            before = edges[rank - 1][0]
            after = edges[rank][1]
            proc = context.Process(target=_rank_main, name=f"mpk-rank-{rank}", daemon=True,
                                   args=(config, shard, controls[rank][1], before, after))
            proc.start()
            self._procs.append(proc)
            self._controls.append(controls[rank][0])
        # only the ranks hold ring ends and their own control end, so a dead rank's peers see EOF
        for receive_end, send_end in edges:
            receive_end.close()
            send_end.close()
        for _, child_end in controls:
            child_end.close()
        self._rendezvous(config.rank_start_timeout_s)

    # -- the rendezvous -----------------------------------------------------------------------------------------
    def _rendezvous(self, timeout_s: float) -> None:
        replies = self._collect(range(self.ranks), "the rendezvous", deadline=time.monotonic() + timeout_s)
        for rank, (kind, info, _) in enumerate(replies):
            if kind != "ready" or info["rank"] != rank:
                self._fail(f"MPK rank {rank} of {self.ranks} answered the rendezvous with {kind!r}")
            shard = self.shards[rank]
            if info["op_indices"] != list(range(shard.start, shard.stop)):
                self._fail(f"MPK rank {rank} of {self.ranks} bound ops {info['op_indices'][:3]}..., "
                           f"not its shard [{shard.start}, {shard.stop})")
            self.ready.append(info)

    @property
    def load_report(self) -> LoadReport:
        """Rank 0's shard count; tensors and bytes uploaded over every rank; the slowest rank's seconds."""
        reports = [info["load"] for info in self.ready]
        return LoadReport(shards=reports[0].shards, tensors=reports[0].tensors, bytes_read=reports[0].bytes_read,
                          seconds=max(r.seconds for r in reports))

    # -- calls ----------------------------------------------------------------------------------------------------
    def _call(self, command: str, *args: Any) -> Any:
        if self._failure is not None:
            raise RankFailure(str(self._failure))
        for rank, control in enumerate(self._controls):
            try:
                control.send((command, args))
            except (BrokenPipeError, ConnectionResetError, EOFError):
                pass  # the rank is gone; _collect names it
        replies = self._collect(range(self.ranks), command)
        for rank, (kind, value, metrics) in enumerate(replies):
            if kind != "ok":
                self._fail(f"MPK rank {rank} of {self.ranks} answered {command} with {kind!r}")
            self._metrics[rank] = metrics
        return replies[0][1]

    def _collect(self, ranks: Any, what: str, *, deadline: float | None = None) -> list[Any]:
        """One reply from each rank, or RankFailure as soon as one rank errs, exits, or the deadline passes."""
        replies: dict[int, Any] = {}
        pending = set(ranks)
        by_conn = {self._controls[r]: r for r in pending}
        by_sentinel = {proc.sentinel: rank for rank, proc in enumerate(self._procs)}
        while pending:
            timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
            ready = wait([self._controls[r] for r in pending] + list(by_sentinel), timeout)
            if not ready:
                missing = ", ".join(str(r) for r in sorted(pending))
                self._fail(f"MPK ranks {missing} of {self.ranks} did not reach {what} within the start timeout")
            # replies first: a rank that answered close and exited is done, not dead
            for item in sorted(ready, key=lambda conn: conn in by_sentinel):
                if item in by_sentinel:
                    rank = by_sentinel[item]
                    if rank in replies and what == "close":
                        del by_sentinel[item]
                        continue
                    self._fail(None, what=what)
                rank = by_conn[item]
                if rank not in pending:
                    continue
                try:
                    reply = item.recv()
                except (EOFError, OSError):
                    self._fail(None, what=what)
                if reply[0] == "error":
                    self._fail(None, what=what, errors={rank: reply[1]})
                replies[rank] = reply
                pending.discard(rank)
        return [replies[r] for r in sorted(replies)]

    def _fail(self, message: str | None, *, what: str = "", errors: dict[int, str] | None = None) -> None:
        """Stop every rank and raise RankFailure: the given message, or one naming each rank that died or raised."""
        if message is None:
            errors = dict(errors or {})
            # let the ranks downstream of a dead one notice it, so the message tells cause from consequence: read
            # every error a rank sent, until SETTLE_S passes or QUIET_S passes with nothing new
            deadline, quiet = time.monotonic() + SETTLE_S, time.monotonic() + QUIET_S
            while True:
                for rank, control in enumerate(self._controls):
                    try:
                        while rank not in errors and control.poll(0):
                            reply = control.recv()
                            if reply[0] == "error":
                                errors[rank] = reply[1]
                                quiet = time.monotonic() + QUIET_S
                    except (EOFError, OSError):
                        pass
                now = time.monotonic()
                if now >= deadline or now >= quiet or not any(p.is_alive() for p in self._procs):
                    break
                time.sleep(0.02)
            died = []
            for rank, proc in enumerate(self._procs):
                if rank in errors or proc.is_alive():
                    continue
                code = proc.exitcode
                how = (f"killed by {signal.Signals(-code).name}" if code is not None and code < 0
                       else f"exit code {code}")
                died.append(f"rank {rank} of {self.ranks} (pid {proc.pid}) died during {what} ({how})")
            raised = [f"rank {rank} of {self.ranks} raised during {what}: {text.strip().splitlines()[-1]}"
                      for rank, text in sorted(errors.items())]
            message = "MPK " + "; ".join(died + raised or [f"a rank failed during {what}"])
        self._failure = RankFailure(message)
        self._stop()
        emit("mpk_rank_failure", message=message)
        raise self._failure

    def _stop(self) -> None:
        for proc in self._procs:
            if proc.is_alive():
                proc.kill()
        for proc in self._procs:
            proc.join(CLOSE_S)
        for control in self._controls:
            control.close()

    # -- the runner protocol --------------------------------------------------------------------------------------
    def prefill(self, slot: int, input_ids: Any) -> Any:
        import torch

        return torch.from_numpy(self._call("prefill", slot, list(input_ids)))

    def decode(self, slots: Any, token_ids: Any, positions: Any) -> Any:
        import torch

        return torch.from_numpy(self._call("decode", list(slots), list(token_ids), list(positions)))

    def free(self, slot: int) -> None:
        if self._failure is None:  # a dead group holds no slot
            self._call("free", slot)

    def close(self) -> None:
        if self._failure is not None:
            return
        try:
            self._call("close")
        except RankFailure:
            return
        for proc in self._procs:
            proc.join(CLOSE_S)
        self._stop()

    def pids(self) -> list[int]:
        return [proc.pid for proc in self._procs]

    def metrics(self) -> dict[str, Any]:
        """Every rank's last metrics merged: rank 0's runtime and steps, the ranks' ops and launches together."""
        known = [m for m in self._metrics if m is not None]
        kernels: dict[str, dict[str, Any]] = {}
        for metrics in known:
            for row in metrics["kernels"]:
                merged = kernels.setdefault(row["op"], dict(row, launches=0))
                merged["launches"] += row["launches"]
        peaks = [m["peak_hbm_bytes"] for m in known if m["peak_hbm_bytes"] is not None]
        first = known[0] if known else {"runtime": None, "steps": 0}
        return {"runtime": first["runtime"], "device": ",".join(str(m["device"]) for m in known),
                "plan_ops": sum(m["plan_ops"] for m in known), "steps": first["steps"],
                "peak_hbm_bytes": max(peaks) if peaks else None, "kernels": list(kernels.values()),
                "ranks": self.ranks}


class RankedV41Backend(V41Backend):
    """`V41Backend` over a `RankGroup`: the plan cut into `config.pipeline_ranks` shards, one CPU process each."""

    async def start(self) -> None:
        root = Path(self._config.model_path)
        shard_paths(root)
        builder = require_builder()
        from superinfer.mpk.builders.shard import ShardError, shard_plan

        def build() -> LoadReport:
            plan, _ = map_checkpoint(self._config, builder)
            try:
                shards = shard_plan(plan, self._config.pipeline_ranks)
            except ShardError as exc:
                raise _MPKUnavailable(f"MPK V4.1: {exc}") from exc
            self._runner = RankGroup(self._config, plan, shards)
            emit("mpk_ranks_ready", ranks=self._runner.ranks,
                 shards=[{key: info[key] for key in ("rank", "pid", "start", "stop", "receives", "sends",
                                                     "param_bytes", "resident_param_bytes", "peak_host_bytes")} for info in self._runner.ready])
            return self._runner.load_report

        self.load_report = await self._device(build)
        report = self.load_report
        emit("mpk_weights_loaded", shards=report.shards, tensors=report.tensors,
             bytes_read=report.bytes_read, seconds=round(report.seconds, 3))
