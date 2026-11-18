"""
The plotter role (``kind = "plotter"``): it reduces and plots each run with
nbs-reduce, without a model call. On the tile, the run's series (its repeats:
the runs of one ``repeat.uid``, else of one ``group_name``, else consecutive
runs of the same plan, sample, edge and plan arguments) overlaid with their
average, naming any repeat that does not match; in the record, also the raw
signal and normalization. It stores the figures (``att:ID``), keeps the
role's tile and record, and passes the reducer's surprise flags and repeat
mismatches on as ``flag`` events (to the integrity role, if one takes them).
Series across samples, doses or positions are the chat role's to judge, at
the end of each group. It calls the role's model only when the keys come back
ambiguous or the chosen signal is flat; that call picks the keys (the prompt
is ``keys.md``), and its choice is kept per plan and set of data keys, so the
next such run is plotted without a call.
"""

import hashlib
import json
import logging
import queue
import shlex
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from ... import prompting
from ...attachments import AttachmentStore
from ...types import CallResult, Emit, Event, Post, Tile
from ..base import Accepted, Role

LOGGER = logging.getLogger(__name__)

AMBIGUOUS_STATUS = 3
# Signal-check problems that mean the chosen signal shows nothing
WEAK_PROBLEMS = ("zero", "flat", "no_structure", "all_non_finite")
PLOTS_DIR = "plots"
KEYS_CACHE_FILE = "keys-cache.json"
KEYS_CHOICE_DIR = "keys-choice"
# Characters of nbs-reduce output put into a keys call's prompt
REDUCE_OUTPUT_CHARS = 6000
RETRY_S = 5.0


def run_reduce(command: str, args: list[str], cwd: str, timeout: float) -> tuple[int, dict[str, Any]]:
    """
    Run one nbs-reduce command and read its JSON.

    Parameters
    ----------
    command : str
        The nbs-reduce command (split like a shell would).
    args : list of str
        Verb and arguments.
    cwd : str
        Working folder (plots are written inside it).
    timeout : float
        Seconds before it is stopped.

    Returns
    -------
    tuple of (int, dict)
        Exit status and the JSON it printed; ``{"error": ...}`` when it
        printed none.
    """
    cmd = shlex.split(command) + ["--indent", "0"] + args
    try:
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 1, {"error": f"{' '.join(cmd)} timed out after {timeout:.0f} s"}
    except OSError as exc:
        return 1, {"error": f"cannot run {cmd[0]}: {exc}"}
    try:
        out = json.loads(proc.stdout)
    except ValueError:
        tail = (proc.stderr or proc.stdout or "").strip()[-500:]
        out = {"error": f"{cmd[0]} exited {proc.returncode} without JSON: {tail}"}
    return proc.returncode, out if isinstance(out, dict) else {"result": out}


def key_args(choice: Optional[dict[str, Any]]) -> list[str]:
    """``--signal``/``--norm`` arguments for a keys choice (none for None)."""
    if not choice:
        return []
    args = []
    for signal in choice.get("signal") or []:
        args += ["--signal", str(signal)]
    norm = choice.get("norm")
    args += ["--norm", str(norm) if norm else "none"]
    return args


def cache_key(plan: Any, data_keys: Any) -> str:
    """The plotter's key-choice cache key: the plan and a hash of the run's data keys."""
    digest = hashlib.sha1(",".join(sorted(str(k) for k in data_keys or [])).encode()).hexdigest()[:12]
    return f"{plan}-{digest}"


def weak_signals(summary: dict[str, Any]) -> list[str]:
    """The signals of an ``nbs-reduce summary`` whose signal check found nothing to see."""
    out = []
    for name, entry in (summary.get("signals") or {}).items():
        problems = set((entry.get("check") or {}).get("problems") or [])
        if problems & set(WEAK_PROBLEMS):
            out.append(f"{name} ({', '.join(sorted(problems & set(WEAK_PROBLEMS)))})")
    return out


def series_key(start: dict[str, Any]) -> tuple[tuple, str]:
    """
    Which series a run belongs to, from its start document.

    Returns
    -------
    tuple of (tuple, str)
        The key (``("repeat", uid)``, ``("group", name)`` or ``("same",
        plan, sample, edge, plan arguments)``; only consecutive runs share a
        ``same`` series) and how to name it.
    """
    repeat = start.get("repeat") or {}
    if isinstance(repeat, dict) and repeat.get("uid"):
        return ("repeat", str(repeat["uid"])), f"repeat of {repeat.get('len') or '?'}"
    if start.get("group_name"):
        return ("group", str(start["group_name"])), f"group {start['group_name']}"
    sample = start.get("sample_id") or start.get("sample_name")
    args = json.dumps(start.get("plan_args") or {}, sort_keys=True, default=str)
    return (("same", start.get("plan_name"), sample, start.get("edge"), args),
            "same plan, sample and edge")


def summary_line(job: dict[str, Any], summary: dict[str, Any]) -> str:
    """One line of what was reduced: the run, the keys and why, and each signal's edge jump and J/N."""
    keys = summary.get("keys") or {}
    norm = keys.get("norm")
    what = ", ".join(f"{s}/{norm}" if norm else str(s) for s in keys.get("signal") or [])
    head = f"scan {job.get('scan_id')} {job.get('plan')}"
    if job.get("sample"):
        head += f" on {job['sample']}"
    parts = [what] if what else []
    why = (keys.get("reasons") or {}).get("signal")
    for name, entry in (summary.get("signals") or {}).items():
        bits = []
        if entry.get("edge_jump") is not None:
            bits.append(f"jump {entry['edge_jump']:.3g}")
        if entry.get("jump_to_noise") is not None:
            bits.append(f"J/N {entry['jump_to_noise']:.3g}")
        if bits:
            parts.append(f"{name} " + ", ".join(bits))
    text = head + (": " + "; ".join(parts) if parts else "")
    if why:
        text += f" (keys: {why})"
    return text


class Plotter(Role):
    """
    The plotter role: reduces and plots each run with nbs-reduce on its own
    thread, without a model call, and calls the model only to choose keys.

    Parameters
    ----------
    cfg : RoleConfig
        The role's settings.
    ctx : RoleContext
        Its window on the assistant.
    attachments : AttachmentStore, optional
        Where figures go; the default store if omitted.
    reduce : callable, optional
        ``reduce(args, cwd) -> (status, dict)``, for tests; runs
        ``[assistant] reduce_command`` if omitted.
    sleep : callable, optional
        Waits between tries of a run Tiled does not have yet, for tests.
    """

    kind = "plotter"

    def __init__(self, cfg: Any, ctx: Any, attachments: Optional[AttachmentStore] = None,
                 reduce: Optional[Callable] = None, sleep: Callable = time.sleep) -> None:
        super().__init__(cfg, ctx)
        self.attachments = attachments or AttachmentStore()
        config = ctx.assistant
        self.reduce = reduce or (lambda args, cwd: run_reduce(config.reduce_command, args, cwd, config.reduce_timeout_s))
        self.sleep = sleep
        self.jobs: "queue.Queue[Optional[dict[str, Any]]]" = queue.Queue()
        # Each series' plotted runs (series_key), newest last, and the last run's series
        self.series: dict[tuple, list[str]] = {}
        self.last_series: Optional[tuple] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def workdir(self) -> Path:
        return self.ctx.workdir

    # ----------------------------------------------------------------- queue

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name=f"assistant-{self.name}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.jobs.put(None)

    def accept(self, event: dict[str, Any]) -> Accepted:
        """A ``run`` is plotted on the role's thread, without a call; ``keys`` events wait for one."""
        if event["kind"] == "run":
            self.submit(event)
            return Accepted.DONE
        return Accepted.QUEUE

    def instructions(self, events: list[dict[str, Any]]) -> list[str]:
        """For a keys call: how to choose keys, and where to write each run's choice."""
        if "keys" not in {e["kind"] for e in events}:
            return []
        lines = [""] + prompting.template(__name__, "keys.md")
        lines += [f"- run {e['run_uids'][0]}: write `{e['choice_file']}`" for e in events
                  if e["kind"] == "keys" and e.get("choice_file") and e["run_uids"]]
        return lines

    def on_call_done(self, result: CallResult) -> list:
        """After a keys call: keep the choices it wrote."""
        keys = [e.to_dict() for e in self.events_of(result, "keys")]
        if keys:
            self.collect_choices(keys)
        return []

    def submit(self, event: dict[str, Any]) -> None:
        """Queue a ``run`` event (with its ``run`` facts) for the worker."""
        self.jobs.put(event)

    def _loop(self) -> None:
        while True:
            job = self.jobs.get()
            if job is None:
                return
            try:
                self.handle(job)
            except Exception:
                LOGGER.exception("Plotter %s failed on %s", self.name, job.get("text"))

    def handle(self, event: dict[str, Any]) -> None:
        """Do one event (on the worker thread, or directly in tests)."""
        if event["kind"] == "run":
            self.plot_run(event["run"])

    def add_to_series(self, run: dict[str, Any]) -> tuple[list[str], str]:
        """Put a run in its series; the series' runs to plot (at most ``plot_runs``) and its name."""
        key, label = run.get("series") or series_key({"plan_name": run.get("plan"), "sample_id": run.get("sample"),
                                                      "edge": run.get("edge")})
        key = tuple(key)
        if key[0] == "same" and key != self.last_series:
            self.series.pop(key, None)
        self.last_series = key
        members = self.series.setdefault(key, [])
        if run["uid"] not in members:
            members.append(run["uid"])
        del members[:-max(1, self.ctx.assistant.plot_runs)]
        return list(members), label

    # ----------------------------------------------------------------- cache

    def _cache(self) -> dict[str, Any]:
        try:
            return json.loads((self.workdir / KEYS_CACHE_FILE).read_text())
        except (OSError, ValueError):
            return {}

    def choice(self, key: str) -> Optional[dict[str, Any]]:
        """The keys a model chose before for this plan and set of data keys, or None."""
        return self._cache().get(key)

    def remember(self, key: str, choice: dict[str, Any]) -> None:
        """Keep a keys choice for the next run with the same plan and data keys."""
        cache = self._cache()
        cache[key] = {"signal": list(choice.get("signal") or []), "norm": choice.get("norm") or None,
                      "why": choice.get("why"), "t": time.time()}
        self.workdir.mkdir(parents=True, exist_ok=True)
        (self.workdir / KEYS_CACHE_FILE).write_text(json.dumps(cache, indent=1))

    def choice_file(self, key: str) -> str:
        """Where a keys call writes its choice, relative to the working folder."""
        return f"{KEYS_CHOICE_DIR}/{key}.json"

    def collect_choices(self, events: list[dict[str, Any]]) -> None:
        """After a keys call: keep the choices it wrote, and drop the files."""
        for event in events:
            key = event.get("cache_key")
            if event.get("kind") != "keys" or not key:
                continue
            path = self.workdir / self.choice_file(key)
            try:
                choice = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(choice, dict) and choice.get("signal"):
                signal = choice["signal"]
                choice["signal"] = [signal] if isinstance(signal, str) else signal
                self.remember(key, choice)
                LOGGER.info("Plotter %s keeps keys %s for %s", self.name, choice, key)
            try:
                path.unlink()
            except OSError:
                pass

    # ----------------------------------------------------------------- work

    def _reduce(self, args: list[str], retry: bool = False) -> tuple[int, dict[str, Any]]:
        """Run nbs-reduce; with ``retry``, keep trying for ``reduce_wait_s`` while it fails (Tiled lag)."""
        self.workdir.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + (self.ctx.assistant.reduce_wait_s if retry else 0)
        while True:
            status, out = self.reduce(args, str(self.workdir))
            if status in (0, AMBIGUOUS_STATUS) or time.monotonic() >= deadline:
                return status, out
            self.sleep(RETRY_S)

    def plot_run(self, run: dict[str, Any]) -> None:
        """
        Reduce and plot one finished run, or ask the model for keys.

        Parameters
        ----------
        run : dict
            Run facts (``run_facts``) with ``data_keys``.
        """
        if not run.get("points"):
            return
        uid = run["uid"]
        key = cache_key(run.get("plan"), run.get("data_keys"))
        choice = self.choice(key)
        status, summary = self._reduce(["summary", uid] + key_args(choice), retry=True)
        if status == AMBIGUOUS_STATUS:
            self.ask_for_keys(run, key, f"nbs-reduce could not settle the keys: {summary.get('error')}", summary)
            return
        if status != 0:
            self.report_error(run, f"nbs-reduce summary failed: {summary.get('error')}")
            return
        weak = weak_signals(summary)
        if weak and not choice:
            self.ask_for_keys(run, key, "the signal nbs-reduce chose shows nothing: " + ", ".join(weak), summary)
            return
        keys = summary.get("keys") or {}
        chosen = key_args({"signal": keys.get("signal"), "norm": keys.get("norm")})
        members, label = self.add_to_series(run)
        name = f"scan{run.get('scan_id') or uid[:8]}"
        figures, failed, mismatch = [], [], []
        if len(members) > 1:
            first = (f"{len(members)} runs ({label}) with their average", members, "normalized", ["--average"])
        else:
            first = ("normalized", members, "normalized", [])
        for what, uids, kind, extra in (first, ("raw signal and norm", [uid], "raw", [])):
            out_file = f"{PLOTS_DIR}/{name}-{kind}{'-series' if extra else ''}.png"
            status, plotted = self._reduce(["plot"] + uids + ["--kind", kind, "-o", out_file] + extra + chosen)
            if status != 0:
                LOGGER.warning("Plotter %s: %s plot of %s failed: %s", self.name, kind, uid, plotted.get("error"))
                failed.append(f"{kind} plot failed: {plotted.get('error')}")
                continue
            try:
                att = self.attachments.put(
                    self.workdir / out_file, alt=f"{summary_line(run, {})}: {what}", run_uid=uid,
                    caption=plotted.get("caption"), role=self.name,
                )
            except (OSError, ValueError) as exc:
                LOGGER.warning("Plotter %s could not store %s: %s", self.name, out_file, exc)
                continue
            figures.append((what, att["id"]))
            residuals = {r["label"]: r["residual"] for r in plotted.get("repeats") or []}
            mismatch += [f"{m} (residual {residuals.get(m)})" for m in plotted.get("mismatch") or []]
        flags = summary.get("flags") or []
        line = summary_line(run, summary)
        severity = "info" if flags or weak else "ok"
        if (failed and not figures) or mismatch:
            severity = "warn"
        if len(members) > 1:
            line += f"; {len(members)} runs in its series ({label})"
        tile = line + (f"; flags: {', '.join(flags)}" if flags else "") + (f"; weak: {', '.join(weak)}" if weak else "")
        if mismatch:
            tile += f"; repeats that do not match the others: {', '.join(mismatch)}"
        tile += "".join(f"; {f}" for f in failed)
        text = tile + "".join(f"\n\n![{what}](att:{att})" for what, att in figures)
        self.post(severity, tile, text, [uid], figures[0][1] if figures else None)
        events = [("flag", f"{line}: reducer flag {flag}", [uid]) for flag in flags]
        if mismatch:
            events.append(("flag", f"{line}: repeats that do not match the others: {', '.join(mismatch)}", members))
        if events:
            self.ctx.emit(*(Event(kind, text, self.ctx.clock(), tuple(uids)) for kind, text, uids in events))

    def ask_for_keys(self, run: dict[str, Any], key: str, why: str, output: dict[str, Any]) -> None:
        """Queue a ``keys`` call for the role's model, with nbs-reduce's output."""
        text = json.dumps(output, default=str, separators=(",", ":"))
        if len(text) > REDUCE_OUTPUT_CHARS:
            text = text[:REDUCE_OUTPUT_CHARS] + " …(cut)"
        event = (
            f"scan {run.get('scan_id')} {run.get('plan')} (run {run['uid']}): {why}.\n"
            f"nbs-reduce said: {text}"
        )
        self.post("info", f"scan {run.get('scan_id')}: choosing keys ({why})", None, [run["uid"]], None)
        self.ctx.emit(Emit(Event("keys", event, self.ctx.clock(), (run["uid"],),
                                 payload={"cache_key": key, "choice_file": self.choice_file(key)}), to=self.name))

    def report_error(self, run: dict[str, Any], why: str) -> None:
        LOGGER.warning("Plotter %s: scan %s: %s", self.name, run.get("scan_id"), why)
        self.post("warn", f"scan {run.get('scan_id')}: could not plot ({why})", None, [run["uid"]], None)

    def post(self, severity: str, tile: str, text: Optional[str], run_uids: list[str], figure: Optional[str]) -> None:
        """Write the tile, and the record entry when ``text`` is given (both as the role)."""
        figure = f"att:{figure}" if figure else None
        actions: list = [Tile(severity, tile, figure=figure, run_uids=tuple(run_uids))]
        if text and "record" in self.cfg.sinks:
            actions.append(Post("summary", text, tuple(run_uids), refs={"worker": True}))
        self.ctx.emit(*actions)
