"""
The plotter role (``kind = "plotter"``): it reduces and plots each run with
nbs-reduce, without a model call. On the tile, the run's series (its repeats:
the runs of one ``repeat.uid``, else of one ``group_name``, else consecutive
runs of the same plan, sample, edge and plan arguments) overlaid with their
average, naming any repeat that does not match (a ``group_name`` series is
overlaid without an average: its runs differ on purpose). A run that did not
succeed (``exit_status`` fail or abort) is plotted alone and left out of its
series. In the record, also the raw signal and normalization. Plot settings a
person confirmed (``nbs_agents.plot_settings``) change what it plots, and a
newly confirmed one re-plots the newest run in its scope at once (its
``on_tick``). It takes no free-text directives (``takes_directives``). It stores the figures (``att:ID``), keeps the
role's tile and record, and passes the reducer's surprise flags and repeat
mismatches on as ``flag`` events (to the integrity role, if one takes them).
Series across samples, doses or positions are the chat role's to judge, at
the end of each group.

That is for spectra (the ``xas`` run type). Every other run is plotted by its
run type's recipe (``RunType.plot_recipe``, ``plot_engineering``): a short
count as a table on the tile and a bar figure, a longer one against time, a
motor or fly scan as panels against the motor with each detector's peak on
the tile (a fly scan's maximized channel, with its maximum marked), a grid
as heatmaps. Detectors that read zero or flat are said on the tile ("i0, sc
zero: screen in?" when a camera sees beam); no model is asked, and only
staged-baseline problems go out as flags. For a spectrum it calls the model only when the keys come back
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

from nbs_agents.plot_settings import effective, excluded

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


def setting_args(choice: Optional[dict[str, Any]], options: dict[str, Any]) -> list[str]:
    """
    ``--signal``/``--norm`` arguments from a kept keys choice with a plot
    setting's ``signal`` and ``norm`` over it. A key the setting leaves out
    and no choice names is left to nbs-reduce's rules.
    """
    signal = options.get("signal") or (choice or {}).get("signal") or []
    args = [a for s in signal for a in ("--signal", str(s))]
    if options.get("norm"):
        args += ["--norm", options["norm"]]
    elif choice:
        args += ["--norm", str(choice.get("norm") or "none")]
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


def plot_type(run: dict[str, Any]) -> Any:
    """The run type whose recipe plots a run: its ``run_type`` (xas or generic from ``kind`` before run types)."""
    from nbs_agents.runtypes import get_run_type

    name = run.get("run_type") or ("xas" if run.get("kind") == "xas" else "generic")
    try:
        return get_run_type(name)
    except KeyError:
        return get_run_type("generic")


def _g(value: Any) -> str:
    return f"{value:.3g}" if isinstance(value, (int, float)) else str(value)


def table_text(signals: dict[str, Any]) -> str:
    """A short count's detectors as ``i0 1.2e+05 ± 30, sc 3.4e+03 ± 2``."""
    cells = []
    for name, entry in signals.items():
        mean = (entry.get("check") or {}).get("mean")
        if mean is None:
            continue
        std = entry.get("std")
        cells.append(f"{name} {_g(mean)}" + (f" ± {_g(std)}" if std else ""))
    return ", ".join(cells)


def peak_text(name: str, entry: dict[str, Any]) -> str:
    """Where a signal is largest, as ``sc max 120 at 0.05 (plateau -0.1 to 0.1, FWHM 0.45)``; empty when unknown."""
    peak = entry.get("peak") or {}
    if peak.get("max") is None or peak.get("flat"):
        return ""
    bits = []
    plateau = peak.get("plateau")
    if plateau and plateau[0] != plateau[1]:
        bits.append(f"plateau {_g(plateau[0])} to {_g(plateau[1])}")
    if peak.get("fwhm") is not None:
        bits.append(f"FWHM {_g(peak['fwhm'])}")
    if peak.get("max_at_edge"):
        bits.append("at the scan's edge: the peak may be outside the range")
    return f"{name} max {_g(peak['max'])} at {_g(peak['max_at'])}" + (f" ({', '.join(bits)})" if bits else "")


def quiet_text(signals: dict[str, Any]) -> str:
    """
    What shows nothing, said plainly: ``i0, sc zero: screen in?`` when the
    detectors are zero but a camera sees something, else which are zero
    and which flat.
    """
    def has(entry: dict[str, Any], problem: str) -> bool:
        return problem in ((entry.get("check") or {}).get("problems") or [])

    zero = [n for n, e in signals.items() if has(e, "zero") or has(e, "all_non_finite")]
    flat = [n for n, e in signals.items() if n not in zero and has(e, "flat")]
    camera = [n for n in signals if n not in zero and n.endswith("_total") and "cam" in n]
    parts = []
    if zero:
        parts.append(f"{', '.join(zero)} zero" + (": screen in?" if camera else ""))
    if flat:
        parts.append(f"{', '.join(flat)} flat")
    return "; ".join(parts)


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
    # It plots by fixed rules and plot settings, not free-text directives
    takes_directives = False

    def __init__(self, cfg: Any, ctx: Any, attachments: Optional[AttachmentStore] = None,
                 reduce: Optional[Callable] = None, sleep: Callable = time.sleep) -> None:
        super().__init__(cfg, ctx)
        self.attachments = attachments or AttachmentStore()
        config = ctx.assistant
        self.reduce = reduce or (lambda args, cwd: run_reduce(config.reduce_command, args, cwd, config.reduce_timeout_s))
        self.sleep = sleep
        self.jobs: "queue.Queue[Optional[Event]]" = queue.Queue()
        # Each series' plotted runs (series_key), newest last, and the last run's series
        self.series: dict[tuple, list[str]] = {}
        self.last_series: Optional[tuple] = None
        # Each series' name, and the facts of recent runs (for exclude and re-plots)
        self.labels: dict[tuple, str] = {}
        self.runs: dict[str, dict[str, Any]] = {}
        # Plot settings already seen active (None until the first check)
        self.seen_settings: Optional[set] = None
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

    def accept(self, event: Event) -> Accepted:
        """A ``run`` is plotted on the role's thread, without a call; ``keys`` events wait for one."""
        if event.kind == "run":
            self.submit(event)
            return Accepted.DONE
        return Accepted.QUEUE

    def instructions(self, events: list[Event]) -> list[str]:
        """For a keys call: how to choose keys, and where to write each run's choice."""
        if "keys" not in {e.kind for e in events}:
            return []
        lines = [""] + prompting.template(__name__, "keys.md")
        lines += [f"- run {e.run_uids[0]}: write `{e.payload['choice_file']}`" for e in events
                  if e.kind == "keys" and e.payload.get("choice_file") and e.run_uids]
        return lines

    def on_call_done(self, result: CallResult) -> list:
        """After a keys call: keep the choices it wrote."""
        keys = [e.to_dict() for e in self.events_of(result, "keys")]
        if keys:
            self.collect_choices(keys)
        return []

    def submit(self, event: Event) -> None:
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
                LOGGER.exception("Plotter %s failed on %s", self.name, job.text)

    def handle(self, event: Event) -> None:
        """Do one event (on the worker thread, or directly in tests)."""
        if event.kind == "run":
            self.plot_run(event.payload["run"])
        elif event.kind == "replot":
            self.plot_run(event.payload["run"], replot=event.payload.get("setting"))

    # ----------------------------------------------------------- settings

    def settings(self) -> list[dict[str, Any]]:
        """The role's active plot settings (directives with ``settings``)."""
        return [d for d in self.ctx.active_directives() if isinstance(d.get("settings"), dict)]

    def on_tick(self, now: float) -> list:
        """Each tick: re-plot for plot settings confirmed since the last one."""
        self.check_settings()
        return []

    def check_settings(self) -> None:
        """
        Re-plot the newest run in scope of each plot setting confirmed since
        the last check, so its effect shows at once. The first check only
        notes the ones already active.
        """
        active = self.settings()
        ids = {d["id"] for d in active}
        if self.seen_settings is None:
            self.seen_settings = ids
            return
        new = [d for d in active if d["id"] not in self.seen_settings]
        self.seen_settings = ids
        for setting in new:
            for run in reversed(list(self.runs.values())):
                options, used = effective([setting], run)
                if used:
                    self.submit(Event("replot", f"plot setting {setting['id']}", self.ctx.clock(), (run["uid"],),
                                      payload={"run": run, "setting": setting["id"]}))
                    break

    def add_to_series(self, run: dict[str, Any]) -> tuple[list[str], str, tuple]:
        """Put a run in its series; the series' runs to plot (at most ``plot_runs``), its name and its key."""
        key, label = run.get("series") or series_key({"plan_name": run.get("plan"), "sample_id": run.get("sample"),
                                                      "edge": run.get("edge")})
        key = tuple(key)
        if key[0] == "same" and key != self.last_series:
            self.series.pop(key, None)
        self.last_series = key
        self.labels[key] = label
        members = self.series.setdefault(key, [])
        if run["uid"] not in members:
            members.append(run["uid"])
        del members[:-max(1, self.ctx.assistant.plot_runs)]
        return list(members), label, key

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

    def remember_run(self, run: dict[str, Any]) -> None:
        self.runs.pop(run["uid"], None)
        self.runs[run["uid"]] = run
        while len(self.runs) > 200:
            self.runs.pop(next(iter(self.runs)))

    def plot_run(self, run: dict[str, Any], replot: Optional[str] = None) -> None:
        """
        Reduce and plot one finished run, or ask the model for keys.

        Parameters
        ----------
        run : dict
            Run facts (``run_facts``) with ``data_keys``.
        replot : str, optional
            The plot setting whose confirmation asked for this re-plot; the
            run's series is plotted again as it stands.
        """
        if not run.get("points"):
            return
        uid = run["uid"]
        if not replot:
            self.remember_run(run)
        options, used = effective(self.settings(), run)
        run_type = plot_type(run)
        if run_type.plot_recipe().signals != "keys":
            self.plot_engineering(run, run_type, options, used, replot)
            return
        key = cache_key(run.get("plan"), run.get("data_keys"))
        choice = self.choice(key)
        x_args = ["--x", options["x"]] if options.get("x") else []
        if run_type.name != "xas":
            # A spectrum of another type (a plugin's): the assistant's type, as it knows the plan tables
            x_args += ["--type", run_type.name]
        status, summary = self._reduce(["summary", uid] + setting_args(choice, options) + x_args, retry=True)
        if options.get("signal") or options.get("norm"):
            choice = {"signal": options.get("signal"), "norm": options.get("norm")}  # a person chose; ask no model
        if status == AMBIGUOUS_STATUS and not options.get("signal"):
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
        chosen = setting_args({"signal": keys.get("signal"), "norm": keys.get("norm")}, options) + x_args
        status_text = run.get("status")
        finished = status_text not in ("fail", "abort")
        set_aside = excluded(run, options.get("exclude"))
        if not finished or set_aside:
            # A run that failed or was aborted, or that a setting leaves out, is plotted alone and joins no series
            members, label, series = [uid], "", ()
        elif replot:
            series = tuple((run.get("series") or [("same",)])[0])
            members, label = list(self.series.get(series) or [uid]), self.labels.get(series, "")
        else:
            members, label, series = self.add_to_series(run)
        left_out = [m for m in members if m != uid and excluded(self.runs.get(m, {"uid": m}), options.get("exclude"))]
        members = [m for m in members if m not in left_out]
        name = f"scan{run.get('scan_id') or uid[:8]}"
        figures, failed, mismatch = [], [], []
        kind = options.get("kind") or "normalized"
        average = options.get("average")
        if average is None:
            # A group's runs differ on purpose (a setting, a dose): overlay them, no average
            average = len(members) > 1 and not (series and series[0] == "group")
        if len(members) > 1:
            first = (f"{len(members)} runs ({label}) " + ("with their average" if average else "overlaid"),
                     members, kind, ["--average"] if average else [])
        else:
            first = (kind, members, kind, [])
        for what, uids, kind, extra in (first, ("raw signal and norm", [uid], "raw", [])):
            out_file = f"{PLOTS_DIR}/{name}-{kind}{'-series' if len(uids) > 1 else ''}{'-replot' if replot else ''}.png"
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
        if not finished:
            line += f"; exit status {status_text}, so left out of its series"
            severity = "info" if severity == "ok" else severity
        elif set_aside:
            line += "; a plot setting leaves it out of its series"
        if left_out:
            line += f"; left out {', '.join(str(self.runs.get(m, {}).get('scan_id') or m[:8]) for m in left_out)}"
        if used:
            line += f"; plot settings {', '.join(used)}"
        if replot:
            line = f"re-plotted for plot setting {replot}: " + line
        tile = line + (f"; flags: {', '.join(flags)}" if flags else "") + (f"; weak: {', '.join(weak)}" if weak else "")
        if mismatch:
            tile += f"; repeats that do not match the others: {', '.join(mismatch)}"
        tile += "".join(f"; {f}" for f in failed)
        text = tile + "".join(f"\n\n![{what}](att:{att})" for what, att in figures)
        self.post(severity, tile, text, [uid], figures[0][1] if figures else None)
        if replot:
            return  # its flags went out when it was first plotted
        events = [("flag", f"{line}: reducer flag {flag}", [uid]) for flag in flags]
        if mismatch:
            events.append(("flag", f"{line}: repeats that do not match the others: {', '.join(mismatch)}", members))
        if events:
            self.ctx.emit(*(Event(kind, text, self.ctx.clock(), tuple(uids)) for kind, text, uids in events))

    def plot_engineering(self, run: dict[str, Any], run_type: Any, options: dict[str, Any], used: list[str],
                         replot: Optional[str]) -> None:
        """
        Plot a run that is not a spectrum (a count, a motor scan, a fly scan,
        a grid) by its type's recipe, without a model call: its detectors
        raw, in panels against the motor or time, as heatmaps for a grid, or
        for a short count as a table on the tile and a bar figure. A signal
        that shows nothing is said on the tile. Only staged-baseline problems
        go out as flags: edge flags are a spectrum's. The run is plotted on
        its own, never averaged with others.
        """
        uid = run["uid"]
        recipe = run_type.plot_recipe()
        x_args = ["--x", options["x"]] if options.get("x") else []
        chosen = ["--type", run_type.name] + setting_args(None, options) + x_args
        status, summary = self._reduce(["summary", uid] + chosen, retry=True)
        if status != 0:
            self.report_error(run, f"nbs-reduce summary failed: {summary.get('error')}")
            return
        keys = summary.get("keys") or {}
        signals = summary.get("signals") or {}
        head = f"scan {run.get('scan_id')} {run.get('plan')}"
        if run.get("sample"):
            head += f" on {run['sample']}"
        line = f"{head} ({run_type.name}, {run.get('points')} pts)"
        if not keys.get("signal"):
            why = "; ".join(keys.get("warnings") or []) or "no detectors"
            self.post("info", f"{line}: nothing to plot ({why})", None, [uid], None)
            return
        table = recipe.table_points and (run.get("points") or 0) <= recipe.table_points
        kind = options.get("kind") or ("bars" if table else recipe.kinds[0])
        parts = [table_text(signals)] if table else []
        parts += [p for p in (peak_text(name, entry) for name, entry in signals.items()) if p][:3]
        nothing = quiet_text(signals)
        if nothing:
            parts.append(nothing)
        name = f"scan{run.get('scan_id') or uid[:8]}"
        out_file = f"{PLOTS_DIR}/{name}-{kind}{'-replot' if replot else ''}.png"
        extra = ["--mark-max"] if recipe.mark_max and kind == "panels" else []
        status, plotted = self._reduce(["plot", uid, "--kind", kind, "-o", out_file] + extra + chosen)
        figures, failed = [], []
        if status != 0:
            LOGGER.warning("Plotter %s: %s plot of %s failed: %s", self.name, kind, uid, plotted.get("error"))
            failed.append(f"{kind} plot failed: {plotted.get('error')}")
        else:
            what = {"bars": "each detector's mean", "map": "a map of each detector"}.get(
                kind, "each detector against " + (keys.get("x") or "the point number"))
            try:
                att = self.attachments.put(self.workdir / out_file, alt=f"{head}: {what}", run_uid=uid,
                                           caption=plotted.get("caption"), role=self.name)
                figures.append((what, att["id"]))
            except (OSError, ValueError) as exc:
                LOGGER.warning("Plotter %s could not store %s: %s", self.name, out_file, exc)
            failed += [w for w in plotted.get("warnings") or [] if "points measured" in w]
        flags = summary.get("flags") or []
        if run.get("status") in ("fail", "abort"):
            parts.append(f"exit status {run.get('status')}")
        if used:
            parts.append(f"plot settings {', '.join(used)}")
        tile = line + (": " + "; ".join(parts) if parts else "")
        if replot:
            tile = f"re-plotted for plot setting {replot}: " + tile
        tile += (f"; flags: {', '.join(flags)}" if flags else "") + "".join(f"; {f}" for f in failed)
        severity = "warn" if failed and not figures else ("info" if flags or nothing else "ok")
        text = tile + "".join(f"\n\n![{what}](att:{att})" for what, att in figures)
        self.post(severity, tile, text, [uid], figures[0][1] if figures else None)
        if flags and not replot:
            self.ctx.emit(*(Event("flag", f"{line}: reducer flag {flag}", self.ctx.clock(), (uid,)) for flag in flags))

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
