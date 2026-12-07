"""
Plot settings: saved changes to the plotter's default ``nbs-reduce plot``.

The plotter plots every run with fixed rules and takes no free-text
directives. A plot setting is the structured way to change what it plots:
the manager proposes one (``nbs-cli plot-setting propose``), a person
confirms it like any directive, and from then on the plotter uses its
options for the runs in its scope until it expires or is revoked. It is a
directive for the plotter role with a ``settings`` field::

    {"scope": {"kind": "series", "series": "group" | "repeat", "name": str}
              | {"kind": "plan", "plan": str, "sample": str or None}
              | {"kind": "all"},
     "options": {"signal": [str], "norm": str ("none" for no normalization),
                 "x": str, "kind": "ratio" | "normalized" | "raw" | "panels" | "map" | "bars",
                 "average": bool, "exclude": [str]},   # every option optional
     "why": str}

``exclude`` names runs (uid, uid prefix or scan id) left out of the series
plot. A series setting beats a plan setting, which beats an every-run
setting; each option comes from the most specific setting that has it,
and the newest of equals. All of them beat the plotter's kept key choices.
"""

import shlex
from typing import Any, Optional

PLOT_KINDS = ("ratio", "normalized", "raw", "panels", "map", "bars")
SCOPE_RANK = {"series": 0, "plan": 1, "all": 2}
OPTIONS = ("signal", "norm", "x", "kind", "average", "exclude")


class PlotSettingError(ValueError):
    """A plot setting the plotter cannot use."""


def parse_scope(text: str) -> dict[str, Any]:
    """
    A scope from its command-line form.

    Parameters
    ----------
    text : str
        ``group:NAME`` or ``repeat:UID`` (one series), ``plan:NAME`` or
        ``plan:NAME@SAMPLE`` (that plan's runs, optionally on one sample), or
        ``all``.
    """
    text = (text or "").strip()
    if text == "all":
        return {"kind": "all"}
    kind, _, rest = text.partition(":")
    rest = rest.strip()
    if kind in ("group", "repeat") and rest:
        return {"kind": "series", "series": kind, "name": rest}
    if kind == "plan" and rest:
        plan, _, sample = rest.partition("@")
        if plan.strip():
            return {"kind": "plan", "plan": plan.strip(), "sample": sample.strip() or None}
    raise PlotSettingError(f"--scope takes group:NAME, repeat:UID, plan:NAME[@SAMPLE] or all, not {text!r}")


def check_options(options: dict[str, Any]) -> dict[str, Any]:
    """The options with empty ones dropped; raises PlotSettingError on a bad one or none at all."""
    out: dict[str, Any] = {}
    for name, value in (options or {}).items():
        if name not in OPTIONS:
            raise PlotSettingError(f"unknown plot option {name!r} (options: {', '.join(OPTIONS)})")
        if value is None or value == [] or value == "":
            continue
        if name in ("signal", "exclude"):
            value = [value] if isinstance(value, str) else [str(v) for v in value]
            if not all(v.strip() for v in value):
                raise PlotSettingError(f"--{name} needs a key")
        elif name == "kind" and value not in PLOT_KINDS:
            raise PlotSettingError(f"--kind is one of {', '.join(PLOT_KINDS)}, not {value!r}")
        elif name == "average":
            value = bool(value)
        else:
            value = str(value).strip()
        out[name] = value
    if not out:
        raise PlotSettingError("a plot setting needs at least one option (--signal, --norm, --x, --kind,"
                               " --average/--no-average, --exclude)")
    return out


def scope_text(scope: dict[str, Any]) -> str:
    if scope["kind"] == "series":
        return f"{scope['series']} {scope['name']}"
    if scope["kind"] == "plan":
        return f"plan {scope['plan']}" + (f" on {scope['sample']}" if scope.get("sample") else "")
    return "every run"


def option_args(options: dict[str, Any]) -> list[str]:
    """The options as ``nbs-reduce plot`` arguments (``exclude`` is the plotter's, not nbs-reduce's)."""
    args: list[str] = []
    for signal in options.get("signal") or []:
        args += ["--signal", signal]
    for name in ("norm", "x", "kind"):
        if options.get(name):
            args += [f"--{name}", options[name]]
    if options.get("average") is True:
        args.append("--average")
    return args


def describe(settings: dict[str, Any]) -> str:
    """One line for people: the scope, the options and why."""
    options = settings["options"]
    parts = [shlex.join(option_args(options))] if option_args(options) else []
    if options.get("average") is False:
        parts.append("no average")
    if options.get("exclude"):
        parts.append("leave out " + ", ".join(options["exclude"]))
    text = f"plot setting for {scope_text(settings['scope'])}: {'; '.join(parts)}"
    if settings.get("why"):
        text += f" ({settings['why']})"
    return text


def make_settings(scope: str, options: dict[str, Any], why: str = "") -> dict[str, Any]:
    """A checked ``settings`` value from the command line's scope and options."""
    return {"scope": parse_scope(scope), "options": check_options(options), "why": (why or "").strip() or None}


def matches(scope: dict[str, Any], run: dict[str, Any]) -> bool:
    """Whether a run (the plotter's run facts, with ``series``) is in a scope."""
    if scope["kind"] == "all":
        return True
    if scope["kind"] == "plan":
        return run.get("plan") == scope["plan"] and (not scope.get("sample") or run.get("sample") == scope["sample"])
    series = run.get("series") or [()]
    key = tuple(series[0]) if series else ()
    return len(key) == 2 and key[0] == scope["series"] and str(key[1]) == scope["name"]


def effective(directives: list[dict[str, Any]], run: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """
    The options for a run from the active plot settings, and the ids used.

    Parameters
    ----------
    directives : list of dict
        The plotter's active directives (those without ``settings`` are skipped).
    run : dict
        Run facts with ``plan``, ``sample`` and ``series``.
    """
    found = [d for d in directives if isinstance(d.get("settings"), dict) and matches(d["settings"]["scope"], run)]
    # Least specific and oldest first, so the most specific and newest win
    found.sort(key=lambda d: (-SCOPE_RANK[d["settings"]["scope"]["kind"]], d.get("proposed_t") or 0))
    options: dict[str, Any] = {}
    used: list[str] = []
    for d in found:
        options.update(d["settings"]["options"])
        used.append(d["id"])
    return options, used


def excluded(run: dict[str, Any], exclude: Optional[list[str]]) -> bool:
    """Whether ``exclude`` names this run (uid, uid prefix of 6 or more, or scan id)."""
    for name in exclude or []:
        name = str(name).strip()
        if name == str(run.get("scan_id")) or name == run.get("uid") or (
                len(name) >= 6 and str(run.get("uid", "")).startswith(name)):
            return True
    return False
