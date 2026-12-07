"""
The chat role's classes, the managers. The harness keeps two in the chat
role's slot (``[assistant.manager]``): ``idle`` (``Summarizer``) while no
driver session is open, ``driver`` (``DigestManager``) while one is. Both
write the same record, answer the same threads and read the same notebook,
so a person sees one manager.

``Summarizer`` summarizes groups of runs, raises alerts, answers, re-checks,
and runs the hourly check-in. ``DigestManager`` does the same, but turns the
driver's groups of runs into digests of its record: at most every
``digest_min_s``, hourly while the driver works, and when a session ends.
Prompts live next to this module (``digest.md``, ``recheck.md``,
``thread.md``, ``thread_close.md``).
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Optional

from nbs_agents.agentlog import ASSISTANT_POST_KINDS
from nbs_agents.threads import seed_text

from ... import prompting
from ...types import CallResult, CallSpec, Event, State, Tag
from ..base import Accepted, Role

LOGGER = logging.getLogger(__name__)

# Entry fields a digest shows after each driver record entry
DIGEST_REFS = ("plan", "scan_id", "exit_status", "run_uid", "item_uid")


def entry_line(entry: dict[str, Any]) -> str:
    """
    One driver record entry for a digest: ``HH:MM:SS [kind] text (refs)``,
    the text whole, its later lines indented.
    """
    when = time.strftime("%H:%M:%S", time.localtime(entry.get("t") or 0))
    refs = ", ".join(f"{k}={entry[k]}" for k in DIGEST_REFS if entry.get(k) is not None)
    text = (entry.get("text") or "").strip().replace("\n", "\n    ")
    return f"{when} [{entry.get('kind')}] {text}" + (f" ({refs})" if refs else "")


def describe_group(runs: list[dict[str, Any]]) -> str:
    """One line naming a group of runs."""
    first = runs[0]
    what = " ".join(str(first.get(k)) for k in ("plan", "sample", "edge") if first.get(k))
    scans = [r.get("scan_id") for r in runs]
    span = f"scan {scans[0]}" if len(scans) == 1 else f"scans {scans[0]}-{scans[-1]}"
    return f"{len(runs)} run(s) of {what} ({span})"


class ManagerBase(Role):
    """What both managers do: calls for their events, blind re-checks and thread conversations."""

    kind = "manager"
    chat = True
    conversations = True

    def accept(self, event: Event) -> Accepted:
        """Driver sessions opening and closing need no call; everything else waits for one."""
        if event.kind in ("driver_opened", "driver_closed"):
            return Accepted.DROP
        return Accepted.QUEUE

    def plan_call(self, events: list[Event]) -> Optional[CallSpec]:
        model = self.model_for(events)
        tag = ",".join(sorted({e.kind for e in events}))
        if events and events[0].kind == "recheck":
            # A re-check runs alone, on the model the person chose if any
            return CallSpec(prompt=self.recheck_prompt(events[0]), model=events[0].payload.get("model") or model,
                            skill=self.cfg.skill, tag=tag)
        digest = self.digest_material() if any(e.kind == "digest" for e in events) else None
        return CallSpec(prompt=self.prompt(events, digest), model=model, skill=self.cfg.skill, tag=tag,
                        keep={"digest": digest})

    def digest_material(self) -> Optional[dict[str, Any]]:
        """What a digest call reads; only the digest manager has any."""
        return None

    def recheck_prompt(self, event: Event) -> str:
        """
        The prompt for a blind re-check of one of the chat role's posts.

        The call gets the events behind the post (kept in the record's
        ``call_events``) and a snapshot without the posts of that call or
        earlier re-checks of it, so it forms its own view.

        Parameters
        ----------
        event : Event
            A ``recheck`` event, with the ``post`` to re-check in its payload.

        Returns
        -------
        str
            Prompt text.
        """
        post = event.payload["post"]
        when = time.strftime("%H:%M:%S", time.localtime(post["t"]))
        record = self.ctx.record_data()
        behind = (record.get("call_events") or {}).get(str(post.get("call"))) or []
        lines = prompting.intro(self.name, self.ctx.uid, True) + [""]
        lines += [line.format(kind=post["kind"], when=when) for line in prompting.template(__name__, "recheck.md")]
        if behind:
            lines.append("The events behind that post were:")
            for e in behind:
                line = f"- [{e.get('kind')}] {e.get('text')}"
                if e.get("run_uids"):
                    line += f" (runs: {' '.join(e['run_uids'])})"
                lines.append(line)
        elif post.get("run_uids"):
            lines.append(f"It was about runs {' '.join(post['run_uids'])}.")
        else:
            lines.append("Its events are no longer known: look at the runs and the state around that time.")
        note = event.payload.get("note")
        if note:
            lines.append(f"The operator added: {note}")

        def hide(e):
            if e.get("kind") not in ASSISTANT_POST_KINDS:
                return False
            if post.get("call") is not None and e.get("call") == post.get("call"):
                return True
            return e.get("t") == post["t"] or e.get("recheck_of") == post["t"]

        lines += self.ctx.snapshot(parts=self.snapshot_parts(), hide=hide)
        lines.append(
            f"Post your own view once with `nbs-cli post --kind {post['kind']} --file notebook/post.md`"
            " (as an alert if the operator must act), then end your turn."
        )
        return "\n".join(lines)

    # ---------------------------------------------------------- conversations

    def conversation_call(self, thread: dict[str, Any], resume: bool) -> CallSpec:
        """
        A thread call: what is new in the thread since the manager last saw
        it. A first call (or one that cannot resume the thread's session)
        also gets the seed, the earlier messages, the snapshot and how to answer.

        Parameters
        ----------
        thread : dict
            The thread.
        resume : bool
            Whether the call resumes the thread's Claude session.

        Returns
        -------
        CallSpec
            On the alert model.
        """
        return CallSpec(prompt=self.thread_prompt(thread, resume), model=self.cfg.alert_model, skill=self.cfg.skill,
                        tag="thread")

    def close_conversation(self, thread: dict[str, Any]) -> Optional[CallSpec]:
        """The call that asks a quiet thread's session for its closing summary, on the routine model."""
        minutes = round(self.ctx.assistant.thread_idle_s / 60)
        prompt = "\n".join(prompting.template(__name__, "thread_close.md")).format(thread_id=thread["id"], minutes=minutes)
        return CallSpec(prompt=prompt, model=self.cfg.model, skill=self.cfg.skill, tag="thread-close")

    def conversation_answer(self, result: CallResult) -> Optional[str]:
        """The answer a thread call gave (its final message), or None when it gave none."""
        return (result.final_text or "").strip() or None

    def thread_prompt(self, thread: dict[str, Any], resume: bool) -> str:
        """The prompt of ``conversation_call``."""
        messages = thread.get("messages") or []
        seen = thread.get("seen") or 0

        def listed(ms):
            out = []
            for m in ms:
                when = time.strftime("%H:%M:%S", time.localtime(m.get("t") or 0))
                who = m.get("by") or (f"the {m['role']} role" if m.get("role") else m.get("source") or "")
                verb = {"question": "asked", "reply": "replied", "answer": "answered"}.get(m.get("kind"), "noted")
                out.append(f"- {when} {who or m.get('kind')} {verb}: {m.get('text', '')}")
            return out

        answer = (f"Your final message is your answer: the runner shows it to the person in thread {thread['id']}."
                  " Do not use `nbs-cli post` for it.")
        if resume:
            return "\n".join([f"New in thread {thread['id']} since your last answer:"] + listed(messages[seen:])
                             + ["", answer])
        lines = prompting.intro(self.name, self.ctx.uid, True) + [
            "",
            f"A person asked you a question. This conversation is thread {thread['id']}: you answer it here,"
            " and their follow-ups resume this conversation.",
            seed_text(thread.get("seed") or {}),
        ]
        if seen:
            lines += ["", "Earlier in this thread:"] + listed(messages[:seen])
        lines += ["", "New:" if seen else "The question:"] + listed(messages[seen:])
        lines += self.ctx.snapshot(parts=self.snapshot_parts())
        lines += self.ctx.directives()
        folder = f"notebook/threads/{thread['id']}"
        lines += ["", answer] + [line.format(folder=folder) for line in prompting.template(__name__, "thread.md")]
        return "\n".join(lines)


class Summarizer(ManagerBase):
    """
    The manager while no driver session is open (``[assistant.manager]
    idle``): it also runs the hourly check-in for the role that takes
    ``checkin`` events, when runs finished and nobody posted for an hour.
    """

    kind = "summarizer"

    def on_tick(self, now: float) -> list[Any]:
        ctx = self.ctx
        if not ctx.takes("checkin") or ctx.last_run_t is None:
            return []
        if ctx.takes("digest") and ctx.drivers()["driver_active"]:
            return []
        if ctx.busy("checkin"):
            return []
        since = ctx.quiet_since("checkin")
        if ctx.last_run_t <= since or now - since < ctx.assistant.checkin_s:
            return []
        ctx.mark_checkin()
        minutes = round(ctx.assistant.checkin_s / 60)
        return [Event("checkin", f"hourly check-in: runs finished in the last {minutes} min with no post from you", now)]


class DigestManager(ManagerBase):
    """
    The manager while a driver session is open (``[assistant.manager]
    driver``). Instead of summarizing each group of the driver's runs, it
    writes a digest of everything the driver did since the last one: a
    driver group end asks for one at most every ``digest_min_s`` (later ones
    wait for it), hourly while the driver does more, and when a session ends.

    Its state (each driver's digest mark, the ended sessions and the group
    ends still waiting) is kept in the chat record (``role_state``), so a
    restarted runner loses none of it; ``digest_since`` and ``last_digest``
    stay in the record as before.
    """

    kind = "digest"

    def __init__(self, cfg: Any, ctx: Any) -> None:
        super().__init__(cfg, ctx)
        self.marks: dict[str, float] = {}
        self.ended: list[dict[str, Any]] = []
        self.wait: list[dict[str, Any]] = []
        # The first digest waits digest_min_s from the start (and from the first driver)
        self.last_t = ctx.clock()
        self._loaded = False

    # ----------------------------------------------------------------- state

    def load(self) -> None:
        """Read the state a previous runner kept, once."""
        if self._loaded:
            return
        self._loaded = True
        saved = self.ctx.saved or {}
        self.marks.update({k: float(v) for k, v in (saved.get("digest_marks") or {}).items()})
        self.ended = list(saved.get("ended_drivers") or []) + self.ended
        self.wait = list(saved.get("digest_wait") or []) + self.wait

    def state(self, **fields: Any) -> State:
        """A ``State`` action keeping the digest state (and any record ``fields``)."""
        return State({"digest_marks": dict(self.marks), "ended_drivers": list(self.ended),
                      "digest_wait": list(self.wait)}, fields=fields)

    def mark(self, agent_uid: str) -> float:
        """The newest entry of a driver's record that the last digest covered (0 for none)."""
        self.load()
        if agent_uid not in self.marks:
            saved = self.ctx.record_data().get("digest_since") or {}
            self.marks[agent_uid] = float(saved.get(agent_uid) or 0)
        return self.marks[agent_uid]

    # ---------------------------------------------------------------- events

    def accept(self, event: Event) -> Accepted:
        kind, now, payload = event.kind, self.ctx.clock(), event.payload
        if kind == "driver_opened":
            if payload.get("first"):
                self.last_t = now
            return Accepted.DROP
        if kind == "driver_closed":
            if not self.ctx.takes("digest"):
                return Accepted.DROP
            self.load()
            driver = payload["driver"]
            self.ended.append(dict(driver, ended=now))
            self.queue_digest(f"driver session {driver['agent_uid'][:8]} ended (goal: {driver.get('goal')})")
            return Accepted.DONE
        if kind == "group_end" and payload.get("driver_group"):
            self.load()
            text = f"a driver's group finished ({payload['why']}): {describe_group(payload['runs'])}"
            uids = [r["uid"] for r in payload["runs"]]
            if now - self.last_t >= self.ctx.assistant.digest_min_s:
                self.queue_digest(text, uids)
            else:
                self.wait.append({"text": text, "run_uids": uids})
                self.ctx.queue(self.state())
            return Accepted.DONE
        return super().accept(event)

    def queue_digest(self, text: str, run_uids: Optional[list[str]] = None) -> None:
        """Queue a digest event now, with any group ends that waited for one."""
        waited, self.wait = self.wait, []
        uids = sorted({u for w in waited for u in w["run_uids"]} | set(run_uids or []))
        lines = [w["text"] for w in waited] + [text]
        self.ctx.queue(Event("digest", "; ".join(lines), self.ctx.clock(), tuple(uids)), self.state())
        self.last_t = self.ctx.clock()

    def on_tick(self, now: float) -> list[Any]:
        """A digest when group ends waited ``digest_min_s``, or hourly while a driver does more."""
        ctx = self.ctx
        if not ctx.takes("digest"):
            return []
        self.load()
        since = now - self.last_t
        drivers = ctx.drivers()
        if self.wait and since >= ctx.assistant.digest_min_s:
            self.queue_digest("digest of the driver groups that finished since the last one")
        elif drivers["driver_active"] and since >= ctx.assistant.checkin_s:
            if ctx.busy("digest", pending_kind="digest"):
                return []
            new = any(ctx.driver_record(d["agent_uid"], since=self.mark(d["agent_uid"])) for d in drivers["drivers"])
            if new:
                minutes = round(ctx.assistant.checkin_s / 60)
                self.queue_digest(f"hourly digest: the driver did more in the last {minutes} min")
            else:
                self.last_t = now
        return []

    # ------------------------------------------------------------------ calls

    def digest_material(self) -> dict[str, Any]:
        """
        What a digest call reads: every driver record entry since the last
        digest, for the open sessions and those that ended since, and each
        open session's queued items with their reasons. The entries are also
        written whole to ``digest/driver-UID8.md`` in the working folder,
        since the prompt holds at most ``digest_chars`` of them.

        Returns
        -------
        dict
            ``lines`` (prompt lines), ``marks`` (``{agent_uid: t}`` to keep
            once the digest is posted) and ``ended`` (agent_uids of the ended
            sessions it covers).
        """
        self.load()
        ctx = self.ctx
        sessions = [(d, True) for d in ctx.drivers()["drivers"]] + [(d, False) for d in self.ended]
        budget = max(1000, ctx.assistant.digest_chars // max(1, len(sessions)))
        folder = Path(ctx.workdir) / "digest"
        lines = ["", "## Driver sessions since the last digest"]
        marks: dict[str, float] = {}
        for driver, open_ in sessions:
            uid = driver["agent_uid"]
            since = self.mark(uid)
            try:
                entries = ctx.driver_record(uid, since=since)
            except Exception as exc:
                entries = []
                LOGGER.exception("Could not read the driver record %s", uid)
                lines += ["", f"(record {uid} unavailable: {type(exc).__name__}: {exc})"]
            marks[uid] = max([since] + [e.get("t") or 0 for e in entries])
            text = "\n".join(entry_line(e) for e in entries) or "(nothing new)"
            path = folder / f"driver-{uid[:8]}.md"
            try:
                folder.mkdir(parents=True, exist_ok=True)
                path.write_text(f"# Driver session {uid}: record since the last digest\n\n{text}\n")
                where = f"all of it in digest/{path.name}"
            except OSError as exc:
                where = f"could not write digest/{path.name}: {exc}"
            start = time.strftime("%H:%M:%S", time.localtime(since)) if since else "the session opened"
            lines += [
                "",
                f"### Session {uid[:8]} ({'open' if open_ else 'ended'}), goal: {driver.get('goal') or 'none given'}",
                f"Its record ({uid}) since {start}: {len(entries)} entries, {where}.",
            ]
            if len(text) > budget:
                text = text[:budget] + f" …(cut; Read digest/{path.name} for the rest)"
            lines.append(text)
            if open_:
                try:
                    queued = ctx.driver_queue(uid)
                    lines += ["Running and queued for it (with the reasons it gave):"]
                    lines += [json.dumps(q, default=str, separators=(",", ":")) for q in queued] or ["(nothing)"]
                except Exception as exc:
                    lines.append(f"(queue unavailable: {type(exc).__name__}: {exc})")
        if not sessions:
            lines.append("(no driver session is open or ended since the last digest)")
        return {"lines": lines, "marks": marks, "ended": [d["agent_uid"] for d in self.ended]}

    def digest_lines(self, digest: dict[str, Any]) -> list[str]:
        return digest["lines"] + [""] + prompting.template(__name__, "digest.md")

    def on_call_done(self, result: CallResult) -> list:
        """A digest call ended well: move the marks on and tag its posts as the digest."""
        if result.returncode != 0 or not self.events_of(result, "digest"):
            return []
        digest = result.spec.keep.get("digest") or {}
        self.marks.update(digest.get("marks") or {})
        ended = set(digest.get("ended") or [])
        self.ended = [d for d in self.ended if d["agent_uid"] not in ended]
        for uid in ended:
            self.marks.pop(uid, None)
        open_ = {d["agent_uid"] for d in self.ctx.drivers()["drivers"]}
        return [
            self.state(digest_since={u: t for u, t in self.marks.items() if u in open_},
                       last_digest={"t": result.started, "n": result.n, "role": self.name}),
            Tag(result.n, {"digest": True}),
        ]
