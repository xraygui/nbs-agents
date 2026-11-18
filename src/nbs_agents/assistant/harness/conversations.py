"""
``Conversations``: the assistant's question threads (``nbs_agents.threads``)
as Claude sessions. Each question a person asks opens a thread; its first
call starts a session, and every follow-up resumes it. A session that cannot
be resumed is retried in a new one shown the whole thread, and a thread that
stays quiet for ``thread_idle_s`` closes with a summary in the chat role's
``notebook/threads.md``. The active manager writes the prompts
(``conversation_call``, ``close_conversation``); this service owns the sessions.
"""

import logging
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from nbs_agents.threads import unseen

from . import actions
from .calls import Call
from .guard import guarded
from ..types import CallResult, NotebookEntry, SessionSpec

LOGGER = logging.getLogger(__name__)

# Closed threads whose summaries notebook/threads.md keeps
THREAD_SUMMARIES_KEPT = 40
# Failed launches of a thread call before its question gets an error instead
LAUNCH_TRIES = 3
STATUS_REFRESH_S = 600.0


class Conversations:
    """
    The thread sessions of the chat role.

    Parameters
    ----------
    agent : AssistantAgent
        The harness: its thread store, chat role, call runner, settings and clock.
    """

    def __init__(self, agent: Any) -> None:
        self.agent = agent
        self.threads = agent.threads
        # Running calls by thread id
        self.running: dict[str, Call] = {}
        self.launch_failures: dict[str, int] = {}
        self._pruned_t = 0.0
        self._calls = 0

    @property
    def chat(self) -> Any:
        return self.agent.chat

    def clock(self) -> float:
        return self.agent.clock()

    def reset(self) -> None:
        """At start: a call a previous runner left running is gone, so its question is answered again."""
        with guarded("Could not reset the threads' running calls"):
            for thread in self.threads.open_threads():
                if thread.get("calling"):
                    self.threads.update(thread["id"], calling=False, seen=thread.get("call_seen_before", 0))

    def from_message(self, message: dict[str, Any]) -> None:
        """Open a thread for a question written straight into the main record (as older UIs do)."""
        self.agent.after(self._open_thread, message)

    def _open_thread(self, message: dict[str, Any]) -> None:
        by = message.get("by") or message.get("source") or "operator"
        chat = self.chat
        with guarded("Could not open a thread for an operator question; answering it in the record") as g:
            thread = self.threads.create(
                message.get("text", ""), by, source=message.get("source") or "operator",
                marker={"record": chat.uid, "t": message["t"]}, t=self.clock(),
            )
            self.agent.agent_log.annotate(chat.uid, lambda e: e.get("t") == message["t"] and e.get("kind") == "operator",
                                          thread=thread["id"])
        if g.failed:
            with self.agent.locked():
                self.agent._add_event("question", f"operator asked: {message.get('text', '')}", role=chat)

    def check(self) -> None:
        """Answer new questions and replies in threads, and close the quiet ones (outside the lock)."""
        self.agent.after(self._check)

    def _check(self) -> None:
        if not self.agent.active or self.agent.calls.launcher is None:
            return
        with guarded("Could not read the threads") as g:
            threads = self.threads.open_threads()
        if g.failed:
            return
        now = self.clock()
        config = self.agent.config
        for thread in threads:
            with self.agent.locked():
                if thread["id"] in self.running or len(self.running) >= max(1, config.thread_calls):
                    continue
                closing = not unseen(thread)
                if closing and now - (thread.get("last_t") or 0) <= config.thread_idle_s:
                    continue
                self.running[thread["id"]] = None  # taken, until its call starts
            self.call(thread, closing=closing)
        if now - self._pruned_t > STATUS_REFRESH_S:
            self._pruned_t = now
            with guarded("Could not prune old threads"):
                self.threads.prune(now - config.thread_keep_days * 86400)

    def call(self, thread: dict[str, Any], closing: bool = False, fresh: bool = False) -> None:
        """
        Start a call for a thread: an answer to what is new in it, or its
        closing summary. It resumes the thread's Claude session unless the
        session does not exist yet or ``fresh`` asks for a new one.
        """
        chat = self.chat
        thread_id = thread["id"]
        resume = bool(thread.get("started")) and not fresh
        if closing and not resume:
            self._release(thread_id)
            self.close(thread, None)
            return
        if fresh:
            thread = self.threads.update(thread_id, session_id=str(uuid.uuid4()), started=False)
        manager = chat.impl
        spec = manager.close_conversation(thread) if closing else manager.conversation_call(thread, resume)
        if spec is None:
            self._release(thread_id)
            self.close(thread, None)
            return
        spec.session = SessionSpec(thread["session_id"], resume)
        seen_before = thread.get("seen") or 0
        env = {"NBS_ASSISTANT_CALL": "", "NBS_RECHECK_OF": "", "NBS_ASSISTANT_THREAD": thread_id}
        self._calls += 1
        with guarded("Could not start a call for thread %s", thread_id) as g:
            (Path(chat.role.workdir).expanduser() / "notebook" / "threads" / thread_id).mkdir(parents=True, exist_ok=True)
            call = self.agent.calls.start(
                f"thread:{thread_id}:{self._calls}", thread_id, f"assistant-thread-{thread_id}", spec,
                chat.cli_role, chat.role.workdir, owner=self.on_exit, env=env,
                info={"model": spec.model, "closing": closing, "resume": resume, "fresh": fresh,
                      "seen_before": seen_before}, hold=True,
            )
        if g.failed:
            self._release(thread_id)
            failures = self.launch_failures.get(thread_id, 0) + 1
            LOGGER.warning("Thread %s call not started (try %s of %s)", thread_id, failures, LAUNCH_TRIES)
            if failures < LAUNCH_TRIES:
                # Left unseen (or idle), so the next check tries again
                self.launch_failures[thread_id] = failures
                return
            self.launch_failures.pop(thread_id, None)
            self.threads.add(thread_id, "error", f"could not start a call: {g.error}", t=self.clock())
            self.threads.mark_seen(thread_id, len(thread.get("messages") or []))
            return
        self.launch_failures.pop(thread_id, None)
        with self.agent.locked():
            self.running[thread_id] = call
        self.threads.mark_seen(thread_id, len(thread.get("messages") or []), calling=True, started=True,
                               call_seen_before=seen_before, model=spec.model)
        call.ready.set()
        LOGGER.info("Assistant thread %s call (%s, %s, %s)", thread_id, spec.model,
                    "closing" if closing else "resume" if resume else "new session", call.pid)

    def _release(self, thread_id: str) -> None:
        with self.agent.locked():
            if self.running.get(thread_id) is None:
                self.running.pop(thread_id, None)

    def on_exit(self, call: Call, result: CallResult) -> None:
        """A thread call ended (under the lock): free it; the rest happens outside the lock."""
        self.running.pop(call.uid, None)
        reply = self.chat.impl.conversation_answer(result)
        self.agent.after(self._ended, call, result, reply)

    def _ended(self, call: Call, result: CallResult, reply: Optional[str]) -> None:
        """A thread call's answer, summary, retry or error."""
        thread_id = call.uid
        info = call.info
        with guarded("Could not record the end of thread %s's call", thread_id):
            thread = self.threads.update(thread_id, calling=False)
            if info["closing"]:
                self.close(thread, reply if result.returncode == 0 else None)
            elif reply:
                self.threads.add(thread_id, "answer", reply, model=info["model"], served_model=result.served_model,
                                 t=self.clock())
            elif info["resume"]:
                # The session could not be resumed (or the call failed): start a new
                # one that is shown the whole thread
                LOGGER.warning("Thread %s call exited %s without an answer; retrying in a new session",
                               thread_id, result.returncode)
                thread = self.threads.mark_seen(thread_id, info["seen_before"])
                self.call(thread, fresh=True)
            else:
                why = "timed out" if result.timed_out else f"exited with status {result.returncode}"
                if result.error:
                    why += f": {result.error}"
                self.threads.add(thread_id, "error", f"the assistant could not answer (call {why}; see"
                                 f" {result.log_path})", t=self.clock())
        self.check()

    def close(self, thread: dict[str, Any], summary: Optional[str]) -> None:
        """Close a thread: its summary goes into the chat role's notebook/threads.md and onto its marker."""
        messages = thread.get("messages") or []
        question = messages[0]["text"] if messages else ""
        if not summary:
            answers = sum(1 for m in messages if m.get("kind") == "answer")
            summary = f"Asked: {question[:300]} ({answers} answer(s); closed without a summary)"
        summary = summary.strip()
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(thread.get("created_t") or self.clock()))
        heading = f"## {when} thread {thread['id']} ({thread.get('created_by')}): {question.splitlines()[0][:120] if question else ''}"
        actions.execute(self.agent, self.chat, NotebookEntry("threads.md", "# Closed threads (newest last)", heading,
                                                             summary, THREAD_SUMMARIES_KEPT))
        with guarded("Could not close thread %s", thread["id"]):
            self.threads.update(thread["id"], status="closed", summary=summary, closed_t=self.clock(), calling=False)
            marker = thread.get("marker") or {}
            if marker.get("record"):
                self.agent.agent_log.annotate(
                    marker["record"], lambda e: e.get("t") == marker.get("t") and e.get("thread"),
                    thread_status="closed", thread_summary=summary,
                )
