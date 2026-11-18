"""The assistant's plain data types: construction, frozen-ness and the Event dict round trip."""

import dataclasses
import unittest

from nbs_agents.assistant.types import (
    Action,
    CallResult,
    CallSpec,
    Emit,
    Event,
    Finding,
    Note,
    Post,
    Reply,
    RunFacts,
    SessionSpec,
    State,
    Tile,
)


def run_facts(**extra):
    kwargs = dict(uid="r1", scan_id=7, plan="c_xas", status="success", reason=None, t=10.0,
                  agent_uid=None, driver_run=False, sample="s1")
    kwargs.update(extra)
    return RunFacts(**kwargs)


class TestRunFacts(unittest.TestCase):
    def test_defaults(self):
        facts = run_facts()
        self.assertEqual(facts.run_type, "generic")
        self.assertEqual(facts.labels, {})
        self.assertEqual(facts.metrics, {})
        self.assertEqual(facts.data_keys, ())
        self.assertEqual(facts.points, 0)

    def test_frozen(self):
        facts = run_facts(run_type="xas", labels={"edge": "C"}, metrics={"edge_jump": 1.0},
                          data_keys=("i0",), points=50)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            facts.status = "abort"
        self.assertEqual(facts.labels["edge"], "C")

    def test_defaults_not_shared(self):
        self.assertIsNot(run_facts().labels, run_facts().labels)


class TestFinding(unittest.TestCase):
    def test_construct_and_frozen(self):
        finding = Finding("alert", "generic.non_finite", "NaN in i0", ("r1",))
        self.assertEqual(finding.severity, "alert")
        self.assertEqual(Finding("info", "x.y", "t").run_uids, ())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.text = "other"
        self.assertEqual(finding, Finding("alert", "generic.non_finite", "NaN in i0", ("r1",)))


class TestEvent(unittest.TestCase):
    def test_round_trip(self):
        dicts = [
            {"kind": "run", "text": "scan 7 ok", "run_uids": ["r1"], "t": 10.0},
            {"kind": "question", "text": "why?", "run_uids": [], "t": 11.5, "thread": "th1", "from": "jamie"},
            {"kind": "keys", "text": "", "run_uids": ["r1", "r2"], "t": 12.0, "choice_file": "/tmp/c.json"},
            {"kind": "request", "text": "plot", "run_uids": [], "t": 13.0, "source": "plotter"},
        ]
        for d in dicts:
            with self.subTest(kind=d["kind"]):
                self.assertEqual(Event.from_dict(d).to_dict(), d)

    def test_from_dict(self):
        event = Event.from_dict({"kind": "keys", "text": "k", "run_uids": ["r1"], "t": 1.0, "choice_file": "f"})
        self.assertEqual(event.run_uids, ("r1",))
        self.assertEqual(event.payload, {"choice_file": "f"})
        self.assertEqual(event.source, "runner")

    def test_missing_optional_keys(self):
        event = Event.from_dict({"kind": "quiet"})
        self.assertEqual((event.text, event.t, event.run_uids), ("", 0.0, ()))
        self.assertEqual(event.to_dict(), {"kind": "quiet", "text": "", "run_uids": [], "t": 0.0})

    def test_source(self):
        event = Event("alert", "beam lost", 5.0, source="health")
        self.assertEqual(event.to_dict()["source"], "health")
        self.assertNotIn("source", Event("alert", "beam lost", 5.0).to_dict())


class TestCall(unittest.TestCase):
    def test_construct(self):
        spec = CallSpec("prompt", "claude-sonnet-5-5", "beamline-assistant")
        self.assertIsNone(spec.session)
        self.assertEqual((spec.tag, spec.keep), ("", {}))
        resumed = CallSpec("p", "m", "s", session=SessionSpec("sess", resume=True), tag="thread", keep={"n": 1})
        self.assertTrue(resumed.session.resume)
        result = CallResult(spec=resumed, events=[Event("question", "q", 1.0)], returncode=0, timed_out=False,
                            log_path="/tmp/call.log", served_model="claude-sonnet-5-5", posts=[], final_text="done")
        self.assertEqual(result.events[0].kind, "question")
        self.assertEqual(result.final_text, "done")


class TestActions(unittest.TestCase):
    def test_construct(self):
        actions: list[Action] = [
            Post("summary", "all good"),
            Tile("ok", "beam on"),
            Emit(Event("alert", "x", 1.0), to="manager"),
            Reply({"kind": "request", "text": "q"}, "a", ("r1",)),
            Note("skipped"),
            State({"n": 1}),
        ]
        post, tile, emit, reply, note, state = actions
        self.assertEqual((post.run_uids, post.refs), ((), {}))
        self.assertIsNone(tile.figure)
        self.assertEqual(emit.to, "manager")
        self.assertIsNone(Emit(Event("run", "", 0.0)).to)
        self.assertEqual(reply.run_uids, ("r1",))
        self.assertEqual(note.text, "skipped")
        self.assertEqual(state.data, {"n": 1})


if __name__ == "__main__":
    unittest.main()
