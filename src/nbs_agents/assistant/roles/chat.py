"""
The chat role (``kind = "chat"``) for now: the shared prompt, plus the
digests and blind re-checks that the assistant still prepares. Step 5 of the
harness refactor replaces it with the summarizer and digest managers.
"""

from typing import Any, Optional

from ..types import CallSpec
from .base import Role


class LegacyChat(Role):
    """The one role people talk to: summaries, alerts, answers, digests and re-checks."""

    kind = "chat"
    chat = True
    conversations = True

    def plan_call(self, events: list[dict[str, Any]]) -> Optional[CallSpec]:
        model = self.model_for(events)
        tag = ",".join(sorted({e["kind"] for e in events}))
        if events and events[0]["kind"] == "recheck":
            # A re-check runs alone, on the model the person chose if any
            return CallSpec(prompt=self.ctx.recheck_prompt(events[0]), model=events[0].get("model") or model,
                            skill=self.cfg.skill, tag=tag)
        digest = self.ctx.digest_material() if any(e["kind"] == "digest" for e in events) else None
        return CallSpec(prompt=self.prompt(events, digest), model=model, skill=self.cfg.skill, tag=tag,
                        keep={"digest": digest})

    def digest_lines(self, digest: dict[str, Any]) -> list[str]:
        return digest["lines"] + [
            "",
            "This call writes the digest. Read the driver records above in full (Read the digest/ file where"
            " one is cut) and post one `summary` for a person who was away: what the driver did and found"
            " since the last digest, what it is doing now and has queued, and anything they need to decide."
            " Do not retell it step by step, and do not judge its science again unless you see a problem"
            " it missed; then say so plainly.",
        ]
