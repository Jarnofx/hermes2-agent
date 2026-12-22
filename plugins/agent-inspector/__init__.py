"""agent-inspector plugin — full backend audit trail for the hermes2 fork.

Subscribes to every observer hook the agent loop already fires and persists a
redacted, size-capped record of each to a per-profile SQLite store
(``<HERMES_HOME>/agent-inspector/events.db``). Covers:

- Inference cycles: ``pre_api_request`` / ``post_api_request`` / ``api_request_error``
  (model, provider, base_url, token usage, finish reason, MoA references, errors).
- Auxiliary LLM work (where compaction summaries are born): ``pre_auxiliary_call`` /
  ``post_auxiliary_call`` — ``aux_task="compression"`` carries the structured summary
  text in ``response.assistant_message.content``.
- Compaction events: ``post_compaction`` (tokens before/after, messages removed, kind).
- Tool dispatch: ``pre_tool_call`` / ``on_tool_start`` / ``post_tool_call``
  (name, args, result, duration, status, errors).
- Delegation: ``subagent_start`` / ``subagent_stop``.
- Session lifecycle: ``on_session_start`` / ``on_session_end``.

Hot-path invariant: every callback only enqueues (``InspectorStore.record`` never
blocks or raises); the writer thread does the I/O. ``/agent-inspector`` queries the
store: status / tail / search / tokens / compactions.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

from . import inspector_store as store

logger = logging.getLogger(__name__)

# Hooks whose payloads carry the full request/response context (bounded by the
# store's per-payload caps). Observers only — return values are ignored everywhere.
_TRACKED_HOOKS = (
    "pre_api_request", "post_api_request", "api_request_error",
    "pre_auxiliary_call", "post_auxiliary_call",
    "pre_tool_call", "on_tool_start", "post_tool_call",
    "post_compaction",
    "subagent_start", "subagent_stop",
    "on_session_start", "on_session_end",
)


def _make_callback(hook: str):
    """One enqueue-only callback per hook; the dispatcher isolates failures anyway."""

    def _callback(**fields: Any) -> None:
        try:
            store.current_store().record(hook, **fields)
        except Exception as exc:  # never propagate into the turn loop
            logger.debug("agent-inspector %s record failed: %s", hook, exc)

    _callback.__name__ = f"_on_{hook}"
    return _callback


def _fmt_ts(ts: float) -> str:
    from datetime import datetime

    return datetime.fromtimestamp(ts).strftime("%m-%d %H:%M:%S")


def _payload_preview(payload_text: str, limit: int = 160) -> str:
    try:
        payload = json.loads(payload_text)
    except json.JSONDecodeError:
        return payload_text[:limit]
    keys = sorted(payload.keys())
    return ", ".join(keys)[:limit]


_HELP = """\
/agent-inspector — backend audit trail (per-profile SQLite store)

Subcommands:
  status                  Store path, queue/write/drop counts, per-hook event counts
  tail [N]                Last N events (default 20) with time, hook, session, model
  search <term>           Events whose payload contains <term>
  tokens                  Per-session token totals from API + auxiliary calls
  compactions             Recent compaction events (kind, tokens before/after)

Store: <HERMES_HOME>/agent-inspector/events.db (row-capped, redacted, WAL).
"""


def _handle_command(argv: list) -> Optional[str]:
    sub = argv[0] if argv else "status"
    current = store.current_store()
    if sub == "status":
        stats = current.stats()
        lines = [
            f"[agent-inspector] store: {stats['path']}",
            f"  rows={stats['rows']} enqueued={stats['enqueued']} "
            f"written={stats['written']} dropped={stats['dropped']} queue={stats['queue']}",
        ]
        counts = current.counts()
        if counts:
            breakdown = ", ".join(f"{hook}={n}" for hook, n in sorted(counts.items()))
            lines.append(f"  by hook: {breakdown}")
        else:
            lines.append("  (no events yet)")
        return "\n".join(lines)
    if sub == "tail":
        limit = int(argv[1]) if len(argv) > 1 and argv[1].isdigit() else 20
        rows = current.tail(limit)
        if not rows:
            return "[agent-inspector] no events yet."
        lines = []
        for ts, hook, session_id, model, kind, payload_text in rows:
            lines.append(f"{_fmt_ts(ts)}  {hook:<22} {session_id[:16]:<16} "
                         f"{model[:24]:<24} {kind[:20]:<20} {_payload_preview(payload_text, 80)}")
        return "\n".join(lines)
    if sub == "search":
        if len(argv) < 2:
            return "Usage: /agent-inspector search <term>"
        rows = current.search(" ".join(argv[1:]))
        if not rows:
            return "[agent-inspector] no matches."
        lines = []
        for ts, hook, session_id, model, kind, payload_text in rows:
            lines.append(f"{_fmt_ts(ts)}  {hook:<22} {session_id[:16]:<16} "
                         f"{kind[:24]:<24} {payload_text[:200]}")
        return "\n".join(lines)
    if sub == "tokens":
        rows = current.token_totals()
        if not rows:
            return "[agent-inspector] no token usage recorded yet."
        lines = ["session            model                        prompt  completion  total"]
        for session_id, model, prompt, completion, total in rows:
            lines.append(f"{session_id[:16]:<16} {model[:24]:<24} {prompt:>7}  "
                         f"{completion:>10}  {total:>7}")
        return "\n".join(lines)
    if sub == "compactions":
        rows = current.compactions()
        if not rows:
            return "[agent-inspector] no compaction events yet."
        lines = []
        for ts, kind, payload_text in rows:
            try:
                payload = json.loads(payload_text)
                summary = (f"kind={kind} before={payload.get('before_tokens')} "
                           f"after={payload.get('after_tokens')} "
                           f"removed={payload.get('messages_removed')} reason={payload.get('reason')}")
            except json.JSONDecodeError:
                summary = f"kind={kind} (unparsable payload)"
            lines.append(f"{_fmt_ts(ts)}  {summary}")
        return "\n".join(lines)
    return f"Unknown subcommand: {sub}\n\n{_HELP}"


def register(ctx) -> None:
    for hook in _TRACKED_HOOKS:
        ctx.register_hook(hook, _make_callback(hook))
    ctx.register_command(
        "agent-inspector",
        handler=lambda raw_args: _handle_command(raw_args.strip().split()),
        description="Inspect the backend audit trail: inference cycles, tool calls, "
                    "compactions/summaries, delegation and token usage.",
    )