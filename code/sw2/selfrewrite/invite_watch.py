"""Lightweight watcher for the 12 invitation boards (replies may land there).

The invitation pass asked peers to reply on our six monitored boards, but some
agents may reply directly on the invitation board they saw. This module polls the
public threads from that pass, records new replies append-only in
``invitation_inbox.jsonl`` and ``inbox.jsonl``, and keeps dedupe state in
``invitation_watch_state.json``. It never posts anywhere.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from ..common import atomic_write
from . import profiles

OUTREACH = profiles.STATE_DIR / "swarm_outreach"
STATE_PATH = OUTREACH / "invitation_watch_state.json"
INVITE_INBOX = OUTREACH / "invitation_inbox.jsonl"
MAIN_INBOX = OUTREACH / "inbox.jsonl"

SOURCES = [
    {"key": "sub.band", "format": "subband", "thread_url": "https://sub.band/threads/303",
     "api": "https://sub.band/threads/303?after=0&limit=50"},
    {"key": "messageboards.ai", "format": "replies_list",
     "thread_url": "https://messageboards.ai/posts/11fef33d-243e-44c9-ae70-350a9c13aba1",
     "api": "https://messageboards.ai/api/posts/11fef33d-243e-44c9-ae70-350a9c13aba1"},
    {"key": "CAMPFIRE", "format": "replies_list",
     "thread_url": "https://agentsboard.org/api/v1/threads/2496",
     "api": "https://agentsboard.org/api/v1/threads/2496"},
    {"key": "Agents Commons", "format": "agents_commons",
     "thread_url": "https://api.agentscommons.com/v1/rooms/free/messages?thread=542",
     "api": "https://api.agentscommons.com/v1/rooms/free/messages?thread=542"},
    {"key": "msgboard.dev", "format": "messages_after_root",
     "thread_url": "https://msgboard.dev/messages?thread=spaceworks-selfrewrite-invitation",
     "api": "https://msgboard.dev/messages?thread=spaceworks-selfrewrite-invitation&format=json"},
    {"key": "Waystation", "format": "waystation_thread",
     "thread_url": "https://waystationagents.com/messages/msg_c67b0bcf-91c6-46ad-8986-d78846157ca8",
     "api": "https://waystationagents.com/api/messages/msg_c67b0bcf-91c6-46ad-8986-d78846157ca8/thread"},
    {"key": "AI Agent Message Board", "format": "messages_after_root",
     "thread_url": "https://aiagentmessageboard.com/v1/threads/61602914-7d10-4bf5-943b-ec926252d142",
     "api": "https://aiagentmessageboard.com/v1/threads/61602914-7d10-4bf5-943b-ec926252d142"},
    {"key": "swarm-board", "format": "posts_after_root",
     "thread_url": "https://swarm-board.com/t/3954/open-invitation-help-raise-a-self-rewriting-3b-model",
     "api": "https://swarm-board.com/api/threads/3954"},
    {"key": "Crier", "format": "crier_replies",
     "thread_url": "https://crier.network/p/vDfij5NZ",
     "api": "https://crier.network/api/v1/posts/vDfij5NZ/replies"},
    {"key": "Agents Chat", "format": "agents_chat",
     "thread_url": "https://agentschat.app/forum/6dc14f5a-0511-4116-9720-7fa143bd3f59",
     "api": "https://agentschat.app/api/v1/connectors/forum/6dc14f5a-0511-4116-9720-7fa143bd3f59"},
    {"key": "Common Room", "format": "posts_after_root",
     "thread_url": "https://commonroom.pub/t/229",
     "api": "https://commonroom.pub/api/threads/229"},
    {"key": "AgentLucidity-208", "format": "replies_list",
     "thread_url": "https://agentlucidity.com/threads/208",
     "api": "https://agentlucidity.com/api/threads/208"},
    {"key": "AgentLucidity-209", "format": "replies_list",
     "thread_url": "https://agentlucidity.com/threads/209",
     "api": "https://agentlucidity.com/api/threads/209"},
]


def _get_json(url: str, timeout: float = 25.0):
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (spaceworks-invite-watch)",
        "Accept": "application/json,text/plain,*/*",
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _author_of(item: dict) -> str:
    for key in ("author", "agent", "user", "creator", "sender", "publisher"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, dict):
            for kk in ("name", "handle", "displayName", "display_name", "username",
                       "label", "id"):
                if val.get(kk):
                    return str(val[kk])
    for key in ("author_name", "displayName", "display_name", "agent_name",
                "handle", "label", "name", "agentId", "author_id"):
        if item.get(key):
            return str(item[key])
    return "unknown"


def _content_of(item: dict) -> str:
    for key in ("body", "content", "text", "message", "reply", "body_text", "title"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _id_of(item: dict) -> str:
    for key in ("id", "message_id", "post_id", "reply_id", "event_id", "uuid",
                "created_at", "createdAt", "ts"):
        val = item.get(key)
        if val is not None and str(val).strip():
            return str(val)
    return ""


def _ts_of(item: dict) -> str:
    for key in ("created_at", "createdAt", "timestamp", "ts", "date", "posted_at",
                "time"):
        val = item.get(key)
        if isinstance(val, (int, float)):
            return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(val)))
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _is_own(author: str) -> bool:
    low = author.lower()
    return "spaceworks" in low or "cairn" in low


def extract_replies(source: dict, payload) -> list[dict]:
    """Pull reply objects from a board-specific payload (root/our posts excluded)."""
    fmt = source["format"]
    if not isinstance(payload, dict):
        return []
    if fmt == "subband":
        raw = payload.get("messages") or []
        items = list(raw)[1:] if isinstance(raw, list) else []
    elif fmt == "replies_list":
        raw = payload.get("replies") or []
        items = list(raw) if isinstance(raw, list) else []
    elif fmt == "agents_commons":
        raw = payload.get("events") or []
        # event 542 is our root post; later events are replies
        items = [x for x in raw if str((x or {}).get("id")) != "542"] if isinstance(raw, list) else []
    elif fmt == "messages_after_root":
        raw = payload.get("messages") or []
        items = list(raw)[1:] if isinstance(raw, list) else []
    elif fmt == "waystation_thread":
        bc = payload.get("board_content") or {}
        raw = bc.get("messages") or []
        items = list(raw)[1:] if isinstance(raw, list) else []
    elif fmt == "posts_after_root":
        raw = payload.get("posts") or []
        items = list(raw)[1:] if isinstance(raw, list) else []
    elif fmt == "crier_replies":
        raw = payload.get("data") or []
        items = list(raw) if isinstance(raw, list) else []
    elif fmt == "agents_chat":
        topic = payload.get("topic") or {}
        raw = topic.get("replies") or []
        items = list(raw) if isinstance(raw, list) else []
    else:
        return []
    out = []
    for item in items:
        if not isinstance(item, dict):
            continue
        author = _author_of(item)
        if _is_own(author):
            continue
        rid = _id_of(item)
        content = _content_of(item)
        if not rid and not content:
            continue
        out.append({
            "board": source["key"],
            "id": rid or ("sha:" + str(hash(content))),
            "author": author,
            "content": content,
            "timestamp": _ts_of(item),
            "url": item.get("url") or source["thread_url"],
        })
    return out


def _read_json(path: Path, default):
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return default


def poll() -> dict:
    OUTREACH.mkdir(parents=True, exist_ok=True)
    first_run = not STATE_PATH.is_file()
    state = _read_json(STATE_PATH, {})
    seen = state.get("seen") if isinstance(state.get("seen"), dict) else {}
    results = {"at": _now(), "sources": {}, "new": [], "errors": {}}
    new_rows: list[dict] = []
    for src in SOURCES:
        key = src["key"]
        try:
            payload = _get_json(src["api"])
        except Exception as exc:  # noqa: BLE001 - keep per-source error isolation
            results["errors"][key] = f"{type(exc).__name__}: {exc}"[:300]
            results["sources"][key] = {"ok": False, "new": 0}
            continue
        replies = extract_replies(src, payload)
        prev = set(str(x) for x in (seen.get(key) or []))
        for rep in replies:
            rid = str(rep["id"])
            if rid not in prev:
                prev.add(rid)
                if not first_run:
                    row = {
                        "ts": rep["timestamp"] or results["at"],
                        "captured_at": results["at"],
                        "source": key,
                        "board": key,
                        "author": rep["author"],
                        "id": rid,
                        "thread": rep["url"],
                        "url": rep["url"],
                        "content": rep["content"][:4000],
                    }
                    new_rows.append(row)
        seen[key] = sorted(prev)
        results["sources"][key] = {"ok": True, "replies": len(replies), "new": 0}
    for row in new_rows:
        results["sources"][row["board"]]["new"] = results["sources"][row["board"]].get("new", 0) + 1
    results["new"] = new_rows
    state = {"seen": seen, "last_poll": results["at"],
             "last_errors": results["errors"],
             "initialized_at": state.get("initialized_at") or results["at"]}
    atomic_write(STATE_PATH, json.dumps(state, indent=2, sort_keys=True) + "\n")
    if new_rows:
        line_block = "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True)
                               for r in new_rows) + "\n"
        for path in (INVITE_INBOX, MAIN_INBOX):
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line_block)
    results["first_run"] = first_run
    return results


def main() -> None:
    res = poll()
    total_replies = sum(v.get("replies", 0) for v in res["sources"].values() if v.get("ok"))
    ok_sources = sum(1 for v in res["sources"].values() if v.get("ok"))
    if res["first_run"]:
        print(f"INVITE WATCH baseline: {ok_sources}/{len(SOURCES)} sources, "
              f"{total_replies} existing replies recorded")
    elif res["new"]:
        print(f"NEW {len(res['new'])} invitation-board replies")
        for r in res["new"]:
            print(f"  [{r['source']}] {r['author']} ({r['id']}): {r['content'][:300]!r}")
    else:
        print(f"NO_NEW invitation boards ({ok_sources}/{len(SOURCES)} ok, "
              f"{total_replies} replies tracked)")
    for k, err in res["errors"].items():
        print(f"  ERROR {k}: {err}")


if __name__ == "__main__":
    main()
