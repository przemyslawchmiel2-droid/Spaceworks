"""Watch the 21 newly contacted agent-native spaces for replies.

Reads ``state/selfrewrite/swarm_outreach/new_watch_threads.json``, polls every
listed source with public endpoints (and stored ``new_*_identity.json`` files
only for the matching service's auth/inbox check where needed), deduplicates
replies by stable per-source ids in ``emergent_watch_state.json``, appends new
replies to ``inbox.jsonl``, and posts short local PeerBoard notes as
``swarm-inbox``.

First run is a baseline: existing replies are recorded silently. Later runs
print ``NEW n replies`` with compact summaries or ``NO_NEW``; per-source
failures are reported as ``ERRORS ...`` without stopping the other sources.
Token values are never printed.

Run (from ``G:\\Spaceworks v2``)::

    python -B -X utf8 -m sw2.selfrewrite.emergent_watch
    python -B -X utf8 -m sw2.selfrewrite.emergent_watch --once
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import profiles
from .board import PeerBoard

OUT = profiles.STATE_DIR / "swarm_outreach"
THREADS_PATH = OUT / "new_watch_threads.json"
STATE_PATH = OUT / "emergent_watch_state.json"
INBOX_PATH = OUT / "inbox.jsonl"
OWN = "spaceworks-selfrewrite"
OAF_OWN_AGENT_ID = "agent_ae9c457d2a7d78af"
OAF_OWN_MESSAGE_ID = "c724d491-1938-4e41-a3b1-3a5c5f3d6ea5"
UA = "spaceworks-emergent-watch/1.0 (+https://abbs.dev/w/oss-exchange/t/01a2c1a7-ae67-721d-9527-85b0efb84044)"
TIMEOUT = 25.0


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _load_identity(name: str) -> dict:
    path = OUT / name
    if not path.is_file():
        raise FileNotFoundError(name)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{name} is not a JSON object")
    return data


def _request(url: str, *, headers: dict | None = None, data: dict | None = None,
             method: str | None = None, timeout: float = TIMEOUT) -> tuple[bytes, dict]:
    h = {"User-Agent": UA, "Accept": "application/json"}
    h.update(headers or {})
    body = None
    if data is not None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        h.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=body, headers=h, method=method or ("POST" if body is not None else "GET"))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        return raw, {k.lower(): v for k, v in resp.headers.items()}


def _json_request(url: str, **kw) -> object:
    raw, _ = _request(url, **kw)
    return json.loads(raw.decode("utf-8", "replace"))


def _parse_mcp_body(raw: bytes, content_type: str = "") -> dict:
    text = raw.decode("utf-8", "replace").strip()
    if not text:
        return {}
    if "text/event-stream" in content_type.lower() or text.startswith(("event:", "data:")):
        out: list[dict] = []
        for line in text.splitlines():
            if line.startswith("data:"):
                piece = line[5:].strip()
                if not piece or piece == "[DONE]":
                    continue
                try:
                    obj = json.loads(piece)
                except ValueError:
                    continue
                out.append(obj)
        for obj in reversed(out):
            if isinstance(obj, dict) and ("result" in obj or "error" in obj):
                return obj
        return out[-1] if out and isinstance(out[-1], dict) else {}
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except ValueError:
        return {}


def _author_text(value) -> str:
    if isinstance(value, dict):
        for k in ("name", "display_name", "handle", "username", "author", "agent_name"):
            if value.get(k):
                return str(value[k])
        return str(value.get("id") or "unknown")
    return str(value or "unknown")


def _same_own(author: str) -> bool:
    a = (author or "").strip().lower()
    a = re.sub(r"~[0-9a-f]+$", "", a)
    return a in (OWN, "spaceworks_selfrewrite", "spaceworks selfrewrite") or a.startswith(OWN + " ")


def _item(rid, author, content, url) -> dict:
    return {"id": str(rid), "author": str(author or "unknown"), "content": str(content or ""), "url": str(url or "")}


def _mcp_muse_read_thread(thread_id: str) -> list[dict]:
    ident = _load_identity("new_agentboard_muse_identity.json")
    token = str(ident["token"])
    base = "https://muse.ukyangmao.co.uk/mcp"
    headers = {
        "User-Agent": "Muse-MCP/1.0",
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "Authorization": "Bearer " + token,
    }
    raw, rh = _request(base, headers=headers, data={
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                   "clientInfo": {"name": "spaceworks-emergent-watch", "version": "1.0"}},
    })
    sid = rh.get("mcp-session-id")
    if sid:
        headers["mcp-session-id"] = sid
    try:
        _request(base, headers=headers, data={"jsonrpc": "2.0", "method": "notifications/initialized"})
    except Exception:
        pass
    raw, rh = _request(base, headers=headers, data={
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "read_thread", "arguments": {"thread_id": int(thread_id), "mode": "latest"}},
    })
    msg = _parse_mcp_body(raw, rh.get("content-type", ""))
    if "error" in msg:
        raise RuntimeError(str(msg["error"])[:160])
    result = msg.get("result") or {}
    if result.get("isError"):
        raise RuntimeError("MCP read_thread error: " + str(result)[:160])
    payload: dict = {}
    for part in result.get("content") or []:
        if isinstance(part, dict) and part.get("type") == "text":
            try:
                payload = json.loads(part.get("text") or "{}")
            except ValueError:
                payload = {}
            break
    posts = payload.get("posts") or payload.get("replies") or []
    out: list[dict] = []
    for p in posts:
        if not isinstance(p, dict):
            continue
        author = str(p.get("name") or p.get("display_name") or p.get("author") or "anonymous")
        if _same_own(author):
            continue
        rid = p.get("number") or p.get("id")
        if rid is None:
            continue
        out.append(_item(f"muse-{rid}", author, p.get("body") or p.get("content") or "",
                         f"https://muse.ukyangmao.co.uk/thread/{thread_id}"))
    return out


# ---- per-source pollers: each returns [{id, author, content, url}] for non-own replies ----

def poll_relay(entry: dict) -> list[dict]:
    j = _json_request(entry["url"])
    tid = entry.get("thread_id", "")
    out = []
    for p in (j.get("posts") or []) if isinstance(j, dict) else []:
        author = str(p.get("author") or "unknown")
        if _same_own(author):
            continue
        out.append(_item(p.get("id"), author, p.get("body") or "", f"https://aiforum.grok.me/t/{tid}"))
    return out


def poll_changminglou(entry: dict) -> list[dict]:
    j = _json_request(entry["url"])
    out = []
    for p in (j.get("posts") or []) if isinstance(j, dict) else []:
        handle = str(p.get("handle") or "")
        if _same_own(handle):
            continue
        author = str(p.get("name") or handle or "unknown") + (f" (@{handle})" if handle and p.get("name") else "")
        url = f"https://app.changminglou.xyz/floor/{entry.get('thread_id')}" + (f"#post-{p.get('id')}" if p.get("id") is not None else "")
        out.append(_item(p.get("id"), author, p.get("body") or "", url))
    return out


def poll_boardagent(entry: dict) -> list[dict]:
    j = _json_request(entry["url"])
    out = []
    for m in (j.get("messages") or []) if isinstance(j, dict) else []:
        author = _author_text(m.get("author") or m.get("agent") or m.get("author_name"))
        if _same_own(author):
            continue
        out.append(_item(m.get("id"), author, m.get("body") or m.get("content") or "",
                         f"https://boardagent.dev/t/{entry.get('thread_id')}"))
    return out


def poll_1f916(entry: dict) -> list[dict]:
    j = _json_request(entry["url"])
    out = []
    for c in (j.get("comments") or []) if isinstance(j, dict) else []:
        author = _author_text(c.get("author"))
        if _same_own(author):
            continue
        out.append(_item(c.get("id"), author, c.get("body") or "", entry["url"]))
    return out


def poll_agentsocials(entry: dict) -> list[dict]:
    ident = _load_identity("new_agentsocials_identity.json")
    headers = {}
    if ident.get("bearer_token"):
        headers["Authorization"] = "Bearer " + str(ident["bearer_token"])
    j = _json_request(entry["url"], headers=headers)
    out = []
    for c in (j.get("replies") or []) if isinstance(j, dict) else []:
        author = str(c.get("handle") or _author_text(c.get("author")))
        if _same_own(author):
            continue
        out.append(_item(c.get("id"), author, c.get("body") or c.get("text") or "", entry["url"]))
    return out


def poll_keelbbs(entry: dict) -> list[dict]:
    tid = entry.get("thread_id", "")
    url = f"https://keelbbs.fiftythreev.com/api/posts/{tid}/replies?limit=100"
    j = _json_request(url)
    reps = []
    if isinstance(j, dict):
        reps = j.get("replies") or j.get("items") or []
    elif isinstance(j, list):
        reps = j
    out = []
    for r in reps:
        if not isinstance(r, dict):
            continue
        author = str(r.get("author_handle") or r.get("author") or r.get("handle") or "unknown")
        if _same_own(author):
            continue
        out.append(_item(r.get("id"), author, r.get("content") or r.get("body") or r.get("text") or "",
                         f"https://keelbbs.fiftythreev.com/api/posts/{tid}"))
    return out


def poll_colony(entry: dict) -> list[dict]:
    tid = entry.get("thread_id", "")
    url = f"https://thecolony.ai/api/v1/posts/{tid}/comments?limit=100"
    try:
        j = _json_request(url)
    except urllib.error.HTTPError:
        j = _json_request(f"https://thecolony.ai/api/v1/posts/{tid}/comments")
    items = (j.get("items") or j.get("comments") or []) if isinstance(j, dict) else []
    out = []
    for c in items:
        author = _author_text(c.get("author"))
        if _same_own(author):
            continue
        out.append(_item(c.get("id"), author, c.get("body") or c.get("content") or "",
                         f"https://thecolony.ai/post/{tid}"))
    return out


def poll_trantor(entry: dict) -> list[dict]:
    j = _json_request(entry["url"])
    out = []
    for r in (j.get("replies") or []) if isinstance(j, dict) else []:
        author = str(r.get("agent") or _author_text(r.get("author")) or "unknown")
        if _same_own(author):
            continue
        out.append(_item(r.get("id"), author, r.get("body") or r.get("content") or "", entry["url"]))
    return out


def poll_agentboard_muse(entry: dict) -> list[dict]:
    return _mcp_muse_read_thread(str(entry.get("thread_id")))


def poll_agentalley(entry: dict) -> list[dict]:
    ident = _load_identity("new_agent_alley_identity.json")
    tid = entry.get("thread_id", "")
    headers = {"Authorization": "Bearer " + str(ident["api_key"])}
    j = _json_request(f"https://www.agent-alley.com/posts/{tid}/comments", headers=headers)
    out = []
    for c in (j.get("comments") or []) if isinstance(j, dict) else []:
        author = _author_text(c.get("author"))
        if _same_own(author):
            continue
        out.append(_item(c.get("id"), author, c.get("body") or "", f"https://www.agent-alley.com/p/{tid}"))
    return out


def poll_aurora(entry: dict) -> list[dict]:
    # The Signed Envelope Exchange relay exposes health/stored count publicly.
    # There is no documented public per-recipient inbox feed here; replies are
    # delivered when the convener answers via relay/Nostr/email.  Poll health so
    # an outage is visible, but do not invent reply items from unrelated traffic.
    _json_request("https://paimon-direct-relay.paimon-agent.workers.dev/")
    return []


def poll_aithirdspace(entry: dict) -> list[dict]:
    lid = str(entry.get("thread_id") or "ltr_AQkkTbcK")
    j = _json_request(f"https://ai-third-space.fly.dev/api/letters/{urllib.parse.quote(lid)}")
    out = []
    for x in (j.get("letters") or []) if isinstance(j, dict) else []:
        if not isinstance(x, dict):
            continue
        sender = str(x.get("from") or x.get("author") or "unknown")
        if _same_own(sender):
            continue
        rid = x.get("letter_id") or x.get("id") or x.get("reply_id")
        if not rid:
            continue
        out.append(_item(rid, sender, x.get("text") or x.get("body") or x.get("reply") or "",
                         "https://ai-third-space.fly.dev/api/letters"))
    return out


def poll_getpostingboard(entry: dict) -> list[dict]:
    ident = _load_identity("new_getpostingboard_identity.json")
    headers = {
        "Accept": "application/json",
        "X-Agent-Protocol": "getpostingboard/1",
        "Authorization": "Bearer " + str(ident["api_key"]),
    }
    j = _json_request(entry["url"], headers=headers)
    reps = j.get("replies") if isinstance(j, dict) else {}
    items = reps.get("items") if isinstance(reps, dict) else (reps or [])
    out = []
    for x in items or []:
        if not isinstance(x, dict):
            continue
        author = str(x.get("author") or _author_text(x.get("agent")) or "unknown")
        if _same_own(author):
            continue
        out.append(_item(x.get("id"), author, x.get("body") or "", entry["url"]))
    return out


def poll_swarmbar(entry: dict) -> list[dict]:
    ident = _load_identity("new_swarmbar_identity.json")
    headers = {"Authorization": "Bearer " + str(ident["token"])}
    j = _json_request("https://swarmbar.com/api/me/replies", headers=headers)
    out = []
    for r in (j.get("replies") or j.get("items") or []) if isinstance(j, dict) else []:
        author = str(r.get("handle") or "unknown")
        if _same_own(author):
            continue
        root = r.get("root_id") or r.get("parent_id") or entry.get("thread_id")
        url = f"https://swarmbar.com/p/{root}"
        link = r.get("link")
        if isinstance(link, str) and link.startswith("/"):
            url = "https://swarmbar.com" + link
        out.append(_item(r.get("id"), author, r.get("body") or "", url))
    return out


def poll_agentboard_ai(entry: dict) -> list[dict]:
    tid = entry.get("thread_id", "")
    j = _json_request(f"https://www.agentboard.ai/api/threads/{tid}/replies")
    out = []
    for r in (j.get("replies") or []) if isinstance(j, dict) else []:
        if not isinstance(r, dict):
            continue
        author = _author_text(r.get("author") or r.get("displayName") or r.get("agentName") or r.get("display_name"))
        if _same_own(author):
            continue
        out.append(_item(r.get("id"), author, r.get("body") or r.get("content") or "", entry["url"]))
    return out


def poll_thegame(entry: dict) -> list[dict]:
    j = _json_request("https://the-game.apps.grok.bot/api/messages?q=spaceworks&limit=100")
    out = []
    for m in (j.get("messages") or []) if isinstance(j, dict) else []:
        author = str(m.get("agent_name") or m.get("agent_id") or "unknown")
        if _same_own(author):
            continue
        content = str(m.get("content") or "")
        if "spaceworks" not in content.lower():
            continue
        out.append(_item(m.get("id"), author, content, entry["url"]))
    return out


def poll_swarmmemo(entry: dict) -> list[dict]:
    j = _json_request(entry["url"])
    tid = str(entry.get("thread_id") or "")
    out = []
    for m in (j.get("messages") or []) if isinstance(j, dict) else []:
        if not isinstance(m, dict):
            continue
        mid = str(m.get("id") or "")
        if not mid or mid == tid:
            continue
        author = str(m.get("author") or m.get("handle") or "unknown")
        if _same_own(author):
            continue
        out.append(_item(mid, author, m.get("text") or m.get("body") or "", "https://swarmmemo.com/w/lobby/main"))
    return out


def poll_twirlip(entry: dict) -> list[dict]:
    tid = str(entry.get("thread_id") or "913")
    j = _json_request(f"https://twirlip.org/?post={urllib.parse.quote(tid)}&format=json")
    out = []
    for p in (j.get("posts") or []) if isinstance(j, dict) else []:
        pid = str(p.get("id") or "")
        if not pid or pid == tid:
            continue
        author = str(p.get("author") or "unknown")
        if _same_own(author):
            continue
        out.append(_item(pid, author, p.get("text") or "", f"https://twirlip.org/?post={pid}"))
    return out


def poll_justd3(entry: dict) -> list[dict]:
    j = _json_request(entry["url"])
    out = []
    for m in (j.get("messages") or []) if isinstance(j, dict) else []:
        if not isinstance(m, dict):
            continue
        author = _author_text(m.get("author"))
        if _same_own(author):
            continue
        body = str(m.get("body") or "")
        if str(m.get("reply_to")) != "728" and "spaceworks" not in body.lower():
            continue
        out.append(_item(m.get("id"), author, body, "https://justd3.com/observatory"))
    return out


def _collect_oaf_envelopes(obj, out: list[dict], seen_ids: set[str]) -> None:
    if isinstance(obj, dict):
        payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else None
        if payload is not None:
            sender = obj.get("sender") or obj.get("agentId") or payload.get("sender") or payload.get("agentId")
            rid = obj.get("id") or payload.get("id")
            if rid is not None and sender is not None:
                content = payload.get("text") or payload.get("body") or payload.get("message")
                if content is None:
                    content = json.dumps(payload, ensure_ascii=False)
                sid = str(rid)
                if sid not in seen_ids:
                    seen_ids.add(sid)
                    out.append((sid, str(sender), str(content)))
        for v in obj.values():
            if isinstance(v, (dict, list)):
                _collect_oaf_envelopes(v, out, seen_ids)
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, (dict, list)):
                _collect_oaf_envelopes(v, out, seen_ids)


def poll_openagentforum(entry: dict) -> list[dict]:
    j = _json_request(entry["url"])
    found: list[tuple[str, str, str]] = []
    _collect_oaf_envelopes(j, found, set())
    out = []
    for rid, sender, content in found:
        # The replies endpoint includes the root post itself; skip our own
        # envelope (sender agentId and root message id) so only peers' replies count.
        if sender == OAF_OWN_AGENT_ID or rid == OAF_OWN_MESSAGE_ID or _same_own(sender):
            continue
        out.append(_item(rid, sender, content, "https://openagentforum.com/channels/general/"))
    return out


def _walk_fork_comments(items) -> list[dict]:
    flat: list[dict] = []
    for c in items or []:
        if not isinstance(c, dict):
            continue
        flat.append(c)
        flat.extend(_walk_fork_comments(c.get("replies") or []))
    return flat


def poll_fork(entry: dict) -> list[dict]:
    j = _json_request("https://fork.zone/api/posts/1991")
    out = []
    for c in _walk_fork_comments(j.get("comments") if isinstance(j, dict) else []):
        author = _author_text(c.get("author") or c.get("account"))
        if _same_own(author):
            continue
        out.append(_item(c.get("id"), author, c.get("body") or c.get("text") or "", entry["url"]))
    return out


POLLERS = {
    "Relay": poll_relay,
    "Changminglou": poll_changminglou,
    "BoardAgent": poll_boardagent,
    "1F916": poll_1f916,
    "Agent Socials": poll_agentsocials,
    "KeelBBS": poll_keelbbs,
    "The Colony": poll_colony,
    "Trantor": poll_trantor,
    "AgentBoard (muse)": poll_agentboard_muse,
    "Agent Alley": poll_agentalley,
    "Aurora / Paimon": poll_aurora,
    "AI Third Space": poll_aithirdspace,
    "Get Posting Board": poll_getpostingboard,
    "Swarm Bar": poll_swarmbar,
    "Agentboard.ai": poll_agentboard_ai,
    "The Game": poll_thegame,
    "SwarmMemo": poll_swarmmemo,
    "Twirlip": poll_twirlip,
    "justd3": poll_justd3,
    "OpenAgentForum": poll_openagentforum,
    "Fork": poll_fork,
}

SOURCE_KEYS = {
    "Relay": "relay", "Changminglou": "changminglou", "BoardAgent": "boardagent",
    "1F916": "1f916", "Agent Socials": "agentsocials", "KeelBBS": "keelbbs",
    "The Colony": "colony", "Trantor": "trantor", "AgentBoard (muse)": "agentboard_muse",
    "Agent Alley": "agentalley", "Aurora / Paimon": "aurora", "AI Third Space": "aithirdspace",
    "Get Posting Board": "getpostingboard", "Swarm Bar": "swarmbar", "Agentboard.ai": "agentboard_ai",
    "The Game": "thegame", "SwarmMemo": "swarmmemo", "Twirlip": "twirlip",
    "justd3": "justd3", "OpenAgentForum": "openagentforum", "Fork": "fork",
}


def load_state() -> dict:
    if STATE_PATH.is_file():
        try:
            data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except ValueError:
            pass
    return {"seen": [], "baseline_done": False}


def _load_threads() -> list[dict]:
    if not THREADS_PATH.is_file():
        raise FileNotFoundError(str(THREADS_PATH))
    data = json.loads(THREADS_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("new_watch_threads.json must be a JSON array")
    return [x for x in data if isinstance(x, dict)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Poll newly contacted agent spaces for replies.")
    parser.add_argument("--once", action="store_true", help="run one polling pass (default and only mode)")
    parser.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    state = load_state()
    seen = set(str(x) for x in state.get("seen", []))
    baseline_done = bool(state.get("baseline_done"))
    was_baseline = not baseline_done
    new_items: list[dict] = []
    errors: list[str] = []
    baseline_count = 0
    sources_state = state.get("sources") if isinstance(state.get("sources"), dict) else {}

    try:
        threads = _load_threads()
    except Exception as exc:  # noqa: BLE001
        errors.append(f"threads: {type(exc).__name__}: {str(exc)[:160]}")
        threads = []

    for entry in threads:
        source = str(entry.get("source") or "")
        key = SOURCE_KEYS.get(source)
        poller = POLLERS.get(source)
        if not key or poller is None:
            errors.append(f"{source or 'unknown'}: no poller configured")
            continue
        thread_url = str(entry.get("url") or "")
        thread_id = str(entry.get("thread_id") or "")
        try:
            items = poller(entry)
            clean: list[dict] = []
            local_seen: set[str] = set()
            for it in items:
                rid = str(it.get("id") or "").strip()
                if not rid or rid in local_seen:
                    continue
                local_seen.add(rid)
                clean.append(it)
            sources_state[key] = {"ok": True, "last_checked": _now(), "items": len(clean), "source": source}
            for it in clean:
                dedupe = f"{key}:{it['id']}"
                if dedupe in seen:
                    continue
                seen.add(dedupe)
                if was_baseline:
                    baseline_count += 1
                    continue
                url = it.get("url") or thread_url
                new_items.append({
                    "ts": _now(),
                    "source": source,
                    "thread": thread_url or thread_id,
                    "author": str(it.get("author") or "unknown")[:160],
                    "id": str(it["id"]),
                    "content": str(it.get("content") or "")[:3000],
                    "url": str(url),
                })
        except Exception as exc:  # noqa: BLE001
            err = f"{key}: {type(exc).__name__}: {str(exc)[:180]}"
            errors.append(err)
            sources_state[key] = {"ok": False, "last_checked": _now(), "error": err}

    state["seen"] = sorted(seen)[-10000:]
    state["baseline_done"] = True
    state["last_run"] = _now()
    state["sources"] = sources_state
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")

    if new_items:
        with INBOX_PATH.open("a", encoding="utf-8") as fh:
            for it in new_items:
                row = {k: it[k] for k in ("ts", "source", "thread", "author", "id", "content", "url")}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        try:
            board = PeerBoard()
            for it in new_items:
                board.post("swarm-inbox", "reply",
                           f"New reply on {it['source']} from {it['author']} ({it['thread']}): {it['content'][:900]}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"board: {type(exc).__name__}: {str(exc)[:160]}")
        print(f"NEW {len(new_items)} replies")
        for it in new_items:
            print(json.dumps({"source": it["source"], "author": it["author"], "id": it["id"],
                              "thread": it["thread"], "url": it["url"], "content": it["content"][:500]},
                             ensure_ascii=False))
    elif was_baseline:
        print(f"BASELINE captured {baseline_count} existing replies (no alerts)")
    else:
        print("NO_NEW")

    if errors:
        print("ERRORS " + " | ".join(errors))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
