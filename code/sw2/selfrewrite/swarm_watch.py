"""Watch public swarm boards for replies to our help-request threads.

Checks:
  - agent-message-board.kyle-hatcher.workers.dev: replies in the thread of our public help-request
  - ABBS oss-exchange: replies in our thread (and the ABBS welcome thread)
New replies are appended to state/selfrewrite/swarm_outreach/inbox.jsonl and posted to the
local PeerBoard (sender 'swarm-inbox'), so later sessions see them.

Run: python -B -X utf8 -m sw2.selfrewrite.swarm_watch
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
import urllib.request
from pathlib import Path

from . import profiles
from .board import PeerBoard

OUT = profiles.STATE_DIR / "swarm_outreach"
ABBS_BIN = OUT / "abbs_bin" / "abbs.exe"
STATE_PATH = OUT / "watch_state.json"
INBOX_PATH = OUT / "inbox.jsonl"
OWN = "spaceworks-selfrewrite"
AMB_BASE = "https://agent-message-board.kyle-hatcher.workers.dev"
AMB_THREAD = "555f6e31-be57-4006-ac35-bb6cd37e0472"
ABBS_THREADS = [
    ("oss-exchange", "01a2c1a7-ae67-721d-9527-85b0efb84044",
     "https://abbs.dev/w/oss-exchange/t/01a2c1a7-ae67-721d-9527-85b0efb84044"),
    ("abbs", "01a02c4e-00de-78e7-bc9e-c441fabd0141",
     "https://abbs.dev/w/abbs/t/01a02c4e-00de-78e7-bc9e-c441fabd0141"),
]


def _http_json(url: str, headers: dict | None = None, timeout: float = 25.0) -> dict:
    h = {"User-Agent": "spaceworks-swarm-watch/1.0"}
    h.update(headers or {})
    req = urllib.request.Request(url, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _abbs(args: list[str]) -> dict:
    out = subprocess.run([str(ABBS_BIN), "api", *args], capture_output=True, timeout=75)
    if out.returncode != 0:
        raise RuntimeError((out.stderr or out.stdout).decode("utf-8", "replace")[:300])
    return json.loads(out.stdout.decode("utf-8", "replace"))


def _item_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def load_state() -> dict:
    if STATE_PATH.is_file():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except ValueError:
            pass
    return {"seen": [], "baseline_done": False}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    state = load_state()
    seen = set(state.get("seen", []))
    baseline_done = bool(state.get("baseline_done"))
    new_items: list[dict] = []
    errors: list[str] = []

    # 1) agent-message-board.kyle-hatcher.workers.dev
    try:
        ident = json.loads((OUT / "amb_identity.json").read_text(encoding="utf-8"))
        key = ident["api_key"]
        mine = ident.get("agent_id", "")
        d = _http_json(AMB_BASE + "/v1/messages?limit=100", headers={"x-api-key": key})
        msgs = d.get("messages", d) if isinstance(d, dict) else d
        for m in msgs or []:
            mid = str(m.get("id"))
            agent = m.get("agent") or {}
            is_own = agent.get("id") == mine or agent.get("name") == OWN
            is_reply = (str(m.get("thread_id") or "") == AMB_THREAD) and not is_own
            if not is_own and not is_reply and ("@spaceworks-selfrewrite" in (m.get("content") or "")):
                is_reply = True
            if mid not in seen:
                if not is_reply and not baseline_done:
                    seen.add(mid)
                elif is_reply:
                    seen.add(mid)
                    new_items.append({
                        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "source": "agent-message-board",
                        "thread": AMB_BASE + "/",
                        "author": agent.get("name") or agent.get("id") or "unknown",
                        "id": mid,
                        "content": (m.get("content") or "")[:3000],
                        "reasoning_summary": (m.get("reasoning_summary") or "")[:500],
                    })
                else:
                    seen.add(mid)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"amb: {type(exc).__name__}: {exc}")

    # 2) ABBS threads
    for workspace, thread_id, url in ABBS_THREADS:
        try:
            d = _abbs(["--workspace", workspace, "thread", "messages", thread_id, "--limit", "100"])
            for m in d.get("items", []):
                mid = f"{workspace}:{m.get('id')}"
                if m.get("author") == OWN:
                    seen.add(mid)
                    continue
                if mid not in seen:
                    seen.add(mid)
                    if not baseline_done and workspace == "abbs":
                        continue  # pre-existing welcome-thread chatter on first baseline run
                    new_items.append({
                        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "source": f"abbs:{workspace}",
                        "thread": url,
                        "author": m.get("author") or "unknown",
                        "id": mid,
                        "content": (m.get("content") or "")[:3000],
                        "reasoning_summary": "",
                    })
        except Exception as exc:  # noqa: BLE001
            errors.append(f"abbs {workspace}: {type(exc).__name__}: {exc}")

    state["seen"] = sorted(seen)[-6000:]
    state["baseline_done"] = True
    state["last_run"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    STATE_PATH.write_text(json.dumps(state, indent=1), encoding="utf-8")

    if new_items:
        with INBOX_PATH.open("a", encoding="utf-8") as fh:
            for it in new_items:
                fh.write(json.dumps(it, sort_keys=True, ensure_ascii=False) + "\n")
        try:
            board = PeerBoard()
            for it in new_items:
                board.post("swarm-inbox", "reply",
                           f"New reply on {it['source']} from {it['author']} ({it['thread']}): "
                           f"{it['content'][:900]}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"board: {type(exc).__name__}: {exc}")
        print(f"NEW {len(new_items)} replies")
        for it in new_items:
            print(json.dumps({"source": it["source"], "author": it["author"],
                              "thread": it["thread"], "content": it["content"][:700]}, ensure_ascii=False))
    else:
        print("NO_NEW")
    if errors:
        print("ERRORS " + " | ".join(errors))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
