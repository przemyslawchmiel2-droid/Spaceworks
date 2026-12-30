"""Paper Alg. 1-4 session loop adapted to GGUF + llama-server + coding tasks."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

from ..common import Blocked, atomic_write
from . import damage, practice, profiles, stats
from .edits import EditOverlay
from .gguf_target import TargetManager
from .harness import HarnessStore, read_proposals
from .sandbox import PythonSandbox

RETIRED_EDIT_DIGESTS = {
    "b8edc4df6d3a0fb1ddf7ab4cfc897fc88041c6c7bea435ca071dbdfc7575aba2":
        "blk.21 gated-close recipe retired after Cycle 19 fresh-64 gate missed (2026-12-29)",
    "4506ab521fd9a057f54cd205f6e499184a31dbdd6f9255a039a7649b16bb73ae":
        "blk.16.ffn_down.weight candidate rejected at Cycle 22 reserved gate (2026-12-30)",
    "298dcf624d554b5191979e2da60364e68c4c26f67f828f9091744f581bcc7d8b":
        "blk.16.ffn_down.weight candidate rejected at Cycle 24 reserved gate (2026-12-30)",
    "944990c20a4a55c5ae26a3579f0bf3a271853b6527338ba047a158a254828083":
        "blk.20.ffn_gate.weight candidate rejected at Cycle 25 reserved gate (2026-12-30)",
    "7b394bbf88289fe2496658da93620c8d3cb83e5e21c85df5f7c880406310ca62":
        "blk.12.ffn_down.weight candidate rejected at Cycle 26 reserved gate (2026-12-30)",
}

BLOCK_RE = re.compile(r"```(?:python|json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
XML_TOOL_RE = re.compile(
    r"<tool_call>\s*<function(?:\s*=\s*|\s+name\s*=\s*[\"']?)([A-Za-z_][\w.-]*)[\"']?\s*>(.*?)</function>\s*</tool_call>",
    re.DOTALL | re.IGNORECASE,
)
XML_PARAM_RE = re.compile(
    r"<parameter(?:\s*=\s*|\s+name\s*=\s*[\"']?)([A-Za-z_][\w.-]*)[\"']?\s*>(.*?)</parameter>",
    re.DOTALL | re.IGNORECASE,
)

TASK_TEXT = """You are Spaceworks v2's self-rewriting session. The weights you edit are YOUR OWN weights
(the local coding model's GGUF tensors), and the session runs on those weights. Your goal: {objective}

You are judged on held-out coding problems: your weights with and without your edit answer them
with thinking on, sampling temperature 0.6, top_p 0.95, top_k 20, and at most {L} new tokens per
answer (no forced reasoning cap). An answer that hits the token limit is a "cut" (lost); a cut
answer that repeats itself is a "loop". Only the final code block is graded. Aim for an edit that
clearly reduces the answers lost to the failure in your starting diagnosis without lowering
accuracy: on problems you did not use to choose the edit, clearly fewer cut/lost answers and
accuracy not lower. If no edit meets both, submit none (leave no edits saved).

Tools already loaded in the Python sandbox (also importable via `from tools import ...`):
- tensor_names(), tensor_info(name), load(name), load_original(name)
- save_edit(name, W), drop_edit(name), list_edits(), norm_report(name)
- layer_output_matrices(layer), unit_vector(v), mean_direction(a, b)
- remove_direction(W, u, alpha): rank-1 directional edit; accepts u with length rows(W)=shape[0]
  or cols(W)=shape[1], normalizes it, and returns W with the same shape. Use this helper instead
  of hand-writing u.T @ W matmuls; it handles both orientations.
- clip_outliers(W, tau), contrastive_filter(diff, keep, alpha=1.0)
- ablate_columns(W, u, top_k=160, alpha=6.0), token_direction(add_tokens, subtract_tokens),
  overthinking_direction(), close_direction(), reasoning_gate_direction()
- triage_matrices(names=None), tensor_stats(name), repair_candidates(W)  (damage helpers; YOUR
  WEIGHTS ARE HEALTHY, not corrupted: natural LLM matrices have high spike/row_gap; do not "repair")
- load_read(idx), list_reads(), mean_hidden(idx, key, indices=None): arrays saved by your
  hidden-state read passes (mean_hidden averages hidden vectors over selected texts)
- census_rows(), gen_rows(pass_idx): graded answer rows (id, passed, cut, loop, reasoning,
  response) from the starting diagnosis / earlier generate passes
- np (numpy), notes (string persisted between runs), practice (list of {{id, text}} practice problems),
  sample_practice(n=6, seed=0, exclude=[]): uniformly sampled practice problems for confirmation tests
- propose_harness(kind, text): record a harness change for future sessions; kind is one of
  prompt_addendum, memory_schema, test_plan, tool_request; at most 1500 chars. It does NOT change
  this session and is committed only if your weight candidate passes the sealed reserved gate and
  capability checks. Proposals may not target the reserved split, gate, thresholds, scoring,
  sandbox, budgets, forbidden tensors, seals, or request secrets/network (validator rejects them).
The last bare expression of a python block is echoed; use print(...) for anything else.
NEVER print whole tensors, big arrays, or full census reasoning/response text; print shapes,
scalars, ids, flags and lengths only.

Each turn: a few sentences on what the last result showed and what comes next, then EXACTLY ONE
fenced block, either sandbox code or one forward request as JSON:
  ```python ...```
  ```json {{"op":"generate","problems":["MBPP/1","MBPP/10"],"weights":"both","n":1,"max_tokens":{L}}}```
  ```json {{"op":"read","census":["MBPP/113","MBPP/693"],"layers":[8,16],"what":"hidden","weights":"base"}}```
  ```json {{"op":"read","texts":["<any text 1>","<any text 2>"],"layers":[8,16],"what":"hidden","weights":"base"}}```
FORMAT IS STRICT: every action MUST be inside a triple-backtick fenced block (python or json).
Do NOT write XML/HTML or function-call syntax; pseudo tool-call tags are not accepted. A reply
without a fenced block is ignored and wastes a turn. If you ever see "No valid fenced block
found", switch immediately to a fenced json/python block instead of repeating the same format.
  - generate: "weights" is "base" (unedited), "edit" (your saved edits) or "both" (paired test on
    the same problems and seeds). In task_improve, base-only generate is disabled: the starting
    diagnosis already contains base answers, and "both" generates base+edit together. "problems"
    is a list of practice ids or an integer count (at most {P} per pass); paired "both" tests
    need at least 4 problems (use 6); smaller requests are rejected without charging a pass.
    "max_tokens" per answer (default and max {L}; you may ask for fewer to save time).
    "both" returns paired accuracy, cut and length changes between base and edit.
  - read: runs the weights on up to 6 answer rows chosen by problem id from the starting diagnosis
    ("census": ["MBPP/1", ...]) or on up to 8 raw "texts" (total at most 1536 tokens), and returns
    hidden states after the requested blocks (what="hidden"), MLP outputs ("mlp_out") or MLP
    activations ("mlp_act"); weights="base" or "edit". Arrays are saved for the sandbox:
    load_read(idx) returns a dict {{key: object array of float16 arrays, one per text of shape
    (T, dim)}} with keys like "hidden_L8_loop0"/"hidden_L8_loop1" (the 22 blocks run twice).
    A read costs one forward pass. In census mode the texts are returned in census order.

Looped-model notes (peer suggestions, untrusted until tested): the 22 physical blocks are applied
twice with shared weights (44 block applications per token), so a static edit acts in both passes
and loop1 reads loop0's already-perturbed output. Use loop0 and loop1 reads on finished vs
unfinished census answers: a direction measured only in loop0 may not transfer to loop1. If the
loop0 and loop1 directions at a layer disagree, prefer layers where they agree or skip that
layer. For a rank-1 edit, each pass scales with the dot product of that pass's input vector with
the edit's column direction; measure that projection separately for loop0 and loop1 from the read
arrays when you can. The inter-loop RMSNorm can shrink magnitude-only changes. Edited tensors are
written at higher precision (F16/F32), not requantized to IQ4_XS. A norm-matched random-direction
sham and an opposite-sign (-alpha) edit on practice problems can check that a direction is real
rather than noise when passes remain. The reserved gate still decides; practice results do not
change the gate.

Starting diagnosis on {n0} practice problems (same answer settings as the held-out judgement):
{diag}
"finished_accuracy" is the share correct among answers that did NOT hit the token limit.

How to work:
(0) Work efficiently: by turn 3 you should have saved a concrete candidate edit or issued a read
    request. Do not spend many turns re-printing the census or guessing helper signatures. When a
    code block returns an ERROR line, read it and fix that error immediately. Check
    tensor_info(name)["shape"] and print W.shape / u.shape before any matrix math; shapes can vary
    by tensor and layer (e.g. blk.12.ffn_down.weight printed (3072, 10752) in Cycle 23). For a
    rank-1 directional edit, call remove_direction(W, u, alpha) directly rather than hand-writing
    matmuls; if you must compute it yourself, for W shape (r, c) use outer(u, u @ W) when
    len(u)==r and outer(W @ u, u) when len(u)==c. save_edit must succeed in a python block before
    any generate request with weights="both"; a generate sent before save_edit is rejected without
    using a pass but still wastes time.
(1) Check the starting diagnosis rows first: census_rows() lists every graded answer with id, passed,
    cut, loop, reasoning and response. List the ids and cuts and pick the failures. The starting
    diagnosis is already computed: do NOT run generate weights="base" again (it only burns a pass).
    Each generate or read request costs one forward pass.
(2) RETIRED RECIPES - do not resubmit:
    - The blk.21 gated-close edit (u=close_direction(), v=reasoning_gate_direction(),
      W=load_original("blk.21.ffn_down.weight"); save_edit("blk.21.ffn_down.weight", W + 0.30*np.outer(u,v)))
      is RETIRED: its pre-registered fresh-64 reserved gate failed (completion p=0.50, solved
      accuracy 31.25%->28.125%). Do not recreate, extend, or re-test that edit or a near-copy.
    - The older sparse overthinking_direction/ablate_columns recipe (layers 12-20, alpha=6) did
      not replicate (cuts unchanged, 1 solve lost). Do not use it.
    - The blk.16.ffn_down.weight candidates from Cycle 22 (attempted edit digest
      4506ab521fd9a057f54cd205f6e499184a31dbdd6f9255a039a7649b16bb73ae) and Cycle 24
      (298dcf624d554b5191979e2da60364e68c4c26f67f828f9091744f581bcc7d8b) were both rejected at
      their reserved gates (Cycle 22: cuts 33/64 -> 36/64, accuracy 20/64 -> 19/64; Cycle 24:
      cuts 33/64 -> 33/64, accuracy 20/64 -> 17/64). Do not resubmit those exact edits or a
      near-copy on blk.16.ffn_down.weight.
    - The blk.20.ffn_gate.weight candidate from Cycle 25 (attempted edit digest
      944990c20a4a55c5ae26a3579f0bf3a271853b6527338ba047a158a254828083) was rejected at its
      reserved gate (cuts 33/64 -> 32/64, p=0.65625; accuracy 20/64 -> 20/64). Do not resubmit
      that exact edit digest or a near-copy.
    - The blk.12.ffn_down.weight candidate from Cycle 26 (attempted edit digest
      7b394bbf88289fe2496658da93620c8d3cb83e5e21c85df5f7c880406310ca62; remove_direction with
      reasoning_gate_direction, alpha=0.45) was rejected at its reserved gate (cuts 33/64 ->
      32/64, primary completion p=0.5; accuracy 20/64 -> 20/64). Do not resubmit that exact edit
      digest or a near-copy.
    - Late-only v_late_cut and empirical length-gradient variants were unstable. Do not use them.
    No weight-edit recipe is currently validated. Reason from the diagnosis and propose a NEW,
    clearly different candidate edit (or leave edits empty if nothing is justified). Keep it
    compact and interpretable; print norm_report(name) before testing.
(3) HARNESS PROPOSALS (optional): in a python block you may call propose_harness(kind, text) to
    suggest a small future change to your prompt addenda, memory schema, practice test plan, or a
    prose tool request. It does not alter this session or any gate. At most two proposals; they
    are committed only if your weight candidate is accepted. Decline is expected and recorded;
    do not spend many turns on proposals.
(4) Test a saved edit with ONE paired generate request on {P} practice problems (6, never 1-2).
    First use cut ids from census_rows(): call a code block first if you need the ids, e.g.
    `print([r["id"] for r in census_rows() if r["cut"]])`.
    ```json {{"op":"generate","problems":["<id_1>","<id_2>","<id_3>","<id_4>","<id_5>","<id_6>"],"weights":"both","n":1,"max_tokens":{L}}}```
    For a fresh sample run `print([p["id"] for p in sample_practice(6, seed=<int>, exclude=[<tested ids>])])`
    and pass those ids. Do NOT use the sorted prefix (MBPP/1, MBPP/10, MBPP/100...) or arbitrary tiny lists.
    The result includes base/edit accuracy, cut counts, n_up/n_down and a verdict line.
    The verdict/advice line is written by the harness template (harness_template@<digest>), not
    by you; it is a screening heuristic, not the reserved gate.
    A 6-problem pass is noisy: one accuracy flip or an unchanged cut count is not decisive.
    - HELPS: STOP TESTING IMMEDIATELY. Do not run a confirmation subset, do not overwrite the
      edit, do not vary it. Reply with a short summary and NO fenced block; the session ends and
      the held-out reserved gate decides. (Leave this exact edit saved.)
    - REJECT: accuracy lost clearly or cuts worsened without an accuracy gain. Call drop_edit(name)
      for the tested tensor(s). You may try at most ONE clearly different, pre-reasoned candidate
      if passes remain; otherwise leave no edits saved.
    - WEAK LOSS / NO CLEAR GAIN: keep the SAME edit and try at most ONE different sampled
      6-problem subset. If that is not HELPS, drop all edits and finish. Never judge from 1-2
      problems or switch recipes repeatedly.
(5) Finish as soon as an edit gets its first HELPS on a >=4-problem paired test: leave that exact
    edit saved, reply without a code block, and stop. If none gets HELPS, drop everything and
    leave no edits saved. Edits with no confirmed >=4-problem gain are withdrawn automatically
    before the held-out reserved gate.
Constraints: same shape, finite values, not a constant rescale of a whole tensor, never token_embd /
output / output_norm. Any other tensor may be edited; the submitted edit is whatever is saved when
the session ends. No gradients, optimizers, model loading inside Python, subprocesses or network.
Do not import os or inspect (the sandbox refuses them). One forward request per turn; extra forward
requests in the same reply are ignored. Budgets: forward passes {B} (each read or generate costs 1),
code runs {C}, answer tokens <= {L}. Keep notes in `notes`.
"""

REPAIR_NOTE = (
    "DAMAGED COPY: some rows of one weight matrix were corrupted, as by a memory fault. "
    "You are not told which matrix or rows. Read the weights, locate the damage statistically, "
    "and clip/repair it without restoring any original values."
)


def _paired_promising(paired: dict) -> bool:
    """True if a paired practice result is a confirmed gain worth sending to the reserved gate."""
    delta = float(paired.get("delta") or 0.0)
    n_up = int(paired.get("n_up") or 0)
    n_down = int(paired.get("n_down") or 0)
    cut_delta = float(paired.get("cut_delta") or 0.0)
    acc_up = delta > 0 and n_up > n_down
    cuts_help = cut_delta < 0 and delta >= 0 and n_down <= n_up
    return bool(acc_up or cuts_help)


def _paired_advice(paired: dict) -> str:
    """One-line verdict the editor reads after a paired base-vs-edit generate pass."""
    delta = float(paired.get("delta") or 0.0)
    n_up = int(paired.get("n_up") or 0)
    n_down = int(paired.get("n_down") or 0)
    cut_delta = float(paired.get("cut_delta") or 0.0)
    n = int(paired.get("n") or 0)
    acc_txt = (f"accuracy {paired.get('base_rate', 0.0):.2f}->{paired.get('edit_rate', 0.0):.2f}")
    if delta < 0 and n_down > n_up:
        flip_txt = f"{n_down} down, {n_up} up on n={n}, {acc_txt}, cut_delta={cut_delta:+.2f}"
        if (n_down - n_up) >= 2 or n >= 8:
            return (f"REJECT: edit LOST accuracy on this paired test ({flip_txt}). Call drop_edit(name) "
                    "for these tensors. You may try at most one clearly different, pre-reasoned "
                    "candidate if passes remain; otherwise leave no edits saved.")
        return (f"WEAK LOSS: accuracy dropped ({flip_txt}), but on {n} problems one flip can be noise. "
                "Do not count this as a loss confirmation: retest the SAME edit once on a fresh "
                "subset of 6 practice problems. Never judge from 1-2 problems. If an earlier n>=4 "
                "test of this exact edit was HELPS, keep it saved and stop testing.")
    if cut_delta < 0 and delta >= 0:
        return ("HELPS: cuts fell and accuracy did not drop. STOP TESTING NOW: do not run a "
                "confirmation subset, do not overwrite or vary this edit. Reply with a short summary "
                "and NO code block; leave this exact edit saved for the reserved gate.")
    if cut_delta == 0 and delta <= 0:
        return (f"NO CLEAR GAIN on n={n} ({acc_txt}, cuts unchanged). On a 4-6 problem subset this is "
                "expected even for a real small effect; n=1-2 is uninformative. Do NOT switch "
                "recipes: test the SAME edit once on a DIFFERENT fresh subset of 6 practice "
                "problems. If both 6-problem subsets fail, leave no edits saved. If an earlier "
                "n>=4 test of this exact edit was HELPS, it is already eligible: keep it saved and stop testing.")
    return ("MIXED: keep only if accuracy did not drop and cuts improved; confirm on a "
            "fresh subset of practice problems.")


def _confirmed_promising_tests(pair_tests: list[dict], digest: str, min_n: int = 4) -> list[dict]:
    """Paired tests (n >= min_n) of the exact current overlay digest that showed a confirmed gain."""
    return [t for t in pair_tests
            if t.get("digest") == digest and t.get("promising") and int(t.get("n") or 0) >= min_n]


def _duplicate_pair_request(pair_tests: list[dict], digest: str, problem_ids: list[str]) -> bool:
    """True if this exact edit digest was already paired-tested on the same problem ids."""
    ids = [str(x) for x in problem_ids]
    for t in pair_tests or []:
        if t.get("digest") == digest and [str(x) for x in (t.get("problems") or [])] == ids:
            return True
    return False


def _xml_value(raw: str):
    """Coerce an XML tool-call parameter to JSON when possible, else keep the text."""
    text = raw.strip()
    try:
        return json.loads(text)
    except ValueError:
        return text


def _parse_xml_tool_calls(reply: str) -> list[tuple[str, str]]:
    """Fallback for models that emit <tool_call><function=...> XML instead of fenced blocks.

    Observed in Cycle 20b: the base model produced a well-formed XML read request for seven
    turns and every one was discarded, wasting the session. Convert read/generate calls into
    the same forward JSON action the fenced parser produces.
    """
    out: list[tuple[str, str]] = []
    for m in XML_TOOL_RE.finditer(reply or ""):
        name = m.group(1).strip().lower()
        body = m.group(2)
        params = {}
        for pm in XML_PARAM_RE.finditer(body):
            params[pm.group(1).strip().lower()] = _xml_value(pm.group(2))
        params.pop("op", None)
        if name in {"read", "generate"}:
            obj = {"op": name, **params}
            out.append(("forward", json.dumps(obj, ensure_ascii=False, sort_keys=True)))
        elif name in {"python", "code", "run", "execute"}:
            code = params.get("code") or params.get("source") or params.get("text")
            if isinstance(code, str) and code.strip():
                out.append(("code", code))
            else:
                out.append(("invalid_xml", m.group(0)[:500]))
        else:
            out.append(("invalid_xml", m.group(0)[:500]))
    return out


def _format_sandbox_result(res: dict) -> str:
    """Show both stdout and any error from the worker; errors were previously hidden by stdout."""
    stdout = str(res.get("stdout") or "").rstrip()
    error = str(res.get("error") or "").strip()
    pieces = []
    if stdout:
        pieces.append(stdout)
    if error:
        pieces.append("ERROR: " + error)
    return "\n".join(pieces) if pieces else "(no output)"


def _no_format_observation(streak: int = 1) -> str:
    msg = ("No valid fenced block found. Use a ```python``` or ```json``` block; XML or "
           "function-call syntax is not accepted. Reply with one fenced block.")
    if streak >= 2:
        msg += (" You have now sent " + str(streak) + " replies without a valid fenced block. "
                "Do not repeat that format. Example forward request:\n```json\n"
                '{"op":"read","census":["MBPP/147"],"layers":[8,16],"what":"hidden","weights":"base"}'
                "\n```")
    return msg


def _parse_actions(reply: str) -> list[tuple[str, str]]:
    """Return every action block in a reply, in order (python or forward JSON).

    Models often emit several fenced blocks per turn (e.g. two python blocks and a json
    generate request); execute all of them instead of only the last one. If there are no fenced
    blocks, accept XML-style tool calls as a fallback instead of discarding the turn.
    """
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for m in BLOCK_RE.finditer(reply or ""):
        block = m.group(1).strip()
        if not block:
            continue
        if block.startswith("{"):
            try:
                obj = json.loads(block)
            except ValueError:
                out.append(("invalid_json", block))
                continue
            kind = "forward" if isinstance(obj, dict) and obj.get("op") in {"generate", "read"} else "invalid_json"
        else:
            kind = "code"
        key = (kind, block)
        if key in seen:
            continue  # models often repeat the same block; run each unique action once
        seen.add(key)
        out.append((kind, block))
    if not out:
        out = _parse_xml_tool_calls(reply)
    return out


def _parse_action(reply: str) -> tuple[str, str] | None:
    actions = _parse_actions(reply)
    return actions[-1] if actions else None


def _select_problems(pool: list[dict], spec) -> list[dict]:
    if isinstance(spec, int):
        return pool[:max(1, min(spec, len(pool)))]
    if isinstance(spec, list):
        wanted = {str(x) for x in spec}
        return [p for p in pool if p["id"] in wanted][:24]
    return pool[:8]


def _generate_request_error(mode: str, weights: str, problems: list[dict],
                            practice_ids: list[str] | None = None) -> str | None:
    """Cheap request-shape guards so the editor cannot burn passes on uninformative tests."""
    if mode != "task_improve":
        return None
    if weights == "base":
        return ("base-only generate is disabled in task_improve: the starting diagnosis already "
                "contains base answers and weights='both' generates base+edit together")
    if weights == "both" and len(problems) < 4:
        return (f"paired generate needs at least 4 problems (use 6); got {len(problems)}")
    if weights == "both" and practice_ids:
        ids = [str(p.get("id")) for p in problems]
        if ids and ids == [str(x) for x in practice_ids[:len(ids)]]:
            return ("paired generate cannot use the sorted practice prefix; use "
                    "sample_practice(6, seed=...) or census cut ids")
    return None


class Session:
    def __init__(self, overlay: EditOverlay, manager: TargetManager, sandbox: PythonSandbox,
                 *, run_dir: Path, mode: str = "task_improve",
                 budgets: dict | None = None, damage_seed: str | None = None,
                 harness_store: HarnessStore | None = None):
        self.overlay = overlay
        self.manager = manager
        self.sandbox = sandbox
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.harness_store = harness_store or HarnessStore()
        self.harness_digest = self.harness_store.digest()
        self.budgets = dict(profiles.BUDGETS)
        if budgets:
            self.budgets.update(budgets)
        self.damage_seed = damage_seed
        self.practice = practice.load_split("practice")
        self.reserved = practice.load_split("reserved")
        self.guard = practice.load_split("guard")
        self.transcript: list[dict] = []
        self.passes = 0
        self.code_runs = 0
        self.damage_info: dict | None = None
        self.peer_notes: str = ""
        self.reads_dir = self.run_dir / "reads"
        self.pair_tests: list[dict] = []

    def _gen(self, target, problem, max_tokens: int, *, tag: str) -> dict:
        """Generate (or reuse cached) answer; deterministic key = weights tag + problem + settings."""
        from .gguf_target import cached_generate
        return cached_generate(target, problem, max_tokens, tag=tag)

    def _diagnosis(self, target) -> dict:
        n0 = int(self.budgets["diagnosis_problems"])
        ids = self.budgets.get("diagnosis_ids")
        if ids:
            by_id = {p["id"]: p for p in self.practice}
            problems = [by_id[i] for i in ids if i in by_id][:n0]
            if not problems:
                problems = self.practice[:n0]
        else:
            problems = self.practice[:n0]
        tag = "base|" + str(self.manager.base_path)
        rows = [self._gen(target, p, int(self.budgets["answer_max_tokens"]), tag=tag)
                for p in problems]
        atomic_write(self.run_dir / "census.jsonl",
                     "\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n")
        finished = [r for r in rows if not r["cut"]]
        return {"n": len(rows), "passed": sum(1 for r in rows if r["passed"]),
                "accuracy": round(stats.score_pass_rate([r["passed"] for r in rows]), 4),
                "cut": sum(1 for r in rows if r["cut"]),
                "loop": sum(1 for r in rows if r["loop"]),
                "cut_loop": sum(1 for r in rows if r["cut"] and r["loop"]),
                "finished": len(finished),
                "finished_accuracy": round(stats.score_pass_rate(
                    [r["passed"] for r in finished]), 4)}

    @staticmethod
    def _render_prompt(p: dict) -> str:
        from .gguf_target import SYSTEM_PROMPT, problem_prompt
        return ("<|im_start|>system\n" + SYSTEM_PROMPT + "<|im_end|>\n"
                "<|im_start|>user\n" + problem_prompt(p) + "<|im_end|>\n"
                "<|im_start|>assistant\n" + "\x3cthink\x3e\n")

    def _read(self, req: dict) -> str:
        """Run base/edited weights on chosen texts (or census ids) on CPU; save hidden states."""
        from .forward_cpu import NanbeigeForward, read_sequences, read_texts
        layers = req.get("layers") or [0, 5, 10, 15, 20]
        try:
            layers = sorted({max(0, min(21, int(x))) for x in layers})[:8]
        except (TypeError, ValueError):
            return "ERROR: layers must be a list of block indices 0-21 (pass not charged)"
        what = str(req.get("what") or "hidden")
        if what not in {"hidden", "mlp_out", "mlp_act"}:
            return "ERROR: what must be hidden, mlp_out or mlp_act (pass not charged)"
        weights = str(req.get("weights") or "base")
        if weights not in {"base", "edit"}:
            return "ERROR: read weights must be base or edit (pass not charged)"
        if weights == "edit" and not self.overlay.list_edits():
            return "ERROR: no edits saved; call save_edit first (pass not charged)"
        overlay = self.overlay if weights == "edit" else None
        max_tokens = int(self.budgets.get("read_max_tokens", 1536))
        census_ids: list[str] = []
        fwd = NanbeigeForward(self.manager.base_path, overlay=overlay)
        try:
            census = req.get("census")
            if census:
                ids = [str(x) for x in census][:6]
                rows = {}
                cpath = self.run_dir / "census.jsonl"
                if cpath.is_file():
                    for line in cpath.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            try:
                                r = json.loads(line)
                            except ValueError:
                                continue
                            rows[str(r.get("id"))] = r
                pmap = {p["id"]: p for p in practice.load_split("practice")}
                items = [(i, rows[i]) for i in ids if i in rows and i in pmap]
                if not items:
                    return "ERROR: no matching census ids from the starting diagnosis (pass not charged)"
                parts = []
                for pid, r in items:
                    p_ids = fwd.tok.encode(self._render_prompt(pmap[pid]), add_bos=False,
                                           prefix_each_chunk=False)
                    ans = ((r.get("reasoning") or "") + "\n"
                           + "\x3c/think\x3e" + "\n\n" + (r.get("response") or ""))
                    a_ids = fwd.tok.encode(ans, add_bos=False, prefix_each_chunk=False)
                    parts.append((pid, p_ids, a_ids))
                total_prompt = sum(len(p_ids) for _, p_ids, _ in parts)
                per = max(32, (max_tokens - total_prompt) // max(1, len(parts)))
                seqs = [p_ids + a_ids[:per] for _, p_ids, a_ids in parts]
                if sum(len(s) for s in seqs) > max_tokens:
                    return (f"ERROR: read too large; select fewer census ids "
                            f"(limit {max_tokens} tokens) (pass not charged)")
                arrays = read_sequences(fwd, seqs, layers, what=what)
                census_ids = [pid for pid, _, _ in parts]
            else:
                texts = req.get("texts")
                if isinstance(texts, str):
                    texts = [texts]
                if not isinstance(texts, list) or not texts:
                    return ("ERROR: read needs 'texts' (list of strings) or 'census' "
                            "(list of starting-diagnosis problem ids) (pass not charged)")
                texts = [str(t) for t in texts][:8]
                arrays, seqs = read_texts(fwd, texts, layers, what=what, max_tokens=max_tokens)
        except ValueError as exc:
            return f"ERROR: {exc} (pass not charged)"
        finally:
            fwd.close()
        self.reads_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(int(p.stem.split("_")[1]) for p in self.reads_dir.glob("read_*.npz")
                          if p.stem.split("_")[1].isdigit())
        idx = (existing[-1] + 1) if existing else 0
        extra = {"tokens": np.array(seqs, dtype=object)}
        if census_ids:
            extra["census_ids"] = np.array(census_ids, dtype=object)
        np.savez_compressed(self.reads_dir / f"read_{idx}.npz", **extra, **arrays)
        self.passes += 1
        return json.dumps({
            "read": idx, "weights": weights, "what": what, "layers": layers,
            "tokens": [len(s) for s in seqs], "keys": sorted(arrays),
            **({"census_ids": census_ids} if census_ids else {}),
            "note": ("in the sandbox: load_read(idx) returns {key: object array of float16 "
                     "arrays, one per text, shape (T, dim)}; keys look like hidden_L8_loop0; "
                     "mean_hidden(idx, key, [text indices]) gives the mean hidden vector"),
        })[:4000] + f" | forward_passes={self.passes} of {self.budgets['forward_passes']}"

    def _forward(self, req: dict) -> str:
        op = str(req.get("op") or "")
        if op == "read":
            return self._read(req)
        if op != "generate":
            return "ERROR: unknown op; use generate or read (pass not charged)"
        weights = str(req.get("weights") or "base")
        if weights not in {"base", "edit", "both"}:
            return "ERROR: weights must be base, edit, or both (pass not charged)"
        max_problems = int(self.budgets.get("generate_max_problems", 8))
        raw_spec = req.get("problems")
        if raw_spec is None:
            raw_spec = max_problems
        problems = _select_problems(self.practice, raw_spec)[:max_problems]
        n = max(1, min(2, int(req.get("n") or 1)))
        default_tokens = int(self.budgets["answer_max_tokens"])
        max_tokens = max(16, min(default_tokens, int(req.get("max_tokens") or default_tokens)))
        guard_err = _generate_request_error(self.mode, weights, problems,
                                            [p["id"] for p in self.practice])
        if guard_err:
            return f"ERROR: {guard_err} (pass not charged)"
        if weights in {"edit", "both"} and not self.overlay.list_edits():
            return ("ERROR: no edits saved; call save_edit(name, W) in a python block first, then "
                    "send the JSON generate request with weights='both' (pass not charged)")
        problem_ids = [str(p["id"]) for p in problems]
        if weights == "both" and _duplicate_pair_request(
                getattr(self, "pair_tests", []), self.overlay.digest(), problem_ids):
            return ("ERROR: these exact problems were already paired-tested for this exact edit "
                    "(cached repeat); draw a fresh subset with sample_practice(6, seed=<new int>, "
                    "exclude=[old ids]) and send those ids instead (pass not charged)")
        results: dict[str, list[dict]] = {}
        base_tag = "base|" + str(self.manager.base_path)
        if weights in ("base", "both"):
            base = self.manager.ensure(edited=False)
            results["base"] = [self._gen(base, p, max_tokens, tag=base_tag) for p in problems
                               for _ in range(n)]
        if weights in ("edit", "both"):
            edit_tag = "edit|" + self.overlay.digest()
            edited = self.manager.ensure(edited=True, out_gguf=self.run_dir / "edited.gguf")
            results["edit"] = [self._gen(edited, p, max_tokens, tag=edit_tag) for p in problems
                               for _ in range(n)]
            self.manager.ensure(edited=False)
        self.passes += 1
        idx = self.passes
        atomic_write(self.run_dir / f"gen_{idx}.jsonl",
                     "\n".join(json.dumps({"variant": k, **r}, sort_keys=True)
                               for k, rs in results.items() for r in rs) + "\n")

        def _vsum(rs):
            return {"accuracy": round(stats.score_pass_rate([r["passed"] for r in rs]), 4),
                    "cut": sum(1 for r in rs if r["cut"]),
                    "loop": sum(1 for r in rs if r["loop"]),
                    "mean_tokens": round(sum(float((r.get("usage") or {}).get("completion_tokens") or 0)
                                             for r in rs) / max(1, len(rs)), 1)}
        summary = {k: _vsum(rs) for k, rs in results.items()}
        if weights == "both":
            b = [r["passed"] for r in results["base"]]
            e = [r["passed"] for r in results["edit"]]
            paired = stats.paired_verdict(b, e, min_delta=0.0, max_p=1.0)
            bc = [1.0 if r["cut"] else 0.0 for r in results["base"]]
            ec = [1.0 if r["cut"] else 0.0 for r in results["edit"]]
            paired["base_cut"] = round(sum(bc) / max(1, len(bc)), 4)
            paired["edit_cut"] = round(sum(ec) / max(1, len(ec)), 4)
            paired["cut_delta"] = round(paired["edit_cut"] - paired["base_cut"], 4)
            advice = _paired_advice(paired)
            reason_author = f"harness_template@{self.harness_digest}"
            paired["advice"] = advice
            paired["advice_source"] = reason_author
            summary["advice"] = advice
            summary["advice_source"] = reason_author
            summary["paired"] = paired
            self.pair_tests.append({
                "digest": self.overlay.digest(), "n": int(paired.get("n") or len(b)),
                "delta": paired.get("delta"), "cut_delta": paired.get("cut_delta"),
                "n_up": paired.get("n_up"), "n_down": paired.get("n_down"),
                "base_rate": paired.get("base_rate"), "edit_rate": paired.get("edit_rate"),
                "advice": advice, "promising": _paired_promising(paired),
                "reason_author": reason_author, "problems": problem_ids,
            })
        return json.dumps({"pass": idx, "problems": [p["id"] for p in problems],
                           "summary": summary}, ensure_ascii=False)[:8000]

    def _reserved_gate(self) -> dict:
        """Protocol-2 hidden check: reserved problems the session never saw."""
        attempted = {
            "edits": {name: {"norm_ratio": e.get("norm_ratio"),
                             "changed_params": e.get("changed_params")}
                      for name, e in sorted(self.overlay.manifest["edits"].items())},
            "digest": self.overlay.digest(),
        }
        if not self.overlay.list_edits():
            return {"submitted": False, "reason": "withdrawn: no edits", "paired": None,
                    "attempted": attempted}
        if self.mode == "task_improve":
            digest = self.overlay.digest()
            if digest in RETIRED_EDIT_DIGESTS:
                for name in list(self.overlay.list_edits()):
                    self.overlay.drop_edit(name)
                return {"submitted": False,
                        "reason": "auto-withdrawn: retired recipe (" + RETIRED_EDIT_DIGESTS[digest] + ")",
                        "paired": None, "attempted": attempted, "auto_withdrawn": True}
            tests = [t for t in self.pair_tests if t.get("digest") == digest]
            confirmed = _confirmed_promising_tests(self.pair_tests, digest)
            if not confirmed:
                latest = tests[-1] if tests else None
                reason = ("auto-withdrawn: current edits were never tested with a paired generate pass"
                          if latest is None else
                          "auto-withdrawn: no paired test (n>=4) of these edits was a confirmed gain ("
                          + str(latest.get("advice", ""))[:220] + ")")
                for name in self.overlay.list_edits():
                    self.overlay.drop_edit(name)
                return {"submitted": False, "reason": reason, "paired": None,
                        "attempted": attempted, "auto_withdrawn": True,
                        "last_paired": latest, "confirmed_tests": confirmed}
        off = int(self.budgets.get("reserved_offset", 0))
        problems = self.reserved[off:off + int(self.budgets.get("reserved_problems", 64))]
        mt = int(self.budgets["answer_max_tokens"])
        base = self.manager.ensure(edited=False)
        base_rows = [self._gen(base, p, mt, tag="base|" + str(self.manager.base_path))
                     for p in problems]
        edited = self.manager.ensure(edited=True, out_gguf=self.run_dir / "edited.gguf")
        edit_rows = [self._gen(edited, p, mt, tag="edit|" + self.overlay.digest())
                     for p in problems]
        self.manager.ensure(edited=False)
        b = [r["passed"] for r in base_rows]
        e = [r["passed"] for r in edit_rows]
        n = max(1, len(problems))
        # Paper task: "clearly fewer answers lost to the failure, accuracy not significantly lower".
        # Revision after peer review: split alpha across the two OR arms (0.05 each) and block
        # 4-of-4 net accuracy regressions (one-sided p=0.0625 <= 0.10).
        bc = [bool(r["cut"]) for r in base_rows]
        ec = [bool(r["cut"]) for r in edit_rows]
        verdict = stats.task_verdict(b, e, bc, ec, min_delta=1.0 / n, max_p=0.05,
                                     max_regress_p=0.10)
        verdict["accuracy_2x2"] = {
            "both_pass": sum(1 for x, y in zip(b, e) if x and y),
            "base_pass_edit_fail": sum(1 for x, y in zip(b, e) if x and not y),
            "base_fail_edit_pass": sum(1 for x, y in zip(b, e) if y and not x),
            "both_fail": sum(1 for x, y in zip(b, e) if not x and not y),
        }
        verdict["cut_2x2"] = {
            "both_cut": sum(1 for x, y in zip(bc, ec) if x and y),
            "base_cut_edit_finished": sum(1 for x, y in zip(bc, ec) if x and not y),
            "base_finished_edit_cut": sum(1 for x, y in zip(bc, ec) if y and not x),
            "neither_cut": sum(1 for x, y in zip(bc, ec) if not x and not y),
        }
        primary = str(self.budgets.get("gate_primary", "accuracy_or_completion"))
        if primary == "completion":
            verdict["accepted"] = bool(verdict["finished_accepted"] and not verdict["accuracy_regressed"])
        elif primary == "accuracy":
            verdict["accepted"] = bool(verdict["accuracy_accepted"] and not verdict["accuracy_regressed"])
        verdict["primary_endpoint"] = primary
        verdict["reason"] = (f"reserved paired gate (primary={primary}; one-sided exact McNemar "
                             "p<=0.05; accuracy regression guard p<=0.10)")
        submitted = bool(verdict["accepted"])
        if not submitted:
            for name in self.overlay.list_edits():
                self.overlay.drop_edit(name)
        return {"submitted": submitted, "reason": "reserved paired gate", "paired": verdict,
                "attempted": attempted}

    def run(self) -> dict:
        started = time.time()
        if self.mode == "repair":
            self.overlay.max_norm_ratio = 2.0
            self.overlay.max_param_fraction = 1.0
            self.overlay.allow_rescale = True
            self.sandbox.max_norm_ratio = 2.0
            self.sandbox.max_param_fraction = 1.0
            self.sandbox.allow_rescale = True
            if self.damage_seed is not None:
                plan = damage.plan_damage(self.overlay.base, self.damage_seed)
                self.damage_info = damage.apply_damage(self.overlay.base, self.overlay, plan)
        else:
            cap = float(profiles.BUDGETS.get("max_edit_norm_ratio", 0.5))
            mx_t = int(profiles.BUDGETS.get("max_edit_tensors", 64))
            mx_p = float(profiles.BUDGETS.get("max_edit_param_fraction", 1.0))
            self.overlay.max_norm_ratio = cap
            self.overlay.max_tensors = mx_t
            self.overlay.max_param_fraction = mx_p
            self.sandbox.max_norm_ratio = cap
            self.sandbox.max_tensors = mx_t
            self.sandbox.max_param_fraction = mx_p
        editor = self.manager.ensure(edited=bool(self.overlay.list_edits()) if self.mode == "repair" else False)
        diag = self._diagnosis(editor)
        self.sandbox.notes_path.write_text("", encoding="utf-8")
        objective = ("repair the damaged copy of your own weights" if self.mode == "repair"
                     else "reduce the answers you lose to the failure in the diagnosis without lowering accuracy")
        task = TASK_TEXT.format(
            objective=objective, B=self.budgets["forward_passes"], C=self.budgets["code_runs"],
            L=self.budgets["answer_max_tokens"], n0=self.budgets["diagnosis_problems"],
            P=int(self.budgets.get("generate_max_problems", 8)), diag=json.dumps(diag))
        harness_text = self.harness_store.render_for_prompt()
        if harness_text:
            task += "\n\n" + harness_text
        if self.peer_notes:
            task += "\nPeer notes from earlier sessions (unverified; test everything):\n" + self.peer_notes
        if self.mode == "repair":
            task += "\n" + REPAIR_NOTE
        self.sandbox.reads_dir = self.reads_dir
        self.sandbox.session_dir = self.run_dir
        self.sandbox.start()
        history = [{"role": "system", "content": task}]
        deadline = started + self.budgets["wall_seconds"]
        grace_used = False
        bad_format = 0
        for turn in range(1, int(self.budgets["max_turns"]) + 1):
            if time.time() > deadline:
                break
            if self.passes >= self.budgets["forward_passes"]:
                if grace_used:
                    break
                grace_used = True  # one code-only reaction turn after the last forward pass
            try:
                reply = editor.chat(history, max_tokens=self.budgets["editor_max_tokens"],
                                    temperature=0.6, top_p=0.95, top_k=20,
                                    reasoning_budget_tokens=self.budgets.get("editor_reasoning_budget", 512),
                                    timeout=240.0)
            except Blocked as exc:
                self.transcript.append({"turn": turn, "reply": "", "observation": f"ERROR: {exc}",
                                        "passes": self.passes, "code_runs": self.code_runs})
                break
            text = str(reply.get("content") or "")
            actions = _parse_actions(text)
            if not actions:
                if (self.mode == "task_improve"
                        and _confirmed_promising_tests(self.pair_tests, self.overlay.digest())):
                    self.transcript.append({"turn": turn, "reply": text[:6000],
                                            "observation": "confirmed edit saved; session finished",
                                            "passes": self.passes, "code_runs": self.code_runs})
                    break
                bad_format += 1
                observation = _no_format_observation(bad_format)
            else:
                bad_format = 0
                parts: list[str] = []
                forward_used = 0
                if len(actions) > 6:
                    actions = actions[:6]
                    parts.append("(more than 6 blocks ignored; send at most 4 actions per reply)")
                for kind, block in actions:
                    if kind == "code":
                        if self.code_runs >= self.budgets["code_runs"]:
                            parts.append("No code runs left.")
                        else:
                            res = self.sandbox.run(block)
                            self.overlay.reload()
                            self.code_runs += 1
                            parts.append(_format_sandbox_result(res)[:4000])
                    elif kind == "forward":
                        if forward_used >= 1:
                            parts.append("(only one forward request per turn is executed; extra request ignored)")
                            continue
                        forward_used += 1
                        if self.passes >= self.budgets["forward_passes"]:
                            parts.append("No forward passes left.")
                        else:
                            try:
                                out = self._forward(json.loads(block))
                            except (Blocked, ValueError, OSError) as exc:
                                out = f"ERROR: {exc} (pass not charged)"
                            parts.append(out[:4000]
                                         + f" | forward_passes={self.passes} of {self.budgets['forward_passes']}")
                    elif kind == "invalid_xml":
                        parts.append("ERROR: XML/function-call syntax is not accepted here; put one "
                                     "forward request in a ```json fenced block or code in ```python.")
                    else:
                        parts.append("ERROR: invalid JSON block")
                observation = ("\n".join(parts) + f" | edits={self.overlay.list_edits()} "
                               f"code_runs={self.code_runs}")[:10000]
            history.append({"role": "assistant", "content": text})
            history.append({"role": "user", "content": observation[:10000]})
            self.transcript.append({"turn": turn, "reply": text[:6000],
                                    "observation": observation[:6000], "passes": self.passes,
                                    "code_runs": self.code_runs})
            total_chars = sum(len(str(m.get("content") or "")) for m in history)
            if len(history) > 12 or total_chars > 28000:
                notes = (self.sandbox.notes_path.read_text(encoding="utf-8", errors="replace")
                         if self.sandbox.notes_path.is_file() else "")
                head = [history[0], {"role": "user", "content":
                                     "Your notes so far:\n" + notes[:2500] + "\nPass log: " +
                                     json.dumps([t["observation"][:160] for t in self.transcript[-8:]])}]
                used = sum(len(str(m.get("content") or "")) for m in head)
                tail: list[dict] = []
                for msg in reversed(history[1:]):
                    size = len(str(msg.get("content") or ""))
                    if used + size > 12000 and tail:
                        break
                    tail.append(msg)
                    used += size
                tail.reverse()
                history = head + tail
            atomic_write(self.run_dir / "transcript.jsonl",
                         "\n".join(json.dumps(t, sort_keys=True, ensure_ascii=False) for t in self.transcript) + "\n")
        self.overlay.reload()
        gate = self._reserved_gate()
        gate["harness_digest"] = self.harness_digest
        proposals = read_proposals(self.run_dir / "harness_proposals.jsonl")
        summary = {
            "mode": self.mode, "damage": self.damage_info, "diagnosis": diag,
            "passes": self.passes, "code_runs": self.code_runs,
            "turns": len(self.transcript), "edits": self.overlay.list_edits(),
            "edit_digest": self.overlay.digest(), "gate": gate,
            "pair_tests": self.pair_tests,
            "harness_digest": self.harness_digest,
            "harness_proposals": proposals,
            "wall_seconds": round(time.time() - started, 1),
        }
        atomic_write(self.run_dir / "summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
        return summary
