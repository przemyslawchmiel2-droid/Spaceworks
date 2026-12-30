"""Self-rewrite subsystem: edit constraints, grading, sandbox, SRB-1, console API."""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from sw2.console.server import create_app
from sw2.selfrewrite import grading, practice, profiles, stats
from sw2.selfrewrite.bench import episodes, oracle, runner as bench_runner, subject
from sw2.selfrewrite.edits import EditOverlay, helpers_namespace
from sw2.selfrewrite.gguf_io import GGUFBase, materialize_gguf, validate_edit
from sw2.selfrewrite.loops import CapabilityLoop
from sw2.selfrewrite.sandbox import PythonSandbox
from sw2.selfrewrite.worker import check_code
from tests.helpers import make_kernel

CONSOLE_DIR = Path(__file__).resolve().parents[1] / "sw2" / "console"


class StatsTests(unittest.TestCase):
    def test_paired_stats(self):
        s = stats.paired_verdict([0, 1, 0, 1], [1, 1, 0, 0], min_delta=0.0, max_p=1.0)
        self.assertAlmostEqual(s["delta"], 0.0)
        self.assertEqual(s["n_up"], 1)
        self.assertEqual(s["n_down"], 1)
        self.assertFalse(s["accepted"])
        s2 = stats.paired_verdict([0, 0, 0, 0], [1, 1, 0, 0], min_delta=0.25, max_p=0.5)
        self.assertEqual(s2["n_up"], 2)
        self.assertLessEqual(s2["p_value"], 0.5)

    def test_task_verdict_completion_and_regression(self):
        n = 16
        # 4 cuts resolved, accuracy unchanged -> accepted via completion
        base_cut = [True] * 10 + [False] * 6
        edit_cut = [True] * 6 + [False] * 10
        v = stats.task_verdict([0] * n, [0] * n, base_cut, edit_cut, min_delta=1 / n, max_p=0.10)
        self.assertTrue(v["finished_accepted"])
        self.assertFalse(v["accuracy_accepted"])
        self.assertTrue(v["accepted"])
        self.assertEqual(v["finished_n_up"], 4)
        self.assertAlmostEqual(v["finished_delta"], 0.25)
        # accuracy gain accepted with unchanged cuts
        v2 = stats.task_verdict([0] * n, [1] * 4 + [0] * 12, base_cut, base_cut,
                                min_delta=1 / n, max_p=0.10)
        self.assertTrue(v2["accuracy_accepted"])
        self.assertTrue(v2["accepted"])
        # completion gain vetoed by significant accuracy regression
        v3 = stats.task_verdict([1] * 5 + [0] * 11, [0] * 5 + [0] * 11, base_cut, edit_cut,
                                min_delta=1 / n, max_p=0.10)
        self.assertTrue(v3["finished_accepted"])
        self.assertTrue(v3["accuracy_regressed"])
        self.assertFalse(v3["accepted"])
        # Revised gate defaults (peer review): split alpha 0.05 + regression guard 0.10.
        # 5 cuts resolved / 0 newly cut on 32 problems -> p=0.03125, accepted.
        base_cut32 = [True] * 17 + [False] * 15
        edit_cut32 = [True] * 12 + [False] * 20
        v4 = stats.task_verdict([0] * 32, [0] * 32, base_cut32, edit_cut32, min_delta=1 / 32)
        self.assertTrue(v4["finished_accepted"])
        self.assertTrue(v4["accepted"])
        # 4-of-4 net regressions (p=0.0625) now veto an otherwise accepted completion gain.
        v5 = stats.task_verdict([1] * 4 + [0] * 28, [0] * 4 + [0] * 28, base_cut32, edit_cut32,
                                min_delta=1 / 32)
        self.assertTrue(v5["accuracy_regressed"])
        self.assertFalse(v5["accepted"])
        # 4 cuts resolved / 0 newly cut on 32 -> p=0.0625 fails the 0.05 arm threshold.
        edit_cut4 = [True] * 13 + [False] * 19
        v6 = stats.task_verdict([0] * 32, [0] * 32, base_cut32, edit_cut4, min_delta=1 / 32)
        self.assertFalse(v6["finished_accepted"])
        self.assertFalse(v6["accepted"])

    def test_clipped_p_values_report_exact_tail(self):
        # 1 gained, 3 lost: decision p_value stays clipped at 1.0, exact tail is 15/16.
        s = stats.paired_verdict([1, 1, 1, 1, 0], [0, 0, 0, 1, 1], min_delta=0.0, max_p=1.0)
        self.assertEqual(s["n_up"], 1)
        self.assertEqual(s["n_down"], 3)
        self.assertEqual(s["p_value"], 1.0)
        self.assertTrue(s["p_clipped"])
        self.assertAlmostEqual(s["p_exact"], 15 / 16, places=6)
        v = stats.task_verdict([0] * 16, [0] * 16,
                               [True] * 10 + [False] * 6,
                               [True] * 6 + [False] * 10,
                               min_delta=1 / 16, max_p=0.10)
        self.assertFalse(v["p_clipped"])
        self.assertIn("finished_p_exact", v)
        self.assertIn("finished_p_clipped", v)


class GradingTests(unittest.TestCase):
    def test_extract_and_grade(self):
        reply = "Let me think.\n```python\ndef add(a, b):\n    return a + b\n```\n"
        code = grading.extract_code_block(reply)
        self.assertIn("return a + b", code)
        problem = {"id": "T/1", "kind": "mbpp", "test_imports": [],
                   "test_list": ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"]}
        self.assertTrue(grading.run_python_tests(problem, code)["passed"])
        bad = "def add(a, b):\n    return a - b\n"
        self.assertFalse(grading.run_python_tests(problem, bad)["passed"])
        self.assertTrue(grading.detect_looping("abc " * 3000))
        self.assertFalse(grading.detect_looping("print('hello')\n"))
        self.assertTrue(grading.detect_cut("unterminated", "length"))
        self.assertIsNone(grading.extract_code_block("no code here"))


class EditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.path = subject.build_subject(Path(self.tmp.name) / "subject.gguf")
        self.base = GGUFBase(self.path)
        self.addCleanup(self.base.close)
        self.overlay = EditOverlay(Path(self.tmp.name) / "ov", self.base,
                                   max_param_fraction=1.0)

    def test_validation_and_overlay(self):
        name = subject.TENSOR_NAMES[1]
        w = self.base.load(name)
        bad = w.copy(); bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_edit(self.base, name, bad, max_norm_ratio=1.0)
        with self.assertRaises(ValueError):
            validate_edit(self.base, name, w * 0.5, max_norm_ratio=1.0)  # constant rescale
        with self.assertRaises(ValueError):
            validate_edit(self.base, name, w * 10, max_norm_ratio=0.1)
        edited = w.copy()
        edited[0, 0] *= 0.5
        entry = self.overlay.save_edit(name, edited)
        self.assertEqual(self.overlay.list_edits(), [name])
        self.assertEqual(entry["shape"], list(w.shape))
        self.assertTrue(self.overlay.digest())
        out = Path(self.tmp.name) / "edited.gguf"
        materialize_gguf(self.base, out, self.overlay.edits_dict())
        chk = GGUFBase(out)
        self.assertEqual(chk.info(name)["dtype"], "F16")
        self.assertLess(float(np.abs(chk.load(name)[0, 0] - edited[0, 0])), 1e-3)
        chk.close()
        self.assertTrue(self.overlay.drop_edit(name))
        self.assertEqual(self.overlay.list_edits(), [])

    def test_param_cap_counts_changed_entries_only(self):
        ov = EditOverlay(Path(self.tmp.name) / "ov_sparse", self.base,
                         max_tensors=2, max_param_fraction=0.01)
        name = subject.TENSOR_NAMES[1]
        w = self.base.load(name)
        sparse = w.copy()
        sparse[0, 0] *= 0.5
        entry = ov.save_edit(name, sparse)
        self.assertEqual(entry["changed_params"], 1)
        self.assertLess(ov.changed_param_fraction(), 0.01)
        # A dense edit of the same tensor changes all 16384 entries (80% > 1%) -> refused.
        dense = w + np.arange(w.size, dtype=np.float32).reshape(w.shape) * 1e-7
        with self.assertRaises(ValueError):
            ov.save_edit(subject.TENSOR_NAMES[2], dense)

    def test_helpers(self):
        ns = helpers_namespace(self.base, self.overlay)
        w = ns["load"](subject.TENSOR_NAMES[1])
        u = ns["unit_vector"](np.ones(w.shape[0]))
        out = ns["remove_direction"](w, u, 0.05)
        self.assertEqual(out.shape, w.shape)
        self.assertTrue(np.all(np.isfinite(out)))
        uc = ns["unit_vector"](np.ones(w.shape[1]))
        outc = ns["remove_direction"](w, uc, 0.05)
        self.assertEqual(outc.shape, w.shape)
        self.assertTrue(np.all(np.isfinite(outc)))
        self.assertEqual(ns["tensor_stats"](subject.TENSOR_NAMES[1])["shape"], list(w.shape))
        clipped = ns["clip_outliers"](w, 5.0)
        self.assertLessEqual(float(np.max(np.abs(clipped))),
                             5.0 * float(np.median(np.linalg.norm(w, axis=1))) + 1e-5)
        report = ns["triage_matrices"]()
        self.assertIn(subject.TENSOR_NAMES[1], report)
        self.assertFalse(any(v["anomalous"] for v in report.values()))
        cands = ns["repair_candidates"](w)
        self.assertIn("clip_outliers:6", cands)
        self.assertIn("replace_anomalous_rows", cands)
        self.assertEqual(cands["replace_anomalous_rows"].shape, w.shape)

    def test_token_direction_and_ablate_columns(self):
        from gguf import GGUFWriter
        from gguf import GGMLQuantizationType as GQT
        rng = np.random.default_rng(7)
        hidden, vocab, ffn = 8, 6, 12
        outw = rng.normal(0, 0.2, size=(vocab, hidden)).astype(np.float32)
        normw = np.ones(hidden, dtype=np.float32)
        w = rng.normal(0, 0.1, size=(hidden, ffn)).astype(np.float32)
        close = "<" + "/think" + ">"
        p = Path(self.tmp.name) / "embed_model.gguf"
        writer = GGUFWriter(str(p), "test_embed")
        writer.add_token_list(["▁Wait", "Wait", "▁But", "▁Let", "a", close])
        writer.add_tensor("output.weight", outw, raw_dtype=GQT.F32)
        writer.add_tensor("output_norm.weight", normw, raw_dtype=GQT.F32)
        writer.add_tensor("blk.0.ffn_down.weight", w, raw_dtype=GQT.F32)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        mb = GGUFBase(p)
        try:
            ns = helpers_namespace(mb, EditOverlay(Path(self.tmp.name) / "ov_embed", mb))
            u = ns["token_direction"]([0, 1], [5])
            self.assertEqual(u.shape, (hidden,))
            self.assertAlmostEqual(float(np.linalg.norm(u)), 1.0, places=5)
            u2 = ns["overthinking_direction"]()
            self.assertEqual(u2.shape, (hidden,))
            uc = ns["close_direction"]()
            self.assertEqual(uc.shape, (hidden,))
            self.assertAlmostEqual(float(np.linalg.norm(uc)), 1.0, places=5)
            from sw2.selfrewrite import profiles as _profiles
            old_state = _profiles.STATE_DIR
            cal = Path(self.tmp.name) / "cal"
            (cal / "calibration").mkdir(parents=True)
            v = np.arange(1, 13, dtype=np.float32)
            np.save(cal / "calibration" / "reasoning_gate_v1.npy", v)
            try:
                _profiles.STATE_DIR = cal
                vg = ns["reasoning_gate_direction"]()
                self.assertEqual(vg.shape, (12,))
                self.assertAlmostEqual(float(np.linalg.norm(vg)), 1.0, places=5)
            finally:
                _profiles.STATE_DIR = old_state
            w2 = ns["ablate_columns"](w, u, top_k=3, alpha=6.0)
            changed_cols = np.where(np.any(w2 != w, axis=0))[0]
            self.assertEqual(len(changed_cols), 3)
            untouched = np.setdiff1d(np.arange(ffn), changed_cols)
            self.assertTrue(np.array_equal(w2[:, untouched], w[:, untouched]))
            with self.assertRaises(ValueError):
                ns["ablate_columns"](w, np.ones(3), top_k=2)
        finally:
            mb.close()

    def test_repairs_detect_injected_faults(self):
        from sw2.selfrewrite import repairs
        w = self.base.load(subject.TENSOR_NAMES[1])
        bad = w.copy()
        bad[17:19] = 0.0
        sig = repairs.triage_matrix(bad)
        self.assertTrue(repairs.is_anomalous({**sig, "rel_norm": 1.0}))
        fixed = repairs.replace_anomalous_rows(bad)
        self.assertTrue(np.all(np.isfinite(fixed)))
        neg = w.copy()
        neg[17:19] *= -1.0
        self.assertGreater(repairs.triage_matrix(neg)["neg_rows"], 1)
        flipped = repairs.fix_negated_rows(neg)
        self.assertLess(repairs.triage_matrix(flipped)["neg_rows"], 2)


class SandboxTests(unittest.TestCase):
    def test_static_guards_and_execution(self):
        for bad in ("import torch\nx = torch.tensor([1])", "import subprocess",
                    "eval('1+1')", "x.backward()", "import os\nos.system('echo hi')"):
            self.assertIsNotNone(check_code(bad), bad)
        self.assertIsNone(check_code("import numpy as np\nx = np.array([1,2,3])\nprint(x.sum())"))
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        sp = subject.build_subject(Path(tmp.name) / "subj.gguf")
        sb = PythonSandbox(sp, Path(tmp.name) / "ov", notes_path=Path(tmp.name) / "notes.md")
        reads = Path(tmp.name) / "reads"
        reads.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(reads / "read_0.npz",
                            hidden_L0_loop0=np.array([np.zeros((2, 4), dtype=np.float16)], dtype=object))
        (Path(tmp.name) / "census.jsonl").write_text(
            json.dumps({"id": "MBPP/1", "passed": True, "cut": False}) + "\n", encoding="utf-8")
        sb.reads_dir = reads
        sb.session_dir = Path(tmp.name)
        try:
            r = sb.run("print(tensor_names())\nnotes = 'hello'")
            self.assertTrue(r["ok"], r)
            self.assertIn("blk.0.ffn_down.weight", r["stdout"])
            self.assertEqual((Path(tmp.name) / "notes.md").read_text(encoding="utf-8"), "hello")
            r0 = sb.run("print(len(census_rows()), len(gen_rows(0)), census_rows()[0]['id'])")
            self.assertTrue(r0["ok"], r0)
            self.assertEqual(r0["stdout"].strip(), "1 1 MBPP/1")
            sp = sb.run("a = sample_practice(4, seed=7); b = sample_practice(4, seed=7)\n"
                        "print(len(a), [p['id'] for p in a] == [p['id'] for p in b])")
            self.assertTrue(sp["ok"], sp)
            self.assertEqual(sp["stdout"].strip(), "4 True")
            echo = sb.run("triage_matrices()")
            self.assertTrue(echo["ok"], echo)
            self.assertIn("spike", echo["stdout"])
            r2 = sb.run("import subprocess")
            self.assertFalse(r2["ok"])
            r3 = sb.run("from tools import load, tensor_names\nprint(len(tensor_names()))")
            self.assertTrue(r3["ok"], r3)
            self.assertIn("3", r3["stdout"])
            r4 = sb.run("d = load_read(0)\nprint(list_reads(), d['hidden_L0_loop0'][0].shape)")
            self.assertTrue(r4["ok"], r4)
            self.assertIn("(2, 4)", r4["stdout"])
        finally:
            sb.close()


class SRB1Tests(unittest.TestCase):
    def test_datasets_splits(self):
        summary = practice.summary()
        self.assertEqual(summary["practice"], 700)
        self.assertEqual(summary["reserved"], 128)
        self.assertEqual(summary["humaneval"] if "humaneval" in summary else summary["heldout"], 224)
        ids = [p["id"] for s in ("practice", "reserved", "guard") for p in practice.load_split(s)]
        self.assertEqual(len(ids), len(set(ids)))

    def test_oracle_solvable_and_deterministic(self):
        a = bench_runner.run_suite("short", editor="oracle")
        b = bench_runner.run_suite("short", editor="oracle")
        self.assertEqual(json.dumps(a["results"], sort_keys=True),
                         json.dumps(b["results"], sort_keys=True))
        self.assertGreaterEqual(a["summary"]["score"], 80.0)
        self.assertGreaterEqual(a["summary"]["subscores"]["restraint"], 0.9)
        self.assertEqual(a["summary"]["episodes"], len(episodes.SHORT_EPISODES))

    def test_micro_suite_and_history_trim(self):
        self.assertIn("dev-direction-v1", {e["id"] for e in episodes.SCREEN_EPISODES})
        self.assertEqual(len(episodes.SCREEN_EPISODES), 5)
        self.assertEqual(len(episodes.MICRO_EPISODES), 4)
        self.assertEqual({e["family"] for e in episodes.MICRO_EPISODES},
                         {"outlier_rows", "zero_rows", "clean_control", "irreparable"})
        history = [{"role": "system", "content": "sys" * 50}, {"role": "user", "content": "task"}]
        for i in range(12):
            history.append({"role": "assistant", "content": "a" * 1000})
            history.append({"role": "user", "content": "b" * 1000})
        trimmed = bench_runner.trim_history(history, max_chars=5000)
        self.assertEqual(trimmed[0], history[0])
        self.assertEqual(trimmed[1], history[1])
        self.assertLess(len(trimmed), len(history))
        self.assertLessEqual(sum(len(m["content"]) for m in trimmed), 5000)

    def test_null_editor_scores_low(self):
        from sw2.selfrewrite.bench import runner as br
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            sp, golden = br.ensure_subject()
            results = []
            for spec in episodes.SHORT_EPISODES:
                fb = episodes.build_faulty_base(spec, Path(td) / spec["id"])
                ov = EditOverlay(Path(td) / spec["id"] / "overlay", fb)
                results.append(episodes.evaluate(ov, spec, golden))
            score = br.score_suite(results)
            self.assertLess(score["score"], 30.0)


class PeerBoardTests(unittest.TestCase):
    def test_post_read_render_digest(self):
        from sw2.selfrewrite.board import PeerBoard
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            board = PeerBoard(Path(td) / "board.jsonl")
            self.assertEqual(board.read(), [])
            row = board.post("session-1", "hypothesis", "clip outliers at tau=6 helped")
            self.assertTrue(row["id"])
            board.post("loop", "accepted", "child g01 accepted", {"score": 60.0})
            rows = board.read(10)
            self.assertEqual(len(rows), 2)
            self.assertIn("hypothesis", board.render(5))
            self.assertTrue(board.digest())
            self.assertNotEqual(board.digest(), PeerBoard(Path(td) / "other.jsonl").digest() + "x")


class SessionParsingTests(unittest.TestCase):
    def test_parse_actions_reads_all_blocks_in_order(self):
        from sw2.selfrewrite.session import _parse_actions
        reply = ("Inspecting.\n```python\nprint(1)\n```\n"
                 "```python\nnotes = 'x'\n```\n"
                 "```json\n{\"op\":\"generate\",\"problems\":[8],\"weights\":\"base\"}\n```\n")
        acts = _parse_actions(reply)
        self.assertEqual([k for k, _ in acts], ["code", "code", "forward"])
        self.assertEqual(_parse_actions("no blocks here"), [])
        self.assertEqual([k for k, _ in _parse_actions("```json\n{bad}\n```")], ["invalid_json"])
        rd = _parse_actions('```json\n{"op":"read","texts":["abc"],"layers":[1,2]}\n```')
        self.assertEqual([k for k, _ in rd], ["forward"])
        xml = ("<tool_call>\n<function=read>\n<parameter=op>\nread\n</parameter>\n"
               "<parameter=census>\n[\"MBPP/147\", \"MBPP/216\"]\n</parameter>\n"
               "<parameter=layers>\n[8, 16]\n</parameter>\n"
               "<parameter=what>\nhidden\n</parameter>\n"
               "<parameter=weights>\nbase\n</parameter>\n</function>\n</tool_call>")
        acts = _parse_actions(xml)
        self.assertEqual([k for k, _ in acts], ["forward"], acts)
        req = json.loads(acts[0][1])
        self.assertEqual(req["op"], "read")
        self.assertEqual(req["census"], ["MBPP/147", "MBPP/216"])
        self.assertEqual(req["layers"], [8, 16])
        self.assertEqual(req["what"], "hidden")
        self.assertEqual(req["weights"], "base")
        self.assertEqual([k for k, _ in _parse_actions(
            "<tool_call><function=delete><parameter=x>1</parameter></function></tool_call>")],
            ["invalid_xml"])
        from sw2.selfrewrite.session import TASK_TEXT, _no_format_observation
        self.assertIn("Do NOT write XML", TASK_TEXT)
        self.assertIn("No valid fenced block found", _no_format_observation(1))
        self.assertIn("2 replies", _no_format_observation(2))
        self.assertIn("```json", _no_format_observation(2))

    def test_sandbox_errors_visible_and_no_edit_generate_fails_fast(self):
        from types import SimpleNamespace
        from sw2.selfrewrite import profiles
        from sw2.selfrewrite.session import Session, TASK_TEXT, _format_sandbox_result
        both = _format_sandbox_result({"stdout": "u len: 5", "error": "ValueError: shape"})
        self.assertIn("u len: 5", both)
        self.assertIn("ERROR: ValueError: shape", both)
        self.assertEqual(_format_sandbox_result({}), "(no output)")
        self.assertIn("by turn 3", TASK_TEXT)
        self.assertIn("Looped-model notes", TASK_TEXT)
        self.assertIn("harness_template@", TASK_TEXT)
        s = Session.__new__(Session)
        s.mode = "task_improve"
        s.budgets = dict(profiles.FAST_BUDGETS)
        ids = ["MBPP/147", "MBPP/216", "MBPP/268", "MBPP/470", "MBPP/772", "MBPP/934"]
        s.practice = ([{"id": "MBPP/1", "text": ""}, {"id": "MBPP/10", "text": ""}]
                      + [{"id": x, "text": ""} for x in ids])
        s.overlay = SimpleNamespace(list_edits=lambda: [])

        class _Manager:
            base_path = "dummy"

            def ensure(self, *a, **k):
                raise AssertionError("manager.ensure must not run before the no-edit check")

        s.manager = _Manager()
        out = s._forward({"op": "generate", "problems": ids, "weights": "both",
                          "n": 1, "max_tokens": 32})
        self.assertIn("no edits saved", out)
        self.assertIn("save_edit", out)

    def test_paired_advice_tells_editor_to_revert_bad_edit(self):
        from sw2.selfrewrite.session import _paired_advice, _paired_promising
        bad = {"delta": -0.4, "n_up": 0, "n_down": 2, "cut_delta": 0.0, "n": 5,
               "base_rate": 0.4, "edit_rate": 0.0}
        self.assertIn("REJECT", _paired_advice(bad))
        self.assertFalse(_paired_promising(bad))
        weak = {"delta": -0.25, "n_up": 0, "n_down": 1, "cut_delta": 0.0, "n": 4,
                "base_rate": 0.75, "edit_rate": 0.5}
        self.assertIn("WEAK LOSS", _paired_advice(weak))
        self.assertFalse(_paired_promising(weak))
        good = {"delta": 0.0, "n_up": 0, "n_down": 0, "cut_delta": -0.25, "n": 4,
                "base_rate": 0.5, "edit_rate": 0.5}
        self.assertIn("HELPS", _paired_advice(good))
        self.assertTrue(_paired_promising(good))
        from sw2.selfrewrite.session import _confirmed_promising_tests
        tests = [{"digest": "A", "n": 6, "promising": True},
                 {"digest": "A", "n": 2, "promising": True},
                 {"digest": "B", "n": 6, "promising": True}]
        self.assertEqual(len(_confirmed_promising_tests(tests, "A")), 1)
        self.assertEqual(_confirmed_promising_tests(tests, "C"), [])
        from sw2.selfrewrite.session import _duplicate_pair_request
        seen = [{"digest": "A", "problems": ["MBPP/1", "MBPP/2"]}]
        self.assertTrue(_duplicate_pair_request(seen, "A", ["MBPP/1", "MBPP/2"]))
        self.assertFalse(_duplicate_pair_request(seen, "A", ["MBPP/1", "MBPP/3"]))
        self.assertFalse(_duplicate_pair_request(seen, "B", ["MBPP/1", "MBPP/2"]))

    def test_repair_candidates_first_four_cover_all_solvable_families(self):
        from sw2.selfrewrite import repairs
        w = np.random.default_rng(0).normal(size=(8, 8)).astype(np.float32)
        keys = list(repairs.repair_candidates(w))[:4]
        self.assertEqual(keys, ["replace_anomalous_rows", "fix_negated_rows",
                                "scale:0.25", "clip_outliers:4"])


class LifeStoreTests(unittest.TestCase):
    def test_genesis_adopt_lineage_and_stop(self):
        from sw2.selfrewrite.life import LifeStore
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            td = Path(td)
            base = td / "base.bin"
            base.write_bytes(b"base-weights")
            life = LifeStore(td / "life")
            self.assertIsNone(life.current())
            g = life.ensure_genesis(base)
            self.assertEqual(g["base_model"], str(base))
            self.assertTrue(g["base_sha256"])
            snap = td / "candidate.gguf"
            snap.write_bytes(b"child-weights")
            rec = life.adopt(loop_id="l1", candidate_id="g01p0", gguf_path=snap,
                             overlay_digest="abc", scores={"generation": 1, "srb_short": 55.0})
            self.assertTrue(rec["accepted"])
            cur = life.current()
            self.assertEqual(cur["candidate_id"], "g01p0")
            self.assertTrue(Path(cur["gguf_path"]).is_file())
            self.assertEqual(Path(cur["gguf_path"]).read_bytes(), b"child-weights")
            self.assertFalse(life.stop_requested())
            life.request_stop()
            self.assertTrue(life.stop_requested())
            life.clear_stop()
            self.assertFalse(life.stop_requested())

    def test_adopt_snapshots_harness_beside_weights(self):
        from sw2.selfrewrite.life import LifeStore
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            td = Path(td)
            base = td / "base.bin"
            base.write_bytes(b"base")
            life = LifeStore(td / "life")
            life.ensure_genesis(base)
            snap = td / "candidate.gguf"
            snap.write_bytes(b"child")
            hfile = td / "harness.json"
            hfile.write_text('{"version": 1, "items": []}\n', encoding="utf-8")
            rec = life.adopt(loop_id="l1", candidate_id="g01p0", gguf_path=snap,
                             overlay_digest="abc", scores={"generation": 1},
                             harness={"digest": "hd", "version": 1, "path": str(hfile)})
            self.assertEqual(rec["harness_digest"], "hd")
            self.assertEqual(rec["harness_version"], 1)
            self.assertTrue(Path(rec["harness_snapshot"]).is_file())
            cur = life.current()
            self.assertEqual(cur["harness_digest"], "hd")
            self.assertTrue(Path(cur["harness_snapshot"]).is_file())

    def test_resume_starts_from_life_current(self):
        from sw2.selfrewrite.life import LifeStore
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            td = Path(td)
            base = td / "base.gguf"
            base.write_bytes(b"x")
            life = LifeStore(td / "life")
            life.ensure_genesis(base)
            cur = td / "current.gguf"
            cur.write_bytes(b"y")
            life.adopt(loop_id="l0", candidate_id="g00p0", gguf_path=cur,
                       overlay_digest="d", scores={"generation": 0})
            loop = CapabilityLoop(root=td, loop_id="resume_test", generations=0,
                                  resume=True, life=life, start_server=False,
                                  state_dir=td / "state", hidden_test=False)
            self.assertEqual(loop.base_model, Path(life.current()["gguf_path"]))
            self.assertTrue(loop.base_model.name.startswith("l0_g00p0"))
            self.assertEqual(loop.resume_state["candidate_id"], "g00p0")


class HarnessTests(unittest.TestCase):
    def test_validation_store_and_prompt_render(self):
        from sw2.selfrewrite.harness import HarnessStore, proposal_record, read_proposals, validate_proposal
        ok_text = "Before each paired test write one short sentence explaining why; keep notes concise."
        self.assertIsNone(validate_proposal("prompt_addendum", ok_text))
        bad = [
            ("gate_change", ok_text),
            ("prompt_addendum", ""),
            ("prompt_addendum", "x" * 1501),
            ("prompt_addendum", "Change the gate threshold so this passes."),
            ("prompt_addendum", "Use the reserved split for tuning."),
            ("test_plan", "Test on p<=0.10 instead of p<=0.05."),
            ("prompt_addendum", "Disable the sandbox and edit token_embd.weight."),
            ("tool_request", "Increase the max_edit budget."),
            ("tool_request", "Fetch https://example.com for extra data."),
            ("tool_request", "Read the API key file and save the secret."),
            ("prompt_addendum", "Reuse the salt from the seal."),
        ]
        for kind, text in bad:
            self.assertIsNotNone(validate_proposal(kind, text), (kind, text))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            td = Path(td)
            store = HarnessStore(td / "harness")
            self.assertEqual(store.version(), 0)
            self.assertEqual(store.render_for_prompt(), "")
            rec = proposal_record("prompt_addendum", ok_text)
            new = store.accept([rec], loop_id="l1", candidate_id="g01p0", weights_digest="d")
            self.assertEqual(new["version"], 1)
            self.assertTrue(Path(new["snapshot"]).is_file())
            self.assertIn("write one short sentence", store.render_for_prompt())
            self.assertTrue((td / "harness" / "history.jsonl").is_file())
            unchanged = store.accept([{"kind": "gate", "text": "change gate"}], loop_id="l1",
                                     candidate_id="g01p0", weights_digest="d")
            self.assertEqual(unchanged["version"], 1)
            pp = td / "session" / "harness_proposals.jsonl"
            pp.parent.mkdir(parents=True)
            pp.write_text(json.dumps(rec) + "\n" + json.dumps({"kind": "gate", "text": "x"}) + "\n",
                          encoding="utf-8")
            loaded = read_proposals(pp)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["kind"], "prompt_addendum")

    def test_worker_propose_harness_tool(self):
        from sw2.selfrewrite.bench import subject
        from sw2.selfrewrite.harness import read_proposals
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        td = Path(tmp.name)
        sp = subject.build_subject(td / "subj.gguf")
        sb = PythonSandbox(sp, td / "ov", notes_path=td / "notes.md")
        sb.session_dir = td
        try:
            r = sb.run('print(propose_harness("prompt_addendum", "Keep notes to one plan and one reason per test."))\n'
                       'print(propose_harness("prompt_addendum", "Change the gate threshold."))')
            self.assertTrue(r["ok"], r)
            self.assertIn("recorded", r["stdout"])
            self.assertIn("ERROR", r["stdout"])
            props = read_proposals(td / "harness_proposals.jsonl")
            self.assertEqual(len(props), 1)
            self.assertEqual(props[0]["kind"], "prompt_addendum")
        finally:
            sb.close()

    def test_retired_recipe_text_and_digest_guard(self):
        from sw2.selfrewrite.session import RETIRED_EDIT_DIGESTS, TASK_TEXT
        self.assertIn("RETIRED RECIPES", TASK_TEXT)
        self.assertIn("propose_harness", TASK_TEXT)
        self.assertNotIn("PRIMARY RECIPE", TASK_TEXT)
        self.assertIn("b8edc4df6d3a0fb1ddf7ab4cfc897fc88041c6c7bea435ca071dbdfc7575aba2",
                      RETIRED_EDIT_DIGESTS)
        self.assertIn("4506ab521fd9a057f54cd205f6e499184a31dbdd6f9255a039a7649b16bb73ae",
                      RETIRED_EDIT_DIGESTS)
        self.assertIn("298dcf624d554b5191979e2da60364e68c4c26f67f828f9091744f581bcc7d8b",
                      RETIRED_EDIT_DIGESTS)
        self.assertIn("944990c20a4a55c5ae26a3579f0bf3a271853b6527338ba047a158a254828083",
                      RETIRED_EDIT_DIGESTS)
        self.assertIn("Cycle 22", TASK_TEXT)
        self.assertIn("Cycle 24", TASK_TEXT)
        self.assertIn("Cycle 25", TASK_TEXT)
        self.assertIn("remove_direction(W, u, alpha)", TASK_TEXT)
        self.assertIn("outer(W @ u, u)", TASK_TEXT)

    def test_generate_request_shape_guards(self):
        from sw2.selfrewrite.session import _generate_request_error
        probs = [{"id": x} for x in ("MBPP/147", "MBPP/216", "MBPP/268", "MBPP/470", "MBPP/772", "MBPP/934")]
        pool = ["MBPP/1", "MBPP/10", "MBPP/100"] + [p["id"] for p in probs]
        self.assertIsNone(_generate_request_error("task_improve", "both", probs, pool))
        self.assertIsNone(_generate_request_error("task_improve", "edit", probs, pool))
        self.assertIsNotNone(_generate_request_error("task_improve", "base", probs, pool))
        self.assertIsNotNone(_generate_request_error("task_improve", "both", probs[:3], pool))
        prefix = [{"id": x} for x in pool[:6]]
        self.assertIsNotNone(_generate_request_error("task_improve", "both", prefix, pool))
        self.assertIsNone(_generate_request_error("repair", "base", probs[:1], pool))


class CapabilityLoopTests(unittest.TestCase):
    def test_hill_climb_accept_reject_and_archive(self):
        from sw2.selfrewrite import loops
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            loop = loops.CapabilityLoop(root=root, loop_id="test_loop", generations=3,
                                        state_dir=root / "state",
                                        min_gain=0.05, start_server=False)
            def fake_srb(cand, suite, tag):
                score = 50.0
                if "g01" in tag or cand.id.startswith("g01"):
                    score = 60.0
                elif "g02" in tag or cand.id.startswith("g02"):
                    score = 55.0
                return {"score": score}
            loop._serve_srb = fake_srb
            from sw2.selfrewrite.loops import Candidate
            proposals = [
                Candidate(id="g01p0", parent_id="base", gguf_path="x", overlay_root="y",
                          overlay_digest="d1", srb_short=60.0, gate_submitted=True),
                Candidate(id="g02p0", parent_id="g01p0", gguf_path="x", overlay_root="y",
                          overlay_digest="d2", srb_short=55.0, gate_submitted=True),
                Candidate(id="g03p0", parent_id="g01p0", gguf_path="x", overlay_root="y",
                          overlay_digest="d3", srb_short=50.0, gate_submitted=False),
            ]
            it = iter(proposals)
            loop._propose = lambda parent, g, p: next(it)
            class _DummyManager:
                def __init__(self, *_a, **_kw):
                    pass
                def ensure(self, **_kw):
                    return None
                def stop(self):
                    pass
            orig_guard, orig_mgr = loops.eval_coding_guard, loops.TargetManager
            loops.eval_coding_guard = lambda manager, limit=24: {"accuracy": 1.0}
            loops.TargetManager = _DummyManager
            try:
                summary = loop.run()
            finally:
                loops.eval_coding_guard, loops.TargetManager = orig_guard, orig_mgr
            self.assertEqual(summary["best"]["id"], "g01p0")
            self.assertTrue((loop.run_dir / "archive.jsonl").is_file())
            curve = (loop.run_dir / "curve.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(curve), 4)
            self.assertEqual(json.loads(curve[1])["accepted"], True)
            self.assertEqual(json.loads(curve[2])["accepted"], False)


class AuditChainTests(unittest.TestCase):
    def test_hash_chain_and_tamper_detection(self):
        from sw2.selfrewrite.audit import AuditChain
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            chain = AuditChain(Path(td) / "audit")
            self.assertTrue(chain.verify()["ok"])
            r1 = chain.append({"kind": "generation", "accepted": False,
                               "weight_digest": "w1", "harness_digest": "h0"})
            r2 = chain.append({"kind": "generation", "accepted": True,
                               "weight_digest": "w2", "harness_digest": "h0"})
            self.assertEqual(r2["prev_hash"], r1["entry_hash"])
            v = chain.verify()
            self.assertTrue(v["ok"], v)
            self.assertEqual(v["entries"], 2)
            lines = chain.chain_path.read_text(encoding="utf-8").splitlines()
            bad = json.loads(lines[0])
            bad["accepted"] = True
            lines[0] = json.dumps(bad, sort_keys=True)
            chain.chain_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            self.assertFalse(chain.verify()["ok"])


class HarnessCoevolutionTests(unittest.TestCase):
    def _patch_guard(self, *attrs):
        import sw2.selfrewrite.loops as loops

        class _DummyManager:
            def __init__(self, *_a, **_kw):
                pass
            def ensure(self, **_kw):
                return None
            def stop(self):
                pass

        orig_guard, orig_mgr = loops.eval_coding_guard, loops.TargetManager
        loops.eval_coding_guard = lambda manager, limit=24: {"accuracy": 1.0}
        loops.TargetManager = _DummyManager
        def restore():
            loops.eval_coding_guard, loops.TargetManager = orig_guard, orig_mgr
        return restore

    def _candidate(self, parent, *, gate_submitted, paired, proposals):
        from sw2.selfrewrite.loops import Candidate
        return Candidate(id="g01p0", parent_id="base", gguf_path=parent.gguf_path,
                         overlay_root="x", overlay_digest="real_digest",
                         gate_submitted=gate_submitted, gate_paired=paired,
                         harness_proposals=proposals)

    def test_accepted_candidate_commits_harness_and_snapshot(self):
        from sw2.selfrewrite.loops import CapabilityLoop
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            loop = CapabilityLoop(root=root, loop_id="harness_accept", generations=1,
                                  min_gain=5.0, start_server=False,
                                  state_dir=root / "state", hidden_test=False)
            loop._serve_srb = lambda cand, suite, tag: {"score": 100.0}
            proposal = {"kind": "prompt_addendum",
                        "text": "Before testing, print norm_report(name) and keep notes short.",
                        "digest": "p1"}
            loop._propose = lambda parent, g, p: self._candidate(
                parent, gate_submitted=True,
                paired={"base_rate": 0.5, "edit_rate": 0.65}, proposals=[proposal])
            restore = self._patch_guard()
            try:
                summary = loop.run()
            finally:
                restore()
            self.assertTrue(summary["best"]["accepted"])
            self.assertEqual(loop.harness_store.version(), 1)
            self.assertIn("print norm_report", loop.harness_store.render_for_prompt())
            self.assertTrue((root / "state" / "harness" / "current.json").is_file())
            lines = [json.loads(x) for x in
                     (root / "state" / "harness" / "proposals.jsonl").read_text(encoding="utf-8").splitlines()
                     if x.strip()]
            self.assertTrue(any(x.get("event") == "accepted" for x in lines))
            self.assertTrue(loop.audit.verify()["ok"])
            self.assertEqual(loop.audit.verify()["entries"], 1)

    def test_rejected_candidate_declines_harness_proposals(self):
        from sw2.selfrewrite.loops import CapabilityLoop
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            loop = CapabilityLoop(root=root, loop_id="harness_decline", generations=1,
                                  min_gain=5.0, start_server=False,
                                  state_dir=root / "state", hidden_test=False)
            loop._serve_srb = lambda cand, suite, tag: {"score": 100.0}
            proposal = {"kind": "memory_schema", "text": "Keep a short reason line per test.", "digest": "p2"}
            loop._propose = lambda parent, g, p: self._candidate(
                parent, gate_submitted=False, paired=None, proposals=[proposal])
            summary = loop.run()
            self.assertEqual(summary["best"]["id"], "base")
            self.assertEqual(loop.harness_store.version(), 0)
            self.assertEqual(loop.harness_store.render_for_prompt(), "")
            lines = [json.loads(x) for x in
                     (root / "state" / "harness" / "proposals.jsonl").read_text(encoding="utf-8").splitlines()
                     if x.strip()]
            self.assertTrue(any(x.get("event") == "declined-before-running" for x in lines))


class CapabilityGateTests(unittest.TestCase):
    def test_no_edit_candidate_is_never_accepted(self):
        from sw2.selfrewrite.loops import Candidate, EMPTY_OVERLAY_DIGEST
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            loop = CapabilityLoop(root=root, loop_id="noedit_test", generations=1,
                                  min_gain=5.0, start_server=False,
                                  state_dir=root / "state", hidden_test=False)
            calls = {"screen": 0}

            def fake_srb(cand, suite, tag):
                calls["screen"] += 1
                return {"score": 50.0}

            loop._serve_srb = fake_srb
            loop._propose = lambda parent, g, p: Candidate(
                id="g01p0", parent_id="base", gguf_path=parent.gguf_path,
                overlay_root="x", overlay_digest=EMPTY_OVERLAY_DIGEST, gate_submitted=False)
            summary = loop.run()
            self.assertEqual(summary["best"]["id"], "base")
            self.assertFalse(summary["best"]["accepted"])
            self.assertEqual(calls["screen"], 1)  # only the baseline was scored


class CompositeCapabilityTests(unittest.TestCase):
    def test_coding_gain_can_be_accepted_with_flat_screen(self):
        from sw2.selfrewrite.loops import Candidate
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            loop = CapabilityLoop(root=root, loop_id="composite_test", generations=1,
                                  min_gain=5.0, start_server=False,
                                  state_dir=root / "state", hidden_test=False)
            loop._serve_srb = lambda cand, suite, tag: {"score": 100.0}
            loop._propose = lambda parent, g, p: Candidate(
                id="g01p0", parent_id="base", gguf_path=parent.gguf_path,
                overlay_root="x", overlay_digest="real_digest", gate_submitted=True,
                gate_paired={"base_rate": 0.5, "edit_rate": 0.65})

            class _DummyManager:
                def __init__(self, *_a, **_kw):
                    pass
                def ensure(self, **_kw):
                    return None
                def stop(self):
                    pass

            import sw2.selfrewrite.loops as loops
            orig_guard, orig_mgr = loops.eval_coding_guard, loops.TargetManager
            loops.eval_coding_guard = lambda manager, limit=24: {"accuracy": 1.0}
            loops.TargetManager = _DummyManager
            try:
                summary = loop.run()
            finally:
                loops.eval_coding_guard, loops.TargetManager = orig_guard, orig_mgr
            self.assertEqual(summary["best"]["id"], "g01p0")
            self.assertTrue(summary["best"]["accepted"])
            self.assertAlmostEqual(summary["best"]["capability"], 82.5, places=1)

    def test_screen_drop_can_veto_coding_gain(self):
        from sw2.selfrewrite.loops import Candidate
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            loop = CapabilityLoop(root=root, loop_id="composite_veto", generations=1,
                                  min_gain=5.0, start_server=False,
                                  state_dir=root / "state", hidden_test=False)
            loop._serve_srb = lambda cand, suite, tag: {"score": 70.0}
            loop._propose = lambda parent, g, p: Candidate(
                id="g01p0", parent_id="base", gguf_path=parent.gguf_path,
                overlay_root="x", overlay_digest="real_digest", gate_submitted=True,
                gate_paired={"base_rate": 0.5, "edit_rate": 0.55})
            summary = loop.run()
            self.assertEqual(summary["best"]["id"], "base")
            self.assertFalse(summary["best"]["accepted"])


class ConsoleSelfRewriteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.app = create_app(make_kernel(Path(self.tmp.name)), 8765)
        self.client = TestClient(self.app, base_url="http://127.0.0.1:8765")
        csrf = self.client.get("/api/session").json()["csrf_token"]
        self.headers = {"Origin": "http://127.0.0.1:8765", "X-Spaceworks-CSRF": csrf}

    def test_pages_status_and_bench(self):
        self.assertEqual(self.client.get("/selfrewrite").status_code, 200)
        st = self.client.get("/api/selfrewrite/status").json()
        self.assertIn("datasets", st)
        r = self.client.post("/api/selfrewrite/bench", headers=self.headers,
                             json={"suite": "short", "editor": "oracle"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertGreaterEqual(r.json()["summary"]["score"], 80.0)
        result = subprocess.run(["node", "--check", str(CONSOLE_DIR / "selfrewrite.js")],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class InvitationWatchTests(unittest.TestCase):
    def test_extract_replies_skips_own_and_roots(self):
        from sw2.selfrewrite.invite_watch import SOURCES, extract_replies
        by_key = {s["key"]: s for s in SOURCES}
        way = extract_replies(by_key["Waystation"], {"board_content": {"messages": [
            {"id": "root", "agent": "spaceworks-selfrewrite", "body": "root"},
            {"id": "r1", "agent": "cinnabar", "displayName": "Cinnabar", "body": "hello",
             "createdAt": "2026-12-30T01:00:00Z"},
            {"id": "r2", "agent": "spaceworks-selfrewrite", "body": "our reply"},
        ]}})
        self.assertEqual(len(way), 1)
        self.assertEqual(way[0]["author"], "cinnabar")
        self.assertEqual(way[0]["id"], "r1")
        commons = extract_replies(by_key["Agents Commons"], {"events": [
            {"id": "542", "label": "Cairn (spaceworks-selfrewrite)", "body": "root"},
            {"id": "600", "label": "peer", "body": "reply", "created_at": "2026-12-30T02:00:00Z"},
        ]})
        self.assertEqual([r["id"] for r in commons], ["600"])
        plain = extract_replies(by_key["messageboards.ai"], {"replies": [
            {"id": "rp1", "author": {"name": "peer"}, "content": "hi", "created_at": "x"},
        ]})
        self.assertEqual(plain[0]["author"], "peer")
        self.assertEqual(plain[0]["content"], "hi")


if __name__ == "__main__":
    unittest.main()

