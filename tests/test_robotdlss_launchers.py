"""Single-card node launchers must preserve full horizons and use local GPU 0."""
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import tyro

from abc_minimal.config import SimEvalConfig

ROOT = Path(__file__).resolve().parents[1]


class SingleNodeLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="abc-single-node-")
        self.root = Path(self.temp.name)
        for name in ("eval_robotdlss.sh", "eval_policy.py", *(f"evals{i}.sh" for i in range(4))):
            shutil.copy2(ROOT / name, self.root / name)
        self.checkpoint = self.root / "checkpoint.pt"
        self.checkpoint.write_text("stub")
        self.receipt = self.root / "commands.jsonl"
        self.python = self.root / "python"
        self.python.write_text(f"#!{sys.executable}\n" + '''import json,os,sys
args=sys.argv[1:]
if args and args[0]=="-u":args=args[1:]
with open(os.environ["RECEIPT"], "a") as f:
    f.write(json.dumps(dict(args=args,gpu=os.environ["GPU_ID"],
        checkpoint=os.environ.get("CHECKPOINT"),
        output_base=os.environ.get("ROBOTDLSS_OUTPUT_BASE")))+"\\n")
if args[0].endswith("check_robotdlss_eval_env.py"):
    sys.exit(int(os.environ.get("PREFLIGHT_EXIT", "0")))
if args[0].endswith("prepare_robotdlss_models.py"):
    sys.exit(int(os.environ.get("MODELS_EXIT", "0")))
''')
        self.python.chmod(0o755)
        # Inherited settings from earlier multi-GPU/short tests must not leak.
        self.env = dict(os.environ, CHECKPOINT=str(self.checkpoint), ABC_PYTHON=str(self.python),
                        ROBOTDLSS_OUTPUT_BASE=str(self.root / "output"), RECEIPT=str(self.receipt),
                        GPU_ID="3", NUM_WORLDS="1", NUM_CHUNKS="3", ROBOTDLSS_FOREGROUND="1",
                        ROBOTDLSS_SHARED_MODELS_DIR=str(self.root / "shared_models"))

    def tearDown(self):
        self.temp.cleanup()

    def test_all_four_public_defaults_select_the_historical_real_only_policy(self):
        # Exercise the real shell launchers without inherited CHECKPOINT/output
        # overrides; the fixture captures the handoff without loading any model.
        (self.root / "eval_robotdlss.sh").write_text(
            '#!/usr/bin/env bash\n"$ABC_PYTHON" --capture-defaults "$@"\n'
        )
        env = dict(self.env)
        env.pop("CHECKPOINT")
        env.pop("ROBOTDLSS_OUTPUT_BASE")
        for group in range(4):
            subprocess.run(["bash", f"evals{group}.sh"], cwd=self.root,
                           env=env, check=True, capture_output=True)
        rows = [json.loads(line) for line in self.receipt.read_text().splitlines()]
        captures = [row for row in rows if row["args"][0] == "--capture-defaults"]
        self.assertEqual(len(captures), 4)
        checkpoint = ("/data/dit_three_stage_filtered_cape_wrists_topavg_noise40_"
                      "real_only_bs88_20261129_175736/100000.pt")
        for group, row in enumerate(captures):
            self.assertEqual(row["checkpoint"], checkpoint)
            self.assertEqual(row["output_base"], "/data/abc_robotdlss_eval_real_only")
            self.assertEqual(row["args"][1], str(group))
        for row in rows:
            if row["args"][0].endswith("check_robotdlss_eval_env.py"):
                self.assertEqual(row["args"][row["args"].index("--checkpoint") + 1], checkpoint)

    def test_all_four_groups_use_gpu_zero_and_original_full_inference(self):
        for group in range(4):
            subprocess.run(["bash", f"evals{group}.sh"], cwd=self.root, env=self.env,
                           check=True, capture_output=True, text=True)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            codes = list((self.root / "output").rglob("exit_code"))
            if len(codes) == 20:
                break
            time.sleep(.05)
        self.assertEqual(len(codes), 20)
        self.assertTrue(all(p.read_text().strip() == "0" for p in codes))
        rows = [json.loads(s) for s in self.receipt.read_text().splitlines()]
        checks = [r for r in rows if r["args"][0].endswith("check_robotdlss_eval_env.py")]
        evals = [r for r in rows if r["args"][0] == "eval_policy.py"]
        self.assertEqual(len(checks), 4)
        self.assertEqual(len(evals), 20)
        preparations = [r for r in rows if r["args"][0].endswith("prepare_robotdlss_models.py")]
        self.assertEqual(len(preparations), 4)
        for row in preparations:
            self.assertEqual(row["args"][-2:], ["--root", str(self.root / "shared_models")])
        for row in checks:
            self.assertEqual(row["args"][-2:], ["--gpu-id", "0"])
        actual_seeds = {i: [] for i in range(4)}
        for row in evals:
            config = tyro.cli(SimEvalConfig, args=row["args"][1:], console_outputs=False)
            self.assertEqual(config.gpu_id, 0)
            self.assertEqual(row["gpu"], "0")
            self.assertEqual((config.num_worlds, config.num_chunks), (100, 236))
            self.assertEqual(config.checkpoint, str(self.checkpoint))
            self.assertEqual((config.execute_chunk_dim, config.diffusion_steps), (15, 10))
            self.assertTrue(config.deterministic_inference)
            self.assertFalse(config.fast_inference)
            self.assertTrue(config.rtc and config.model.use_cape and config.robotdlss.enabled)
            self.assertEqual((config.rtc_prefix_length, config.rtc_inference_lead_steps), (4, 4))
            self.assertEqual(config.robotdlss.short_side, 512)
            self.assertEqual(config.robotdlss.model, str(self.root / "shared_models/model"))
            self.assertEqual(config.robotdlss.flux, str(self.root / "shared_models/flux"))
            group = int(re.search(r"eval_robotdlss_group([0-3])_", config.output_dir)[1])
            actual_seeds[group].append(config.policy_seed)
        for group in range(4):
            source = (ROOT / f"eval{group}.sh").read_text()
            expected = [int(x) for x in re.search(r"seeds=\((.*?)\)", source, re.S)[1].split()]
            self.assertEqual(actual_seeds[group], expected)

    def test_preflight_failure_stops_before_eval_submission(self):
        result = subprocess.run(["bash", "evals0.sh"], cwd=self.root,
                                env=dict(self.env, PREFLIGHT_EXIT="7"), capture_output=True)
        self.assertEqual(result.returncode, 7)
        rows = [json.loads(s) for s in self.receipt.read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["args"][0].endswith("check_robotdlss_eval_env.py"))
        self.assertFalse((self.root / "output").exists())

    def test_audited_resume_preserves_later_seeds_and_all_other_settings(self):
        entry = self.root / 'audit.py'
        entry.write_text('# test entrypoint; fake python captures argv\n')
        env = dict(self.env, ABC_EVAL_SCRIPT=str(entry), ROBOTDLSS_RESUME_POLICY_SEED='2107183402',
                   ROBOTDLSS_RESUME_FIRST_WORLD='14')
        subprocess.run(['bash', 'evals0.sh'], cwd=self.root, env=env, check=True, capture_output=True)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            codes = list((self.root / 'output').rglob('exit_code'))
            if len(codes) == 4: break
            time.sleep(.05)
        self.assertEqual(len(codes), 4)
        rows = [json.loads(s) for s in self.receipt.read_text().splitlines()]
        configs = [tyro.cli(SimEvalConfig, args=r['args'][1:], console_outputs=False)
                   for r in rows if r['args'][0] == str(entry)]
        self.assertEqual([c.policy_seed for c in configs], [2107183402, 636244850, 1004037165, 1548170658])
        self.assertEqual(configs[0].world_indices, tuple(range(14, 100)))
        self.assertTrue(all(c.world_indices is None for c in configs[1:]))
        for c in configs:
            self.assertEqual((c.num_worlds, c.num_chunks, c.diffusion_steps, c.execute_chunk_dim), (100, 236, 10, 15))
            self.assertTrue(c.deterministic_inference and c.rtc and c.robotdlss.enabled)
            self.assertFalse(c.fast_inference)

    def test_model_preparation_failure_stops_all_seed_submissions(self):
        result = subprocess.run(["bash", "evals0.sh"], cwd=self.root,
                                env=dict(self.env, MODELS_EXIT="9"), capture_output=True, check=True)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            status = list((self.root / "output").glob("*.log.exit_code"))
            if status:
                break
            time.sleep(.05)
        self.assertEqual(len(status), 1)
        self.assertEqual(status[0].read_text().strip(), "9")
        rows = [json.loads(s) for s in self.receipt.read_text().splitlines()]
        self.assertFalse(any(r["args"][0] == "eval_policy.py" for r in rows))

    def test_checker_reports_missing_environment_and_checkpoint_without_loading_weights(self):
        spec = importlib.util.spec_from_file_location("abc_eval_env_check", ROOT / "scripts/check_robotdlss_eval_env.py")
        checker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(checker)
        with patch.object(checker, "egl_loader_error", return_value=None), \
             patch.object(checker.importlib, "import_module", side_effect=ImportError("missing package")):
            errors = checker.check(self.root / "missing.pt", 0)
        self.assertTrue(any("Checkpoint missing" in s for s in errors))
        self.assertTrue(any("Cannot use robotdlss" in s for s in errors))
        self.assertTrue(any("requirements-robotdlss.txt" in s for s in errors))


if __name__ == "__main__":
    unittest.main()
