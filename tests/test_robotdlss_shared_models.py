"""Shared preparation concurrency, offline reuse, integrity and recovery."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/prepare_robotdlss_models.py"
spec = importlib.util.spec_from_file_location("abc_shared_models", SCRIPT)
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)

PAYLOADS = {
    "model/config.json": "{}", "model/model.safetensors": "fake-model-weights",
    "flux/model_index.json": "{}", "flux/transformer/config.json": "{}",
    "flux/transformer/diffusion_pytorch_model.safetensors": "fake-flux-weights",
    "flux/vae/config.json": "{}", "flux/vae/diffusion_pytorch_model.safetensors": "fake-vae-weights",
    "flux/scheduler/scheduler_config.json": "{}",
}


def inventory():
    files = {}
    for name, text in PAYLOADS.items():
        content = text.encode()
        kind = "git-sha1" if name.endswith(".json") else "sha256"
        digest = (hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
                  if kind == "git-sha1" else hashlib.sha256(content).hexdigest())
        folder, filename = name.split("/", 1)
        model = next(s for s in shared.SPECS if s["folder"] == folder)
        files[name] = dict(repo=model["repo"], revision=model["revision"], filename=filename,
                           size=len(content), hash_kind=kind, digest=digest)
    return dict(specs=list(shared.SPECS), files=files)


class SharedModelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="abc-shared-weights-")
        self.base = Path(self.temp.name)
        self.root = self.base / "models"
        self.calls = []

    def tearDown(self):
        self.temp.cleanup()

    def fetch(self, root, name, record):
        self.calls.append(name)
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(PAYLOADS[name])

    def test_revisions_match_the_official_renderer_defaults(self):
        from abc_minimal.config import RobotDLSSConfig
        config = RobotDLSSConfig()
        self.assertEqual((shared.SPECS[0]["repo"], shared.SPECS[0]["revision"]),
                         (config.model, config.model_revision))
        self.assertEqual((shared.SPECS[1]["repo"], shared.SPECS[1]["revision"]),
                         (config.flux, config.flux_revision))

    def test_offline_ready_reuse_and_config_hashes(self):
        shared.prepare(self.root, inventory, self.fetch)
        self.assertTrue(shared.ready(self.root))
        self.assertEqual(len(self.calls), len(PAYLOADS))
        def unexpected(*args):
            self.fail("Ready shared weights must not query/download from the network")
        shared.prepare(self.root, unexpected, unexpected)
        self.assertFalse((self.root / ".prepare.lock").exists())

    def test_four_processes_download_each_file_once(self):
        fixture = self.base / "fixture.json"
        fixture.write_text(json.dumps(dict(inventory=inventory(), payloads=PAYLOADS)))
        worker = self.base / "worker.py"
        worker.write_text('''import importlib.util,json,pathlib,sys,time
spec=importlib.util.spec_from_file_location("shared",sys.argv[1])
shared=importlib.util.module_from_spec(spec);spec.loader.exec_module(shared)
root=pathlib.Path(sys.argv[2]);fixture=json.loads(pathlib.Path(sys.argv[3]).read_text())
def fetch(root,name,record):
    with (root.parent/"fetch.jsonl").open("a") as log:log.write(json.dumps(name)+"\\n")
    time.sleep(.04)
    path=root/name;path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(fixture["payloads"][name])
shared.prepare(root,lambda:fixture["inventory"],fetch)
''')
        processes = [subprocess.Popen([sys.executable, str(worker), str(SCRIPT), str(self.root), str(fixture)],
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(4)]
        try:
            for process in processes:
                out, err = process.communicate(timeout=15)
                self.assertEqual(process.returncode, 0, (out, err))
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        names = [json.loads(s) for s in (self.base / "fetch.jsonl").read_text().splitlines()]
        self.assertEqual(sorted(names), sorted(PAYLOADS))
        self.assertTrue(shared.ready(self.root))

    def test_failure_resumes_without_fetching_completed_files(self):
        def interrupted(root, name, record):
            self.fetch(root, name, record)
            raise RuntimeError("network interruption")
        with self.assertRaisesRegex(RuntimeError, "interruption"):
            shared.prepare(self.root, inventory, interrupted)
        self.assertFalse(shared.ready(self.root))
        self.assertFalse((self.root / ".prepare.lock").exists())
        def no_metadata():
            self.fail("Pinned inventory must be reused on resume")
        shared.prepare(self.root, no_metadata, self.fetch)
        self.assertEqual(sorted(self.calls), sorted(PAYLOADS))

    def test_checksum_failure_never_publishes_ready(self):
        def corrupt(root, name, record):
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x" * record["size"])
        with self.assertRaisesRegex(RuntimeError, "verification failed"):
            shared.prepare(self.root, inventory, corrupt)
        self.assertFalse((self.root / "ready.json").exists())
        self.assertFalse((self.root / ".prepare.lock").exists())

    def test_only_corrupt_file_is_refetched_and_mtime_only_change_needs_no_network(self):
        shared.prepare(self.root, inventory, self.fetch)
        target = self.root / "model/model.safetensors"
        target.write_bytes(b"x" * target.stat().st_size)
        self.assertFalse(shared.ready(self.root))
        self.calls.clear()
        shared.prepare(self.root, inventory, self.fetch)
        self.assertEqual(self.calls, ["model/model.safetensors"])
        self.calls.clear()
        stat = target.stat()
        os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000))
        shared.prepare(self.root, inventory, self.fetch)
        self.assertEqual(self.calls, [])

    def test_stale_owner_recovery_and_lost_owner_cannot_publish(self):
        self.root.mkdir()
        lock = self.root / ".prepare.lock"
        lock.mkdir()
        owner = lock / "owner.json"
        owner.write_text(json.dumps(dict(token="dead", host="other-node", pid=123)))
        old = time.time() - 1000
        os.utime(owner, (old, old))
        with shared.shared_lease(self.root, stale_after=.1, heartbeat_every=.01, poll_every=.01) as owned:
            owned()
            time.sleep(.03)
            self.assertGreater((lock / "owner.json").stat().st_mtime, old)
        self.assertFalse(lock.exists())
        self.assertEqual(len(list(self.root.glob(".prepare.stale-*"))), 1)
        with shared.shared_lease(self.root, heartbeat_every=.01) as owned:
            lock.rename(self.root / "moved-owner")
            lock.mkdir()
            replacement = dict(token="replacement", host="other-node", pid=456)
            (lock / "owner.json").write_text(json.dumps(replacement))
            time.sleep(.03)
            with self.assertRaisesRegex(RuntimeError, "lease was lost"):
                owned()
        self.assertEqual(json.loads((lock / "owner.json").read_text()), replacement)


if __name__ == "__main__":
    unittest.main()
