"""Submission must publish a readable log before the worker can start."""
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest


REPO = Path(__file__).resolve().parents[1]
LAUNCHER = REPO / "scripts/start_dit_visual_shortcut_audit.sh"


class AuditSubmissionTests(unittest.TestCase):
    def wait_for(self, predicate):
        deadline = time.monotonic() + 5
        while not predicate():
            if time.monotonic() > deadline:
                self.fail("detached stub did not finish within five seconds")
            time.sleep(.01)

    def test_readable_log_at_submission_then_persistent_failure(self):
        with tempfile.TemporaryDirectory(prefix="dit_audit_log_test_") as directory:
            root = Path(directory)
            checkpoint = root / "model.pt"
            checkpoint.write_text("process stub, not a model")
            stub = root / "python_stub"
            stub.write_text('#!/usr/bin/env bash\n'
                            'while [[ ! -e "$AUDIT_STUB_RELEASE" ]]; do sleep .01; done\n'
                            'printf "stub failure visible\\n"\nexit 23\n')
            stub.chmod(0o755)
            # No worker output is allowed until after the caller has returned
            # and opened the advertised log. The audit itself is not invoked.
            for index in range(20):
                output = root / f"run_{index}"
                release = root / f"release_{index}"
                env = dict(os.environ, ABC_PYTHON=str(stub), AUDIT_OUTPUT_DIR=str(output),
                           AUDIT_STUB_RELEASE=str(release))
                script = "scripts/audit_dit_libero_noise.py" if index % 2 else "scripts/audit_dit_visual_shortcuts.py"
                env["ABC_AUDIT_SCRIPT"] = script
                result = subprocess.run(["bash", str(LAUNCHER), str(checkpoint)],
                                        env=env, text=True, capture_output=True, check=True)
                self.assertIn(f"LOG={output}/audit.log", result.stdout)
                log = output / "audit.log"
                try:
                    with log.open() as stream:
                        self.assertEqual(stream.read(), "")
                finally:
                    release.touch()
                self.wait_for(lambda: (output / "exit_code").exists())
                self.assertEqual((output / "exit_code").read_text().strip(), "23")
                self.assertIn("stub failure visible", log.read_text())
                self.assertIn("Audit ended: exit_code=23", log.read_text())
                self.assertIn('"$PYTHON" "$AUDIT_SCRIPT"', (output / "run.sh").read_text())


if __name__ == "__main__":
    unittest.main()
