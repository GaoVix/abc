"""Missing node-local EGL must fail before a slow dependency/model import."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    "robotdlss_egl_check", Path(__file__).resolve().parents[1] / "scripts/check_robotdlss_eval_env.py"
)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


class EglPreflightTests(unittest.TestCase):
    def test_missing_loader_explains_per_container_system_dependency(self):
        with patch.object(checker.ctypes.util, "find_library", return_value=None):
            error = checker.egl_loader_error()
        self.assertIn("libegl1 libegl-mesa0", error)
        self.assertIn("each evaluation container", error)
        self.assertIn("shared Python .venv", error)

    def test_broken_loader_reports_dynamic_linker_failure(self):
        with patch.object(checker.ctypes.util, "find_library", return_value="libEGL.so.1"), \
             patch.object(checker.ctypes, "CDLL", side_effect=OSError("missing transitive library")):
            error = checker.egl_loader_error()
        self.assertIn("missing transitive library", error)

    def test_loadable_library_does_not_request_a_rendering_context(self):
        with patch.object(checker.ctypes.util, "find_library", return_value="libEGL.so.1"), \
             patch.object(checker.ctypes, "CDLL", return_value=object()):
            self.assertIsNone(checker.egl_loader_error())

    def test_missing_egl_stops_before_dependency_imports(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            checkpoint.write_bytes(b"fixture")
            with patch.object(checker, "egl_loader_error", return_value="EGL missing"), \
                 patch.object(checker.importlib, "import_module") as import_module:
                errors = checker.check(checkpoint, 0)
        self.assertIn("EGL missing", errors)
        import_module.assert_not_called()


if __name__ == "__main__":
    unittest.main()
