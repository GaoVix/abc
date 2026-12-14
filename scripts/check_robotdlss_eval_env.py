"""Small read-only preflight for the single-node RobotDLSS eval launchers."""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import importlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
INSTALL = "uv pip install --python .venv/bin/python -r requirements-robotdlss.txt"
DEPENDENCIES = (
    ("torch", "torch", "2.6", None),
    ("numpy", "numpy", "1.26", None),
    ("robotdlss", "robotdlss", "0.2.1", None),
    ("diffusers", "diffusers", "0.39", None),
    ("transformers", "transformers", "4.57", "5"),
    ("peft", "peft", "0.17", None),
    ("safetensors", "safetensors", "0.4", None),
    ("huggingface_hub", "huggingface-hub", "0.34", None),
    ("cv2", "opencv-python-headless", "4.9", None),
    ("jaxtyping", "jaxtyping", "0.2.30", None),
    ("yaml", "PyYAML", "6", None),
)


def egl_loader_error() -> str | None:
    """Check the node-local loader without creating a GL/CUDA context."""
    try:
        library = ctypes.util.find_library("EGL")
        if library:
            ctypes.CDLL(library)
            return None
        detail = "libEGL was not found"
    except OSError as exc:
        detail = str(exc)
    return (f"EGL loader unavailable on this node: {detail}. On Ubuntu install "
            "libegl1 libegl-mesa0 in each evaluation container; the shared Python "
            ".venv does not provide these system libraries.")


def check(checkpoint: Path, gpu_id: int) -> list[str]:
    print("[env] Checking checkpoint and bundled references...", flush=True)
    errors = []
    if sys.version_info < (3, 11):
        errors.append("Use the existing ABC environment with Python >= 3.11")
    checkpoint = checkpoint.expanduser()
    print(f"[env] Policy checkpoint: {checkpoint}", flush=True)
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        errors.append(f"Checkpoint missing/empty on this node: {checkpoint}")
    refs = ROOT / "assets/robotdlss/dishrack"
    try:
        entries = json.loads((refs / "refs.json").read_text())["refs"]
        for ref in entries:
            for key in ("file", "mask", "iid_map"):
                if key in ref:
                    path = refs / ref[key]
                    if not path.is_file() or path.stat().st_size == 0:
                        errors.append(f"Reference missing/empty: {path}")
    except (OSError, ValueError, KeyError) as exc:
        errors.append(f"Bundled references unavailable; update the CaPE branch: {exc}")
    print("[env] Checking this container's EGL loader...", flush=True)
    egl_error = egl_loader_error()
    if egl_error:
        return [*errors, egl_error]
    try:
        from packaging.version import Version
    except ImportError:
        errors.append(f"Python dependencies not installed. Run: {INSTALL}")
        return errors
    modules = {}
    for module, distribution, minimum, maximum in DEPENDENCIES:
        print(f"[env] Importing {module}...", flush=True)
        try:
            modules[module] = importlib.import_module(module)
            # Also accept a source checkout exposed through PYTHONPATH, and
            # ABC's existing full opencv-python rather than its headless wheel.
            try:
                version = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                version = modules[module].__version__
            if Version(version) < Version(minimum) or (maximum and Version(version) >= Version(maximum)):
                errors.append(f"Unsupported {distribution} {version}; need >= {minimum}"
                              + (f", < {maximum}" if maximum else ""))
        except Exception as exc:
            errors.append(f"Cannot use {module}: {type(exc).__name__}: {exc}")
    torch = modules.get("torch")
    if torch is not None:
        print(f"[env] Checking CUDA GPU {gpu_id}...", flush=True)
        try:
            if not torch.cuda.is_available() or not 0 <= gpu_id < torch.cuda.device_count():
                errors.append(f"CUDA GPU {gpu_id} is unavailable in this node's ABC Python")
            else:
                print(f"[env] Python {sys.version.split()[0]}; torch {torch.__version__}; "
                      f"CUDA {torch.version.cuda}; GPU {gpu_id}: {torch.cuda.get_device_name(gpu_id)}", flush=True)
        except Exception as exc:
            errors.append(f"CUDA initialization failed: {exc}")
    if "robotdlss" in modules:
        print("[env] Checking the official RobotDLSS streaming entrypoint...", flush=True)
        try:
            from robotdlss._core.stream_memory import stream
            if "frame_at" not in inspect.signature(stream).parameters:
                errors.append("RobotDLSS does not provide the pinned official streaming entrypoint")
        except Exception as exc:
            errors.append(f"Cannot import RobotDLSS streaming path: {exc}")
    if any("Cannot use" in x or "Unsupported" in x or "RobotDLSS" in x for x in errors):
        errors.append(f"Install the pinned optional dependencies in this node: {INSTALL}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gpu-id", type=int, default=0)
    args = parser.parse_args()
    errors = check(args.checkpoint, args.gpu_id)
    if errors:
        for error in errors:
            print(f"[env] ERROR: {error}", file=sys.stderr)
        return 1
    print("[env] Dependencies, GPU, checkpoint and reference files ready.", flush=True)
    print("[env] No weights were downloaded by this check; evals0-3 prepare/reuse shared official models "
          "in the detached group job.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
