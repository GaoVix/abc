"""Prepare pinned official weights once in shared storage, without loading CUDA."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fnmatch
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import socket
import threading
import time
import uuid

SPECS = (
    dict(folder="model", repo="allenai/RobotDLSS", revision="221554f2e46e4896d3dfb2d02c756de5589b7c1c",
         patterns=["config.json", "model.safetensors"]),
    dict(folder="flux", repo="black-forest-labs/FLUX.2-klein-4B",
         revision="e7b7dc27f91deacad38e78976d1f2b499d76a294",
         patterns=["model_index.json", "transformer/*", "vae/*", "scheduler/*"]),
)


def log(message):
    print(f"[shared-models] {message}", flush=True)


def write_json(path, value):
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temp.open("w") as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def safe_file(root, relative):
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe model filename: {relative}")
    return root / relative


def digest(path, kind):
    hasher = hashlib.new("sha1" if kind == "git-sha1" else "sha256")
    if kind == "git-sha1":
        hasher.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def matches(path, record):
    return (path.is_file() and path.stat().st_size == record["size"]
            and digest(path, record["hash_kind"]) == record["digest"])


def layout_ready(root):
    required = ("model/config.json", "model/model.safetensors", "flux/model_index.json",
                "flux/transformer/config.json", "flux/vae/config.json", "flux/scheduler/scheduler_config.json")
    if any(not (root / name).is_file() or not (root / name).stat().st_size for name in required):
        return False
    return all(any(p.stat().st_size for p in (root / "flux" / sub).glob("*.safetensors"))
               for sub in ("transformer", "vae"))


def ready(root):
    """Fast, offline reuse: hashes were verified once before publishing ready.json."""
    manifest = read_json(root / "ready.json")
    if not manifest or manifest.get("specs") != list(SPECS) or not layout_ready(root):
        return False
    try:
        if not manifest["files"]:
            return False
        for relative, record in manifest["files"].items():
            stat = safe_file(root, relative).stat()
            if (stat.st_size, stat.st_mtime_ns) != (record["size"], record["mtime_ns"]):
                return False
        return True
    except (OSError, KeyError, ValueError):
        return False


@contextmanager
def shared_lease(root, stale_after=900., heartbeat_every=15., poll_every=1.):
    """Atomic mkdir is visible across nodes, unlike process-local locks.

    A heartbeat lets another node resume after a failed node stops renewing its
    lease. A resumed former owner cannot publish completion under a lost lease.
    """
    lock = root / ".prepare.lock"
    token = uuid.uuid4().hex
    last_log = 0.
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            if ready(root):
                yield None
                return
            try:
                owner_path = lock / "owner.json"
                stamp = owner_path.stat().st_mtime if owner_path.exists() else lock.stat().st_mtime
                if time.time() - stamp > stale_after:
                    stale = root / (".prepare.stale-" + uuid.uuid4().hex)
                    lock.rename(stale)
                    log(f"Expired downloader lease retained at {stale}; resuming preparation")
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() - last_log >= 30.:
                log("Waiting for the shared downloader; no model download in this process")
                last_log = time.monotonic()
            time.sleep(poll_every)
    owner_path = lock / "owner.json"
    owner_bytes = json.dumps(dict(token=token, host=socket.gethostname(), pid=os.getpid())).encode()
    owner_path.write_bytes(owner_bytes)
    descriptor = os.open(owner_path, os.O_WRONLY)
    stop, lost = threading.Event(), threading.Event()

    def owned():
        return (read_json(lock / "owner.json") or {}).get("token") == token

    def assert_owned():
        if lost.is_set() or not owned():
            raise RuntimeError("Shared model preparation lease was lost; completion was not published")

    def heartbeat():
        while not stop.wait(heartbeat_every):
            try:
                if not owned():
                    lost.set()
                    return
                # The descriptor follows this owner's file even after takeover;
                # an old process can never touch the new owner's heartbeat.
                os.pwrite(descriptor, owner_bytes, 0)
                os.fsync(descriptor)
            except OSError:
                lost.set()
                return

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        yield assert_owned
    finally:
        stop.set()
        thread.join(timeout=5)
        os.close(descriptor)
        if owned():
            owner_path.unlink()
            lock.rmdir()


def remote_inventory():
    from huggingface_hub import HfApi

    files = {}
    for spec in SPECS:
        info = HfApi().model_info(spec["repo"], revision=spec["revision"], files_metadata=True)
        for sibling in info.siblings:
            name = sibling.rfilename
            if not any(fnmatch.fnmatch(name, pattern) for pattern in spec["patterns"]):
                continue
            lfs = sibling.lfs
            sha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
            value = sha or sibling.blob_id
            if not value or not sibling.size:
                raise RuntimeError(f"Missing official file size/hash: {spec['repo']}/{name}")
            files[f"{spec['folder']}/{name}"] = dict(repo=spec["repo"], revision=spec["revision"],
                filename=name, size=int(sibling.size), hash_kind="sha256" if sha else "git-sha1", digest=value)
    if not files:
        raise RuntimeError("The pinned Hugging Face repositories returned no model files")
    return dict(specs=list(SPECS), files=files)


def fetch_file(root, relative, record):
    from huggingface_hub import hf_hub_download

    folder = relative.split("/", 1)[0]
    target = safe_file(root, relative)
    # local_dir stores real files in shared storage, without a second complete
    # node-local Hub blob cache. Partial downloads remain resumable there.
    hf_hub_download(repo_id=record["repo"], filename=record["filename"], revision=record["revision"],
                    local_dir=str(root / folder), force_download=target.exists())


def prepare(root, inventory_fn=None, fetch_fn=None):
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if ready(root):
        log(f"Reusing verified shared weights: {root}")
        return root
    with shared_lease(root) as assert_owned:
        if assert_owned is None or ready(root):
            log(f"Reusing verified shared weights: {root}")
            return root
        inventory = read_json(root / "inventory.json")
        if not inventory or inventory.get("specs") != list(SPECS):
            inventory = (inventory_fn or remote_inventory)()
            assert_owned()
            write_json(root / "inventory.json", inventory)
        records = {}
        for relative, record in inventory["files"].items():
            assert_owned()
            target = safe_file(root, relative)
            if not matches(target, record):
                log(f"Downloading {relative} ({record['size']:,} bytes)")
                (fetch_fn or fetch_file)(root, relative, record)
                if not matches(target, record):
                    raise RuntimeError(f"Official size/hash verification failed: {target}")
            if target.suffix == ".json":
                if not isinstance(json.loads(target.read_text()), dict):
                    raise RuntimeError(f"Invalid model config: {target}")
            stat = target.stat()
            records[relative] = {**record, "mtime_ns": stat.st_mtime_ns}
        if not layout_ready(root):
            raise RuntimeError("The pinned shared model layout is incomplete; ready.json was not published")
        assert_owned()
        write_json(root / "ready.json", dict(specs=list(SPECS), files=records))
        log(f"Official weights verified and ready for all nodes: {root}")
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root)


if __name__ == "__main__":
    main()
