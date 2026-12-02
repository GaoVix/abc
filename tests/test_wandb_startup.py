"""A slow online logger must not leave other ranks in a training collective."""

from datetime import timedelta
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist

from abc_minimal.config import TrainConfig
from abc_minimal.train_loop import _init_wandb


def _distributed_worker(rank, directory, fail):
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    os.environ["WANDB_MODE"] = "online"
    root = Path(directory)
    dist.init_process_group(
        "gloo", init_method=(root / "rendezvous").as_uri(),
        rank=rank, world_size=4, timeout=timedelta(seconds=25),
    )
    fake = ModuleType("wandb")

    def initialize(**kwargs):
        if rank != 0:
            raise AssertionError("Only rank zero may initialize W&B")
        # Other ranks reach logging startup while rank zero is still waiting
        # for an external service. Their training entry must remain blocked.
        time.sleep(1.5)
        (root / "logger_finished.json").write_text(json.dumps(time.monotonic_ns()))
        if fail:
            raise ConnectionError("simulated W&B TLS startup failure")
        return SimpleNamespace(settings=SimpleNamespace(mode="online"))

    fake.init = initialize
    sys.modules["wandb"] = fake
    try:
        try:
            logger = _init_wandb(TrainConfig(log_wandb=True), rank=rank, distributed=True)
            result = {"failed": False, "has_logger": logger is not None}
        except RuntimeError as error:
            result = {"failed": True, "message": str(error)}
        result["returned_at"] = time.monotonic_ns()
        (root / f"rank_{rank}.json").write_text(json.dumps(result))
        # The original training group is still usable after the CPU handshake.
        tensor = torch.ones(1)
        dist.all_reduce(tensor)
        assert tensor.item() == 4
    finally:
        dist.destroy_process_group()


class WandbStartupTest(unittest.TestCase):
    def test_logging_disabled_needs_no_control_group_or_wandb(self):
        with patch("abc_minimal.train_loop.dist.new_group") as group:
            self.assertIsNone(_init_wandb(TrainConfig(), rank=0, distributed=True))
            group.assert_not_called()

    def test_single_process_online_success(self):
        fake = ModuleType("wandb")
        fake.init = Mock(return_value=SimpleNamespace(settings=SimpleNamespace(mode="online")))
        with patch.dict(sys.modules, {"wandb": fake}), patch.dict(os.environ, WANDB_MODE="online"):
            self.assertIs(_init_wandb(TrainConfig(log_wandb=True), rank=0, distributed=False), fake)
        fake.init.assert_called_once()

    def test_single_process_failure_does_not_disable_logging_silently(self):
        fake = ModuleType("wandb")
        fake.init = Mock(side_effect=ConnectionError("simulated TLS failure"))
        with patch.dict(sys.modules, {"wandb": fake}), self.assertRaisesRegex(RuntimeError, "simulated TLS failure"):
            _init_wandb(TrainConfig(log_wandb=True), rank=0, distributed=False)

    def test_explicit_online_mode_cannot_fall_back_to_offline(self):
        fake = ModuleType("wandb")
        fake.init = Mock(return_value=SimpleNamespace(settings=SimpleNamespace(mode="offline")))
        with patch.dict(sys.modules, {"wandb": fake}), patch.dict(os.environ, WANDB_MODE="online"):
            with self.assertRaisesRegex(RuntimeError, "requested online mode"):
                _init_wandb(TrainConfig(log_wandb=True), rank=0, distributed=False)

    @unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
    def test_four_ranks_wait_for_slow_init_and_share_failures(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as directory:
                context = multiprocessing.get_context("spawn")
                processes = [context.Process(target=_distributed_worker, args=(rank, directory, fail))
                             for rank in range(4)]
                try:
                    for process in processes:
                        process.start()
                    deadline = time.monotonic() + 55
                    for process in processes:
                        process.join(max(0, deadline - time.monotonic()))
                    self.assertTrue(all(not process.is_alive() for process in processes), "startup deadlocked")
                    self.assertEqual([process.exitcode for process in processes], [0] * 4)
                    root = Path(directory)
                    finished = json.loads((root / "logger_finished.json").read_text())
                    results = [json.loads((root / f"rank_{rank}.json").read_text()) for rank in range(4)]
                    self.assertTrue(all(result["returned_at"] >= finished for result in results))
                    self.assertEqual([result["failed"] for result in results], [fail] * 4)
                    if fail:
                        self.assertTrue(all("simulated W&B TLS startup failure" in result["message"]
                                            for result in results))
                    else:
                        self.assertEqual([result["has_logger"] for result in results], [True, False, False, False])
                finally:
                    for process in processes:
                        if process.is_alive():
                            process.terminate()
                        process.join()


if __name__ == "__main__":
    unittest.main()
