"""Check four-GPU compiler/cache compatibility without loading training data/models."""

import os
from pathlib import Path
import tempfile
from multiprocessing.connection import Listener

import torch


def operation(x, weight):
    z = torch.nn.functional.layer_norm(x @ weight, (weight.shape[1],))
    return (z.sin() + torch.rand_like(z) * 0.001).square().mean()


def main():
    rank = int(os.environ.get('LOCAL_RANK', '0'))
    if int(os.environ.get('WORLD_SIZE', '1')) != 4 or torch.cuda.device_count() < 4:
        raise SystemExit('Run with torchrun --standalone --nproc-per-node 4 on the H100 node')
    from torch._inductor.codecache import cache_dir

    cache = Path(cache_dir()).resolve()
    if not cache.is_relative_to(Path('/tmp').resolve()):
        raise SystemExit(f'Compiler cache is not node-local /tmp: {cache}; inspect TORCHINDUCTOR_CACHE_DIR')
    triton = os.environ.get('TRITON_CACHE_DIR')
    if triton and not Path(triton).resolve().is_relative_to(Path('/tmp').resolve()):
        raise SystemExit(f'Triton cache is not node-local /tmp: {triton}; inspect TRITON_CACHE_DIR')
    if tempfile.gettempdir() != '/tmp':
        raise SystemExit(f'Worker temporary directory is not /tmp: {tempfile.gettempdir()}')
    with Listener(family='AF_UNIX') as listener:
        if not Path(listener.address).is_relative_to('/tmp'):
            raise SystemExit('Worker IPC socket is not under /tmp')

    torch.cuda.set_device(rank)
    x = torch.randn(32, 128, device=f'cuda:{rank}', requires_grad=True)
    weight = torch.randn(128, 128, device=f'cuda:{rank}', requires_grad=True)
    compiled = torch.compile(operation, fullgraph=True)
    for _ in range(2):
        value = compiled(x, weight)
        value.backward()
        if not all(torch.isfinite(t).all().item() for t in (value, x.grad, weight.grad)):
            raise RuntimeError('Nonfinite result in compiler compatibility check')
        x.grad = weight.grad = None
    torch.cuda.synchronize()
    print(f'PASS: GPU {rank}: IPC, compiled forward/backward and cache read/write; cache={cache}', flush=True)


if __name__ == '__main__':
    main()
