"""Optional CUDA Graph backend. Warm up once per field, then query serially."""

import numpy as np
import torch

from infofield3d import Field, _evaluate


def cuda_query(field, *, fuse=False, tau0=3.0):
    """Capture a fixed field on the current GPU. The callback owns reusable buffers."""
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA build of PyTorch and an NVIDIA GPU are required")
    if not tau0 > 0:
        raise ValueError("Expected a positive optical depth cap")
    gpu = Field(**{k: torch.as_tensor(v, device="cuda") if isinstance(v, np.ndarray) else v
                   for k, v in vars(field).items()})
    host = torch.empty(3, dtype=torch.float64, pin_memory=True)
    out = torch.empty(4, dtype=torch.float64, pin_memory=True)
    xyz = gpu.sources[0] + 1.0

    def evaluate():
        score, grad = _evaluate(xyz, gpu, tau0, 4.0, torch)
        return torch.cat((score.reshape(1), grad))

    kernel = torch.compile(evaluate, fullgraph=True) if fuse else evaluate
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            kernel()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    host.zero_()
    with torch.cuda.graph(graph, stream=stream):
        xyz.copy_(host, non_blocking=True)
        packed = kernel()
        out.copy_(packed, non_blocking=True)
    host_np, out_np = host.numpy(), out.numpy()

    def query(x):
        x = np.asarray(x, dtype=float)
        if x.shape != (3,) or not np.isfinite(x).all() or np.any(np.all(field.sources == x, 1)):
            raise ValueError("Expected a finite XYZ position distinct from all sources")
        host_np[:] = x
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        return float(out_np[0]), out_np[1:].copy()

    # The graph stores addresses. Keep every captured input alive for its lifetime.
    query.inputs = gpu, kernel, host, out, packed
    return query
