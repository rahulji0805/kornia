"""Compare a branch with its base on MPS: python bench_mps.py nms|masks BASE [DEVICE], from the kornia checkout."""

import statistics
import subprocess
import sys
import time
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd()))
import kornia.geometry.bbox as new_bbox  # noqa: E402
import kornia.geometry.boxes as new_boxes  # noqa: E402

KIND, BASE = sys.argv[1:3]
DEVICE = sys.argv[3] if len(sys.argv) > 3 else "mps"


def load_old(name):
    source = subprocess.run(
        ["git", "show", f"{BASE}:kornia/geometry/{name}.py"], check=True, capture_output=True, encoding="utf-8"
    ).stdout
    module = types.ModuleType(f"kornia.geometry._{name}_before")
    module.__package__ = "kornia.geometry"
    sys.modules[module.__name__] = module
    exec(compile(source, f"{name}_before.py", "exec"), module.__dict__)
    return module


def sync():
    if DEVICE == "mps":
        torch.mps.synchronize()
    elif DEVICE == "cuda":
        torch.cuda.synchronize()


def time_ms(fn):
    sync()
    start = time.perf_counter()
    fn()
    sync()
    return (time.perf_counter() - start) * 1e3


def compare(old, new):
    """Median times of alternating calls, for at most about 3 s per case."""
    for fn in (old, new, old, new):
        fn()
    before, after = [], []
    begin = time.perf_counter()
    while len(before) < 101 and (len(before) < 9 or time.perf_counter() - begin < 3):
        before.append(time_ms(old))
        after.append(time_ms(new))
    b, a = statistics.median(before), statistics.median(after)
    return f"{b:.2f} → {a:.2f} | {b / a:.2f}x | {len(before)}"


def driver_mb(fn):
    """Growth of the memory that Metal gives to PyTorch, from an empty cache. torch.mps has no peak counter."""
    if DEVICE == "cuda":  # CUDA has a peak counter
        sync()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        fn()
        return f"{(torch.cuda.max_memory_allocated() - start) / 2**20:.1f}"
    if DEVICE != "mps":
        return "-"
    sync()
    torch.mps.empty_cache()
    start = torch.mps.driver_allocated_memory()
    fn()
    sync()
    return f"{(torch.mps.driver_allocated_memory() - start) / 2**20:.1f}"


def spread(n, size):
    gen = torch.Generator().manual_seed(n + size)
    corner = torch.rand(n, 2, generator=gen) * 640
    extent = torch.rand(n, 2, generator=gen) * size + 1
    return torch.cat([corner, corner + extent], 1).to(DEVICE), torch.rand(n, generator=gen).to(DEVICE)


def clustered(n):
    """Many candidates around 30 objects, as a detector returns before NMS."""
    gen = torch.Generator().manual_seed(n)
    corner, extent = torch.rand(30, 2, generator=gen) * 600, torch.rand(30, 2, generator=gen) * 200 + 30
    pick = torch.randint(30, (n,), generator=gen)
    x1y1 = corner[pick] + 4 * torch.randn(n, 2, generator=gen)
    x2y2 = x1y1 + extent[pick] + 4 * torch.randn(n, 2, generator=gen)
    return torch.cat([x1y1, x2y2], 1).to(DEVICE), torch.rand(n, generator=gen).to(DEVICE)


def one_object(n):
    """All boxes overlap, so the highest-scored one suppresses the rest."""
    torch.manual_seed(12)
    xy = torch.rand(n, 2) * 4
    return torch.cat([xy, xy + 32], -1).to(DEVICE), torch.rand(n).to(DEVICE)


def grouped(objects, n):
    """All candidates of an object score higher than those of the next object."""
    gen = torch.Generator().manual_seed(n)
    index = torch.arange(objects).repeat_interleave(n // objects)
    xy = torch.rand(len(index), 2, generator=gen) * 4 + 100 * torch.stack([index % 10, index // 10], -1)
    return torch.cat([xy, xy + 32], -1).to(DEVICE), (torch.rand(len(index), generator=gen) - 2 * index).to(DEVICE)


def random_boxes(n, size):
    gen = torch.Generator().manual_seed(n)
    extent = torch.tensor(size, dtype=torch.float32)
    low = torch.rand(n, len(size), generator=gen) * extent * 0.7
    high = low + 1 + torch.rand(n, len(size), generator=gen) * extent * 0.5
    return torch.cat([low, high], -1).to(DEVICE)


def nms():
    old = load_old("bbox").nms
    memory = "Peak memory" if DEVICE == "cuda" else "Driver memory growth"
    print(f"| Boxes | Kept | Before → after (ms) | Speedup | Runs | Same indices | {memory} (MB), before → after |")
    print("|---|---|---|---|---|---|---|")
    cases = [("spread", n, s) for n, s in ((0, 150), (1, 150), (10, 150), (100, 150), (750, 150), (2000, 300))]
    cases += [("clustered", n, None) for n in (100, 1000, 8732, 25200, 100000)]
    cases += [("one object", n, None) for n in (32, 1000)]
    cases += [("grouped scores", 1000, objects) for objects in (2, 9, 12, 40)]
    for kind, n, size in cases:
        boxes, scores = {
            "spread": lambda: spread(n, size),
            "clustered": lambda: clustered(n),
            "one object": lambda: one_object(n),
            "grouped scores": lambda: grouped(size, n),
        }[kind]()

        def f_old(boxes=boxes, scores=scores):
            return old(boxes, scores, 0.5)

        def f_new(boxes=boxes, scores=scores):
            return new_bbox.nms(boxes, scores, 0.5)

        kept = f_new()
        same = torch.equal(f_old().cpu(), kept.cpu())
        times = compare(f_old, f_new)
        print(f"| {kind} {n} | {len(kept)} | {times} | {same} | {driver_mb(f_old)} → {driver_mb(f_new)} |", flush=True)


def masks():
    old = load_old("boxes")
    print("| Call | Boxes | Mask size | Before → after (ms) | Speedup | Runs | Same masks |")
    print("|---|---|---|---|---|---|---|")
    cases = [("Boxes", n, s) for s in ((64, 64), (640, 480)) for n in (0, 1, 8, 64)]
    cases += [("Boxes3D", n, s) for s in ((32, 32, 32), (128, 128, 64)) for n in (0, 1, 8, 64)]
    for cls, n, size in cases:
        data, mode, args = random_boxes(n, size), "xyzxyz" if len(size) == 3 else "xyxy", size[::-1]
        before = getattr(old, cls).from_tensor(data, mode=mode)
        after = getattr(new_boxes, cls).from_tensor(data, mode=mode)

        def f_old(boxes=before, args=args):
            return boxes.to_mask(*args)

        def f_new(boxes=after, args=args):
            return boxes.to_mask(*args)

        same = torch.equal(f_old().cpu(), f_new().cpu())
        print(f"| {cls} | {n} | {'x'.join(map(str, args))} | {compare(f_old, f_new)} | {same} |", flush=True)


print(f"\ntorch {torch.__version__}, Python {sys.version.split()[0]}, device {DEVICE}, base {BASE}\n")
{"nms": nms, "masks": masks}[KIND]()
