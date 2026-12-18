# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.24", "scipy>=1.11", "pillow>=9.2", "matplotlib>=3.7", "moderngl>=5.10", "glfw>=2.7"]
# ///
"""Compute two task-specific viewpoints for the same tabletop."""
from pathlib import Path
import argparse

import numpy as np
from infofield3d import build_scene, recommend, value_and_gradient


ASSETS = Path(__file__).parent / "assets"
TASKS = ("Open the middle drawer", "Place the bowl on the plate")
BOUNDS = np.array([[-0.62, 0.68], [-0.62, 0.68], [1.15, 2.16]])
BALL = (np.array([0., 0., 1.]), 0.55)
START = np.array([0.658613, 0., 1.61035])


def tabletop():
    with np.load(ASSETS / "tabletop.npz") as data:
        region = data["region"]
        # Dense target samples supplement the uniformly thinned context.
        areas = np.where(region == 0, 0.016**2, 0.004**2)
        scene = build_scene(data["points"], data["normals"], areas, region, max_units=200)
        return scene, data["points"], data["weights"].T


def bind(scene, weights, cuda=False, native=False):
    field = scene.condition(weights)
    def query(p):
        return value_and_gradient(p, field)

    if cuda:
        from if3d_cuda import cuda_query
        query = cuda_query(field)

    elif native:
        from fast_cpu import cpu_query
        query = cpu_query(field)

    return query


def solve(query, start):
    steps = [start.copy()]
    position, score = recommend(query, BOUNDS, exclude=BALL, start=start,
                                callback=lambda p: steps.append(p.copy()))
    # SLSQP may report trial points rejected by its subsequent line search.
    path = [steps[0]]
    best = query(path[0])[0]
    for p in steps[1:]:
        v = query(p)[0]
        if (best < v < score and np.linalg.norm(p - BALL[0]) >= BALL[1]
                and np.all((p >= BOUNDS[:,0]) & (p <= BOUNDS[:,1]))):
            path.append(p)
            best = v
    path.append(position)
    return np.array(path), score


def search(scene, weights, cuda=False, start=START, native=False):
    query = bind(scene, weights, cuda, native)
    return (query, *solve(query, start))


def headless():
    import os, sys
    return (sys.platform.startswith("linux") and not
            (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--native", action="store_true", help="use the compiled OpenMP backend")
    backend.add_argument("--cuda", action="store_true", help="use the optional PyTorch backend")
    parser.add_argument("--no-gui", action="store_true", help="print camera positions only")
    parser.add_argument("--save", type=Path, help="save a side-by-side PNG instead of opening a window")
    args = parser.parse_args()
    scene, points, tasks = tabletop()
    queries = [bind(scene, weights, args.cuda, args.native) for weights in tasks]
    if args.no_gui:
        for label, query in zip(TASKS, queries):
            path, score = solve(query, START)
            print(f"{label}    xyz = {path[-1].round(3)}    score = {score:.4f}")
    elif args.save and headless():
        from snapshot import show
        results = []
        for query, weights in zip(queries, tasks):
            path, _ = solve(query, START)
            results.append((query, path, weights))
        show(points, results, TASKS, BOUNDS, BALL, args.save)
    else:
        from viewer import show
        show(points, tasks, queries, solve, TASKS, BOUNDS, BALL, START, args.save)
