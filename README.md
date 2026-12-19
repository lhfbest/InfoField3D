# InfoField3D
**Paper:** [InfoField3D: Differentiable Information Field for Embodied Task-Oriented View Planning](https://arxiv.org/abs/2611.29230)

**Where should a camera look from to best observe a task?** InfoField3D turns a task-weighted surface into a differentiable function of the camera's 3D position.

[Paper](https://arxiv.org/abs/2611.29230) · [Demo](https://lhfbest.github.io/InfoField3D/)  
Huan Lyu · Yawei Luo — ReLER Lab, Zhejiang University

## Implementation Notes

This repository provides a further optimized implementation of InfoField3D. These improvements enable efficient viewpoint optimization even on CPUs, without requiring a dedicated GPU. An optional CUDA backend is also provided. The current implementation prioritizes algorithmic clarity, accessibility, and ease of integration. Substantial opportunities for further optimization remain on both CPU and GPU architectures.

## Installation

From the project directory (Python 3.10+):

~~~bash
python -m pip install -r requirements.txt
~~~

## Demo

Run `uv run example.py` or `uv run query.py` on a computer with an OpenGL 3.3 display.

## Use your own point cloud

```python
from infofield3d import build_scene, value_and_gradient, recommend

scene = build_scene(points, normals, areas)
field = scene.condition(relevance)
value, gradient = value_and_gradient(xyz, field)
position, score = recommend(field, bounds, exclude=(center, radius))
```

Use positions in metres, outward normals (both `N × 3`), and positive sample areas in m² (`N`). Supply nonnegative relevance per point (`N`) or per point and task role (`N × K`). Each role needs positive mass. For a new task, reuse the scene and call `condition` again.

`bounds` gives three XYZ ranges; `exclude` is an optional `(center, radius)` ball. Keep candidate positions away from source centers. By default, `recommend` uses SHGO with SLSQP refinement; pass `start=xyz` for local SLSQP.

## Choosing a backend

Start with CPU for interactive, one-camera queries. An accelerated CPU backend and a CUDA backend are optional; performance depends on the workload and hardware.

## Optional accelerated CPU

The default NumPy implementation needs no compiler. For larger fields, build the optional double-precision ray integrator from the project directory on Linux with GCC and OpenMP.

```bash
g++ -O3 -fno-math-errno -ffp-contract=off -fopenmp -fPIC -shared fast.cpp -o rays.so
```

For your own task, pass `cpu_query(field, threads=16)` from `fast_cpu.py` to `recommend`; choose the thread count for your machine. Treat the field as immutable and call `scene.condition` again after changing weights.

## Optional CUDA

Requires a CUDA-enabled build of PyTorch. A CUDA Graph is captured once per field for serial reuse.

```python
from if3d_cuda import cuda_query

query = cuda_query(field)
position, score = recommend(query, bounds, exclude=(center, radius))
```

This repository covers field construction, querying and viewpoint search. Reconstruction, VLM reasoning and the benchmark datasets are external to the example.

## Citation and assets

Huan Lyu and Yawei Luo. [InfoField3D: Differentiable Information Field for Embodied Task-Oriented View Planning](https://arxiv.org/abs/2611.29230). arXiv:2611.29230, 2026.

```bibtex
@misc{lyu2026infofield3ddifferentiableinformationfield,
      title={InfoField3D: Differentiable Information Field for Embodied Task-Oriented View Planning}, 
      author={Huan Lyu and Yawei Luo},
      year={2026},
      eprint={2611.29230},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2611.29230}, 
}
```


The [MIT license](LICENSE) covers the source code. The example point clouds, scene geometry and materials come from the authors' experiments in [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO). Third-party assets retain their original terms.

The static display asset was exported from the authors’ LIBERO tabletop scene with its robot, fixtures and object textures. It is separate from the optimizer and is not covered by the code license. Check upstream asset terms before redistribution.
