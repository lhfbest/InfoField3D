# InfoField3D
**Paper:** [InfoField3D: Differentiable Information Field for Embodied Task-Oriented View Planning](https://arxiv.org/abs/2611.29230)

**Where should a camera look from to best observe a task?** InfoField3D turns a task-weighted surface into a differentiable function of the camera's 3D position.

[Paper](https://arxiv.org/abs/2611.29230) · [Core](infofield3d.py) · [Example](example.py) · [MIT](LICENSE) · [Interactive Demo](https://lhfbest.github.io/InfoField3D/)  
Huan Lyu · Yawei Luo — ReLER Lab, Zhejiang University

[![The two runs share one scene. The drawer favors a frontal view and the bowl and plate favor a top view.](assets/overview.jpg)](https://lhfbest.github.io/InfoField3D/)

## Implementation Notes

This repository provides a streamlined and further optimized implementation of InfoField3D, developed after the experiments reported in the paper.

The implementation preserves the core mathematical formulation of the differentiable information field, while introducing additional computational optimizations, including polynomial precomputation, efficient Gaussian integration, and CPU parallelization.

These improvements enable efficient viewpoint optimization even on CPUs, without requiring a dedicated GPU. An optional CUDA backend is also provided.

Implementation details and numerical results may differ from those reported in the paper.

## Start with the examples

Run `uv run query.py` on a computer with an OpenGL 3.3 display. Alternatively install `python -m pip install -r requirements-query.txt` and run `python query.py`.

1. **Open the middle drawer** starts automatically. Follow the camera path and compare the three handles in the RGB view.
2. Select **Bowl on plate** to see how the camera finds a view that includes both objects. Click either card to run the search again, or press **1** or **2**.

Drag the cloud to rotate it. Drag the RGB image to set the starting camera. Press **Optimize** to repeat the search from there. Both examples use the original fixed task weights in tabletop.npz and run locally without the text model. Use `python example.py --no-gui` to compute both results without a window.

### Advanced · Custom semantic query

Select **Advanced** at the bottom of the examples panel. First use downloads the [MiniLM encoder and tokenizer](https://huggingface.co/Xenova/all-MiniLM-L6-v2) (about 23 MB, SHA-256 checked). The model runs locally on CPU.

Type a short English phrase such as `coffee pot handle`. Add another phrase and adjust the relative weights. Press Enter to optimize. **Back to examples** returns to the last example and keeps your custom inputs for the current session. An explicit `--target` opens the advanced view directly.

For numerical results after installing the query requirements, run

```bash
python query.py --no-gui --target "book" 60 --target "bowl" 40
python inspect_query.py "coffee pot handle" --out response.csv --points response.npz
python bench_parts.py
```

### What the semantic vectors represent

[View the surface atlas](captions/index.html) locally to inspect two images of each patch together with its [caption](captions/regions.jsonl). Geometry, normals and RGB cues determine the partition automatically. A vision-language assistant reviewed the highlighted views and spatial layout, then wrote one English description per patch. The assistant knew example queries and refined some captions after inspecting responses. This is a curated scene demonstration. It cannot establish blind generalization or automatic caption quality on new scenes.

The workspace crop (z > 0.835 m) retains 176 of 178 patches. For 38 unassigned samples we used the nearest assigned sample in the same geometric group. Each of 143,565 points indexes one normalized 384-dimensional caption embedding. Points in a patch share a vector. These features are text embeddings of visual descriptions. They do not come from an internal visual layer of the assistant.

[semantics.py](semantics.py) encodes each full phrase with the same MiniLM model. With unit rows F and Q and nonnegative user weights w summing to one, the raw relevance is

```python
scores = (F @ Q.T) @ w
point_scores = scores[region]
```

There are no keyword routes, per-object priors or additional retrieval models. The planner needs nonnegative surface weights. It applies exp((score − 1) / 0.03) and normalizes by surface area. The temperature controls concentration. Regional mass combines density with patch area, so the largest region mass can differ from the highest dot product. The preview uses a precomputed 10 × 10 × 12 grid basis. Two extra layers at 0.900 and 1.025 m extend the visualization to the tabletop. The camera search retains its original lower limit of 1.15 m. The continuous search evaluates the conditioned field and its derivatives at runtime.

`inspect_query.py` verifies the expanded product in blocks. In its NPZ export, `features[region] @ query` reproduces `dot` to floating-point precision. `bench_parts.py` checks mixtures and preview samples and writes vector_runs.csv. Timing excludes startup, model loading and rendering.

**Limits.** All queries yield relative scores, including names of absent objects. A large normalized mass cannot confirm presence. Patches may mix parts. The local view search may leave the target occluded even when retrieval succeeds. The bundled captions apply only to this scene.

### Rebuild the bundled index

Work in a copy with the query dependencies and a working graphics context. Run

```bash
python index_scene.py
python regions.py patches
```

Compare the numbered views against the atlas before using the bundled captions. Rendering differences may change patch IDs. For a changed partition, update the JSONL pairs of patch ID and caption and rebuild the atlas before sharing. Run `python pack_index.py patches` to regenerate assets/parts.npz. Caption authorship is an offline step external to these scripts.

## Original two-task demo

From the extracted folder, run the following command with [uv](https://docs.astral.sh/uv/). It installs the Python dependencies in an isolated environment on first use.

```bash
uv run example.py
```

Or use Python 3.10+ with pip in a virtual environment.

```bash
python -m pip install -r requirements.txt
python example.py
```

### Explore the scene

- **Left panel** — drag to orbit the cloud. Scroll to zoom. This changes only your view of the 3D scene.
- **Right panel** — drag the RGB view to move the starting camera around the table. Scroll to change its distance. The camera stays in the example box and outside the exclusion sphere.
- **Optimize** runs a fresh search from your chosen start. Clicking either task runs the corresponding optimizer again from that same start. **Reset** restores the default start and overview.
- **Show result** jumps to the selected view. Drag the progress bar to inspect the current run. The 2.6-second animation is for display only.

Shortcuts: **1** and **2** select a task, **Enter** runs the search, **Space** skips or reruns it, **R** resets the view, and **Esc** closes the window.

The default solver uses the CPU. The desktop renderer needs an OpenGL 3.3 display, including compatible integrated graphics. CUDA is optional. For numerical results alone use `python example.py --no-gui`. To save a comparison image use `python example.py --save views.png`. On Linux without a display the snapshot command uses the simpler CPU point renderer.

### What runs locally

- `example.py` builds the geometry and binds two supplied weight vectors once. Each optimization uses the continuous field, analytic gradients and local SLSQP. Different starts can reach different local solutions.
- `viewer.py` and `graphics.py` sample a 10 × 10 × 12 grid per task at startup and interpolate it for the heat map. The white path connects feasible improvements from the optimizer callback. The yellow guide indicates the direction of the active display segment. Interpolation is illustrative and does not plan collision-free motion.
- `assets/tabletop.npz` supplies the optimizer's points and task weights. `assets/surface.npz` supplies a denser point cloud for the left panel. The right panel renders a textured, static triangle mesh in `assets/studio.npz` at the current camera position. The visual framing turns toward the weighted target and zooms in during the move. Only position is optimized. No video or stored solution is needed.

This compact Figure 3 example uses approximate sample areas, a box with an exclusion sphere and a camera aimed at the weighted target centroid. It omits the training-view prior. The selected positions can differ from the original experiment. The example ends at view selection. It requires no language model, robot policy, videos or server.

## Use your own point cloud

```python
from infofield3d import build_scene, value_and_gradient, recommend

scene = build_scene(points, normals, areas)
field = scene.condition(relevance)
value, gradient = value_and_gradient(xyz, field)
position, score = recommend(field, bounds, exclude=(center, radius))
```

Use positions in metres, outward normals (both `N × 3`), and positive sample areas in m² (`N`). Supply nonnegative relevance per point (`N`) or per point and task role (`N × K`). Each role needs positive mass. For a new task, reuse the scene and call `condition` again.

- **Geometry** — Principal-axis splits form local units. Spherical harmonics encode their directional response. Finite Gaussian line integrals model occlusion, including by surfaces with zero task weight.
- **Scoring** — Each role is normalized by its area-weighted mass. The geometric mean rewards views that cover all roles. The query returns the score and analytic XYZ gradient. The experimental setting smoothly caps optical depth (scale 3, exponent 4). Use `tau0=np.inf` in `value_and_gradient` for uncapped attenuation.
- **Search** — Give three pairs of XYZ bounds and an optional exclusion ball. Keep candidate positions away from source centers. The default solver uses SHGO with SLSQP refinement. Passing `start=xyz` runs local SLSQP.

## Choosing a backend

Start with the CPU for interactive, one-camera requests. In our two examples the compiled CPU backend returned views faster than the hybrid CUDA backend. CUDA also outperformed the default NumPy CPU implementation. Performance depends on field size, CPU parallelism and driver overhead.

CUDA evaluates scores and gradients on the GPU while SciPy runs the solver on the CPU. Each query synchronizes the two. Large fields with many independent ray integrals can make GPU execution worthwhile. Benchmark on your own hardware. The current API processes one camera position at a time.

## Optional accelerated CPU

The default NumPy implementation needs no compiler. For larger fields, build the optional double-precision ray integrator from the project directory on Linux with GCC and OpenMP.

```bash
g++ -O3 -fno-math-errno -ffp-contract=off -fopenmp -fPIC -shared fast.cpp -o rays.so
python example.py --native
```

To use this backend with your own task, pass `cpu_query(field, threads=16)` from `fast_cpu.py` to `recommend`. Small fields run serially. For large fields, choose the thread count for your machine. The Linux benchmark used `OMP_PLACES=cores`, `OMP_PROC_BIND=close`, `OMP_WAIT_POLICY=ACTIVE` and single-threaded BLAS. Active waiting can occupy cores between queries. Leave it disabled on shared desktops.

The field caches polynomial coefficients and their derivatives. Treat it as immutable and call `scene.condition` again after changing weights. Global search uses an optional SciPy SHGO internal interface to reuse graph vertex keys. The accelerated path was tested with SciPy 1.18.1. Without the interface it falls back to public `shgo`. The two local desktop tasks use public SLSQP throughout.

## Optional CUDA

With a CUDA-enabled build of PyTorch, run `python example.py --cuda`. The optional backend captures a CUDA Graph once per field for serial reuse.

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


The MIT license covers the source code. The example point clouds, scene geometry and materials come from the authors' experiments in [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO). Third-party assets retain their original terms.

The static display asset was exported from the authors’ LIBERO tabletop scene with its robot, fixtures and object textures. It is separate from the optimizer and is not covered by the code license. Check upstream asset terms before redistribution.
