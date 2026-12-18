"""Tabletop field visualization, independent of camera movement limits."""
import numpy as np
from scipy.ndimage import zoom

TABLE_Z = 0.900

def preview_grid(bounds):
    x, y, z = [np.linspace(lo, hi, 10) for lo, hi in bounds]
    if z[0] > TABLE_Z:
        # Preserve every original sample and evaluate the near-table slab separately.
        z = np.r_[TABLE_Z, (TABLE_Z + z[0]) / 2, z]
    return np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1)


def particles(grid, field):
    values = zoom(field, 3, order=1)
    indices = np.indices(values.shape).reshape(3, -1).T
    jitter = np.random.default_rng(1).uniform(-.48, .48, indices.shape)
    uvw = np.clip((indices + jitter) / (np.array(values.shape) - 1), 0, 1)
    xyz = grid[0, 0, 0] + uvw * (grid[-1, -1, -1] - grid[0, 0, 0])
    z = grid[0, 0, :, 2]
    xyz[:, 2] = np.interp(uvw[:, 2] * (len(z) - 1), np.arange(len(z)), z)
    return xyz, values.ravel() / max(1.e-12, field.max())
