"""CPU point rendering for the tabletop example."""
from pathlib import Path
import numpy as np
from field_grid import preview_grid, particles
from scipy.ndimage import minimum_filter, gaussian_filter
from PIL import Image, ImageDraw, ImageFilter

SIZE = 480
BG = (9, 20, 35)
MINT = (101, 243, 204)
AMBER = (255, 184, 66)


def unit(v):
    return v / np.linalg.norm(v)


class Cloud:
    def __init__(self):
        with np.load(Path(__file__).parent / "assets" / "surface.npz") as data:
            self.p = data["xyz_mm"] / 1000.
            self.rgb = data["rgb"]

    def camera(self, eye, target):
        d = unit(target - eye)
        tilt = np.clip((-d[2] - .73) / .21, 0, 1)
        right = unit(np.cross(d, [-tilt, -.12*tilt, 1]))
        x, y, z = ((self.p - eye) @ np.array([-right, np.cross(d, right), d]).T).T
        focal = 1.58 * SIZE
        ok = (z > .035) & (np.maximum(abs(x), abs(y)) * focal < (SIZE / 2 - 1) * z)
        u, v = (SIZE / 2 + focal * np.array([x[ok], y[ok]]) / z[ok]).astype(int)
        # A packed depth / vertex index is a CPU z-buffer for small point splats.
        n = len(self.p)
        depth = np.full((SIZE, SIZE), 2**31-1, np.int32)
        np.minimum.at(depth, (v, u), np.int32(z[ok]*3000)*n + np.flatnonzero(ok))
        img = np.full((SIZE, SIZE, 3), BG, np.uint8)
        wide = minimum_filter(depth, 17)
        near = minimum_filter(depth, 8)
        nearest = np.where(near - wide < n * 70, near, wide)
        seen = nearest < 2**31 - 1
        img[seen] = self.rgb[nearest[seen] % n]
        return np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(.85)))


def project(p):
    axis = unit(np.array([1., .86, .91]))
    side = unit(np.cross([0, 0, 1], axis))
    basis = np.array([side, np.cross(side, axis), axis])
    return (p - [-.03, .025, 1.34]) @ basis.T * (SIZE * .49) + SIZE / 2


def cloud_view(cloud, points, weights):
    x, y, z = project(cloud.p).T
    idx = np.argsort(z)
    y, x = y[idx].astype(int), x[idx].astype(int)
    img = np.zeros((SIZE, SIZE, 3), np.float32)
    bright = np.where(cloud.p[:, 2] < .91, .19, .68)
    img[y, x] = (np.array([100, 188, 245]) * bright[idx, None] *
                 (.43 + cloud.rgb[idx].mean(1)[:, None] / 255))
    img += gaussian_filter(img, (2, 2, 0)) * .49 + BG
    mask = weights > 0
    x, y, _ = project(points[mask]).astype(int).T
    heat = np.zeros((SIZE, SIZE))
    np.maximum.at(heat, (y, x), weights[mask] / weights.max())
    hot = np.clip(gaussian_filter(heat, 1.8) * 7, 0, 1)
    img *= 1 - hot[:, :, None]
    img += hot[:, :, None] * [255, 121, 14] + gaussian_filter(hot, 4)[:, :, None] * [150, 35, 0]
    return Image.fromarray(img.clip(0, 255).astype('uint8'))


def volume(query, bounds, ball):
    samples = preview_grid(bounds)
    field = np.array([query(p)[0] for p in samples.reshape(-1, 3)]).reshape(samples.shape[:3])
    xyz, level = particles(samples, field)
    legal = np.linalg.norm(xyz-ball[0], axis=1) >= ball[1]
    colors = np.array([[33, 76, 140], [21, 166, 236], [54, 229, 205],
                       [229, 231, 101], [255, 138, 48], [255, 75, 32]])
    rgb = np.stack([np.interp(level, np.linspace(0, 1, len(v)), v) for v in colors.T], 1)
    x, y, _ = project(xyz).astype(int).T
    inside = (x >= 0) & (x < SIZE) & (y >= 0) & (y < SIZE)

    def layer(mask):
        heat = np.zeros((SIZE, SIZE, 3), np.float32)
        np.add.at(heat, (y[mask], x[mask]), rgb[mask] * (.2 + level[mask, None]))
        return gaussian_filter(heat, (.8, .8, 0)) * 2.6
    return layer(inside), layer(inside & legal)


class View:
    def __init__(self, cloud, points, plan, bounds, ball):
        query, self.path, weights = plan
        self.cloud = cloud
        self.aim = np.average(points, axis=0, weights=weights)
        self.surface = cloud_view(cloud, points, weights)
        self.full, self.feasible = volume(query, bounds, ball)
        length = np.r_[0, np.linalg.norm(np.diff(self.path, axis=0), axis=1).cumsum()]
        self.arc = length / max(length[-1], 1e-12)
        self.initial = self.cloud.camera(self.path[0], [0, 0, 1])

    def frame(self, fraction):
        u = 1. if fraction >= 1 else np.clip((fraction - .34) / .66, 0, 1)
        t = u*u*(3-2*u)
        eye = np.array([np.interp(t, self.arc, v) for v in self.path.T])
        focus = np.clip(u * 5, 0, 1)
        target = (1-focus) * np.array([0, 0, 1]) + focus * self.aim
        right = self.cloud.camera(eye, target) if u else self.initial
        alpha = np.clip((fraction-.10)/.05, 0, 1)
        mix = np.clip((fraction-.212)/.04, 0, 1)
        opacity = alpha * (1 - .77 * np.clip(u * 6, 0, 1))
        rgb = np.asarray(self.surface) + opacity*((1-mix)*self.full + mix*self.feasible)
        left = Image.fromarray(rgb.clip(0, 255).astype('uint8'))
        if fraction >= .34:
            draw = ImageDraw.Draw(left)
            path = project(np.vstack((self.path[self.arc<t], eye)))[:, :2].ravel().tolist()
            if len(path) >= 4:
                draw.line(path, BG, 6)
                draw.line(path, 'white', 3)
            end = np.array(path[-2:])
            f = unit(project(target)[:2] - end)
            tip = end + f * 23
            wing = np.array([-f[1], f[0]]) * 10
            outline = np.array([end, tip+wing, tip-wing, end]).ravel().tolist()
            draw.line(outline, BG, 4)
            draw.line(outline, MINT, 2)
            for (x, y), color in [(path[:2], '#6bacff'), (path[-2:], AMBER if fraction < 1 else MINT)]:
                draw.ellipse((x-6, y-6, x+6, y+6), color, BG, 2)
        return np.asarray(left), right


def show(points, plans, labels, bounds, ball, save):
    import matplotlib
    if save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"toolbar": "none", "figure.facecolor": "#060f1e",
                         "text.color": "#ebf4ff", "font.size": 11})
    cloud = Cloud()
    views = [View(cloud, points, plan, bounds, ball) for plan in plans]
    if save or plt.get_backend().lower() == "agg":
        fig, axes = plt.subplots(2, 4, figsize=(14, 8), layout="constrained")
        for row, view, name in zip(axes, views, labels):
            a, _ = view.frame(0)
            b, _ = view.frame(.19)
            c, d = view.frame(1)
            for ax, im, label in zip(row, (a, b, c, d),
                                     (name, "Information field", "Search path", "Selected view")):
                ax.imshow(im)
                ax.axis("off")
                ax.set_title(label, color="#75eaca" if ax == row[0] else "#d9e9f7", pad=9)
        fig.suptitle("InfoField3D    /    Task-oriented view planning", weight="bold", fontsize=17)
        out = save or "infofield3d.png"
        fig.savefig(out, dpi=145)
        print(f"Saved {out}")
        plt.close(fig)
        return
