"""person_cam.py - finds people in a camera picture (used by people_check.py).

YOLOX-tiny, trained on everyday photos; runs on the mini PC's processor, no
internet. Needs the folder hx_vision next to this file.
"""
import glob
import os
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = 416
DARK = 8                       # average brightness (0-255) below this: too dark to trust


def _load():
    try:
        import onnxruntime
        return onnxruntime
    except ImportError:
        lib = os.path.join(HERE, "hx_vision", "lib")
        if not os.path.isdir(os.path.join(lib, "onnxruntime")):
            whl = glob.glob(os.path.join(HERE, "hx_vision", "onnxruntime*.whl"))
            if not whl:
                raise RuntimeError("folder hx_vision is missing next to person_cam.py")
            with zipfile.ZipFile(whl[0]) as z:
                z.extractall(lib)
        sys.path.insert(0, lib)
        import onnxruntime
        return onnxruntime


def _resize(img, h, w):
    """Smooth resize without extra libraries."""
    H, W = img.shape[:2]
    y, x = np.clip((np.arange(h) + 0.5) * H / h - 0.5, 0, H - 1), np.clip((np.arange(w) + 0.5) * W / w - 0.5, 0, W - 1)
    y0, x0 = y.astype(int), x.astype(int)
    y1, x1 = np.minimum(y0 + 1, H - 1), np.minimum(x0 + 1, W - 1)
    fy, fx = (y - y0)[:, None, None].astype(np.float32), (x - x0)[None, :, None].astype(np.float32)
    a = img.astype(np.float32)
    return (a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx) * (1 - fy) + (a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx) * fy


class PersonCam:
    def __init__(self, threads=2):
        ort = _load()
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        self.net = ort.InferenceSession(os.path.join(HERE, "hx_vision", "yolox_tiny.onnx"), o,
                                        providers=["CPUExecutionProvider"])
        self.inp = self.net.get_inputs()[0].name
        g, st = [], []
        for s in (8, 16, 32):
            n = SIZE // s
            yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            g.append(np.stack([xx, yy], -1).reshape(-1, 2))
            st.append(np.full((n * n, 1), s))
        self.grid, self.stride = np.concatenate(g), np.concatenate(st)

    def find(self, rgb, min_conf=0.35):
        """rgb: (h, w, 3) uint8. Returns (people, brightness); people: list of
        (x0, y0, x1, y1, confidence) in picture pixels, most certain first."""
        light = float(rgb[::4, ::4].mean())
        h, w = rgb.shape[:2]
        k = min(SIZE / h, SIZE / w)
        nh, nw = int(h * k), int(w * k)
        im = _resize(rgb[:, :, ::-1], nh, nw)                    # the net wants BGR, 0-255
        if light < 90:                                           # brighten a dark picture
            top = max(float(np.percentile(im, 99)), 8.0)
            im = 255.0 * np.clip(im / top, 0, 1) ** 0.7
        pad = np.full((SIZE, SIZE, 3), 114, np.float32)
        pad[:nh, :nw] = im
        out = self.net.run(None, {self.inp: pad.transpose(2, 0, 1)[None]})[0][0]
        conf = out[:, 4] * out[:, 5]                             # objectness x "person"
        q = conf > min_conf
        if not q.any():
            return [], light
        c = (out[q, :2] + self.grid[q]) * self.stride[q]
        s = np.exp(out[q, 2:4]) * self.stride[q]
        b, conf = np.c_[c - s / 2, c + s / 2] / k, conf[q]
        keep = []
        for i in np.argsort(-conf):                              # drop double boxes
            for j in keep:
                iw = min(b[i, 2], b[j, 2]) - max(b[i, 0], b[j, 0])
                ih = min(b[i, 3], b[j, 3]) - max(b[i, 1], b[j, 1])
                if iw > 0 and ih > 0:
                    a = iw * ih
                    A = [(b[n, 2] - b[n, 0]) * (b[n, 3] - b[n, 1]) for n in (i, j)]
                    if a / (sum(A) - a) > 0.45 or a / min(A) > 0.8:
                        break
            else:
                keep.append(i)
        return [(float(max(b[i, 0], 0)), float(max(b[i, 1], 0)), float(min(b[i, 2], w)), float(min(b[i, 3], h)),
                 float(conf[i])) for i in keep], light
