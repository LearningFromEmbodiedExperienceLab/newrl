"""Four vertical sky panels shared by Cycles and the static camera."""

import numpy as np


def panels(site, dusk):
    for i, (x, y) in enumerate([(1, 0), (0, 1), (-1, 0), (0, -1)]):
        f = np.array([x, y, 0])
        r = np.array([y, -x, 0])
        z = np.array([0, 0, 1])
        quad = 5000 * np.array([f - r - z, f + r - z, f - r + z, f + r + z], dtype="f")
        yield site / f"sky{i + 4 * int(dusk)}.png", quad[[[0, 1, 2], [3, 2, 1]]]
