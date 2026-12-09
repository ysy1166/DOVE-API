"""Compatibility modules and globals preloaded for benchmark programs."""
from __future__ import annotations

import math
import re
import sys
import types


def install_compat_modules() -> None:
    """Install API and optional-package compatibility used by the dataset."""
    import numpy as np
    import pandas as pd

    if not hasattr(np.linalg, "trace"):
        np.linalg.trace = np.trace
    if "matlib" not in np.__dict__:
        import numpy.matlib as matlib
        np.matlib = matlib
    if "bool" not in np.__dict__:
        np.bool = bool

    original_to_hdf = pd.DataFrame.to_hdf
    if not getattr(original_to_hdf, "_runner_benchmark_compat", False):
        def compatible_to_hdf(self, path_or_buf, *args, **kwargs):
            kwargs.pop("table", None)
            return original_to_hdf(self, path_or_buf, *args, **kwargs)
        compatible_to_hdf._runner_benchmark_compat = True
        pd.DataFrame.to_hdf = compatible_to_hdf

    try:
        __import__("bitarray")
    except ImportError:
        module = types.ModuleType("bitarray")

        class bitarray:
            def __init__(self, values=()):
                self._values = [bool(value) for value in values]

            def __iter__(self):
                return iter(self._values)

            def tolist(self):
                return list(self._values)

        module.bitarray = bitarray
        sys.modules["bitarray"] = module

    try:
        __import__("natsort")
    except ImportError:
        module = types.ModuleType("natsort")

        def natsorted(values):
            def key(value):
                return [int(part) if part.isdigit() else part.lower()
                        for part in re.split(r"(\d+)", str(value))]
            return sorted(values, key=key)

        module.natsorted = natsorted
        sys.modules["natsort"] = module

    try:
        __import__("shapely.geometry")
    except ImportError:
        geometry = types.ModuleType("shapely.geometry")

        class Point:
            def __init__(self, x, y):
                self.x, self.y = float(x), float(y)

        class Polygon:
            def __init__(self, vertices):
                self.vertices = [(float(x), float(y)) for x, y in vertices]

            def contains(self, point):
                inside = False
                vertices = self.vertices
                for index, (x1, y1) in enumerate(vertices):
                    x2, y2 = vertices[(index + 1) % len(vertices)]
                    if (y1 > point.y) != (y2 > point.y):
                        crossing = (x2 - x1) * (point.y - y1) / (y2 - y1) + x1
                        if point.x < crossing:
                            inside = not inside
                return inside

        geometry.Point, geometry.Polygon = Point, Polygon
        shapely = types.ModuleType("shapely")
        shapely.geometry = geometry
        sys.modules["shapely"] = shapely
        sys.modules["shapely.geometry"] = geometry

    try:
        __import__("cv2")
    except ImportError:
        cv2 = types.ModuleType("cv2")
        cv2.COLOR_RGB2HSV = 0
        cv2.DIST_L2 = 2

        def cvt_color(image, code):
            if code != cv2.COLOR_RGB2HSV:
                raise ValueError("unsupported color conversion")
            rgb = image.astype(np.float32) / 255.0
            red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
            maximum, minimum = rgb.max(-1), rgb.min(-1)
            delta = maximum - minimum
            hue = np.zeros_like(maximum)
            mask = delta != 0
            red_mask = (maximum == red) & mask
            green_mask = (maximum == green) & mask
            blue_mask = (maximum == blue) & mask
            hue[red_mask] = ((green[red_mask] - blue[red_mask]) / delta[red_mask]) % 6
            hue[green_mask] = (blue[green_mask] - red[green_mask]) / delta[green_mask] + 2
            hue[blue_mask] = (red[blue_mask] - green[blue_mask]) / delta[blue_mask] + 4
            saturation = np.where(maximum == 0, 0, delta / maximum) * 255.0
            value = maximum * 255.0
            return np.stack([hue * 30.0, saturation, value], axis=-1).astype(np.uint8)

        def fit_line(points, dist_type, param, reps, aeps):
            points = np.asarray(points, dtype=float)
            center = points.mean(axis=0)
            direction = np.linalg.svd(points - center, full_matrices=False)[2][0]
            direction /= np.linalg.norm(direction)
            return np.array([[*direction, *center]], dtype=np.float32).T

        def rodrigues(rotation):
            rotation = np.asarray(rotation, dtype=float).reshape(3)
            theta = np.linalg.norm(rotation)
            if theta < 1e-15:
                return np.eye(3), None
            unit = rotation / theta
            matrix = np.array([
                [0, -unit[2], unit[1]],
                [unit[2], 0, -unit[0]],
                [-unit[1], unit[0], 0],
            ])
            result = (np.eye(3) + math.sin(theta) * matrix
                      + (1 - math.cos(theta)) * (matrix @ matrix))
            return result, None

        cv2.cvtColor = cvt_color
        cv2.fitLine = fit_line
        cv2.Rodrigues = rodrigues
        sys.modules["cv2"] = cv2


def get_preloaded_globals() -> dict:
    install_compat_modules()
    base = {
        "__builtins__": __builtins__, "__name__": "__main__",
        "__doc__": None, "__package__": None,
    }
    import abc
    import bisect
    import collections
    import copy
    import datetime
    import decimal
    import functools
    import hashlib
    import itertools
    import json as json_module
    import math as math_module
    import numbers
    import random
    import re as re_module
    import string
    import time as time_module
    import tracemalloc
    import numpy as np
    import pandas as pd
    from abc import ABC, abstractmethod

    base.update({
        "abc": abc, "bisect": bisect, "collections": collections,
        "copy": copy, "datetime": datetime, "decimal": decimal,
        "functools": functools, "hashlib": hashlib, "itertools": itertools,
        "json": json_module, "math": math_module, "numbers": numbers,
        "random": random, "re": re_module, "string": string,
        "time": time_module, "tracemalloc": tracemalloc,
        "ABC": ABC, "abstractmethod": abstractmethod, "np": np, "pd": pd,
    })
    try:
        from scipy.spatial.distance import cdist
        base["cdist"] = cdist
    except ImportError:
        pass
    try:
        from PIL import Image
        base["Image"] = Image
    except ImportError:
        pass
    try:
        import cv2
        base["cv2"] = cv2
    except ImportError:
        pass
    return base


PRELOADED_GLOBALS = get_preloaded_globals()
