"""LIBERO-Plus sensor-noise parameterization for the 224px audit.

Reference: sylvestf/LIBERO-plus, tree 4976dc30028e805ff8094b55501d532c48fec182,
libero/libero/envs/env_wrapper.py (blob be94797073ce1cc78b2f783495faf356ff19b306).
Independent implementation of its five operators and ten severity settings.
Uses SciPy's Gaussian filter (skimage's default nearest boundary convention)
and the same ImageMagick C operation as Wand. No Python package installation.
"""
from __future__ import annotations

import ctypes as C
import ctypes.util
from io import BytesIO

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom

UPSTREAM = "https://github.com/sylvestf/LIBERO-plus/blob/4976dc30028e805ff8094b55501d532c48fec182/libero/libero/envs/env_wrapper.py"
FAMILIES = ("motion", "gaussian", "zoom", "fog", "glass")
MOTION = [(5, 2), (8, 3), (10, 4), (12, 5), (15, 6), (18, 8), (20, 10), (25, 12), (30, 15), (35, 20)]
FOG = [(.5, 3), (1, 2.8), (1.5, 2.5), (2, 2.2), (2.5, 2), (3, 1.8), (3.5, 1.6), (4, 1.5), (4.5, 1.4), (5, 1.3)]
GLASS = [(.5, 1, 3), (.7, 1, 3), (.9, 2, 3), (1, 2, 2), (1.1, 3, 2), (1.3, 3, 2), (1.5, 4, 2), (1.8, 4, 2), (2.2, 5, 1), (2.5, 5, 1)]
ZOOM = [(1.11, .01), (1.16, .01), (1.21, .02), (1.26, .02), (1.31, .03), (1.36, .01), (1.41, .01), (1.46, .02), (1.51, .02), (1.56, .03)]


def gaussian(x, sigma):
    return gaussian_filter(x, sigma=(sigma, sigma, 0), mode="nearest", truncate=4.)


def motion_blur(rgb, radius, sigma, angle):
    name = ctypes.util.find_library("MagickWand-6.Q16")
    if name is None:
        raise RuntimeError("existing ImageMagick 6 Q16 library required for official motion blur")
    lib = C.CDLL(name)
    specs = {
        "MagickWandGenesis": (None, []), "NewMagickWand": (C.c_void_p, []),
        "DestroyMagickWand": (C.c_void_p, [C.c_void_p]),
        "MagickReadImageBlob": (C.c_int, [C.c_void_p, C.c_void_p, C.c_size_t]),
        "MagickMotionBlurImage": (C.c_int, [C.c_void_p, C.c_double, C.c_double, C.c_double]),
        "MagickGetImageBlob": (C.c_void_p, [C.c_void_p, C.POINTER(C.c_size_t)]),
        "MagickRelinquishMemory": (C.c_void_p, [C.c_void_p]),
    }
    for key, (restype, argtypes) in specs.items():
        getattr(lib, key).restype, getattr(lib, key).argtypes = restype, argtypes
    lib.MagickWandGenesis()
    wand = lib.NewMagickWand()
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    source = buffer.getvalue()
    blob = None
    try:
        if not lib.MagickReadImageBlob(wand, source, len(source)):
            raise RuntimeError("ImageMagick could not read audit RGB")
        if not lib.MagickMotionBlurImage(wand, radius, sigma, angle):
            raise RuntimeError("ImageMagick motion blur failed")
        size = C.c_size_t()
        blob = lib.MagickGetImageBlob(wand, C.byref(size))
        if not blob:
            raise RuntimeError("ImageMagick produced no image")
        with Image.open(BytesIO(C.string_at(blob, size.value))) as image:
            return np.asarray(image.convert("RGB")).copy()
    finally:
        if blob:
            lib.MagickRelinquishMemory(blob)
        lib.DestroyMagickWand(wand)


def plasma(rng, decay):
    """256px diamond-square noise, preserving the reference's wibble formula."""
    a = np.empty((256, 256), dtype=np.float64)
    a[0, 0] = 0
    step, wibble = 256, 100.
    while step >= 2:
        half = step // 2
        ul = a[::step, ::step]
        corners = ul + np.roll(ul, -1, axis=0)
        corners += np.roll(corners, -1, axis=1)
        def jitter(values):
            return values / 4 + wibble * rng.uniform(-wibble, wibble, values.shape)
        a[half::step, half::step] = jitter(corners)
        dr = a[half::step, half::step]
        a[::step, half::step] = jitter(dr + np.roll(dr, 1, axis=0) + ul + np.roll(ul, -1, axis=1))
        a[half::step, ::step] = jitter(dr + np.roll(dr, 1, axis=1) + ul + np.roll(ul, -1, axis=0))
        step //= 2
        wibble /= decay
    a -= a.min()
    return a / a.max()


def corrupt(rgb, family, severity, seed):
    """Return uint8 RGB, parameters. RandomState is local; global RNG untouched."""
    rgb = np.asarray(rgb)
    if rgb.shape != (224, 224, 3) or rgb.dtype != np.uint8:
        raise ValueError("protocol requires 224x224 uint8 RGB")
    if family not in FAMILIES or severity not in range(1, 11):
        raise ValueError("unknown family or severity outside 1..10")
    rng = np.random.RandomState(seed)
    index = severity - 1
    x = rgb.astype(np.float64) / 255
    params = dict(family=family, severity=severity, seed=int(seed))
    if family == "motion":
        radius, sigma = MOTION[index]
        angle = float(rng.uniform(-45, 45))
        params.update(radius=radius, sigma=sigma, angle_degrees=angle)
        return motion_blur(rgb, radius, sigma, angle), params
    if family == "gaussian":
        params["sigma_pixels"] = severity
        out = gaussian(x, severity)
    elif family == "zoom":
        factors = np.arange(1, *ZOOM[index])
        params["zoom_factors"] = factors.tolist()
        x = x.astype(np.float32)
        total = np.zeros_like(x)
        for factor in factors:
            size = int(np.ceil(224 / float(factor)))
            offset = (224 - size) // 2
            enlarged = zoom(x[offset:offset + size, offset:offset + size], (factor, factor, 1), order=1)
            trim = (enlarged.shape[0] - 224) // 2
            total += enlarged[trim:trim + 224, trim:trim + 224]
        out = (x + total) / (len(factors) + 1)
    elif family == "fog":
        strength, decay = FOG[index]
        params.update(strength=strength, decay=decay)
        maximum = x.max()
        out = (x + strength * plasma(rng, decay)[:224, :224, None]) * maximum / (maximum + strength)
    else:
        sigma, delta, iterations = GLASS[index]
        params.update(sigma_pixels=sigma, max_delta_pixels=delta, iterations=iterations)
        shuffled = (gaussian(x, sigma) * 255).astype(np.uint8)
        for _ in range(iterations):
            for h in range(224 - delta, delta, -1):
                for w in range(224 - delta, delta, -1):
                    dx, dy = rng.randint(-delta, delta, size=2)
                    # Preserve the reference's NumPy view-assignment semantics.
                    shuffled[h, w], shuffled[h + dy, w + dx] = shuffled[h + dy, w + dx], shuffled[h, w]
        out = gaussian(shuffled / 255., sigma)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8), params
