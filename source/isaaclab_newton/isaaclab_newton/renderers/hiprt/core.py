# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Plumbing of the HIPRT renderer: where HIPRT lives, and the PyTorch extension that owns its context.

HIPRT is not shipped with Isaac Lab. ``build_hiprt.sh`` in this directory fetches, patches and
installs it; :data:`HIPRT_PREFIX` is where the result is expected. The extension
(``hiprt_bridge.cpp``) is compiled on first use against the installed HIPRT and the ROCm build of
PyTorch, and the trace kernel (``trace_kernel.h``) is compiled at run time by HIPRT.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "isaaclab" / "hiprt"
HIPRT_SRC = Path(os.environ.get("HIPRT_PATH", _CACHE / "HIPRT"))
"""HIPRT source tree; HIPRT reads its own kernels from it at run time. Override with ``HIPRT_PATH``."""
HIPRT_PREFIX = Path(os.environ.get("HIPRT_PREFIX", _CACHE / "install"))
"""HIPRT install prefix. Override with ``HIPRT_PREFIX``."""
KERNEL = ROOT / "trace_kernel.h"
BRIDGE = ROOT / "hiprt_bridge.cpp"

# Must match the texture slots in trace_kernel.h.
SLOT_ALBEDO = 0
SLOT_COUNT = 5


def _require_hiprt_paths():
    lib = HIPRT_PREFIX / "bin" / "libhiprt0300164.so"
    include = HIPRT_PREFIX / "include"
    if not lib.exists() or not include.exists():
        raise RuntimeError(
            f"HIPRT is not installed under {HIPRT_PREFIX}. Build it with {ROOT / 'build_hiprt.sh'}, "
            "or point HIPRT_PREFIX and HIPRT_PATH at an existing install and source tree."
        )
    return lib, include


def _rocm_lib_dir():
    """Directory holding libamdhip64, for the bridge's link line and rpath.

    $ROCM_HOME / $ROCM_PATH / $HIP_PATH when set, else the directory of the libamdhip64 that
    torch already loaded (a pip-installed ROCm SDK has no /opt/rocm), else /opt/rocm.
    """
    for var in ("ROCM_HOME", "ROCM_PATH", "HIP_PATH"):
        root = os.environ.get(var)
        if root and any(Path(root, "lib").glob("libamdhip64.so*")):
            return Path(root, "lib")
    try:
        with open("/proc/self/maps") as maps:
            for line in maps:
                if "libamdhip64.so" in line:
                    return Path(line.split()[-1]).parent
    except OSError:
        pass
    return Path("/opt/rocm/lib")


def _amdhip_link_flag(lib_dir):
    """-lamdhip64, or the versioned file name when only libamdhip64.so.N exists (runtime-only SDK)."""
    if (lib_dir / "libamdhip64.so").exists():
        return "-lamdhip64"
    versioned = sorted(p.name for p in lib_dir.glob("libamdhip64.so.*") if p.name.split(".")[-1].isdigit())
    return f"-l:{versioned[-1]}" if versioned else "-lamdhip64"


@lru_cache(maxsize=1)
def _ext():
    import torch
    from torch.utils.cpp_extension import load

    lib, include = _require_hiprt_paths()
    os.environ.setdefault("HIPRT_PATH", str(HIPRT_SRC))
    # hiprt_bridge.cpp reads the same variable for hiprtSetCacheDirPath().
    Path(os.environ.setdefault("HIPRT_KERNEL_CACHE", "/tmp/hiprt_kernel_cache")).mkdir(parents=True, exist_ok=True)
    torch.cuda.init()  # loads libamdhip64 so _rocm_lib_dir() can find it and HIPRT shares torch's runtime
    rocm_lib = _rocm_lib_dir()
    torch_lib = Path(torch.__file__).parent / "lib"
    # with_cuda=False: the bridge is host-only C++ (see the header comment in hiprt_bridge.cpp), so
    # the ROCm include / library flags that torch would add for a hipcc build are given here.
    return load(
        name="isaaclab_hiprt_bridge_v1",
        sources=[str(BRIDGE)],
        extra_cflags=[
            "-O3",
            "-std=c++17",
            "-D__HIP_PLATFORM_AMD__=1",
            "-DUSE_ROCM=1",
            "-Wno-deprecated-declarations",
            f"-I{include}",
        ],
        extra_ldflags=[
            f"-L{lib.parent}",
            "-lhiprt0300164",
            f"-Wl,-rpath,{lib.parent}",
            f"-L{torch_lib}",
            "-lc10_hip",
            "-ltorch_hip",
            f"-L{rocm_lib}",
            _amdhip_link_flag(rocm_lib),
            f"-Wl,-rpath,{rocm_lib}",
        ],
        extra_include_paths=[str(rocm_lib.parent / "include")],
        with_cuda=False,
        verbose=bool(os.environ.get("HIPRT_BRIDGE_VERBOSE")),
    )


def _pad_small_mesh(faces):
    """Repeat triangles so a mesh never has 3 to 5 of them.

    HIPRT's LBVH build on gfx950 faults on those counts (1, 2 and 6+ are fine).
    Repeated triangles coincide with the originals, so hits shade the same.
    """
    if 3 <= len(faces) <= 5:
        faces = np.concatenate([faces, faces[: 6 - len(faces)]], axis=0)
    return np.ascontiguousarray(faces)
