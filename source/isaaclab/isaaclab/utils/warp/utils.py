# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import functools

import warp as wp

##
# Capture safety — property guard.
##


def capture_unsafe(reason: str | None = None):
    """Mark a callable as not CUDA-graph-capture-safe.

    Raises ``RuntimeError`` if the decorated callable is invoked while
    ``wp.get_device().is_capturing`` is ``True``.

    Args:
        reason: Optional explanation appended to the error message.

    Usage::

        @property
        @capture_unsafe("Relies on a Python timestamp guard.")
        def projected_gravity_b(self) -> wp.array: ...
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if wp.get_device().is_capturing:
                msg = f"'{func.__qualname__}' cannot be called during CUDA graph capture."
                if reason:
                    msg = f"{msg} {reason}"
                raise RuntimeError(msg)
            return func(*args, **kwargs)

        return wrapper

    return decorator


def supports_graph_capture(device: wp.DeviceLike = None) -> bool:
    """Whether Warp can capture and replay CUDA graphs on a GPU device.

    Warp builds for ROCm report HIP devices as CUDA devices but run :class:`warp.ScopedCapture` eagerly without
    producing a graph, which they report through ``Device.supports_graph_capture``. Warp builds without that attribute
    capture on every CUDA device.

    Args:
        device: Warp device. Defaults to the current device.

    Returns:
        True if ``device`` is a CUDA device that supports graph capture.
    """
    device = wp.get_device(device)
    return device.is_cuda and getattr(device, "supports_graph_capture", True)
