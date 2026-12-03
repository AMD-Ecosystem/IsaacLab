# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the HIPRT renderer."""

from typing import Literal

from isaaclab.utils.configclass import configclass

from .newton_warp_renderer_cfg import NewtonWarpRendererCfg


@configclass
class HiprtRendererCfg(NewtonWarpRendererCfg):
    """Configuration for the HIPRT renderer.

    The HIPRT renderer draws the scene of the Newton Warp renderer with HIPRT on an AMD GPU. It
    traces ``rgb`` and ``rgba`` with the Newton Warp renderer's shading; the remaining outputs
    come from the Newton Warp renderer itself. The settings of
    :class:`~isaaclab_newton.renderers.NewtonWarpRendererCfg` apply to both.

    HIPRT has to be built first, see ``isaaclab_newton/renderers/hiprt/build_hiprt.sh``.
    """

    renderer_type: str = "hiprt"
    """Type identifier for the HIPRT renderer."""

    hiprt_device: str = "cuda:0"
    """Torch device HIPRT traces on. It is independent of the simulation device."""

    look: Literal["newton", "pbr"] = "newton"
    """Shading of the color outputs: ``"newton"`` reproduces the Newton Warp renderer, ``"pbr"`` is
    HIPRT's own direct-light shading."""

    texture_filter: Literal["cuda", "cpu"] = "cuda"
    """Texture filtering that the ``"newton"`` look reproduces: ``"cuda"`` is Warp's hardware fetch on
    an NVIDIA GPU (bilinear weights quantized to 1/256), ``"cpu"`` is Warp's software fetch."""

    fallback_outputs: bool = True
    """Whether the Newton Warp renderer renders the outputs HIPRT does not produce (depth, normals,
    albedo, HDR color, instance segmentation). When False those outputs stay zero."""
