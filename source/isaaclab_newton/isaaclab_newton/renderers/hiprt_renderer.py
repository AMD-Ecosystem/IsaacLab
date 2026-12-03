# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""HIPRT renderer: the Newton Warp renderer's scene, with the color outputs traced by HIPRT on an AMD GPU."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab.utils.warp.proxy_array import ProxyArray

from ..physics import NewtonManager
from .hiprt.scene import DEFAULT_LIGHT_DIRECTION, NEWTON_DIRECTIONAL, NewtonHiprtScene, camera_rows, to_u8
from .newton_warp_renderer import NewtonWarpRenderer, RenderData

if TYPE_CHECKING:
    from isaaclab.renderers import CameraRenderSpec

    from .hiprt_renderer_cfg import HiprtRendererCfg


class HiprtRenderData(RenderData):
    """Newton render data plus the per-camera state the HIPRT trace needs."""

    def __init__(self, newton_sensor, spec: CameraRenderSpec):
        super().__init__(newton_sensor, spec)
        if self.ppisp_pipeline is not None:
            raise NotImplementedError(
                "The HIPRT renderer does not support CameraCfg.isp_cfg: the ISP pipeline turns the Newton "
                "sensor's HDR image into the color output, which HIPRT draws instead. Use "
                "NewtonWarpRendererCfg for cameras with an ISP."
            )
        self.tan_half_fovy: torch.Tensor | None = None
        """Tangent of half the vertical field of view shared by the cameras, shape (1,), on the CPU."""
        self.packed_rgba: torch.Tensor | None = None
        """8-bit RGBA of the last frame on the HIPRT device, shape (num_envs, H, W, 4); reused every frame."""

    def update(self, positions: ProxyArray, orientations: ProxyArray, intrinsics: ProxyArray):
        super().update(positions, orientations, intrinsics)
        if self.tan_half_fovy is None:
            # Like the camera rays of the Newton sensor: set once, from the focal length of the first camera.
            self.tan_half_fovy = (self.height / (2.0 * intrinsics.torch[0:1, 1, 1])).to("cpu", torch.float32)


class HiprtRenderer(NewtonWarpRenderer):
    """Newton Warp renderer whose color outputs are traced by HIPRT.

    The renderer reads the Newton model and state that the Newton Warp renderer reads, so the same
    scene is drawn. All environments are traced in one kernel launch. The simulation and HIPRT may
    sit on different devices: with the physics on the CPU, each frame copies the body poses to the
    GPU and the 8-bit image back.
    """

    RenderData = HiprtRenderData

    def __init__(self, cfg: HiprtRendererCfg):
        super().__init__(cfg)
        self._scene: NewtonHiprtScene | None = None
        self.last_render_time: float = 0.0
        """Wall time of the last :meth:`render` call [s]."""

    def initialize(self) -> None:
        """Post-physics setup: build the Newton sensor, then the HIPRT scene of the same model."""
        super().initialize()
        # The Newton Warp renderer lights the scene with Newton's default light only; mirror that.
        lights = []
        if self.cfg.create_default_light:
            lights.append((NEWTON_DIRECTIONAL, (0.0, 0.0, 0.0), DEFAULT_LIGHT_DIRECTION, self.cfg.enable_shadows))
        self._scene = NewtonHiprtScene(
            self._newton_model,
            device=self.cfg.hiprt_device,
            load_textures=self.cfg.enable_textures,
            lights=lights,
            ambient=0.5 if self.cfg.enable_ambient_lighting else 0.0,
            shadows=self.cfg.enable_shadows,
            look=self.cfg.look,
            max_distance=self.cfg.max_distance,
            backface_culling=self.cfg.enable_backface_culling,
            texture_filter=self.cfg.texture_filter,
        )

    def create_render_data(self, spec: CameraRenderSpec) -> HiprtRenderData:
        """Create render data for the HIPRT camera.
        See :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.create_render_data`."""
        return HiprtRenderData(self.newton_sensor, spec)

    def render(self, render_data: HiprtRenderData):
        """Render and write to output buffers. See :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.render`."""
        start = time.perf_counter()
        outputs = render_data.outputs
        color = outputs.color_image
        other_outputs = (
            outputs.hdr_color_image,
            outputs.albedo_image,
            outputs.depth_image,
            outputs.normals_image,
            outputs.instance_segmentation_image,
        )
        if self.cfg.fallback_outputs and any(image is not None for image in other_outputs):
            # The Newton sensor renders everything but the color, which HIPRT writes below.
            outputs.color_image = None
            try:
                super().render(render_data)
            finally:
                outputs.color_image = color
        if color is None:
            self.last_render_time = time.perf_counter() - start
            return

        self._scene.update(NewtonManager.get_state())
        transforms = wp.to_torch(render_data.camera_transforms).reshape(-1, 7).to("cpu", torch.float32)
        num_envs = transforms.shape[0]
        height, width = render_data.height, render_data.width
        rows = camera_rows(transforms[:, :3], transforms[:, 3:], render_data.tan_half_fovy.expand(num_envs))
        # One launch renders the camera of every environment; its rays see that environment and the global shapes.
        image = self._scene.render_worlds(range(num_envs), rows, height, width)
        # ``color`` aliases the camera's (num_envs, H, W, 4) uint8 rgba buffer as packed uint32.
        rgba = wp.to_torch(
            wp.array(ptr=color.ptr, dtype=wp.uint8, shape=(num_envs, height, width, 4), device=color.device, copy=False)
        )
        # Pack on the GPU, then move the frame to the camera buffer in one copy: the buffer is in host
        # memory when the simulation runs on the CPU.
        packed = render_data.packed_rgba
        if packed is None or packed.shape != rgba.shape or packed.device != image.device:
            packed = render_data.packed_rgba = torch.full(rgba.shape, 255, dtype=torch.uint8, device=image.device)
        packed[..., :3] = to_u8(image)
        rgba.copy_(packed)
        self.last_render_time = time.perf_counter() - start

    def cleanup(self, render_data: HiprtRenderData | None):
        """Release the HIPRT scene. See :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.cleanup`."""
        super().cleanup(render_data)
        if self._scene is not None:
            self._scene.close()
            self._scene = None
