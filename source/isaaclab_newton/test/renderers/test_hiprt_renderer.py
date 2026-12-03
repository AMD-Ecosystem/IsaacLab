# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compare the HIPRT renderer with the Newton Warp renderer on one scene.

The test needs an AMD GPU, a ROCm build of PyTorch and an installed HIPRT
(``isaaclab_newton/renderers/hiprt/build_hiprt.sh``); it is skipped otherwise.
The simulation runs on the CPU, where the Newton Warp renderer is available as
the reference, and HIPRT traces on the GPU.
"""

import numpy as np
import pytest
import torch
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonManager
from isaaclab_newton.renderers import HiprtRendererCfg, NewtonWarpRendererCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors.camera import CameraCfg
from isaaclab.sim import SimulationCfg, build_simulation_context
from isaaclab.utils import configclass

NUM_ENVS = 2
IMAGE_SIZE = 128


def _hiprt_unavailable_reason() -> str | None:
    """Return why the HIPRT renderer cannot run here, or None when it can."""
    if torch.version.hip is None or not torch.cuda.is_available():
        return "requires a ROCm build of PyTorch and an AMD GPU"
    from isaaclab_newton.renderers.hiprt import core

    if not (core.HIPRT_PREFIX / "bin" / "libhiprt0300164.so").exists():
        return f"HIPRT is not installed under {core.HIPRT_PREFIX}"
    return None


def _rigid(name: str, spawn_cls, color: tuple[float, float, float], pos: tuple[float, float, float], **shape):
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        spawn=spawn_cls(
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
            **shape,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos),
    )


def _camera(name: str, renderer_cfg) -> CameraCfg:
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        height=IMAGE_SIZE,
        width=IMAGE_SIZE,
        update_period=0.0,
        # On the lit side of the objects, looking back at them and 25 degrees down.
        offset=CameraCfg.OffsetCfg(pos=(2.7, 0.0, 1.2), rot=(-0.21644, 0.0, 0.97630, 0.0), convention="world"),
        data_types=["rgb", "depth"],
        renderer_cfg=renderer_cfg,
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.05, 30.0)),
    )


@configclass
class _SceneCfg(InteractiveSceneCfg):
    """Four primitives on a slab, seen by one camera per renderer at the same pose."""

    floor = AssetBaseCfg(
        prim_path="/World/floor",
        spawn=sim_utils.CuboidCfg(
            size=(12.0, 12.0, 0.2),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.45, 0.5)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.1)),
    )
    cube = _rigid("Cube", sim_utils.CuboidCfg, (0.8, 0.1, 0.1), (0.0, -0.5, 0.4), size=(0.3, 0.3, 0.3))
    sphere = _rigid("Sphere", sim_utils.SphereCfg, (0.1, 0.2, 0.9), (0.0, 0.0, 0.5), radius=0.2)
    capsule = _rigid("Capsule", sim_utils.CapsuleCfg, (0.1, 0.7, 0.2), (0.0, 0.5, 0.5), radius=0.1, height=0.3)
    cylinder = _rigid("Cylinder", sim_utils.CylinderCfg, (0.7, 0.2, 0.8), (0.5, 0.4, 0.5), radius=0.12, height=0.35)
    camera_newton = _camera("CameraNewton", NewtonWarpRendererCfg())
    # The reference runs on the CPU, so HIPRT reproduces Warp's software texture fetch.
    camera_hiprt = _camera("CameraHiprt", HiprtRendererCfg(texture_filter="cpu"))


def test_hiprt_renderer_matches_newton_warp_renderer():
    """HIPRT draws the scene of the Newton Warp renderer: same colors, and depth from the Newton sensor."""
    reason = _hiprt_unavailable_reason()
    if reason is not None:
        pytest.skip(reason)

    sim_cfg = SimulationCfg(
        dt=1.0 / 120.0,
        device="cpu",
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(njmax=200, nconmax=100, integrator="implicitfast"),
            num_substeps=1,
            use_cuda_graph=False,
        ),
    )
    with build_simulation_context(sim_cfg=sim_cfg, device="cpu") as sim:
        scene = InteractiveScene(_SceneCfg(num_envs=NUM_ENVS, env_spacing=6.0, lazy_sensor_update=False))
        sim.reset()
        scene.reset()
        # Give every shape of every environment its own color; both renderers read the model's colors each frame.
        model = NewtonManager.get_model()
        colors = np.random.default_rng(0).uniform(0.05, 0.95, size=(model.shape_count, 3))
        model.shape_color.assign(colors.astype(np.float32))
        # Let the objects fall and settle, so the image depends on the body poses of the current step.
        for _ in range(60):
            sim.step()
            scene.update(sim.cfg.dt)
        newton = {key: value.torch.clone() for key, value in scene["camera_newton"].data.output.items()}
        hiprt = {key: value.torch.clone() for key, value in scene["camera_hiprt"].data.output.items()}

    assert hiprt["rgb"].shape == (NUM_ENVS, IMAGE_SIZE, IMAGE_SIZE, 3)
    difference = (newton["rgb"].to(torch.int16) - hiprt["rgb"].to(torch.int16)).abs().amax(dim=-1)
    # The image is not flat, and the environments are told apart: each camera sees the objects of its own.
    assert all(len(image.reshape(-1, 3).unique(dim=0)) > 100 for image in hiprt["rgb"])
    assert not torch.equal(hiprt["rgb"][0], hiprt["rgb"][1])
    # HIPRT tessellates the curved primitives that Newton intersects analytically and shades in
    # single precision on another device, so a few pixels differ by one 8-bit level.
    assert (difference == 0).float().mean().item() > 0.99
    assert (difference <= 1).float().mean().item() > 0.995
    # Depth is not traced by HIPRT: the Newton sensor of the HIPRT renderer writes it.
    torch.testing.assert_close(hiprt["depth"], newton["depth"])
