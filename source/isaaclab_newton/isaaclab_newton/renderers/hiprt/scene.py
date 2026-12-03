# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Render a Newton model (the scene behind Isaac Lab's Newton Warp renderer) with HIPRT.

Newton keeps simulating. This module reads the same inputs Newton's own camera
(`newton.sensors.SensorTiledCamera`, warp_raytrace) reads:

    model.shape_type / shape_scale / shape_transform / shape_body / shape_world
    model.shape_flags (VISIBLE), model.shape_color, model.shape_source (Mesh:
    vertices, indices, normals, uvs, texture), state.body_q

and turns every rendered shape into one HIPRT instance. Primitives (sphere,
capsule, cylinder, cone, ellipsoid, box, plane) are tessellated once with
Newton's own mesh builders; Newton intersects them analytically, so silhouettes
of curved primitives differ by the tessellation error only.

All worlds of a batched simulation live in one HIPRT scene. Shapes that repeat
across worlds share one geometry (BLAS), every instance carries its world in its
instance mask, and each camera's rays enter only the instances of its own world
plus the global ones (world -1), like Newton's per-world BVH groups. One kernel
launch then renders the camera of every world.

The model and the renderer may live on different devices: with Isaac Lab's
physics on the CPU the model is a CPU model, while HIPRT always renders on the
GPU (`device`). Static shape data is uploaded once; each frame uploads the body
poses and the shape colors.

With `look="newton"` (the default) the kernel is compiled with
HIPRT_LOOK_NEWTON=1 and reproduces warp_raytrace's shading: Lambert albedo,
hemispheric ambient, N.L lights, 8-bit truncation. The color pipeline follows
the installed Newton (see `newton_uses_srgb`).
"""

from __future__ import annotations

import logging
import os
import time

import numpy as np
import torch

from .core import HIPRT_PREFIX, KERNEL, SLOT_ALBEDO, SLOT_COUNT, _ext, _pad_small_mesh

logger = logging.getLogger(__name__)

# newton.GeoType values (newton/_src/geometry/types.py). GAUSSIAN moved from 12 to 11 between
# newton 1.2 and 1.6; it is not rendered here, so only the stable values are named.
PLANE, HFIELD, SPHERE, CAPSULE, ELLIPSOID, CYLINDER, BOX, MESH, CONE, CONVEX_MESH = range(1, 11)
# Shape types warp_raytrace draws. CONVEX_MESH is in its BVH but has no intersection routine
# (raycast.ray_intersect_shape), so it is never hit; heightfields and Gaussians are not drawn here.
RENDERED = {BOX, CAPSULE, CYLINDER, ELLIPSOID, PLANE, SPHERE, CONE, MESH}
VISIBLE_FLAG = 1 << 0  # newton.ShapeFlags.VISIBLE

# Newton RenderLightType: SPOTLIGHT 0, DIRECTIONAL 1; any other value is a point light
# (lighting.py). HIPRT light_kind bits: 1 positional, 2 casts shadows, 4 spot.
NEWTON_SPOT = 0
NEWTON_DIRECTIONAL = 1
DEFAULT_LIGHT_DIRECTION = (-0.57735026, 0.57735026, -0.57735026)  # SensorTiledCamera.utils.create_default_light
CLEAR_RGB_U8 = (0xEE, 0xEE, 0xEE)  # NewtonWarpRenderer clear_color 0xFFEEEEEE (ABGR)

SEGMENTS = int(os.environ.get("HIPRT_NEWTON_SEGMENTS", "128"))  # tessellation of curved primitives
# Full extent of an infinite plane [m]. Larger than any max_distance in use: the kernel
# clips primary rays at max_distance (HIPRT_NEWTON_MAX_DISTANCE), as warp_raytrace does.
INFINITE_PLANE = float(os.environ.get("HIPRT_NEWTON_PLANE_EXTENT", "20000.0"))


def newton_uses_srgb():
    """True when the installed Newton shades in linear light and writes sRGB.

    Newton 1.6 does (its RenderConfig has `output_color_space`). Newton 1.2 uses shape colors and
    textures as stored and writes the shaded value directly. The releases in between were not checked,
    so this looks for the field instead of comparing version numbers.
    """
    try:
        from newton._src.sensors.warp_raytrace.types import RenderConfig
    except ImportError:
        return False
    return hasattr(RenderConfig, "output_color_space") or "output_color_space" in getattr(
        RenderConfig, "__dataclass_fields__", {}
    )


def srgb_to_linear(color):
    """newton.utils.color.srgb_channel_to_linear_wp on a torch tensor or numpy array."""
    if isinstance(color, torch.Tensor):
        c = color.clamp_min(0.0)
        return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055).pow(2.4))
    c = np.clip(np.asarray(color, np.float32), 0.0, None)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4)).astype(np.float32)


def _kernel_variant(path, defines):
    """Copy of the kernel source with `defines` in front."""
    import hashlib
    import tempfile
    from pathlib import Path

    source = defines + Path(path).read_text()
    digest = hashlib.sha1(source.encode()).hexdigest()[:16]
    out = Path(tempfile.gettempdir()) / f"hiprt_trace_kernel_{digest}.h"
    if not out.exists():
        tmp = out.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(source)
        os.replace(tmp, out)
    return str(out)


def _primitive_mesh(shape_type, scale):
    """Local-frame (verts, faces, normals) of a Newton primitive, as Newton sizes it."""
    import newton

    sx, sy, sz = (float(v) for v in scale)
    if shape_type == SPHERE:
        m = newton.Mesh.create_sphere(sx, num_latitudes=SEGMENTS, num_longitudes=SEGMENTS, compute_inertia=False)
    elif shape_type == ELLIPSOID:
        m = newton.Mesh.create_ellipsoid(
            sx, sy, sz, num_latitudes=SEGMENTS, num_longitudes=SEGMENTS, compute_inertia=False
        )
    elif shape_type == CAPSULE:
        return _capsule_mesh(sx, sy, SEGMENTS)
    elif shape_type == CYLINDER:
        return _cylinder_mesh(sx, sy, SEGMENTS)
    elif shape_type == CONE:
        return _cone_mesh(sx, sy, SEGMENTS)
    elif shape_type == BOX:
        m = newton.Mesh.create_box(sx, sy, sz, compute_inertia=False)
    elif shape_type == PLANE:
        # size = full (width, length); 0 means infinite along that axis.
        m = newton.Mesh.create_plane(
            sx if sx > 0 else INFINITE_PLANE, sy if sy > 0 else INFINITE_PLANE, compute_inertia=False
        )
    else:
        raise ValueError(f"unsupported Newton shape type {shape_type}")
    verts = np.asarray(m.vertices, np.float32).reshape(-1, 3)
    faces = np.asarray(m.indices, np.int32).reshape(-1, 3)
    normals = None if m.normals is None else np.asarray(m.normals, np.float32).reshape(-1, 3)
    return verts, faces, normals


def _primitive_params(shape_type, scale):
    """(GeoType, a, b) the Newton-look kernel evaluates a curved primitive's analytic normal with.

    (0, 0, 0) for shapes shaded with their stored normals: meshes, boxes and planes.
    """
    sx, sy, sz = (float(v) for v in scale)
    if shape_type == SPHERE:
        return float(SPHERE), 0.0, 0.0
    if shape_type == CAPSULE:
        return float(CAPSULE), sy, 0.0  # half height of the cylindrical part
    if shape_type == ELLIPSOID:
        return float(ELLIPSOID), (sz / max(sx, 1e-12)) ** 2, (sz / max(sy, 1e-12)) ** 2
    if shape_type == CYLINDER:
        return float(CYLINDER), sy, 0.0
    if shape_type == CONE:
        return float(CONE), sx / max(2.0 * abs(sy), 1e-6), 0.0  # raycast.ray_intersect_cone's slope
    return 0.0, 0.0, 0.0


def _cylinder_mesh(radius, half_height, segments):
    """Cylinder along local Z with warp_raytrace's analytic normals: radial on the side, +-Z on the caps.

    The side and the caps keep their own vertices, so the rim is a hard edge as in the analytic shape.
    """
    a = np.linspace(0.0, 2.0 * np.pi, segments + 1, dtype=np.float64)
    c, s = np.cos(a), np.sin(a)
    ring = np.stack([radius * c, radius * s], 1)
    side_n = np.stack([c, s, np.zeros_like(a)], 1)
    n_ring = segments + 1
    i = np.arange(segments)
    verts = [
        np.concatenate([ring, np.full((n_ring, 1), -half_height)], 1),  # side bottom
        np.concatenate([ring, np.full((n_ring, 1), half_height)], 1),  # side top
    ]
    normals = [side_n, side_n]
    faces = [np.stack([i, i + 1, n_ring + i], 1), np.stack([i + 1, n_ring + i + 1, n_ring + i], 1)]
    base = 2 * n_ring
    for z, nz in ((half_height, 1.0), (-half_height, -1.0)):
        verts += [np.array([[0.0, 0.0, z]]), np.concatenate([ring, np.full((n_ring, 1), z)], 1)]
        normals += [np.array([[0.0, 0.0, nz]]), np.tile([0.0, 0.0, nz], (n_ring, 1))]
        fan = np.stack([np.full(segments, base), base + 1 + i, base + 1 + i + 1], 1)
        faces.append(fan if nz > 0 else fan[:, ::-1])
        base += 1 + n_ring
    verts = np.concatenate(verts).astype(np.float32)
    normals = np.concatenate(normals).astype(np.float32)
    return verts, np.concatenate(faces).astype(np.int32), normals


def _cone_mesh(radius, half_height, segments):
    """Cone along local Z (tip +h, base -h) with warp_raytrace's analytic side normals.

    The side normal of a cone is constant along each generator line,
    normalize(cos a, sin a, r / 2h). Newton's own cone mesh shares one apex vertex,
    so interpolating toward its normal tilts the whole side; here every side
    triangle has its own apex vertex carrying the normal of its mid generator.
    """
    a = np.linspace(0.0, 2.0 * np.pi, segments + 1, dtype=np.float64)
    slope = radius / max(2.0 * half_height, 1e-12)
    ring = np.stack([radius * np.cos(a), radius * np.sin(a), np.full_like(a, -half_height)], 1)
    ring_n = np.stack([np.cos(a), np.sin(a), np.full_like(a, slope)], 1)
    mid = 0.5 * (a[:-1] + a[1:])
    tip = np.tile([0.0, 0.0, half_height], (segments, 1))
    tip_n = np.stack([np.cos(mid), np.sin(mid), np.full_like(mid, slope)], 1)
    n_ring = segments + 1
    verts = [ring, tip]
    normals = [ring_n, tip_n]
    i = np.arange(segments)
    side = np.stack([i, i + 1, n_ring + i], 1)
    # base cap (normal -Z): its own center and ring vertices so the side normals stay unshared
    verts += [np.array([[0.0, 0.0, -half_height]]), ring.copy()]
    normals += [np.array([[0.0, 0.0, -1.0]]), np.tile([0.0, 0.0, -1.0], (n_ring, 1))]
    c = n_ring + segments  # index of the cap center
    cap = np.stack([np.full(segments, c), c + 1 + i + 1, c + 1 + i], 1)
    verts = np.concatenate(verts).astype(np.float32)
    normals = np.concatenate(normals)
    normals = (normals / np.linalg.norm(normals, axis=1, keepdims=True)).astype(np.float32)
    faces = np.concatenate([side, cap]).astype(np.int32)
    return verts, faces, normals


def _capsule_mesh(radius, half_height, segments):
    """Capsule along local Z with exact normals: a UV sphere cut at the equator, the halves
    moved to +-half_height, the duplicated equator rows forming the cylinder band."""
    lat = segments // 2 * 2
    phi = np.linspace(0.0, np.pi, lat + 1)
    rows = list(phi[: lat // 2 + 1]) + list(phi[lat // 2 :])  # equator twice
    shift = [half_height] * (lat // 2 + 1) + [-half_height] * (lat // 2 + 1)
    theta = np.linspace(0.0, 2.0 * np.pi, segments + 1)
    verts, normals = [], []
    for p, s in zip(rows, shift):
        n = np.stack([np.sin(p) * np.cos(theta), np.sin(p) * np.sin(theta), np.full_like(theta, np.cos(p))], 1)
        normals.append(n)
        verts.append(n * radius + [0.0, 0.0, s])
    verts = np.concatenate(verts).astype(np.float32)
    normals = np.concatenate(normals).astype(np.float32)
    cols = segments + 1
    faces = []
    for r in range(len(rows) - 1):
        a = r * cols + np.arange(segments)
        b = a + cols
        faces += [np.stack([a, b, a + 1], 1), np.stack([a + 1, b, b + 1], 1)]
    return verts, np.concatenate(faces).astype(np.int32), normals


def _face_winding_outward(verts, faces, normals):
    """Flip triangles whose winding disagrees with their vertex normals.

    The tessellated primitives stand in for analytic shapes whose normal always points outward,
    so their geometric normal has to as well (the kernel may shade a face with it).
    """
    if normals is None:
        return faces
    tri = verts[faces]
    face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vn = normals[faces].sum(1)
    flip = (face_n * vn).sum(1) < 0.0
    if flip.any():
        faces = faces.copy()
        faces[flip] = faces[flip][:, ::-1]
    return faces


def _load_texture_rgb(texture):
    """RGB uint8 (H, W, 3) of a Newton Mesh.texture, read the way render_context.py reads it."""
    from newton.utils import load_texture, normalize_texture

    pixels = load_texture(texture)
    if pixels is None:
        raise ValueError(f"failed to load texture: {texture}")
    pixels = normalize_texture(pixels, require_channels=True)
    if pixels.dtype != np.uint8:
        pixels = pixels.astype(np.uint8, copy=False)
    pixels = np.ascontiguousarray(pixels)
    if pixels.ndim == 2:
        pixels = np.repeat(pixels[..., None], 3, axis=2)
    return np.ascontiguousarray(pixels[..., :3])


GLOBAL_MASK = 0xFFFFFFFF  # instance mask of a shape every world sees (shape_world == -1)


class NewtonHiprtScene:
    """HIPRT copy of a Newton model's visible shapes: one scene holding every world.

    scene = NewtonHiprtScene(model)
    scene.update(state)                               # instance transforms from state.body_q
    rgb = scene.render_worlds(worlds, cameras, h, w)  # one camera row per entry of `worlds`

    Args:
        model: The Newton model (on any device).
        worlds: Worlds to build scenes for; all of them by default.
        device: Torch device HIPRT renders on. Defaults to "cuda:0", whatever device the model is on.
        load_textures: RenderConfig.enable_textures.
        lights: (newton_type, position, orientation[, cast_shadow]) per light; one default light when None.
        ambient: Ambient intensity (0.5 when RenderConfig.enable_ambient_lighting, else 0).
        shadows: RenderConfig.enable_shadows.
        look: "newton" for warp_raytrace's shading, "pbr" for the kernel's own direct-light PBR.
        max_distance: RenderConfig.max_distance [m].
        backface_culling: RenderConfig.enable_backface_culling.
        srgb: Color pipeline of the Newton look; None follows the installed Newton (newton_uses_srgb()).
        texture_filter: Which wp.texture_sample the Newton look reproduces: "cuda" (hardware fetch,
            bilinear weights quantized to 1/256; what Newton's renderer does on an NVIDIA GPU) or
            "cpu" (Warp's software fetch with float weights).
    """

    def __init__(
        self,
        model,
        worlds=None,
        *,
        device="cuda:0",
        load_textures=True,
        lights=None,
        ambient=0.5,
        diffuse=1.0,
        shadows=False,
        look="newton",
        max_distance=1000.0,
        backface_culling=True,
        srgb=None,
        texture_filter="cuda",
    ):
        self.model = model
        self.max_distance = float(max_distance)  # RenderConfig.max_distance
        self.device = torch.device(device)
        self.ambient = float(ambient)  # Newton: ambient_intensity 0.5 when enable_ambient_lighting
        self.diffuse = float(diffuse)
        self.shadows = bool(shadows)
        self.look = look
        self.load_textures = load_textures
        self.backface_culling = bool(backface_culling)
        self.srgb = newton_uses_srgb() if srgb is None else bool(srgb)
        if texture_filter not in ("cuda", "cpu"):
            raise ValueError(f"texture_filter must be 'cuda' or 'cpu', got {texture_filter!r}")
        self.texture_filter = texture_filter
        self.world_count = int(model.world_count)
        self.worlds = list(range(self.world_count)) if worlds is None else [int(w) for w in worlds]
        self.background = background_from_u8(CLEAR_RGB_U8)
        self.set_lights(
            lights if lights is not None else [(NEWTON_DIRECTIONAL, (0.0, 0.0, 0.0), DEFAULT_LIGHT_DIRECTION)]
        )
        self._handle = None
        self._warned_nonfinite = False
        # Identity rotation far outside any max_distance: where a shape with a NaN pose is parked.
        self._parked = torch.tensor(
            [[1.0, 0.0, 0.0, 1.0e7], [0.0, 1.0, 0.0, 1.0e7], [0.0, 0.0, 1.0, 1.0e7]], device=self.device
        )
        self.last_update_s = 0.0
        self.last_trace_s = 0.0
        self._build()

    # ------------------------------------------------------------------ scene

    def set_lights(self, lights):
        """lights: iterable of (newton_type, position, orientation[, cast_shadow]); Newton lights are white.

        Inactive lights are left out by the caller.
        """
        vec, col, kind = [], [], []
        for light in lights:
            light_type, position, orientation = light[:3]
            cast = bool(light[3]) if len(light) > 3 else True
            color = np.ones(3, np.float32)
            if int(light_type) == NEWTON_DIRECTIONAL:
                d = -np.asarray(orientation, np.float32)
                vec.append(d / max(np.linalg.norm(d), 1e-12))
                k = 0
            else:
                vec.append(np.asarray(position, np.float32))
                k = 1
                if int(light_type) == NEWTON_SPOT:
                    k |= 4
                    color = np.asarray(orientation, np.float32)  # the kernel reads the spot axis here
            kind.append(k | (2 if cast else 0))
            col.append(color)
        if not vec:
            vec, col, kind = [np.zeros(3, np.float32)], [np.zeros(3, np.float32)], [0]
        self._lights = (
            torch.as_tensor(np.stack(vec), dtype=torch.float32, device=self.device),
            torch.as_tensor(np.stack(col), dtype=torch.float32, device=self.device),
            torch.as_tensor(np.asarray(kind, np.int32), dtype=torch.int32, device=self.device),
        )

    def _build(self):
        m = self.model
        t0 = time.perf_counter()
        shape_type = m.shape_type.numpy()
        shape_flags = m.shape_flags.numpy()
        shape_scale = m.shape_scale.numpy()
        shape_world = m.shape_world.numpy()
        sources = list(m.shape_source)

        visible = [i for i in range(len(shape_type)) if int(shape_flags[i]) & VISIBLE_FLAG]
        rendered = [i for i in visible if int(shape_type[i]) in RENDERED]
        skipped_types, skipped_counts = np.unique(
            [int(shape_type[i]) for i in visible if int(shape_type[i]) not in RENDERED] or [0], return_counts=True
        )
        self.skipped = {int(t): int(c) for t, c in zip(skipped_types, skipped_counts) if t != 0}

        in_worlds = set(self.worlds)
        rendered = [i for i in rendered if int(shape_world[i]) == -1 or int(shape_world[i]) in in_worlds]
        if not rendered:
            raise ValueError("the Newton model has no visible shape that HIPRT can render")

        # Unique geometries: (source, scale) for meshes, (type, scale) for primitives. Every shape
        # is an instance of one of them, so a robot repeated in N worlds is built once.
        geo_index = {}
        self._geometries = []
        tex_cache = {}
        tex_chunks = []
        tex_bytes = 0
        self._shapes = rendered
        instance_geo, instance_mask, tex_info, params = [], [], [], []
        for i in rendered:
            st = int(shape_type[i])
            scale = tuple(float(v) for v in shape_scale[i])
            src = sources[i] if i < len(sources) else None
            key = (id(src), scale) if st == MESH else (st, scale)
            if key not in geo_index:
                geo_index[key] = len(self._geometries)
                self._geometries.append(self._shape_geometry(st, scale, src))
            geo = geo_index[key]
            has_uvs = self._geometries[geo][4]
            info = np.full((SLOT_COUNT, 3), -1, np.int64)
            textured = False
            # render_context.py attaches textures to Mesh sources only.
            if self.load_textures and st == MESH and src is not None and getattr(src, "texture", None) is not None:
                h = getattr(src, "texture_hash", None) or id(src.texture)
                if h not in tex_cache:
                    rgb = _load_texture_rgb(src.texture)
                    tex_cache[h] = (tex_bytes, rgb.shape[1], rgb.shape[0])
                    tex_chunks.append(rgb.reshape(-1))
                    tex_bytes += rgb.size
                info[SLOT_ALBEDO] = tex_cache[h]
                textured = True
            world = int(shape_world[i])
            instance_geo.append(geo)
            instance_mask.append(GLOBAL_MASK if world < 0 else world + 1)
            tex_info.append(info)
            # roughness, metallic, opacity, emission, specular for the PBR look. The Newton look has
            # no BSDF and reads the channels as: 0 the GeoType of a curved primitive (else 0),
            # 1 the UV source (0 mesh UVs, 1 warp_raytrace's cubic projection for a textured mesh
            # without UVs), 3 and 4 the primitive's parameters.
            if self.look == "newton":
                kind, pa, pb = _primitive_params(st, scale)
                params.append(np.asarray([kind, 1.0 if (textured and not has_uvs) else 0.0, 1.0, pa, pb], np.float32))
            else:
                params.append(np.asarray([1.0, 0.0, 1.0, 0.0, 0.0], np.float32))

        dev = self.device
        self._shape_index = torch.as_tensor(rendered, dtype=torch.int64, device=dev)
        # Static per-shape data of the rendered shapes, on the render device.
        self._shape_xform = torch.as_tensor(m.shape_transform.numpy(), dtype=torch.float32, device=dev).reshape(-1, 7)[
            self._shape_index
        ]
        self._shape_body = torch.as_tensor(m.shape_body.numpy(), dtype=torch.int64, device=dev)[self._shape_index]
        ext = _ext()
        kernel = str(KERNEL)
        if self.look == "newton":
            kernel = _kernel_variant(
                kernel,
                "#define HIPRT_LOOK_NEWTON 1\n"
                f"#define HIPRT_NEWTON_MAX_DISTANCE {self.max_distance:.6e}f\n"
                f"#define HIPRT_NEWTON_SRGB {int(self.srgb)}\n"
                f"#define HIPRT_NEWTON_CULL {int(self.backface_culling)}\n"
                f"#define HIPRT_NEWTON_TEXTURE_FIXED {int(self.texture_filter == 'cuda')}\n",
            )
        self._kernel = kernel
        self._handle = ext.create(kernel, str(HIPRT_PREFIX / "include"))

        verts = [g[0] for g in self._geometries]
        faces = [g[1] for g in self._geometries]
        counts = [len(v) for v in verts]
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        face_offsets = np.concatenate([[0], np.cumsum([len(f) for f in faces])])
        ext.build_geometries(
            self._handle,
            torch.from_numpy(np.concatenate(verts)).to(dev),
            torch.from_numpy(np.concatenate(faces)).to(dev),
            torch.as_tensor(starts, dtype=torch.int64),
            torch.as_tensor(counts, dtype=torch.int64),
            torch.as_tensor(face_offsets, dtype=torch.int64),
        )
        ext.set_instances(
            self._handle,
            torch.as_tensor(instance_geo, dtype=torch.int64),
            torch.as_tensor(instance_mask, dtype=torch.int64),
        )
        ext.set_materials(
            self._handle,
            torch.from_numpy(np.concatenate([g[3] for g in self._geometries])).to(dev),
            torch.from_numpy(np.concatenate([g[2] for g in self._geometries])).to(dev),
            torch.as_tensor(
                np.concatenate(tex_chunks) if tex_chunks else np.zeros(1, np.uint8), dtype=torch.uint8, device=dev
            ),
            torch.as_tensor(np.stack(tex_info), dtype=torch.int64, device=dev),
            # warp_raytrace: albedo = shape_color * texture. The color is the per-frame albedo.
            torch.ones((len(rendered), 3), dtype=torch.float32, device=dev),
            torch.as_tensor(np.stack(params), dtype=torch.float32, device=dev),
        )
        self.build_s = time.perf_counter() - t0
        triangles = int(face_offsets[-1])
        logger.info(
            f"HIPRT scene: worlds={len(self.worlds)} instances={len(rendered)} geometries={len(self._geometries)} "
            f"({triangles} triangles) textures={len(tex_cache)} skipped_types={self.skipped} "
            f"build={self.build_s:.2f}s look={self.look} srgb={int(self.srgb)} cull={int(self.backface_culling)} "
            f"texture_filter={self.texture_filter} device={self.device}"
        )

    def _shape_geometry(self, st, scale, src):
        """(verts, faces, normals, uvs, has_uvs) of one shape, in its local frame with the scale applied."""
        has_uvs = False
        if st == MESH:
            scale_np = np.asarray(scale, np.float32)
            verts = np.asarray(src.vertices, np.float32).reshape(-1, 3) * scale_np
            faces = np.asarray(src.indices, np.int32).reshape(-1, 3)
            if np.prod(scale_np) < 0.0:
                # A mirroring scale reverses the winding of the scaled triangles. warp_raytrace takes the
                # face normal from the unscaled mesh (normalize(n / scale)), so restore the winding.
                faces = np.ascontiguousarray(faces[:, ::-1])
            normals = getattr(src, "normals", None)
            if normals is not None:
                normals = np.asarray(normals, np.float32).reshape(-1, 3)
                # warp_raytrace: normal_world = R * normalize(n / scale), 0 scale -> EPSILON (safe_div_vec3)
                normals = normals / np.where(scale_np != 0.0, scale_np, 1.0e-6)
                normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            uvs = getattr(src, "uvs", None)
            uvs = None if uvs is None else np.asarray(uvs, np.float32).reshape(-1, 2)
            has_uvs = uvs is not None and len(uvs) > 0
        else:
            verts, faces, normals = _primitive_mesh(st, scale)
            faces = _face_winding_outward(verts, faces, normals)
            uvs = None
        if has_uvs:
            uvs = np.stack([uvs[:, 0], 1.0 - uvs[:, 1]], axis=1)  # textures.flip_v
        if normals is None or len(normals) != len(verts):
            normals = np.zeros_like(verts)  # zero normal -> the kernel uses the face normal
        if not has_uvs or len(uvs) != len(verts):
            uvs = np.zeros((len(verts), 2), np.float32)
        faces = _pad_small_mesh(faces)
        return (
            np.ascontiguousarray(verts, np.float32),
            np.ascontiguousarray(faces, np.int32),
            np.ascontiguousarray(normals, np.float32),
            np.ascontiguousarray(uvs, np.float32),
            has_uvs,
        )

    # ------------------------------------------------------------------ per frame

    def shape_matrices(self, state):
        """(instance_count, 3, 4) world transforms: body_q[shape_body] * shape_transform (bvh.py)."""
        import warp as wp

        xs, body = self._shape_xform, self._shape_body
        tb = torch.zeros((len(body), 7), device=self.device)
        tb[:, 6] = 1.0
        if state is not None and state.body_q is not None and state.body_q.shape[0] > 0:
            bq = wp.to_torch(state.body_q).to(self.device, torch.float32).reshape(-1, 7)
            has = body >= 0
            tb[has] = bq[body[has]]
        p = tb[:, :3] + _quat_rotate(tb[:, 3:], xs[:, :3])
        q = _quat_mul(tb[:, 3:], xs[:, 3:])
        mats = torch.empty((len(body), 3, 4), device=self.device)
        mats[:, :, :3] = _quat_to_mat(q)
        mats[:, :, 3] = p
        # A diverged simulation hands over NaN / inf poses. They poison the TLAS (frames of hundreds
        # of ms) and draw nothing anyway, so park those instances beyond every ray instead.
        bad = ~torch.isfinite(mats).reshape(len(body), -1).all(dim=1)
        if bool(bad.any()):
            if not self._warned_nonfinite:
                self._warned_nonfinite = True
                logger.warning(
                    f"HIPRT scene: {int(bad.sum())} of {len(body)} shapes have a non-finite transform "
                    "(the simulation state contains NaN / inf); they are not drawn."
                )
            mats[bad] = self._parked
        return mats

    def shape_albedo(self):
        """(instance_count, 3) albedo the kernel shades with: model.shape_color, linearized for sRGB Newton."""
        m = self.model
        if m.shape_color is None:
            return torch.ones((len(self._shape_body), 3), device=self.device)
        color = torch.as_tensor(m.shape_color.numpy(), dtype=torch.float32, device=self.device).reshape(-1, 3)
        color = color[self._shape_index]
        return srgb_to_linear(color) if (self.srgb and self.look == "newton") else color

    def update(self, state):
        """Upload the instance transforms and colors of this frame and rebuild the TLAS."""
        t0 = time.perf_counter()
        # The colors are read every frame: visual-material events write model.shape_color.
        _ext().update_instances(self._handle, self.shape_matrices(state).contiguous(), self.shape_albedo().contiguous())
        torch.cuda.synchronize(self.device)
        self.last_update_s = time.perf_counter() - t0

    def render_worlds(self, worlds, cameras, height, width, background=None, max_distance=None):
        """Display-encoded [0, 1] RGB float (N, H, W, 3), on the render device: one launch for N cameras.

        Args:
            worlds: World of each camera; its rays see that world's shapes and the global ones.
            cameras: Float32 (N, 13) camera rows, see :func:`camera_rows`.
            background: RGB written where a ray hits nothing; defaults to Newton's clear color.
            max_distance: Far limit of the primary rays [m]; defaults to the scene's max_distance.
                Newton look only.
        """
        rows = torch.as_tensor(cameras, dtype=torch.float32).reshape(-1, 13)
        ext_rows = torch.zeros((rows.shape[0], 16), dtype=torch.float32)
        ext_rows[:, :13] = rows
        if max_distance is not None and self.look == "newton":
            ext_rows[:, 13] = float(max_distance)
        # Instance masks are uint32; int32 carries the same bits to the kernel.
        masks = (torch.as_tensor(list(worlds), dtype=torch.int64) + 1).to(torch.int32)
        if len(masks) != len(ext_rows):
            raise ValueError(f"{len(masks)} worlds for {len(ext_rows)} cameras")
        image = torch.empty((len(ext_rows), height, width, 3), dtype=torch.float32, device=self.device)
        bg = self.background if background is None else background
        t0 = time.perf_counter()
        _ext().render_worlds(
            self._handle,
            image,
            ext_rows.to(self.device),
            masks.to(self.device),
            self._lights[0],
            self._lights[1],
            self._lights[2],
            self.ambient,
            self.diffuse,
            bg[0],
            bg[1],
            bg[2],
            self.shadows,
        )
        torch.cuda.synchronize(self.device)
        self.last_trace_s = time.perf_counter() - t0
        return image

    def render(self, world, cameras, height, width, background=None, max_distance=None):
        """:meth:`render_worlds` for several cameras looking at the same world."""
        rows = torch.as_tensor(cameras, dtype=torch.float32).reshape(-1, 13)
        return self.render_worlds([world] * len(rows), rows, height, width, background, max_distance)

    def close(self):
        if getattr(self, "_handle", None) is not None:
            _ext().destroy(self._handle)
            self._handle = None


def background_from_u8(rgb_u8):
    """Float RGB that `to_u8` truncates back to the given 8-bit clear color."""
    return tuple((int(c) + 0.5) / 255.0 for c in rgb_u8)


def to_u8(image):
    """warp_raytrace pack_rgba_to_uint32: uint32(x * 255) clamped, i.e. truncation."""
    return (image.clamp(0.0, 1.0) * 255.0).to(torch.uint8)


def camera_rows(positions, quats_xyzw_opengl, tan_half_fovy=None, *, intrinsics=None, width=None, height=None):
    """CPU float32 (N, 13) camera rows from OpenGL-convention camera poses (x right, y up, -z forward).

    Give either `tan_half_fovy` (centered pinhole with square pixels) or `intrinsics` (N or 1, 3, 3)
    together with the image `width` and `height`. With intrinsics the rows reproduce warp_raytrace's
    ray through pixel (x, y), normalize((x + 0.5 - cx) / fx, -(y + 0.5 - cy) / fy, -1): the kernel
    builds its rays as right * a + up * b + forward with a, b spanning +-tan * aspect and +-tan,
    so fx != fy scales `right` and an off-center principal point shifts `forward`.
    """
    pos = torch.as_tensor(positions, dtype=torch.float32).reshape(-1, 3).cpu()
    q = torch.as_tensor(quats_xyzw_opengl, dtype=torch.float32).reshape(-1, 4).cpu()
    r = _quat_to_mat(q)
    right, up, forward = r[:, :, 0], r[:, :, 1], -r[:, :, 2]
    if intrinsics is None:
        tan = torch.as_tensor(tan_half_fovy, dtype=torch.float32).reshape(-1).cpu().expand(len(pos))
    else:
        k = torch.as_tensor(intrinsics, dtype=torch.float32).reshape(-1, 3, 3).cpu().expand(len(pos), 3, 3)
        fx, fy, cx, cy = k[:, 0, 0], k[:, 1, 1], k[:, 0, 2], k[:, 1, 2]
        tan = float(height) / (2.0 * fy)
        forward = (
            forward
            + right * ((0.5 * float(width) - cx) / fx)[:, None]
            + up * ((cy - 0.5 * float(height)) / fy)[:, None]
        )
        right = right * (fy / fx)[:, None]
    return torch.cat([pos, right, up, forward, tan[:, None]], dim=1).contiguous()


def _quat_rotate(q, v):
    """Rotate v by unit quaternions q (xyzw)."""
    u, w = q[:, :3], q[:, 3:4]
    t = 2.0 * torch.cross(u, v, dim=1)
    return v + w * t + torch.cross(u, t, dim=1)


def _quat_mul(a, b):
    ax, ay, az, aw = a.unbind(1)
    bx, by, bz, bw = b.unbind(1)
    return torch.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dim=1,
    )


def _quat_to_mat(q):
    x, y, z, w = q.unbind(1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        dim=1,
    ).reshape(-1, 3, 3)
