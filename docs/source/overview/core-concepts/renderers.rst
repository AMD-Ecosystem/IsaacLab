.. _overview_renderers:

Renderers
=========

Isaac Lab uses a pluggable renderer architecture to support different rendering backends for camera sensors.
The :class:`~isaaclab.renderers.BaseRenderer` abstract base class defines the interface that all renderer
implementations must follow.

Isaac Lab supports four rendering backends:

- **Isaac RTX renderer** (``IsaacRtxRendererCfg``) — NVIDIA's Omniverse RTX rendering pipeline
  running inside Isaac Sim. Requires Isaac Sim. Best for photorealistic rendering, full camera
  sensor support (RGB, depth, semantic segmentation, etc.), and production quality outputs.
- **OVRTX renderer** (``OVRTXRendererCfg``) — A standalone RTX path-tracing renderer provided by
  the ``isaaclab_ov`` extension. Delivers RTX-quality rendering.
- **Newton Warp renderer** (``NewtonWarpRendererCfg``) — A lightweight GPU-accelerated renderer
  built on NVIDIA Warp. Works with the Newton physics backend and does **not** require Isaac Sim
  (kit-less mode). Ideal for training workflows where full RTX fidelity is not needed.
- **HIPRT renderer** (``HiprtRendererCfg``) — Draws the scene of the Newton Warp renderer on an
  AMD GPU with `HIPRT <https://github.com/GPUOpen-LibrariesAndSDKs/HIPRT>`_, AMD's ray tracing
  library for HIP. Works with the Newton physics backend and does **not** require Isaac Sim.
  See :ref:`overview_renderers_hiprt`.

Choosing a renderer backend
----------------------------

+---------------------+-------------------------------+---------------------------------+
| Backend             | Requires Isaac Sim?           | Best For                        |
+=====================+===============================+=================================+
| Isaac RTX           | Yes                           | Full sensor fidelity, RTX       |
|                     |                               | photorealism, PhysX backend     |
+---------------------+-------------------------------+---------------------------------+
| OVRTX               | No (kit-less; needs           | RTX-quality rendering without   |
|                     | ``isaaclab_ov`` + ``ovrtx``)  | requiring Isaac Sim             |
+---------------------+-------------------------------+---------------------------------+
| Newton Warp         | No (kit-less)                 | Newton backend, fast training   |
+---------------------+-------------------------------+---------------------------------+
| HIPRT               | No (kit-less; needs a ROCm    | Newton backend, color cameras   |
|                     | build of PyTorch and HIPRT)   | on AMD GPUs                     |
+---------------------+-------------------------------+---------------------------------+

.. note::

   Visualization markers are not yet supported by Newton-based renderer backends,
   including the Newton Warp renderer. Use an RTX-based renderer, such as the
   Isaac RTX renderer or OVRTX renderer, when marker visualization is needed.

.. note::
   **Temporal information for camera-based RL.** Unlike RTX modes with temporal
   anti-aliasing (DLSS, DLAA, TAA), the Newton Warp renderer does not inject
   prior-frame information into the current image. Camera-control tasks that depend
   on velocity-like visual cues should add explicit temporal observations
   (e.g. task-local frame stacking) rather than relying on renderer-specific artifacts.

Architecture Overview
---------------------

The renderer system consists of:

1. **BaseRenderer** — Abstract base class defining the rendering lifecycle and interface
2. **Renderer** — Factory that instantiates the appropriate backend based on renderer configuration class
3. **RendererCfg** — Base configuration; each backend extends it with backend-specific options
4. **Concrete implementations** — Backend-specific renderers in extension packages
5. **RenderContext** — A management class for instantiating and accessing renderer instances using a **RendererCfg**.
   After instantiation, a config can then be used to acquire the instance of the renderer as needed.

.. code-block:: python

   import isaaclab.sim as sim_utils
   from isaaclab.renderers import BaseRenderer
   from isaaclab_newton.renderers import NewtonWarpRendererCfg

   # Create a Newton Warp renderer (no Isaac Sim required)
   sim_ctx = sim_utils.SimulationContext.instance()
   # RenderContext.get_renderer will instantiate the renderer backend
   # or return an existing renderer with a matching config
   renderer: BaseRenderer = sim_ctx.render_context.get_renderer(NewtonWarpRendererCfg())
   assert isinstance(renderer, BaseRenderer)

For the RTX renderer (requires Isaac Sim):

.. code-block:: python

   import isaaclab.sim as sim_utils
   from isaaclab.renderers import BaseRenderer
   from isaaclab_physx.renderers import IsaacRtxRendererCfg

   # Create an RTX renderer
   sim_ctx = sim_utils.SimulationContext.instance()
   # RenderContext.get_renderer will instantiate the renderer backend
   # or return an existing renderer with a matching config
   renderer: BaseRenderer = sim_ctx.render_context.get_renderer(IsaacRtxRendererCfg())

For RTX renderer settings and presets (quality, balanced, performance), see
:doc:`/source/how-to/configure_rendering`.

Core concepts
-------------

- **Use the RenderContext**: Always instantiate renderers via the RenderContext with a renderer-specific config class
  (e.g. ``sim_ctx.render_context.get_renderer(IsaacRtxRendererCfg())``). Do not import or instantiate concrete backend classes
  (e.g. ``IsaacRtxRenderer``, ``OVRTXRenderer``) directly—their names and package locations are
  implementation details and may change without notice.

- **Lightweight config imports**: Importing a renderer configuration class does not pull in backend-specific
  dependencies. The backend is lazily loaded when the renderer is instantiated, and instantiation may fail
  if the backend is not installed.

  .. code-block:: python

     import isaaclab.sim as sim_utils
     from isaaclab.renderers import BaseRenderer
     # Lightweight: does not import OVRTX backend dependencies
     from isaaclab_ov.renderers import OVRTXRendererCfg

     # Lazily loads ovrtx when instantiated; may fail if isaaclab_ov / ovrtx is not installed
     sim_ctx = sim_utils.SimulationContext.instance()
     renderer: BaseRenderer = sim_ctx.render_context.get_renderer(OVRTXRendererCfg())

Installing the OVRTX renderer
------------------------------

The OVRTX renderer is provided by the ``isaaclab_ov`` extension. The extension's
source package ships with the core install, but the renderer's ``ovrtx`` runtime
wheel (the `ovrtx <https://github.com/NVIDIA-Omniverse/ovrtx>`_ package, hosted on
``pypi.nvidia.com``) is **not** installed by default. You must request it
explicitly — OVRTX does **not** require Isaac Sim.

Install via the Isaac Lab CLI using the ``ov[ovrtx]`` token:

.. code-block:: bash

   # Install the ovrtx runtime wheel on top of an existing install
   ./isaaclab.sh -i ov[ovrtx]

.. note::

   The bare ``ov`` token does **not** install any runtime wheel (the source
   packages are already part of the core install). Use ``ov[ovrtx]`` (or ``ov[all]``)
   to pull in the ``ovrtx`` dependency.

Or install manually with pip (note the ``[ovrtx]`` extra and the extra index URL):

.. code-block:: bash

   pip install --extra-index-url https://pypi.nvidia.com -e "source/isaaclab_ov[ovrtx]"

- **Opaque render data**: The render data object returned by :meth:`~isaaclab.renderers.BaseRenderer.create_render_data` is passed to
  subsequent renderer methods. It should be completely opaque to the caller: inspecting or modifying it
  via get/set attributes is an anti-pattern and breaks the API contract.

.. note::

   The :class:`~isaaclab.renderers.BaseRenderer` class is under active development and may change without notice.

.. _overview_renderers_hiprt:

Using the HIPRT renderer
------------------------

The HIPRT renderer traces the color outputs (``rgb`` and ``rgba``) of a camera on an AMD GPU. It reads
the Newton model and the body poses that the Newton Warp renderer reads and reproduces its shading, so
a camera can switch between the two renderers without the image changing: on the scene of the
renderer's test, more than 99% of the pixels are identical and the rest differ by one 8-bit level.
All environments are traced in one kernel launch.

**Requirements.** An AMD GPU supported by ROCm, a ROCm SDK with ``hipcc``, CMake, a C++17 compiler
and a ROCm build of PyTorch.

**Build HIPRT.** HIPRT is not shipped with Isaac Lab. Build it once:

.. code-block:: bash

   HIP_PATH=/opt/rocm bash source/isaaclab_newton/isaaclab_newton/renderers/hiprt/build_hiprt.sh

The script clones HIPRT at a pinned commit, applies the patches next to it and installs the result
under ``~/.cache/isaaclab/hiprt``. Set ``HIPRT_PATH`` (source tree) and ``HIPRT_PREFIX`` (install
prefix) to use other locations, for the build and at run time. With ROCm installed from pip packages,
``HIP_PATH`` is the output of ``hipconfig --path``, and the directory of ``libamdhip64.so`` has to be
on ``LD_LIBRARY_PATH``. The first camera compiles a PyTorch extension and the trace kernel, which
takes about half a minute; both are cached.

**Select the renderer.** Tasks whose cameras use
:class:`~isaaclab_tasks.utils.presets.MultiBackendRendererCfg` take it from the command line:

.. code-block:: bash

   python train.py --task=Isaac-Cartpole-Camera-Presets-Direct-v0 --device cpu \
       physics=newton_mjwarp renderer=hiprt_renderer presets=rgb

In a task of your own, set it on the camera configuration:

.. code-block:: python

   from isaaclab_newton.renderers import HiprtRendererCfg

   camera_cfg = CameraCfg(..., renderer_cfg=HiprtRendererCfg())

**What to expect.**

- ``HiprtRendererCfg`` extends ``NewtonWarpRendererCfg``; the settings of the Newton Warp renderer
  (shadows, textures, ambient lighting, backface culling, maximum distance) apply to both.
- The simulation and HIPRT may sit on different devices: ``HiprtRendererCfg.hiprt_device`` selects
  the GPU that traces. The tested setup runs Newton on the CPU (``--device cpu``) and HIPRT on the
  GPU; each frame then copies the body poses to the GPU and the 8-bit image back.
- Depth, normals, albedo, HDR color and instance segmentation are not traced by HIPRT. The Newton
  Warp renderer renders them on the simulation device, as it does on its own.
- Rigid shapes are drawn: boxes, spheres, capsules, cylinders, cones, ellipsoids, planes and meshes.
  Height fields and Gaussians are not.
- A camera with ``CameraCfg.isp_cfg`` is refused: the ISP pipeline produces the color output from
  the Newton Warp renderer's HDR image. Use ``NewtonWarpRendererCfg`` for such cameras.

See Also
--------

- :doc:`scene_data_providers` — how scene data flows from physics backends to renderers
- :doc:`/source/overview/core-concepts/visualization` — lightweight visualizer backends for interactive feedback
