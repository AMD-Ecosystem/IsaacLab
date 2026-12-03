Added
^^^^^

* Added :class:`~isaaclab_newton.renderers.HiprtRenderer` and
  :class:`~isaaclab_newton.renderers.HiprtRendererCfg`, a camera renderer for
  AMD GPUs. It traces the ``rgb`` and ``rgba`` outputs of the Newton Warp
  renderer's scene with HIPRT and reproduces that renderer's shading; the other
  outputs are rendered by the Newton Warp renderer. HIPRT is built separately
  with ``isaaclab_newton/renderers/hiprt/build_hiprt.sh``.
