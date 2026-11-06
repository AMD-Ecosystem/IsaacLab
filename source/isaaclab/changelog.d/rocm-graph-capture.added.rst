* Added :func:`~isaaclab.utils.warp.utils.supports_graph_capture` to check whether Warp can capture CUDA graphs on a
  device, and :func:`~isaaclab.test.utils.skip_without_graph_capture` to skip the capture part of a test on devices
  that cannot.
* Added the HIP version to the GPU info benchmark recorder on ROCm builds of PyTorch.
