* Fixed CUDA graph capture of Newton actuators and graph memory reservation on GPU devices whose Warp build cannot
  capture graphs, such as HIP devices on ROCm, by running them eagerly.
