* Fixed particle surface extraction on GPU devices whose Warp build cannot capture CUDA graphs, such as HIP devices
  on ROCm, by running it eagerly.
