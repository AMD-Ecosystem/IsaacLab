* Fixed the captured Newton IK solver of the GB300 Sharpa insertion task on GPU devices whose Warp build cannot capture
  CUDA graphs, such as HIP devices on ROCm, by solving eagerly.
