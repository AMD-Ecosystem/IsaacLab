* Fixed physics steps, BVH refits, ray casts, frame transforms and Warp rendering on GPU devices whose Warp build cannot
  capture CUDA graphs, such as HIP devices on ROCm. They ran eagerly inside a capture that produced no graph, which
  stepped physics twice per step and failed on replay; they now run eagerly without capturing.
