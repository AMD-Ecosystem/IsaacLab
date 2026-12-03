// Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT

// Host-only translation unit: every HIP call here is a runtime API call and the trace kernel is
// compiled at run time by hiprtc, so this file is built with the C++ compiler, not hipcc.
// That keeps the build independent of the ROCm development headers (rocThrust, hipSPARSE, ...)
// that <ATen/cuda/CUDAContext.h> and a hipcc build of the torch headers would pull in, and that a
// pip-installed ROCm SDK (rocm-sdk-core, as in the rocm/pytorch images) does not ship.
// Only the current torch stream is needed from the HIP context.
#include <c10/hip/HIPStream.h>
#include <torch/extension.h>

#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#include <hiprt/hiprt.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// All instances go into one TLAS so every ray runs a single traversal.
// (The renderer used to split instances into scenes of <= 512; the kernel
// still maps hit -> geometry as scene * instances_per_scene + instanceID.)
constexpr uint32_t kMaxInstancesPerScene = 1u << 20;

// Must match CameraSet in trace_kernel.h (the kernel argument is copied byte for byte).
constexpr int kMaxCameras = 8;
constexpr int kCameraFloats = 13;
// Row length of the extended camera buffer (kCameraExtFloats in trace_kernel.h).
constexpr int kCameraExtFloats = 16;
struct CameraSet {
  int count;
  float data[kMaxCameras * kCameraFloats];
};

void hip_check(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(err));
  }
}

void hiprt_check(hiprtError err, const char* what) {
  if (err != hiprtSuccess) {
    throw std::runtime_error(std::string(what) + ": hiprtError=" + std::to_string(static_cast<int>(err)));
  }
}

hiprtApiStream current_stream() {
  return reinterpret_cast<hiprtApiStream>(c10::cuda::getCurrentCUDAStream().stream());
}

#include <cstdlib>
#include <cstdio>

static hiprtBuildFlags env_build_flags(const char* name, hiprtBuildFlags fallback) {
  const char* value = std::getenv(name);
  return value && *value ? static_cast<hiprtBuildFlags>(std::strtoul(value, nullptr, 0)) : fallback;
}

struct HiprtRenderer {
  hiprtContext ctxt = nullptr;
  hiprtDevicePtr geom_temp = nullptr;
  hiprtDevicePtr scene_temp = nullptr;
  size_t geom_temp_bytes = 0;
  size_t scene_temp_bytes = 0;

  std::vector<hiprtGeometry> geoms;
  std::vector<hiprtGeometryBuildInput> geom_inputs;
  torch::Tensor verts;
  torch::Tensor faces;
  torch::Tensor vert_offsets;
  torch::Tensor face_offsets;
  torch::Tensor vert_offsets_dev;
  torch::Tensor face_offsets_dev;
  torch::Tensor texcoords;
  torch::Tensor normals;
  torch::Tensor texture_data;
  torch::Tensor texture_info;
  torch::Tensor texture_factors;
  torch::Tensor material_params;
  torch::Tensor instances_dev;
  torch::Tensor frames_dev;
  torch::Tensor albedo;
  // Instances of the TLAS. build_geometries makes one per geometry; set_instances replaces them
  // with any number of instances that share geometries (and their BLAS), each with a mask.
  int64_t instance_count = 0;
  torch::Tensor instance_masks_dev;  // int32 bit patterns of the uint32 instance masks, or undefined

  std::vector<hiprtScene> scenes;
  std::vector<hiprtSceneBuildInput> scene_inputs;
  torch::Tensor scenes_dev;
  bool scene_built = false;

  hiprtApiFunction kernel = nullptr;
  hiprtFuncTable func_table = nullptr;
  std::string kernel_src;

  // render_cameras_async: one stream and one completion event per camera.
  std::vector<hipStream_t> cam_streams;
  std::vector<int> cam_stream_prio;
  std::vector<hipEvent_t> cam_done;
  hipEvent_t inputs_ready = nullptr;
  hipStream_t copy_stream = nullptr;
  // Per launched camera: device planes (color, albedo, normal) and their pinned host destinations.
  std::vector<std::array<void*, 3>> cam_dev;
  std::vector<std::array<void*, 3>> cam_host;
  size_t cam_plane_bytes = 0;

  // Persistent schedule (see HiprtTraceKernel): one slot per launch shape.
  struct Sched {
    int ncam = 0, width = 0, height = 0;
    int tiles = 0;
    uint32_t* dev = nullptr;        // [counter, pad, units...]
    uint32_t* cost_dev = nullptr;   // ticks per tile
    uint32_t* host_units = nullptr; // pinned upload buffer
    uint32_t* host_cost = nullptr;  // pinned copy of the last launch's cost_dev
    hipEvent_t cost_ready = nullptr;
    hipEvent_t ev_k0 = nullptr, ev_k1 = nullptr;  // kernel timing (HIPRT_PERSIST_LOG)
    bool have_cost = false;
    int cap_units = 0;
  };
  std::vector<Sched> sched;
  int resident_waves = 0;
};

void free_sched(HiprtRenderer::Sched& s) {
  if (s.cost_ready) (void)hipEventSynchronize(s.cost_ready), (void)hipEventDestroy(s.cost_ready);
  if (s.dev) (void)hipFree(s.dev);
  if (s.cost_dev) (void)hipFree(s.cost_dev);
  if (s.host_units) (void)hipHostFree(s.host_units);
  if (s.host_cost) (void)hipHostFree(s.host_cost);
  s = HiprtRenderer::Sched{};
}

int env_int(const char* name, int fallback) {
  const char* v = std::getenv(name);
  return v && *v ? std::atoi(v) : fallback;
}

void destroy_renderer(HiprtRenderer* r) {
  if (!r) return;
  auto stream = current_stream();
  (void)stream;
  for (auto scene : r->scenes) {
    if (scene && r->ctxt) hiprtDestroyScene(r->ctxt, scene);
  }
  if (!r->geoms.empty() && r->ctxt) {
    hiprtDestroyGeometries(r->ctxt, static_cast<uint32_t>(r->geoms.size()), r->geoms.data());
  }
  if (r->geom_temp) (void)hipFree(r->geom_temp);
  if (r->scene_temp) (void)hipFree(r->scene_temp);
  if (r->func_table && r->ctxt) hiprtDestroyFuncTable(r->ctxt, r->func_table);
  for (auto e : r->cam_done) (void)hipEventDestroy(e);
  for (auto st : r->cam_streams) (void)hipStreamDestroy(st);
  if (r->inputs_ready) (void)hipEventDestroy(r->inputs_ready);
  if (r->copy_stream) (void)hipStreamDestroy(r->copy_stream);
  for (auto& sc : r->sched) free_sched(sc);
  if (r->ctxt) hiprtDestroyContext(r->ctxt);
  delete r;
}

HiprtRenderer* create_renderer(const std::string& kernel_path, const std::string& hiprt_include) {
  torch::Device device(torch::kCUDA, 0);
  (void)device;
  int hip_dev = 0;
  hip_check(hipGetDevice(&hip_dev), "hipGetDevice");
  hipDevice_t raw_dev{};
  hip_check(hipDeviceGet(&raw_dev, hip_dev), "hipDeviceGet");
  hipCtx_t raw_ctx = nullptr;
  hipError_t ctx_err = hipCtxGetCurrent(&raw_ctx);
  if (ctx_err != hipSuccess || raw_ctx == nullptr) {
    hip_check(hipDevicePrimaryCtxRetain(&raw_ctx, raw_dev), "hipDevicePrimaryCtxRetain");
  }

  auto* r = new HiprtRenderer();
  hiprtContextCreationInput input{};
  input.ctxt = raw_ctx;
  input.device = static_cast<hiprtApiDevice>(raw_dev);
  input.deviceType = hiprtDeviceAMD;
  try {
    hiprt_check(hiprtCreateContext(HIPRT_API_VERSION, input, r->ctxt), "hiprtCreateContext");
    hiprtSetLogLevel(r->ctxt, hiprtLogLevelError);
    // Compiled trace / BVH-builder kernels are cached here. HIPRT_KERNEL_CACHE lets a container
    // keep the cache on a mounted volume instead of its own /tmp.
    const char* cache_dir = std::getenv("HIPRT_KERNEL_CACHE");
    hiprtSetCacheDirPath(r->ctxt, (cache_dir && *cache_dir) ? cache_dir : "/tmp/hiprt_kernel_cache");

    std::ifstream in(kernel_path);
    if (!in) throw std::runtime_error("cannot open HIPRT kernel " + kernel_path);
    std::ostringstream ss;
    ss << in.rdbuf();
    r->kernel_src = ss.str();
    if (r->kernel_src.find("CameraSet") == std::string::npos) {
      throw std::runtime_error(
          "HIPRT kernel " + kernel_path + " predates the CameraSet launch argument this bridge passes");
    }

    const char* func_name = "HiprtTraceKernel";
    std::string include_flag = "-I" + hiprt_include;
    const char* opts[8];
    uint32_t nopts = 0;
    opts[nopts++] = "-std=c++17";
    opts[nopts++] = "-ffast-math";
    // libhiprt is built without BITCODE, so the HIPRT traversal is already
    // compiled from headers in this TU and fully inlined (no s_swappc).
    // hiprtc defaults to -O3; -O2 skips the O3-only passes that grow the
    // inlined traversal loop and runs the latency-bound trace kernel ~2.5% faster.
    opts[nopts++] = "-O2";
    if (!hiprt_include.empty()) {
      opts[nopts++] = include_flag.c_str();
    }

    // One geom type / ray type: SAPIEN-style opaque backface ignore filter.
    hiprtFuncNameSet name_set{};
    name_set.intersectFuncName = nullptr;
    name_set.filterFuncName = "SapienOpaqueBackfaceFilter";
    hiprt_check(
        hiprtBuildTraceKernels(
            r->ctxt,
            1,
            &func_name,
            r->kernel_src.c_str(),
            "HiprtTraceKernel",
            0,
            nullptr,
            nullptr,
            nopts,
            opts,
            1,
            1,
            &name_set,
            &r->kernel,
            nullptr,
            true),
        "hiprtBuildTraceKernels");
    hiprt_check(hiprtCreateFuncTable(r->ctxt, 1, 1, r->func_table), "hiprtCreateFuncTable");
    hiprtFuncDataSet data_set{};
    data_set.intersectFuncData = nullptr;
    data_set.filterFuncData = nullptr;
    hiprt_check(hiprtSetFuncTable(r->ctxt, r->func_table, 0, 0, data_set), "hiprtSetFuncTable");
  } catch (...) {
    destroy_renderer(r);
    throw;
  }
  return r;
}

void ensure_buf(hiprtDevicePtr& ptr, size_t& cap, size_t need) {
  if (need == 0) return;
  if (ptr && cap >= need) return;
  if (ptr) hip_check(hipFree(ptr), "hipFree temp");
  hip_check(hipMalloc(&ptr, need), "hipMalloc temp");
  cap = need;
}

void build_geometries(
    HiprtRenderer* r,
    torch::Tensor verts,
    torch::Tensor faces,
    torch::Tensor vert_starts,
    torch::Tensor vert_counts,
    torch::Tensor face_offsets) {
  TORCH_CHECK(verts.is_cuda() && verts.dtype() == torch::kFloat32 && verts.dim() == 2 && verts.size(1) == 3);
  TORCH_CHECK(faces.is_cuda() && faces.dtype() == torch::kInt32 && faces.dim() == 2 && faces.size(1) == 3);
  TORCH_CHECK(vert_starts.is_cpu() && vert_starts.dtype() == torch::kInt64);
  TORCH_CHECK(vert_counts.is_cpu() && vert_counts.dtype() == torch::kInt64);
  TORCH_CHECK(face_offsets.is_cpu() && face_offsets.dtype() == torch::kInt64);
  TORCH_CHECK(
      vert_starts.numel() > 0 &&
      vert_starts.numel() == vert_counts.numel() &&
      face_offsets.numel() == vert_starts.numel() + 1);

  r->verts = verts.contiguous();
  r->faces = faces.contiguous();
  r->vert_offsets = vert_starts.contiguous();
  r->face_offsets = face_offsets.contiguous();
  r->vert_offsets_dev = r->vert_offsets.to(r->verts.device(), torch::kInt64);
  r->face_offsets_dev = r->face_offsets.to(r->verts.device(), torch::kInt64);
  auto counts = vert_counts.contiguous();

  const int64_t n = r->vert_offsets.numel();
  TORCH_CHECK(n > 0, "no HIPRT meshes");

  if (!r->geoms.empty()) {
    hiprtDestroyGeometries(r->ctxt, static_cast<uint32_t>(r->geoms.size()), r->geoms.data());
    r->geoms.clear();
  }
  for (auto scene : r->scenes) {
    if (scene) hiprtDestroyScene(r->ctxt, scene);
  }
  r->scenes.clear();
  r->scene_inputs.clear();
  r->scenes_dev = torch::Tensor();
  r->scene_built = false;

  r->geom_inputs.assign(static_cast<size_t>(n), hiprtGeometryBuildInput{});
  r->geoms.assign(static_cast<size_t>(n), nullptr);
  std::vector<hiprtGeometry*> geom_addrs(static_cast<size_t>(n));
  auto vo = r->vert_offsets.accessor<int64_t, 1>();
  auto vc = counts.accessor<int64_t, 1>();
  auto offsets = r->face_offsets.accessor<int64_t, 1>();

  hiprtBuildOptions options{};
  options.buildFlags = env_build_flags("HIPRT_BLAS_FLAGS", hiprtBuildFlagBitPreferHighQualityBuild);
  // The upstream BatchBuilder still produces incomplete BVHs on gfx950/wave64.
  // A zero cutoff routes every geometry through the corrected LBVH path.
  options.batchBuildMaxPrimCount = 0;

  auto* vptr = r->verts.data_ptr<float>();
  auto* fptr = r->faces.data_ptr<int>();

  for (int64_t i = 0; i < n; ++i) {
    hiprtTriangleMeshPrimitive mesh{};
    mesh.vertices = vptr + vo[i] * 3;
    mesh.vertexCount = static_cast<uint32_t>(vc[i]);
    mesh.vertexStride = sizeof(float) * 3;
    mesh.triangleIndices = fptr + offsets[i] * 3;
    mesh.triangleCount = static_cast<uint32_t>(offsets[i + 1] - offsets[i]);
    mesh.triangleStride = sizeof(int) * 3;
    TORCH_CHECK(
        mesh.vertexCount >= 3 && mesh.triangleCount >= 1,
        "invalid HIPRT chunk at ", i);
    r->geom_inputs[i].type = hiprtPrimitiveTypeTriangleMesh;
    // geomType 0 enables the SapienOpaqueBackfaceFilter func-table entry.
    r->geom_inputs[i].geomType = 0;
    r->geom_inputs[i].primitive.triangleMesh = mesh;
    geom_addrs[i] = &r->geoms[i];
  }
  hiprt_check(
      hiprtCreateGeometries(
          r->ctxt,
          static_cast<uint32_t>(n),
          r->geom_inputs.data(),
          options,
          geom_addrs.data()),
      "hiprtCreateGeometries");

  size_t temp = 0;
  hiprt_check(
      hiprtGetGeometriesBuildTemporaryBufferSize(
          r->ctxt, static_cast<uint32_t>(n), r->geom_inputs.data(), options, temp),
      "hiprtGetGeometriesBuildTemporaryBufferSize");
  ensure_buf(r->geom_temp, r->geom_temp_bytes, temp);
  hiprt_check(
      hiprtBuildGeometries(
          r->ctxt,
          hiprtBuildOperationBuild,
          static_cast<uint32_t>(n),
          r->geom_inputs.data(),
          options,
          r->geom_temp,
          0,
          r->geoms.data()),
      "hiprtBuildGeometries");
  hip_check(hipDeviceSynchronize(), "sync after BLAS");

  r->instances_dev = torch::empty({n, 2}, r->verts.options().dtype(torch::kInt64));
  auto inst = r->instances_dev.contiguous();
  std::vector<hiprtInstance> host_inst(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    host_inst[i].type = hiprtInstanceTypeGeometry;
    host_inst[i].geometry = r->geoms[i];
  }
  hip_check(
      hipMemcpy(inst.data_ptr(), host_inst.data(), sizeof(hiprtInstance) * static_cast<size_t>(n), hipMemcpyHostToDevice),
      "copy instances");
  r->instances_dev = inst;

  r->frames_dev = torch::zeros({n, 16}, r->verts.options().dtype(torch::kFloat32));
  r->albedo = torch::ones({n, 3}, r->verts.options().dtype(torch::kFloat32)) * 0.7f;
  r->instance_count = n;
  r->instance_masks_dev = torch::Tensor();
}

// Replace the one-instance-per-geometry default with `geometry_index.numel()` instances. Instance i
// draws geometry geometry_index[i], so repeated shapes (the same robot in every world of a batched
// simulation) share one BLAS. masks[i] is the instance mask: rays launched with a world mask
// (render_worlds) enter only instances whose mask equals it or is 0xffffffff.
// Per-instance inputs of set_materials / update_instances are sized by the instance count afterwards.
void set_instances(HiprtRenderer* r, torch::Tensor geometry_index, torch::Tensor masks) {
  TORCH_CHECK(r && !r->geoms.empty(), "call build_geometries first");
  TORCH_CHECK(
      geometry_index.is_cpu() && geometry_index.dtype() == torch::kInt64 && geometry_index.dim() == 1 &&
          geometry_index.numel() > 0,
      "geometry_index must be a non-empty CPU int64 (instances,) tensor");
  TORCH_CHECK(
      masks.is_cpu() && masks.dtype() == torch::kInt64 && masks.sizes() == geometry_index.sizes(),
      "masks must be a CPU int64 tensor matching geometry_index");
  const int64_t n = geometry_index.numel();
  const int64_t geometry_count = static_cast<int64_t>(r->geoms.size());
  auto gi = geometry_index.contiguous();
  auto mk = masks.contiguous();
  auto gi_a = gi.accessor<int64_t, 1>();
  auto mk_a = mk.accessor<int64_t, 1>();
  auto vo = r->vert_offsets.accessor<int64_t, 1>();
  auto offsets = r->face_offsets.accessor<int64_t, 1>();

  std::vector<hiprtInstance> host_inst(static_cast<size_t>(n));
  std::vector<int64_t> host_vo(static_cast<size_t>(n));
  std::vector<int64_t> host_fo(static_cast<size_t>(n));
  std::vector<int32_t> host_mask(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    const int64_t g = gi_a[i];
    TORCH_CHECK(g >= 0 && g < geometry_count, "geometry_index[", i, "] = ", g, " is out of range");
    host_inst[i].type = hiprtInstanceTypeGeometry;
    host_inst[i].geometry = r->geoms[static_cast<size_t>(g)];
    // The kernel indexes its vertex / face tables by instance id.
    host_vo[i] = vo[g];
    host_fo[i] = offsets[g];
    const uint32_t mask = static_cast<uint32_t>(mk_a[i]);
    std::memcpy(&host_mask[i], &mask, sizeof(mask));
  }
  const auto dev_i64 = r->verts.options().dtype(torch::kInt64);
  r->instances_dev = torch::empty({n, 2}, dev_i64);
  hip_check(
      hipMemcpy(
          r->instances_dev.data_ptr(), host_inst.data(), sizeof(hiprtInstance) * static_cast<size_t>(n),
          hipMemcpyHostToDevice),
      "copy instances");
  r->vert_offsets_dev = torch::empty({n}, dev_i64);
  r->face_offsets_dev = torch::empty({n}, dev_i64);
  r->instance_masks_dev = torch::empty({n}, r->verts.options().dtype(torch::kInt32));
  hip_check(
      hipMemcpy(r->vert_offsets_dev.data_ptr(), host_vo.data(), sizeof(int64_t) * static_cast<size_t>(n), hipMemcpyHostToDevice),
      "copy vertex offsets");
  hip_check(
      hipMemcpy(r->face_offsets_dev.data_ptr(), host_fo.data(), sizeof(int64_t) * static_cast<size_t>(n), hipMemcpyHostToDevice),
      "copy face offsets");
  hip_check(
      hipMemcpy(
          r->instance_masks_dev.data_ptr(), host_mask.data(), sizeof(int32_t) * static_cast<size_t>(n),
          hipMemcpyHostToDevice),
      "copy instance masks");
  r->frames_dev = torch::zeros({n, 16}, r->verts.options().dtype(torch::kFloat32));
  r->albedo = torch::ones({n, 3}, r->verts.options().dtype(torch::kFloat32)) * 0.7f;
  r->instance_count = n;

  // The TLAS is rebuilt from the new instance list on the next update_instances.
  for (auto scene : r->scenes) {
    if (scene) hiprtDestroyScene(r->ctxt, scene);
  }
  r->scenes.clear();
  r->scene_inputs.clear();
  r->scenes_dev = torch::Tensor();
  r->scene_built = false;
}

void set_materials(
    HiprtRenderer* r,
    torch::Tensor texcoords,
    torch::Tensor normals,
    torch::Tensor texture_data,
    torch::Tensor texture_info,
    torch::Tensor texture_factors,
    torch::Tensor material_params) {
  TORCH_CHECK(r && !r->geoms.empty(), "call build_geometries first");
  const int64_t n = r->instance_count;
  TORCH_CHECK(
      texcoords.is_cuda() && texcoords.dtype() == torch::kFloat32 &&
          texcoords.sizes() == torch::IntArrayRef({r->verts.size(0), 2}),
      "texcoords must be a cuda float32 (total_vertices, 2) tensor");
  TORCH_CHECK(
      normals.is_cuda() && normals.dtype() == torch::kFloat32 &&
          normals.sizes() == torch::IntArrayRef({r->verts.size(0), 3}),
      "normals must be a cuda float32 (total_vertices, 3) tensor");
  TORCH_CHECK(
      texture_data.is_cuda() && texture_data.dtype() == torch::kUInt8 &&
          texture_data.dim() == 1,
      "texture_data must be a flat cuda uint8 tensor");
  TORCH_CHECK(
      texture_info.is_cuda() && texture_info.dtype() == torch::kInt64 &&
          texture_info.sizes() == torch::IntArrayRef({n, 5, 3}),
      "texture_info must be a cuda int64 (instance_count, 5, 3) tensor");
  TORCH_CHECK(
      texture_factors.is_cuda() && texture_factors.dtype() == torch::kFloat32 &&
          texture_factors.sizes() == torch::IntArrayRef({n, 3}),
      "texture_factors must be a cuda float32 (instance_count, 3) tensor");
  TORCH_CHECK(
      material_params.is_cuda() && material_params.dtype() == torch::kFloat32 &&
          material_params.sizes() == torch::IntArrayRef({n, 5}),
      "material_params must be a cuda float32 (instance_count, 5) tensor");
  r->texcoords = texcoords.contiguous();
  r->normals = normals.contiguous();
  r->texture_data = texture_data.contiguous();
  r->texture_info = texture_info.contiguous();
  r->texture_factors = texture_factors.contiguous();
  r->material_params = material_params.contiguous();
}

void update_instances(HiprtRenderer* r, torch::Tensor matrices, torch::Tensor albedo) {
  TORCH_CHECK(r && !r->geoms.empty(), "call build_geometries first");
  const int64_t n = r->instance_count;
  TORCH_CHECK(matrices.sizes() == torch::IntArrayRef({n, 3, 4}) || matrices.sizes() == torch::IntArrayRef({n, 12}));
  TORCH_CHECK(albedo.sizes() == torch::IntArrayRef({n, 3}));
  auto mats = matrices.to(r->verts.device(), torch::kFloat32).contiguous().view({n, 12});
  r->albedo = albedo.contiguous().to(r->verts.device(), torch::kFloat32);

  // hiprtFrameMatrix is alignas(64): 12 matrix floats, the time float, padding
  // (one 16-float row of frames_dev). Write the matrices on device; the time
  // column stays at the 0 written when frames_dev was zero-initialized.
  r->frames_dev.narrow(1, 0, 12).copy_(mats);
  // hiprtBuildScene below runs on the null stream. If torch is on another
  // stream, make sure the frame copy has landed first.
  auto torch_stream = c10::cuda::getCurrentCUDAStream().stream();
  if (torch_stream != nullptr) {
    hip_check(hipStreamSynchronize(reinterpret_cast<hipStream_t>(torch_stream)), "sync frame copy");
  }

  hiprtBuildOptions options{};
  options.buildFlags = env_build_flags("HIPRT_TLAS_FLAGS", hiprtBuildFlagBitPreferFastBuild);
  // Keep TLAS construction on the same corrected wave64 LBVH path.
  options.batchBuildMaxPrimCount = 0;

  if (r->scene_inputs.empty()) {
    const size_t group_count =
        (static_cast<size_t>(n) + kMaxInstancesPerScene - 1) / kMaxInstancesPerScene;
    r->scene_inputs.resize(group_count);
    r->scenes.assign(group_count, nullptr);
    auto* instance_ptr = reinterpret_cast<hiprtInstance*>(r->instances_dev.data_ptr());
    auto* frame_ptr = reinterpret_cast<hiprtFrameMatrix*>(r->frames_dev.data_ptr());
    for (size_t group = 0; group < group_count; ++group) {
      const size_t begin = group * kMaxInstancesPerScene;
      const size_t count =
          std::min(static_cast<size_t>(n) - begin, static_cast<size_t>(kMaxInstancesPerScene));
      auto& input = r->scene_inputs[group];
      input.instanceCount = static_cast<uint32_t>(count);
      input.instances = instance_ptr + begin;
      input.instanceFrames = frame_ptr + begin;
      if (r->instance_masks_dev.defined()) {
        input.instanceMasks = reinterpret_cast<uint32_t*>(r->instance_masks_dev.data_ptr()) + begin;
      }
      input.frameCount = static_cast<uint32_t>(count);
      input.frameType = hiprtFrameTypeMatrix;
    }
  }

  size_t temp = 0;
  for (const auto& input : r->scene_inputs) {
    size_t one = 0;
    hiprt_check(hiprtGetSceneBuildTemporaryBufferSize(r->ctxt, input, options, one), "scene temp size");
    temp = std::max(temp, one);
  }
  ensure_buf(r->scene_temp, r->scene_temp_bytes, temp);

  // Rebuild the TLAS every frame instead of refitting it. A refit on gfx950
  // read stale instance frames (see patches/hiprt-update-frame-race.patch)
  // and, even with that fixed, leaves frame-to-frame differences that depend
  // on launch timing. A build makes each frame a function of the current pose
  // only. For ~600 instances it costs about 1 ms per frame.
  const auto op = hiprtBuildOperationBuild;
  for (size_t group = 0; group < r->scene_inputs.size(); ++group) {
    if (!r->scenes[group]) {
      hiprt_check(
          hiprtCreateScene(r->ctxt, r->scene_inputs[group], options, r->scenes[group]),
          "hiprtCreateScene");
    }
    hiprt_check(
        hiprtBuildScene(
            r->ctxt, op, r->scene_inputs[group], options, r->scene_temp, 0, r->scenes[group]),
        "hiprtBuildScene");
  }
  hip_check(hipDeviceSynchronize(), "sync after scene build");
  // Scene handles are created once and stay fixed; upload them only then.
  if (!r->scenes_dev.defined()) {
    r->scenes_dev =
        torch::empty({static_cast<int64_t>(r->scenes.size())}, r->verts.options().dtype(torch::kInt64));
    hip_check(
        hipMemcpy(
            r->scenes_dev.data_ptr(),
            r->scenes.data(),
            r->scenes.size() * sizeof(hiprtScene),
            hipMemcpyHostToDevice),
        "copy scene handles");
  }
  r->scene_built = true;
}

// image, albedo_image, normal_image: (cameras, H, W, 3). One launch; blockIdx.z picks the camera.
void launch_trace(
    HiprtRenderer* r,
    torch::Tensor image,
    const CameraSet& cameras,
    torch::Tensor light_vec,
    torch::Tensor light_color,
    torch::Tensor light_kind,
    double ambient,
    double diffuse,
    double bg_r,
    double bg_g,
    double bg_b,
    bool shadows,
    double shadow_spread,
    int path_samples,
    int path_depth,
    int linear_output,
    torch::Tensor albedo_image,
    torch::Tensor normal_image,
    hipStream_t stream_override = nullptr,
    int sched_slot = -1,
    torch::Tensor camera_ext = torch::Tensor(),
    torch::Tensor camera_world = torch::Tensor()) {
  TORCH_CHECK(r && r->scene_built, "HIPRT scene is not built");
  TORCH_CHECK(image.is_cuda() && image.dtype() == torch::kFloat32 && image.dim() == 4 && image.size(3) == 3);
  // Extended cameras (render_worlds): a device buffer of rows instead of the by-value CameraSet.
  const bool ext_cameras = camera_ext.defined();
  if (ext_cameras) {
    TORCH_CHECK(
        camera_ext.is_cuda() && camera_ext.dtype() == torch::kFloat32 && camera_ext.dim() == 2 &&
            camera_ext.size(1) == kCameraExtFloats && camera_ext.size(0) == image.size(0),
        "cameras must be a cuda float32 (N, ", kCameraExtFloats, ") tensor with one row per image");
    TORCH_CHECK(
        !camera_world.defined() ||
            (camera_world.is_cuda() && camera_world.dtype() == torch::kInt32 && camera_world.dim() == 1 &&
             camera_world.size(0) == camera_ext.size(0)),
        "camera_world must be a cuda int32 (N,) tensor");
    TORCH_CHECK(image.size(0) <= 65535, "at most 65535 cameras per launch");
    camera_ext = camera_ext.contiguous();
    if (camera_world.defined()) camera_world = camera_world.contiguous();
    sched_slot = -1;  // the tile schedule encodes the camera in 4 bits
  } else {
    TORCH_CHECK(
        cameras.count >= 1 && cameras.count <= kMaxCameras && image.size(0) == cameras.count,
        "need one (H, W, 3) image per camera, at most ", kMaxCameras, " cameras");
  }
  TORCH_CHECK(
      light_vec.is_cuda() && light_vec.dtype() == torch::kFloat32 && light_vec.dim() == 2 &&
          light_vec.size(1) == 3,
      "light_vec must be a cuda float32 (N, 3) tensor");
  TORCH_CHECK(
      light_color.sizes() == light_vec.sizes() && light_color.dtype() == torch::kFloat32 &&
          light_color.is_cuda(),
      "light_color must match light_vec");
  TORCH_CHECK(
      light_kind.is_cuda() && light_kind.dtype() == torch::kInt32 && light_kind.dim() == 1 &&
          light_kind.size(0) == light_vec.size(0),
      "light_kind must be a cuda int32 (N,) tensor");
  auto img = image.contiguous();
  auto lvec = light_vec.contiguous();
  auto lcol = light_color.contiguous();
  auto lkind = light_kind.contiguous();
  int height = static_cast<int>(img.size(1));
  int width = static_cast<int>(img.size(2));
  CameraSet cams = cameras;

  float3 bg{static_cast<float>(bg_r), static_cast<float>(bg_g), static_cast<float>(bg_b)};
  float amb = static_cast<float>(ambient);
  float dif = static_cast<float>(diffuse);
  int enable_shadow = shadows ? 1 : 0;
  float spread = static_cast<float>(shadow_spread);
  int samples = path_samples < 1 ? 1 : path_samples;
  int depth = path_depth < 1 ? 1 : path_depth;
  int linear = linear_output ? 1 : 0;
  float* image_ptr = img.data_ptr<float>();
  torch::Tensor feature_albedo;
  torch::Tensor feature_normal;
  float* feature_albedo_ptr = nullptr;
  float* feature_normal_ptr = nullptr;
  if (linear) {
    TORCH_CHECK(
        albedo_image.is_cuda() && albedo_image.dtype() == torch::kFloat32 &&
            albedo_image.sizes() == img.sizes(),
        "albedo_image must match the color image");
    TORCH_CHECK(
        normal_image.is_cuda() && normal_image.dtype() == torch::kFloat32 &&
            normal_image.sizes() == img.sizes(),
        "normal_image must match the color image");
    feature_albedo = albedo_image.contiguous();
    feature_normal = normal_image.contiguous();
    feature_albedo_ptr = feature_albedo.data_ptr<float>();
    feature_normal_ptr = feature_normal.data_ptr<float>();
  }
  float3* light_vec_ptr = reinterpret_cast<float3*>(lvec.data_ptr<float>());
  float3* light_color_ptr = reinterpret_cast<float3*>(lcol.data_ptr<float>());
  int* light_kind_ptr = lkind.data_ptr<int>();
  int light_count = static_cast<int>(lvec.size(0));
  float3* albedo_ptr = reinterpret_cast<float3*>(r->albedo.data_ptr<float>());
  TORCH_CHECK(r->texcoords.defined() && r->normals.defined(), "call set_materials before render");
  int* faces_ptr = r->faces.data_ptr<int>();
  float3* verts_ptr = reinterpret_cast<float3*>(r->verts.data_ptr<float>());
  float3* normals_ptr = reinterpret_cast<float3*>(r->normals.data_ptr<float>());
  int64_t* vert_offsets_ptr = r->vert_offsets_dev.data_ptr<int64_t>();
  int64_t* face_offsets_ptr = r->face_offsets_dev.data_ptr<int64_t>();
  float2* texcoords_ptr = reinterpret_cast<float2*>(r->texcoords.data_ptr<float>());
  unsigned char* texture_data_ptr = r->texture_data.data_ptr<unsigned char>();
  int64_t* texture_info_ptr = r->texture_info.data_ptr<int64_t>();
  float3* texture_factors_ptr =
      reinterpret_cast<float3*>(r->texture_factors.data_ptr<float>());
  float4* material_params_ptr =
      reinterpret_cast<float4*>(r->material_params.data_ptr<float>());
  int instances_per_scene = static_cast<int>(kMaxInstancesPerScene);
  hiprtScene* scenes = reinterpret_cast<hiprtScene*>(r->scenes_dev.data_ptr());
  int scene_count = static_cast<int>(r->scenes.size());
  // trace_kernel.h traverses scenes[0] only.
  TORCH_CHECK(scene_count == 1, "trace kernel expects a single TLAS");
  hiprtFuncTable func_table = r->func_table;
  uint32_t* sched_ptr = nullptr;
  int unit_count = 0;
  uint32_t* cost_ptr = nullptr;
  float* camera_ext_ptr = ext_cameras ? camera_ext.data_ptr<float>() : nullptr;
  uint32_t* camera_world_ptr =
      (ext_cameras && camera_world.defined()) ? reinterpret_cast<uint32_t*>(camera_world.data_ptr<int>()) : nullptr;
  int camera_ext_count = ext_cameras ? static_cast<int>(camera_ext.size(0)) : 0;
  const int camera_planes = ext_cameras ? camera_ext_count : cams.count;
  void* kernel_args[] = {
      &scenes, &scene_count, &image_ptr, &width, &height, &cams,
      &light_vec_ptr, &light_color_ptr, &light_kind_ptr, &light_count,
      &amb, &dif, &albedo_ptr, &faces_ptr, &verts_ptr, &normals_ptr, &vert_offsets_ptr,
      &face_offsets_ptr, &texcoords_ptr, &texture_data_ptr, &texture_info_ptr,
      &texture_factors_ptr, &material_params_ptr, &instances_per_scene, &bg, &enable_shadow,
      &spread, &samples, &depth, &linear, &feature_albedo_ptr, &feature_normal_ptr, &func_table,
      &sched_ptr, &unit_count, &cost_ptr, &camera_ext_ptr, &camera_world_ptr, &camera_ext_count};

  constexpr int bx = 8;
  constexpr int by = 8;
  const int gx = (width + bx - 1) / bx;
  const int gy = (height + by - 1) / by;
  hipStream_t stream = stream_override ? stream_override : reinterpret_cast<hipStream_t>(current_stream());
  HiprtRenderer::Sched* sc = nullptr;
  // Probe (HIPRT_PERSIST_PROBE="spp,depth"): a cheap launch of the same kernel at low spp/depth into the
  // same output buffers (the real launch overwrites every pixel) whose per-tile times order the real launch.
  int probe_spp = 0, probe_depth = 0;
  const bool persist = sched_slot >= 0 && env_int("HIPRT_PERSIST", 1) != 0;
  {
    const char* pr = std::getenv("HIPRT_PERSIST_PROBE");
    std::sscanf(pr && *pr ? pr : "2,2", "%d,%d", &probe_spp, &probe_depth);
  }
  const bool probe = persist && probe_spp > 1 && probe_depth >= 1 && probe_spp < samples;
  const int real_samples = samples, real_depth = depth;
  const int oracle_passes = persist && (env_int("HIPRT_PERSIST_ORACLE", 0) || probe) ? 2 : 1;
  for (int pass = 0; pass < oracle_passes; ++pass)
  if (persist) {
    const bool probe_pass = probe && pass == 0;
    samples = probe_pass ? probe_spp : real_samples;
    depth = probe_pass ? probe_depth : real_depth;
    if (static_cast<int>(r->sched.size()) <= sched_slot) r->sched.resize(sched_slot + 1);
    sc = &r->sched[sched_slot];
    const int tiles = gx * gy * cams.count;
    if (sc->ncam != cams.count || sc->width != width || sc->height != height) {
      free_sched(*sc);
      sc->ncam = cams.count;
      sc->width = width;
      sc->height = height;
      sc->tiles = tiles;
      sc->cap_units = tiles * 8;  // room for every tile split into row bands
      hip_check(hipMalloc(&sc->dev, sizeof(uint32_t) * (2 + sc->cap_units)), "sched alloc");
      hip_check(hipMalloc(&sc->cost_dev, sizeof(uint32_t) * tiles), "sched cost alloc");
      hip_check(hipHostMalloc(&sc->host_units, sizeof(uint32_t) * (2 + sc->cap_units)), "sched host alloc");
      hip_check(hipHostMalloc(&sc->host_cost, sizeof(uint32_t) * tiles), "sched host cost alloc");
      hip_check(hipEventCreateWithFlags(&sc->cost_ready, hipEventDisableTiming), "sched event");
    }
    if (r->resident_waves <= 0) {
      int per_cu = 0;
      if (hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
              &per_cu, reinterpret_cast<hipFunction_t>(r->kernel), bx * by, 0) != hipSuccess || per_cu <= 0)
        per_cu = 8;
      int dev = 0;
      hipDeviceProp_t prop{};
      hip_check(hipGetDevice(&dev), "get device");
      hip_check(hipGetDeviceProperties(&prop, dev), "device props");
      r->resident_waves = per_cu * prop.multiProcessorCount;
      if (std::getenv("HIPRT_PERSIST_LOG"))
        fprintf(stderr, "[persist] %d blocks/CU x %d CUs = %d resident waves\n", per_cu, prop.multiProcessorCount,
                r->resident_waves);
    }
    // Order: longest tile first by the previous launch's measured cost; classic order on the first call.
    std::vector<uint32_t> order(tiles);
    for (int i = 0; i < tiles; ++i) order[i] = static_cast<uint32_t>(i);
    const int mode = probe_pass ? 0 : env_int("HIPRT_PERSIST_ORDER", 1);  // 0 classic, 1 longest first
    const bool plog = std::getenv("HIPRT_PERSIST_LOG") != nullptr;
    if (plog && !sc->ev_k0) {
      hip_check(hipEventCreate(&sc->ev_k0), "ev");
      hip_check(hipEventCreate(&sc->ev_k1), "ev");
    }
    if (sc->have_cost) {
      hip_check(hipEventSynchronize(sc->cost_ready), "sched cost wait");
      if (plog) {
        float ms = 0.f;
        (void)hipEventElapsedTime(&ms, sc->ev_k0, sc->ev_k1);
        fprintf(stderr, "[persist] kernel %.2f ms\n", ms);
      }
      if (const char* dump = std::getenv("HIPRT_PERSIST_DUMP")) {
        if (FILE* f = std::fopen(dump, "ab")) {
          const int32_t hdr[4] = {sc->ncam, sc->width, sc->height, env_int("HIPRT_PERSIST_ORDER", 1)};
          std::fwrite(hdr, sizeof(hdr), 1, f);
          std::fwrite(sc->host_cost, sizeof(uint32_t), sc->tiles, f);
          std::fclose(f);
        }
      }
    }
    if (sc->have_cost && mode == 1) {
      const uint32_t* c = sc->host_cost;
      std::stable_sort(order.begin(), order.end(), [c](uint32_t a, uint32_t b) { return c[a] > c[b]; });
    }
    // Heavy split: the top split_pct per mille of tiles (by cost) run as row bands of band_rows rows.
    const int split_pm = sc->have_cost && mode == 1 ? env_int("HIPRT_PERSIST_SPLIT_PM", 0) : 0;
    const int band_rows = std::max(1, std::min(8, env_int("HIPRT_PERSIST_BAND_ROWS", 2)));
    int n_split = static_cast<int>(static_cast<long long>(tiles) * split_pm / 1000);
    // Relative threshold (tenths): split every tile whose cost exceeds split_x/10 times the median.
    const int split_x = sc->have_cost && mode == 1 ? env_int("HIPRT_PERSIST_SPLIT_X", 30) : 0;
    if (split_x > 0) {
      const uint64_t med = sc->host_cost[order[tiles / 2]];
      n_split = 0;
      while (n_split < tiles && uint64_t(sc->host_cost[order[n_split]]) * 10 > med * split_x) ++n_split;
    }
    // Tail split: the lightest tail_pm per mille run as two 4-row halves at the end of the queue.
    const int tail_pm = sc->have_cost && mode == 1 ? env_int("HIPRT_PERSIST_TAIL_PM", 0) : 0;
    const int tail_from = tiles - static_cast<int>(static_cast<long long>(tiles) * tail_pm / 1000);
    uint32_t* units = sc->host_units + 2;
    int n_units = 0;
    const int per_cam = gx * gy;
    for (int i = 0; i < tiles; ++i) {
      const uint32_t t = order[i];
      const uint32_t cam = t / per_cam, rem = t % per_cam, ty = rem / gx, tx = rem % gx;
      if (i < n_split) {
        for (int r0 = 0; r0 < 8; r0 += band_rows)
          units[n_units++] = (cam << 28) | (ty << 18) | (tx << 8) | (uint32_t(r0) << 4) | uint32_t(std::min(8, r0 + band_rows));
      } else if (i >= tail_from) {
        units[n_units++] = (cam << 28) | (ty << 18) | (tx << 8) | 4u;
        units[n_units++] = (cam << 28) | (ty << 18) | (tx << 8) | (4u << 4) | 8u;
      } else {
        units[n_units++] = (cam << 28) | (ty << 18) | (tx << 8) | 8u;
      }
    }
    sc->host_units[0] = 0u;
    sc->host_units[1] = 0u;
    unit_count = n_units;
    sched_ptr = sc->dev;
    cost_ptr = sc->cost_dev;
    hip_check(
        hipMemcpyAsync(sc->dev, sc->host_units, sizeof(uint32_t) * (2 + n_units), hipMemcpyHostToDevice, stream),
        "sched upload");
    hip_check(hipMemsetAsync(sc->cost_dev, 0, sizeof(uint32_t) * tiles, stream), "sched cost clear");
    // Sorted grid: block b runs units[b]; the dispatcher hands blocks out in order as slots free up,
    // which is longest-processing-time-first list scheduling over all cameras of the launch.
    const int waves = n_units;
    if (plog) hip_check(hipEventRecord(sc->ev_k0, stream), "ev");
    hip_check(
        hipModuleLaunchKernel(
            reinterpret_cast<hipFunction_t>(r->kernel), waves, 1, 1, bx, by, 1, 0, stream, kernel_args, nullptr),
        "hipModuleLaunchKernel");
    if (plog) hip_check(hipEventRecord(sc->ev_k1, stream), "ev");
    hip_check(
        hipMemcpyAsync(sc->host_cost, sc->cost_dev, sizeof(uint32_t) * tiles, hipMemcpyDeviceToHost, stream),
        "sched cost download");
    hip_check(hipEventRecord(sc->cost_ready, stream), "sched cost event");
    sc->have_cost = true;
  } else {
    hip_check(
        hipModuleLaunchKernel(
            reinterpret_cast<hipFunction_t>(r->kernel), gx, gy, camera_planes, bx, by, 1, 0, stream, kernel_args,
            nullptr),
        "hipModuleLaunchKernel");
  }
  if (!image.is_contiguous()) image.copy_(img);
}

// One direct-lighting launch for any number of cameras, e.g. the camera of every world of a batched
// simulation. image: cuda float32 (N, H, W, 3). cameras: cuda float32 (N, 16) rows of eye, right, up,
// forward, tan(fovy / 2), far limit of the primary rays (0: kernel default), 2 unused floats.
// camera_world: cuda int32 (N,) instance masks (see set_instances); an undefined tensor or a 0 entry
// lets that camera see every instance.
void render_worlds(
    HiprtRenderer* r,
    torch::Tensor image,
    torch::Tensor cameras,
    torch::Tensor camera_world,
    torch::Tensor light_vec,
    torch::Tensor light_color,
    torch::Tensor light_kind,
    double ambient,
    double diffuse,
    double bg_r,
    double bg_g,
    double bg_b,
    bool shadows) {
  CameraSet none{};
  launch_trace(
      r, image, none, light_vec, light_color, light_kind, ambient, diffuse, bg_r, bg_g, bg_b, shadows, 0.0, 1,
      1, 0, image, image, nullptr, -1, cameras, camera_world);
}

void render(
    HiprtRenderer* r,
    torch::Tensor image,
    double eye_x,
    double eye_y,
    double eye_z,
    double right_x,
    double right_y,
    double right_z,
    double up_x,
    double up_y,
    double up_z,
    double fwd_x,
    double fwd_y,
    double fwd_z,
    double tan_half_fovy,
    torch::Tensor light_vec,
    torch::Tensor light_color,
    torch::Tensor light_kind,
    double ambient,
    double diffuse,
    double bg_r,
    double bg_g,
    double bg_b,
    bool shadows,
    double shadow_spread,
    int path_samples,
    int path_depth,
    int linear_output,
    torch::Tensor albedo_image,
    torch::Tensor normal_image) {
  TORCH_CHECK(image.dim() == 3, "render takes one (H, W, 3) image; use render_batch for several cameras");
  CameraSet cams{};
  cams.count = 1;
  const double values[kCameraFloats] = {
      eye_x, eye_y, eye_z, right_x, right_y, right_z, up_x, up_y, up_z, fwd_x, fwd_y, fwd_z, tan_half_fovy};
  for (int i = 0; i < kCameraFloats; ++i) cams.data[i] = static_cast<float>(values[i]);
  const bool linear = linear_output != 0;
  launch_trace(
      r, image.unsqueeze(0), cams, light_vec, light_color, light_kind, ambient, diffuse, bg_r, bg_g, bg_b,
      shadows, shadow_spread, path_samples, path_depth, linear_output,
      linear ? albedo_image.unsqueeze(0) : albedo_image, linear ? normal_image.unsqueeze(0) : normal_image);
}

// cameras: CPU float32 (N, 13), rows of eye, right, up, forward, tan(fovy / 2).
void render_batch(
    HiprtRenderer* r,
    torch::Tensor image,
    torch::Tensor cameras,
    torch::Tensor light_vec,
    torch::Tensor light_color,
    torch::Tensor light_kind,
    double ambient,
    double diffuse,
    double bg_r,
    double bg_g,
    double bg_b,
    bool shadows,
    double shadow_spread,
    int path_samples,
    int path_depth,
    int linear_output,
    torch::Tensor albedo_image,
    torch::Tensor normal_image) {
  TORCH_CHECK(
      !cameras.is_cuda() && cameras.dtype() == torch::kFloat32 && cameras.dim() == 2 &&
          cameras.size(1) == kCameraFloats && cameras.size(0) >= 1 && cameras.size(0) <= kMaxCameras,
      "cameras must be a CPU float32 (N, 13) tensor with 1 <= N <= ", kMaxCameras);
  auto rows = cameras.contiguous();
  CameraSet cams{};
  cams.count = static_cast<int>(rows.size(0));
  std::memcpy(cams.data, rows.data_ptr<float>(), sizeof(float) * cams.count * kCameraFloats);
  launch_trace(
      r, image, cams, light_vec, light_color, light_kind, ambient, diffuse, bg_r, bg_g, bg_b, shadows,
      shadow_spread, path_samples, path_depth, linear_output, albedo_image, normal_image, nullptr, 0);
}


// Launch every camera as its own single-camera trace (same kernel, same 8x8 blocks, z = 1) and copy its
// color/albedo/normal planes into pinned host buffers. The RNG seed only depends on the pixel index,
// so camera k renders exactly as it does inside a batch. Each camera signals cam_done[k] once its host
// copy has landed; wait_camera / query_camera let the host denoise cameras as they finish.
// stream_ids[k] picks camera k's stream (cameras sharing a stream run in order); stream_prio[s] = 1 makes
// stream s a high-priority stream.
void render_cameras_async(
    HiprtRenderer* r,
    torch::Tensor image,
    torch::Tensor cameras,
    torch::Tensor light_vec,
    torch::Tensor light_color,
    torch::Tensor light_kind,
    double ambient,
    double diffuse,
    double bg_r,
    double bg_g,
    double bg_b,
    bool shadows,
    double shadow_spread,
    int path_samples,
    int path_depth,
    torch::Tensor albedo_image,
    torch::Tensor normal_image,
    torch::Tensor host_color,
    torch::Tensor host_albedo,
    torch::Tensor host_normal,
    const std::vector<int>& stream_ids,
    const std::vector<int>& stream_prio) {
  TORCH_CHECK(
      !cameras.is_cuda() && cameras.dtype() == torch::kFloat32 && cameras.dim() == 2 &&
          cameras.size(1) == kCameraFloats && cameras.size(0) >= 1 && cameras.size(0) <= kMaxCameras,
      "cameras must be a CPU float32 (N, 13) tensor with 1 <= N <= ", kMaxCameras);
  const int n = static_cast<int>(cameras.size(0));
  for (const auto* t : {&image, &albedo_image, &normal_image}) {
    TORCH_CHECK(
        t->is_cuda() && t->is_contiguous() && t->dtype() == torch::kFloat32 && t->dim() == 4 && t->size(0) == n &&
            t->sizes() == image.sizes(),
        "device images must be contiguous cuda float32 (N, H, W, 3)");
  }
  for (const auto* t : {&host_color, &host_albedo, &host_normal}) {
    TORCH_CHECK(
        !t->is_cuda() && t->is_contiguous() && t->dtype() == torch::kFloat32 && t->sizes() == image.sizes(),
        "host images must be contiguous CPU float32 matching the device images");
  }
  if (!r->inputs_ready) {
    hip_check(hipEventCreateWithFlags(&r->inputs_ready, hipEventDefault), "create ready event");
  }
  TORCH_CHECK(static_cast<int>(stream_ids.size()) == n, "need one stream id per camera");
  const int nstreams = static_cast<int>(stream_prio.size());
  for (int id : stream_ids) TORCH_CHECK(id >= 0 && id < nstreams, "bad stream id");
  int least = 0, greatest = 0;
  hip_check(hipDeviceGetStreamPriorityRange(&least, &greatest), "stream priority range");
  for (int sidx = 0; sidx < nstreams; ++sidx) {
    if (sidx < static_cast<int>(r->cam_streams.size()) && r->cam_stream_prio[sidx] == stream_prio[sidx]) continue;
    hipStream_t st = nullptr;
    const int kind = stream_prio[sidx];
    if (kind >= 100) {
      // CU mask: an interleaved (kind - 100) percent of the CUs.
      hipDeviceProp_t prop{};
      int dev = 0;
      hip_check(hipGetDevice(&dev), "get device");
      hip_check(hipGetDeviceProperties(&prop, dev), "device props");
      const int cus = prop.multiProcessorCount;
      std::vector<uint32_t> mask((cus + 31) / 32, 0u);
      const int pct = std::min(100, kind - 100);
      for (int i = 0; i < cus; ++i) {
        if (((i + 1) * pct) / 100 > (i * pct) / 100) mask[i / 32] |= 1u << (i % 32);
      }
      hip_check(
          hipExtStreamCreateWithCUMask(&st, static_cast<uint32_t>(mask.size()), mask.data()),
          "create masked camera stream");
    } else {
      hip_check(
          hipStreamCreateWithPriority(&st, hipStreamNonBlocking, kind == 1 ? greatest : least),
          "create camera stream");
    }
    if (sidx < static_cast<int>(r->cam_streams.size())) {
      hip_check(hipStreamSynchronize(r->cam_streams[sidx]), "drain camera stream");
      (void)hipStreamDestroy(r->cam_streams[sidx]);
      r->cam_streams[sidx] = st;
      r->cam_stream_prio[sidx] = stream_prio[sidx];
    } else {
      r->cam_streams.push_back(st);
      r->cam_stream_prio.push_back(stream_prio[sidx]);
    }
  }
  while (static_cast<int>(r->cam_done.size()) < n) {
    hipEvent_t ev = nullptr;
    hip_check(hipEventCreateWithFlags(&ev, hipEventBlockingSync), "create camera event");
    r->cam_done.push_back(ev);
  }
  // Inputs (images, lights, TLAS) were produced on torch's current stream.
  hip_check(
      hipEventRecord(r->inputs_ready, reinterpret_cast<hipStream_t>(current_stream())), "record ready event");
  auto rows = cameras.contiguous();
  const float* row_ptr = rows.data_ptr<float>();
  const size_t plane_bytes = static_cast<size_t>(image.size(1)) * image.size(2) * 3 * sizeof(float);
  r->cam_plane_bytes = plane_bytes;
  r->cam_dev.assign(n, {nullptr, nullptr, nullptr});
  r->cam_host.assign(n, {nullptr, nullptr, nullptr});
  if (!r->copy_stream) hip_check(hipStreamCreateWithFlags(&r->copy_stream, hipStreamNonBlocking), "copy stream");
  for (int k = 0; k < n; ++k) {
    hipStream_t st = r->cam_streams[stream_ids[k]];
    hip_check(hipStreamWaitEvent(st, r->inputs_ready, 0), "wait ready event");
    CameraSet cams{};
    cams.count = 1;
    std::memcpy(cams.data, row_ptr + k * kCameraFloats, sizeof(float) * kCameraFloats);
    auto img_k = image.narrow(0, k, 1);
    auto alb_k = albedo_image.narrow(0, k, 1);
    auto nrm_k = normal_image.narrow(0, k, 1);
    launch_trace(
        r, img_k, cams, light_vec, light_color, light_kind, ambient, diffuse, bg_r, bg_g, bg_b, shadows,
        shadow_spread, path_samples, path_depth, 1, alb_k, nrm_k, st);
    // The host copies planes in fetch_camera once the trace is done: an in-order copy engine would
    // otherwise hold a light camera's copy behind a heavy camera's.
    r->cam_dev[k] = {img_k.data_ptr(), alb_k.data_ptr(), nrm_k.data_ptr()};
    r->cam_host[k] = {
        static_cast<char*>(host_color.data_ptr()) + k * plane_bytes,
        static_cast<char*>(host_albedo.data_ptr()) + k * plane_bytes,
        static_cast<char*>(host_normal.data_ptr()) + k * plane_bytes};
    hip_check(hipEventRecord(r->cam_done[k], st), "record camera event");
  }
}

void wait_camera(HiprtRenderer* r, int k) {
  TORCH_CHECK(k >= 0 && k < static_cast<int>(r->cam_done.size()), "bad camera index");
  hip_check(hipEventSynchronize(r->cam_done[k]), "wait camera event");
}

// Wait for camera k's trace, then copy its three planes into the pinned host buffers.
void fetch_camera(HiprtRenderer* r, int k) {
  TORCH_CHECK(k >= 0 && k < static_cast<int>(r->cam_dev.size()), "bad camera index");
  hip_check(hipStreamWaitEvent(r->copy_stream, r->cam_done[k], 0), "copy waits on camera");
  for (int i = 0; i < 3; ++i) {
    hip_check(
        hipMemcpyAsync(r->cam_host[k][i], r->cam_dev[k][i], r->cam_plane_bytes, hipMemcpyDeviceToHost, r->copy_stream),
        "copy camera plane to host");
  }
  hip_check(hipStreamSynchronize(r->copy_stream), "sync camera copy");
}

// Milliseconds from the launch of render_cameras_async to each camera's trace completion
// (valid once every camera has been fetched).
std::vector<float> camera_times(HiprtRenderer* r) {
  std::vector<float> out;
  for (size_t k = 0; k < r->cam_dev.size(); ++k) {
    float ms = 0.0f;
    hip_check(hipEventElapsedTime(&ms, r->inputs_ready, r->cam_done[k]), "camera elapsed time");
    out.push_back(ms);
  }
  return out;
}

bool query_camera(HiprtRenderer* r, int k) {
  TORCH_CHECK(k >= 0 && k < static_cast<int>(r->cam_done.size()), "bad camera index");
  hipError_t err = hipEventQuery(r->cam_done[k]);
  if (err == hipErrorNotReady) return false;
  hip_check(err, "query camera event");
  return true;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "render_cameras_async",
      [](uintptr_t handle, torch::Tensor image, torch::Tensor cameras, torch::Tensor light_vec,
         torch::Tensor light_color, torch::Tensor light_kind, double ambient, double diffuse, double bg_r,
         double bg_g, double bg_b, bool shadows, double shadow_spread, int path_samples, int path_depth,
         torch::Tensor albedo_image, torch::Tensor normal_image, torch::Tensor host_color,
         torch::Tensor host_albedo, torch::Tensor host_normal, std::vector<int> stream_ids,
         std::vector<int> stream_prio) {
        render_cameras_async(
            reinterpret_cast<HiprtRenderer*>(handle), image, cameras, light_vec, light_color, light_kind, ambient,
            diffuse, bg_r, bg_g, bg_b, shadows, shadow_spread, path_samples, path_depth, albedo_image,
            normal_image, host_color, host_albedo, host_normal, stream_ids, stream_prio);
      });
  m.def(
      "wait_camera",
      [](uintptr_t handle, int k) { wait_camera(reinterpret_cast<HiprtRenderer*>(handle), k); },
      pybind11::call_guard<pybind11::gil_scoped_release>());
  m.def(
      "fetch_camera",
      [](uintptr_t handle, int k) { fetch_camera(reinterpret_cast<HiprtRenderer*>(handle), k); },
      pybind11::call_guard<pybind11::gil_scoped_release>());
  m.def("camera_times", [](uintptr_t handle) { return camera_times(reinterpret_cast<HiprtRenderer*>(handle)); });
  m.def("query_camera", [](uintptr_t handle, int k) {
    return query_camera(reinterpret_cast<HiprtRenderer*>(handle), k);
  });
  m.def("create", [](const std::string& kernel, const std::string& include) {
    return reinterpret_cast<uintptr_t>(create_renderer(kernel, include));
  });
  m.def("destroy", [](uintptr_t handle) { destroy_renderer(reinterpret_cast<HiprtRenderer*>(handle)); });
  m.def(
      "build_geometries",
      [](uintptr_t handle,
         torch::Tensor v,
         torch::Tensor f,
         torch::Tensor starts,
         torch::Tensor counts,
         torch::Tensor offsets) {
        build_geometries(reinterpret_cast<HiprtRenderer*>(handle), v, f, starts, counts, offsets);
      });
  m.def("set_instances", [](uintptr_t handle, torch::Tensor geometry_index, torch::Tensor masks) {
    set_instances(reinterpret_cast<HiprtRenderer*>(handle), geometry_index, masks);
  });
  m.def(
      "render_worlds",
      [](uintptr_t handle, torch::Tensor image, torch::Tensor cameras, torch::Tensor camera_world,
         torch::Tensor light_vec, torch::Tensor light_color, torch::Tensor light_kind, double ambient,
         double diffuse, double bg_r, double bg_g, double bg_b, bool shadows) {
        render_worlds(
            reinterpret_cast<HiprtRenderer*>(handle), image, cameras, camera_world, light_vec, light_color,
            light_kind, ambient, diffuse, bg_r, bg_g, bg_b, shadows);
      });
  m.def("update_instances", [](uintptr_t handle, torch::Tensor mats, torch::Tensor albedo) {
    update_instances(reinterpret_cast<HiprtRenderer*>(handle), mats, albedo);
  });
  m.def(
      "set_materials",
      [](uintptr_t handle,
         torch::Tensor texcoords,
         torch::Tensor normals,
         torch::Tensor texture_data,
         torch::Tensor texture_info,
         torch::Tensor texture_factors,
         torch::Tensor material_params) {
        set_materials(
            reinterpret_cast<HiprtRenderer*>(handle),
            texcoords,
            normals,
            texture_data,
            texture_info,
            texture_factors,
            material_params);
      });
  m.def(
      "render",
      [](uintptr_t handle,
         torch::Tensor image,
         double eye_x,
         double eye_y,
         double eye_z,
         double right_x,
         double right_y,
         double right_z,
         double up_x,
         double up_y,
         double up_z,
         double fwd_x,
         double fwd_y,
         double fwd_z,
         double tan_half_fovy,
         torch::Tensor light_vec,
         torch::Tensor light_color,
         torch::Tensor light_kind,
         double ambient,
         double diffuse,
         double bg_r,
         double bg_g,
         double bg_b,
         bool shadows,
         double shadow_spread,
         int path_samples,
         int path_depth,
         int linear_output,
         torch::Tensor albedo_image,
         torch::Tensor normal_image) {
        render(
            reinterpret_cast<HiprtRenderer*>(handle),
            image,
            eye_x,
            eye_y,
            eye_z,
            right_x,
            right_y,
            right_z,
            up_x,
            up_y,
            up_z,
            fwd_x,
            fwd_y,
            fwd_z,
            tan_half_fovy,
            light_vec,
            light_color,
            light_kind,
            ambient,
            diffuse,
            bg_r,
            bg_g,
            bg_b,
            shadows,
            shadow_spread,
            path_samples,
            path_depth,
            linear_output,
            albedo_image,
            normal_image);
      });
  m.def(
      "render_batch",
      [](uintptr_t handle,
         torch::Tensor image,
         torch::Tensor cameras,
         torch::Tensor light_vec,
         torch::Tensor light_color,
         torch::Tensor light_kind,
         double ambient,
         double diffuse,
         double bg_r,
         double bg_g,
         double bg_b,
         bool shadows,
         double shadow_spread,
         int path_samples,
         int path_depth,
         int linear_output,
         torch::Tensor albedo_image,
         torch::Tensor normal_image) {
        render_batch(
            reinterpret_cast<HiprtRenderer*>(handle),
            image,
            cameras,
            light_vec,
            light_color,
            light_kind,
            ambient,
            diffuse,
            bg_r,
            bg_g,
            bg_b,
            shadows,
            shadow_spread,
            path_samples,
            path_depth,
            linear_output,
            albedo_image,
            normal_image);
      });
}
