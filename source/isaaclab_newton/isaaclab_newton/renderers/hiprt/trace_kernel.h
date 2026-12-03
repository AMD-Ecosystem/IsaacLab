// Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT

#pragma once

#include <hiprt/hiprt_device.h>

// HIPRT_AMBIENT_CLOSE=1: a path that reaches the depth limit adds the uniform
// ambient its surface would reflect (diffuse and the split-sum specular term)
// instead of stopping. With path depth 1 this is a rasterizer's lighting:
// direct light + ambient * albedo, without indirect bounces. Default 0.
#ifndef HIPRT_AMBIENT_CLOSE
#define HIPRT_AMBIENT_CLOSE 0
#endif

// HIPRT_LOOK_NEWTON=1: the direct-lighting path (one sample) shades like Newton's
// warp_raytrace camera, which Isaac Lab's NewtonWarpRenderer uses: Lambert albedo times a
// hemispheric sky/ground ambient (scaled by `ambient`) plus N.L per light (scaled by
// `diffuse`), point lights attenuated by 1 / (1 + 0.02 d^2), shadowed lights kept at 0.3.
// Default 0.
#ifndef HIPRT_LOOK_NEWTON
#define HIPRT_LOOK_NEWTON 0
#endif
#ifndef HIPRT_NEWTON_MAX_DISTANCE
#define HIPRT_NEWTON_MAX_DISTANCE 1000.0f
#endif
// HIPRT_NEWTON_SRGB selects the color pipeline of the Newton look.
//   0 (newton 1.2): shape colors and albedo textures are used as stored and the shaded
//     value is written without a display transform.
//   1 (newton 1.6, RenderConfig.output_color_space = SRGB, the default): shape colors and
//     albedo textures are sRGB encoded, shading is linear, and the packed color is sRGB encoded.
//     The host passes shape colors already linearized; texels are filtered first and decoded
//     after, as wp.texture_sample + srgb_to_linear_wp do.
#ifndef HIPRT_NEWTON_SRGB
#define HIPRT_NEWTON_SRGB 0
#endif
// HIPRT_NEWTON_CULL: RenderConfig.enable_backface_culling. With 0 a back face is a hit like any
// other and is shaded with its own (away-facing) normal, as warp_raytrace does.
#ifndef HIPRT_NEWTON_CULL
#define HIPRT_NEWTON_CULL 1
#endif
// HIPRT_NEWTON_TEXTURE_FIXED selects which wp.texture_sample the Newton look reproduces.
//   1: Warp on CUDA, a hardware tex2D fetch: the bilinear weights are 9-bit fixed point with
//      8 fractional bits (CUDA Programming Guide, "Linear Filtering").
//   0: Warp on the CPU, a software fetch with float weights (warp/native/texture.h).
#ifndef HIPRT_NEWTON_TEXTURE_FIXED
#define HIPRT_NEWTON_TEXTURE_FIXED 1
#endif

constexpr int kSlotAlbedo	  = 0;
constexpr int kSlotRoughness = 1;
constexpr int kSlotMetallic  = 2;
constexpr int kSlotNormal	  = 3;
constexpr int kSlotOpacity	  = 4;
constexpr int kSlotCount	  = 5;

// Cameras of one launch, passed by value; must match CameraSet in hiprt_bridge.cpp.
// Per camera: eye, right, up, forward (3 floats each), tan(fovy / 2).
constexpr int kMaxCameras  = 8;
constexpr int kCameraFloats = 13;
// Row length of the extended camera buffer (HiprtTraceKernel's camera_ext).
constexpr int kCameraExtFloats = 16;
struct CameraSet
{
	int	  count;
	float data[kMaxCameras * kCameraFloats];
};

__device__ inline float3 add3( float3 a, float3 b )
{
	return { a.x + b.x, a.y + b.y, a.z + b.z };
}
__device__ inline float3 sub3( float3 a, float3 b )
{
	return { a.x - b.x, a.y - b.y, a.z - b.z };
}
__device__ inline float3 mul3( float3 a, float s )
{
	return { a.x * s, a.y * s, a.z * s };
}
__device__ inline float3 mul3( float3 a, float3 b )
{
	return { a.x * b.x, a.y * b.y, a.z * b.z };
}
__device__ inline float dot3( float3 a, float3 b )
{
	return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ inline float3 nrm3( float3 v )
{
	const float len = sqrtf( fmaxf( 1.0e-12f, dot3( v, v ) ) );
	return { v.x / len, v.y / len, v.z / len };
}
__device__ inline float3 mix3( float3 a, float3 b, float t )
{
	return { a.x + ( b.x - a.x ) * t, a.y + ( b.y - a.y ) * t, a.z + ( b.z - a.z ) * t };
}
__device__ inline float3 cross3( float3 a, float3 b )
{
	return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
}

// roughness, metallic, opacity, emission, specular
__device__ inline float material_value( const float* params, int geom, int channel )
{
	return params[static_cast<long long>( geom ) * 5 + channel];
}

// SAPIEN displays linear radiance with gamma 2.2 and no shoulder.
// The sRGB curve plus the old soft knee shifted dark levels and held
// near-white pixels down by about two code values.
__device__ inline float linear_to_display( float c )
{
	return powf( fmaxf( 0.0f, c ), 1.0f / 2.2f );
}

__device__ inline int wrap_texel( int value, int size )
{
	value %= size;
	return value < 0 ? value + size : value;
}

__device__ inline float srgb_to_linear( float c )
{
	c = fmaxf( 0.0f, c );
	return c <= 0.04045f ? c / 12.92f : powf( ( c + 0.055f ) / 1.055f, 2.4f );
}

// newton.utils.color.linear_channel_to_srgb_wp
__device__ inline float linear_to_srgb( float c )
{
	c = fmaxf( 0.0f, c );
	return c <= 0.0031308f ? c * 12.92f : 1.055f * powf( c, 1.0f / 2.4f ) - 0.055f;
}

__device__ inline float3 sample_texture(
	const unsigned char* pixels, long long offset, int width, int height, float2 uv, bool srgb )
{
	if ( offset < 0 || width <= 0 || height <= 0 ) return { 0.0f, 0.0f, 0.0f };
	const float u = uv.x - floorf( uv.x );
	const float v = uv.y - floorf( uv.y );
	const float x = u * width - 0.5f;
	// The UVs arrive in the top-left image convention of the texture rows.
	// Flipping V again here would sample the opposite part of atlas textures.
	const float y = v * height - 0.5f;
	const int	x0 = static_cast<int>( floorf( x ) );
	const int	y0 = static_cast<int>( floorf( y ) );
	const float tx = x - x0;
	const float ty = y - y0;
	const int ix0 = wrap_texel( x0, width );
	const int ix1 = wrap_texel( x0 + 1, width );
	const int iy0 = wrap_texel( y0, height );
	const int iy1 = wrap_texel( y0 + 1, height );
	const long long p00 = offset + ( static_cast<long long>( iy0 ) * width + ix0 ) * 3;
	const long long p10 = offset + ( static_cast<long long>( iy0 ) * width + ix1 ) * 3;
	const long long p01 = offset + ( static_cast<long long>( iy1 ) * width + ix0 ) * 3;
	const long long p11 = offset + ( static_cast<long long>( iy1 ) * width + ix1 ) * 3;
	float3 result{};
	for ( int channel = 0; channel < 3; ++channel )
	{
		float a = pixels[p00 + channel] * ( 1.0f / 255.0f );
		float b = pixels[p10 + channel] * ( 1.0f / 255.0f );
		float c = pixels[p01 + channel] * ( 1.0f / 255.0f );
		float d = pixels[p11 + channel] * ( 1.0f / 255.0f );
		// Albedo images are sRGB. Decode each texel before filtering. Data maps stay linear.
		if ( srgb )
		{
			a = srgb_to_linear( a );
			b = srgb_to_linear( b );
			c = srgb_to_linear( c );
			d = srgb_to_linear( d );
		}
		const float value = ( a + ( b - a ) * tx ) * ( 1.0f - ty ) + ( c + ( d - c ) * tx ) * ty;
		if ( channel == 0 ) result.x = value;
		else if ( channel == 1 ) result.y = value;
		else result.z = value;
	}
	return result;
}

// wp.texture_sample(texture, uv) of a LINEAR / WRAP / normalized-coordinate RGBA8 texture, written
// the way warp/native/texture.h (cpu_sample_2d_channel_at_level) evaluates it. Texels are returned
// as stored; the caller decodes sRGB after filtering.
__device__ inline float3 sample_texture_newton(
	const unsigned char* pixels, long long offset, int width, int height, float2 uv )
{
	if ( offset < 0 || width <= 0 || height <= 0 ) return { 0.0f, 0.0f, 0.0f };
	const float fw = static_cast<float>( width );
	const float fh = static_cast<float>( height );
	float		tx = uv.x * fw - 0.5f;
	float		ty = uv.y * fh - 0.5f;
	tx			   = tx - floorf( tx / fw ) * fw;
	ty			   = ty - floorf( ty / fh ) * fh;
	if ( tx < 0.0f ) tx += fw;
	if ( ty < 0.0f ) ty += fh;
	const int x0 = static_cast<int>( floorf( tx ) );
	const int y0 = static_cast<int>( floorf( ty ) );
	float	  fx = tx - static_cast<float>( x0 );
	float	  fy = ty - static_cast<float>( y0 );
#if HIPRT_NEWTON_TEXTURE_FIXED
	fx = floorf( fx * 256.0f + 0.5f ) * ( 1.0f / 256.0f );
	fy = floorf( fy * 256.0f + 0.5f ) * ( 1.0f / 256.0f );
#endif
	const int		ix0 = wrap_texel( x0, width );
	const int		ix1 = wrap_texel( x0 + 1, width );
	const int		iy0 = wrap_texel( y0, height );
	const int		iy1 = wrap_texel( y0 + 1, height );
	const long long p00 = offset + ( static_cast<long long>( iy0 ) * width + ix0 ) * 3;
	const long long p10 = offset + ( static_cast<long long>( iy0 ) * width + ix1 ) * 3;
	const long long p01 = offset + ( static_cast<long long>( iy1 ) * width + ix0 ) * 3;
	const long long p11 = offset + ( static_cast<long long>( iy1 ) * width + ix1 ) * 3;
	float			out[3];
	for ( int channel = 0; channel < 3; ++channel )
	{
		const float v00 = pixels[p00 + channel] / 255.0f;
		const float v10 = pixels[p10 + channel] / 255.0f;
		const float v01 = pixels[p01 + channel] / 255.0f;
		const float v11 = pixels[p11 + channel] / 255.0f;
		const float v0	= v00 * ( 1.0f - fx ) + v10 * fx;
		const float v1	= v01 * ( 1.0f - fx ) + v11 * fx;
		out[channel]	= v0 * ( 1.0f - fy ) + v1 * fy;
	}
	return { out[0], out[1], out[2] };
}

__device__ inline float3 sample_slot(
	const unsigned char* texture_data,
	const long long*	 texture_info,
	uint32_t			 geom,
	int					 slot,
	float2				 uv,
	float3				 fallback )
{
	const long long base = ( static_cast<long long>( geom ) * kSlotCount + slot ) * 3;
	const long long offset = texture_info[base];
	if ( offset < 0 ) return fallback;
	return sample_texture(
		texture_data,
		offset,
		static_cast<int>( texture_info[base + 1] ),
		static_cast<int>( texture_info[base + 2] ),
		uv,
		slot == kSlotAlbedo && !HIPRT_LOOK_NEWTON );
}

// glTF normal map in the shading normal's tangent frame. The tangent follows
// +U, and the bitangent is rebuilt with cross(n, t) so a smoothed normal does
// not shear the basis. The result stays on n: a map must not flip a reversed
// shading normal onto the geometric one.
__device__ inline float3 apply_normal_map(
	float3				 n,
	const unsigned char* texture_data,
	const long long*	 texture_info,
	uint32_t			 geom,
	float2				 uv,
	float3				 p0,
	float3				 p1,
	float3				 p2,
	float2				 uv0,
	float2				 uv1,
	float2				 uv2,
	hiprtScene			 scene,
	uint32_t			 instance )
{
	if ( texture_info[( static_cast<long long>( geom ) * kSlotCount + kSlotNormal ) * 3] < 0 )
		return n;
	const float3 nmap = sample_slot(
		texture_data, texture_info, geom, kSlotNormal, uv, { 0.5f, 0.5f, 1.0f } );
	const float3 ts{ nmap.x * 2.0f - 1.0f, nmap.y * 2.0f - 1.0f, nmap.z * 2.0f - 1.0f };
	const float3 e1	 = sub3( p1, p0 );
	const float3 e2	 = sub3( p2, p0 );
	const float	 du1 = uv1.x - uv0.x;
	const float	 dv1 = uv1.y - uv0.y;
	const float	 du2 = uv2.x - uv0.x;
	const float	 dv2 = uv2.y - uv0.y;
	const float	 det = du1 * dv2 - dv1 * du2;
	if ( fabsf( det ) <= 1.0e-8f ) return n;
	const float inv = 1.0f / det;
	float3		t	= mul3( sub3( mul3( e1, dv2 ), mul3( e2, dv1 ) ), inv );
	t				= hiprtVectorObjectToWorld( t, scene, instance );
	t				= sub3( t, mul3( n, dot3( t, n ) ) );
	if ( dot3( t, t ) < 1.0e-12f ) return n;
	t				= nrm3( t );
	const float	 hand = det >= 0.0f ? 1.0f : -1.0f;
	const float3 b	  = mul3( cross3( n, t ), hand );
	float3		 out  = nrm3( add3( add3( mul3( t, ts.x ), mul3( b, ts.y ) ), mul3( n, ts.z ) ) );
	if ( dot3( out, n ) < 0.0f ) out = mul3( out, -1.0f );
	return out;
}

__device__ inline float2 hit_uv(
	const int*		 faces,
	const float2*	 texcoords,
	const long long* vertex_offsets,
	const long long* face_offsets,
	uint32_t		 geom,
	const hiprtHit&	 hit )
{
	const long long face   = face_offsets[geom] + hit.primID;
	const long long vertex = vertex_offsets[geom];
	const int		i0	   = faces[face * 3];
	const int		i1	   = faces[face * 3 + 1];
	const int		i2	   = faces[face * 3 + 2];
	const float		w	   = 1.0f - hit.uv.x - hit.uv.y;
	return {
		w * texcoords[vertex + i0].x + hit.uv.x * texcoords[vertex + i1].x +
			hit.uv.y * texcoords[vertex + i2].x,
		w * texcoords[vertex + i0].y + hit.uv.x * texcoords[vertex + i1].y +
			hit.uv.y * texcoords[vertex + i2].y };
}

// Match SAPIEN rt/camera.rahit: ignore opaque back faces during traversal
// (ignoreIntersectionEXT) so a coincident front face at the same t can win.
// Return true to reject the hit. Ray/normal are in object space here.
// Signature must match HIPRT's generated filterFunc dispatcher (includes payload).
// Payload for the shadow any-hit query. Only opaque geometry (opacity
// parameter >= 1 and no opacity map) may terminate the traversal; every other
// front-face hit is rejected and flagged so the caller can fall back to the
// exact closest-hit transparency loop.
struct ShadowAnyHitPayload
{
	const float*	 material_params;
	const long long* texture_info;
	uint32_t		 geom_base;
	int				 saw_transparent;
};

__device__ inline bool geom_is_opaque( const float* material_params, const long long* texture_info, uint32_t geom )
{
	return material_params[static_cast<long long>( geom ) * 5 + 2] >= 1.0f &&
		   texture_info[( static_cast<long long>( geom ) * kSlotCount + kSlotOpacity ) * 3] < 0;
}

__device__ bool SapienOpaqueBackfaceFilter(
	const hiprtRay& ray, const void* /* data */, void* payload, const hiprtHit& hit )
{
	// Reject geometric back faces (SAPIEN camera.rahit / ignoreIntersection).
	// HIPRT supplies the object-space geometric normal after transformRay.
	// Front faces have N·D <= 0 with our winding; back faces have N·D > 0.
	// Rejecting N·D < 0 was inverted: white dielectrics shaded as gray gradients
	// because the near front face was skipped and the far back face was kept.
	if ( hit.normal.x * ray.direction.x + hit.normal.y * ray.direction.y + hit.normal.z * ray.direction.z >
		 0.0f )
		return true;
	if ( payload == nullptr ) return false;
	ShadowAnyHitPayload* sp = static_cast<ShadowAnyHitPayload*>( payload );
	if ( geom_is_opaque( sp->material_params, sp->texture_info, sp->geom_base + hit.instanceID ) ) return false;
	sp->saw_transparent = 1;
	return true;
}

// Custom TLAS/BLAS traversal for HIPRT's software (RTIP 0) node formats:
// Box4Node (128 B), TrianglePairNode (64 B), UserInstanceNode (64 B).
// It reproduces hiprtSceneTraversal{Closest,AnyHit} with one instance level
// and the SapienOpaqueBackfaceFilter: same slab and triangle tests, same
// child order (sorting network), same 64-entry stack capacity and overflow
// behavior. It loads nodes as global (not flat) dwordx4 vectors, so a node
// fetch does not also wait on the LDS stack counter, keeps the hit payload to
// what the shader uses, and selects barycentrics without a scratch round trip.
constexpr uint32_t kTraceStackSize	= 64u;
constexpr uint32_t kTraceStackLanes = 64u;
constexpr uint32_t kNodeInvalid		= 0xffffffffu;
constexpr uint32_t kNodeBoxType		= 5u;
constexpr uint32_t kNodeRoot		= kNodeBoxType;
constexpr uint32_t kFatLeafMask		= 0x7fffffffu;
// The bottom kLdsStackSize entries live in LDS (lane-interleaved, conflict
// free); deeper entries spill to a small per-lane private tail, so capacity
// and overflow behavior stay those of the 64-entry stack while the LDS per
// wave shrinks enough for more resident waves.
#ifndef TRACE_LDS_STACK
#define TRACE_LDS_STACK 64u
#endif
constexpr uint32_t kLdsStackSize  = TRACE_LDS_STACK;
constexpr uint32_t kTailStackSize = kTraceStackSize - kLdsStackSize;

__shared__ uint32_t s_trace_stack[kLdsStackSize * kTraceStackLanes];

struct TraceStack
{
	uint32_t* base;
	uint32_t  top;
	uint32_t  tail[kTailStackSize > 0u ? kTailStackSize : 1u];
	__device__ __forceinline__ void push( uint32_t v )
	{
		if ( kTailStackSize == 0u || top < kLdsStackSize ) base[top * kTraceStackLanes] = v;
		else tail[top - kLdsStackSize] = v;
		++top;
	}
	__device__ __forceinline__ uint32_t pop()
	{
		--top;
		if ( kTailStackSize == 0u || top < kLdsStackSize ) return base[top * kTraceStackLanes];
		return tail[top - kLdsStackSize];
	}
};

typedef float	trace_nf4 __attribute__( ( ext_vector_type( 4 ) ) );
typedef uint32_t trace_nu4 __attribute__( ( ext_vector_type( 4 ) ) );

// Explicit global (address space 1) loads: hiprt's node pointers are generic,
// which makes every node fetch a flat load that also waits on lgkmcnt (the
// LDS stack traffic). Native vector types keep each fetch one dwordx4.
__device__ __forceinline__ float4 trace_ld4( const char* p )
{
	const trace_nf4 v = *reinterpret_cast<__attribute__( ( address_space( 1 ) ) ) const trace_nf4*>(
		( __attribute__( ( address_space( 1 ) ) ) const char* )p );
	return { v.x, v.y, v.z, v.w };
}
__device__ __forceinline__ uint4 trace_ldu4( const char* p )
{
	const trace_nu4 v = *reinterpret_cast<__attribute__( ( address_space( 1 ) ) ) const trace_nu4*>(
		( __attribute__( ( address_space( 1 ) ) ) const char* )p );
	return { v.x, v.y, v.z, v.w };
}

struct TraceHit
{
	float	 t;
	float	 u;
	float	 v;
	uint32_t primID;
	uint32_t instanceID;
};

// 1/d with zero (or denormal) components mapped to +-2^100 instead of +-inf:
// the FMA slab form below computes max*invD - origin*invD, which would give
// inf - inf = NaN for an axis-parallel ray. 2^100 scales every slab distance
// far past any ray length, so such an axis still only rejects boxes the ray
// cannot reach.
__device__ __forceinline__ float trace_rcp1( float a )
{
	return fabsf( a ) >= 0x1p-100f ? 1.0f / a : copysignf( 0x1p100f, a );
}
__device__ __forceinline__ float3 trace_rcp( float3 a ) { return { trace_rcp1( a.x ), trace_rcp1( a.y ), trace_rcp1( a.z ) }; }

// Möller-Trumbore exactly as hiprt::Triangle::intersect. Returns the
// determinant through denom so the caller can derive the face side.
__device__ __forceinline__ bool trace_triangle(
	float3 o, float3 d, float minT, float maxT, float3 v0, float3 v1, float3 v2, uint32_t flags, float& t,
	float& u, float& v, float& denom )
{
	const float3 e1 = sub3( v1, v0 );
	const float3 e2 = sub3( v2, v0 );
	const float3 s1 = cross3( d, e2 );
	denom			= dot3( s1, e1 );
	if ( denom == 0.0f ) return false;
	const float	 inv = 1.0f / denom;
	const float3 dd	 = sub3( o, v0 );
	const float	 by	 = dot3( dd, s1 ) * inv;
	const float3 s2	 = cross3( dd, e1 );
	const float	 bz	 = dot3( d, s2 ) * inv;
	const float	 t0	 = dot3( e2, s2 ) * inv;
	if ( ( by < 0.0f ) || ( by > 1.0f ) || ( bz < 0.0f ) || ( by + bz > 1.0f ) || ( t0 < minT ) || ( t0 > maxT ) )
		return false;
	const float	   bx = 1.0f - by - bz;
	const uint32_t iu = flags & 3u;
	const uint32_t iv = ( flags >> 2 ) & 3u;
	u				  = iu == 0u ? bx : ( iu == 1u ? by : bz );
	v				  = iv == 0u ? bx : ( iv == 1u ? by : bz );
	t				  = t0;
	return true;
}

// SapienOpaqueBackfaceFilter on the object-space ray: hiprt's geometric
// normal is cross(e1, e2) (negated by flag bit 5), and N.D = -denom.
__device__ __forceinline__ bool trace_backface( uint32_t flags, float denom )
{
	return ( ( flags >> 5 ) & 1u ) ? denom > 0.0f : denom < 0.0f;
}

__device__ inline bool geom_is_opaque( const float* material_params, const long long* texture_info, uint32_t geom );

// kAnyHit: return the first accepted hit (shadow query; result does not
// depend on visit order, so children are pushed unsorted).
template <bool kAnyHit>
__device__ __forceinline__ bool trace_scene(
	hiprtScene		 scene,
	float3			 wo,
	float3			 wd,
	float			 minT,
	float			 maxT,
	bool			 use_filter,
	const float*	 material_params,
	const long long* texture_info,
	int*			 saw_transparent,
	TraceHit&		 out,
	uint32_t		 world_mask = 0u )
{
	const hiprt::SceneHeader* sh	   = reinterpret_cast<const hiprt::SceneHeader*>( scene );
	const char*				  tlas_box = reinterpret_cast<const char*>( sh->m_boxNodes );
	const char*				  tlas_ins = reinterpret_cast<const char*>( sh->m_primNodes );
	TraceStack				  st;
	st.base = s_trace_stack + ( ( threadIdx.x + threadIdx.y * blockDim.x ) & ( kTraceStackLanes - 1u ) );
	st.top	= 0u;
	st.push( kNodeInvalid );
	float3		o		   = wo;
	float3		d		   = wd;
	float3		inv		   = trace_rcp( wd );
	// Slab test as max * invD - origin * invD: one FMA per plane.
	float3		oi		   = { -o.x * inv.x, -o.y * inv.y, -o.z * inv.z };
	const char* box_nodes  = tlas_box;
	const char* prim_nodes = nullptr;
	uint32_t	inst	   = kNodeInvalid;
	uint32_t	node	   = kNodeRoot;
	bool		has_hit	   = false;

	while ( node != kNodeInvalid )
	{
		// Reconvergence point (lead_B): without a convergent op here the structurizer
		// splits this loop at its two `continue` back edges into nested sub-loops.
		// wave_barrier emits no instruction. Arithmetic unchanged.
		__builtin_amdgcn_wave_barrier();
		if ( ( node & 7u ) == kNodeBoxType )
		{
			const char*	 np = box_nodes + static_cast<size_t>( ( node & kFatLeafMask ) >> 4 ) * 128u;
			const uint4	 ci = trace_ldu4( np );
			const float4 q0 = trace_ld4( np + 16 );
			const float4 q1 = trace_ld4( np + 32 );
			const float4 q2 = trace_ld4( np + 48 );
			const float4 q3 = trace_ld4( np + 64 );
			const float4 q4 = trace_ld4( np + 80 );
			const float4 q5 = trace_ld4( np + 96 );
			// box_i = {min.xyz, max.xyz}, packed back to back from offset 16.
			auto slab = [&]( float mnx, float mny, float mnz, float mxx, float mxy, float mxz, float& t0 ) -> bool {
				const float fx = fmaf( mxx, inv.x, oi.x );
				const float fy = fmaf( mxy, inv.y, oi.y );
				const float fz = fmaf( mxz, inv.z, oi.z );
				const float nx = fmaf( mnx, inv.x, oi.x );
				const float ny = fmaf( mny, inv.y, oi.y );
				const float nz = fmaf( mnz, inv.z, oi.z );
				const float t1 = fminf( fminf( fminf( fmaxf( fx, nx ), fmaxf( fy, ny ) ), fmaxf( fz, nz ) ), maxT );
				t0 = fmaxf( fmaxf( fmaxf( fminf( fx, nx ), fminf( fy, ny ) ), fminf( fz, nz ) ), 0.0f );
				return t0 <= t1;
			};
			float	 d0, d1, d2, d3;
			uint32_t r0 = slab( q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, d0 ) ? ci.x : kNodeInvalid;
			uint32_t r1 = slab( q1.z, q1.w, q2.x, q2.y, q2.z, q2.w, d1 ) ? ci.y : kNodeInvalid;
			uint32_t r2 = slab( q3.x, q3.y, q3.z, q3.w, q4.x, q4.y, d2 ) ? ci.z : kNodeInvalid;
			uint32_t r3 = slab( q4.z, q4.w, q5.x, q5.y, q5.z, q5.w, d3 ) ? ci.w : kNodeInvalid;
			if constexpr ( !kAnyHit )
			{
#define TRACE_SORT( cA, cB, dA, dB )                                    \
	if ( ( cB != kNodeInvalid && dB < dA ) || cA == kNodeInvalid )      \
	{                                                                   \
		const float	   tf = dA;                                         \
		const uint32_t tc = cA;                                         \
		cA				  = cB;                                         \
		dA				  = dB;                                         \
		cB				  = tc;                                         \
		dB				  = tf;                                         \
	}
				TRACE_SORT( r0, r2, d0, d2 )
				TRACE_SORT( r1, r3, d1, d3 )
				TRACE_SORT( r0, r1, d0, d1 )
				TRACE_SORT( r2, r3, d2, d3 )
				TRACE_SORT( r1, r2, d1, d2 )
#undef TRACE_SORT
			}
			else
			{
				// Order is irrelevant for the any-hit result; only make sure
				// a valid child (if any) lands in r0.
				if ( r0 == kNodeInvalid )
				{
					r0 = r1 != kNodeInvalid ? r1 : ( r2 != kNodeInvalid ? r2 : r3 );
					if ( r0 == r1 ) r1 = kNodeInvalid;
					else if ( r0 == r2 ) r2 = kNodeInvalid;
					else r3 = kNodeInvalid;
				}
			}
			if ( kTraceStackSize - st.top < 3u ) break; // stack overflow: stop, keep the closest hit so far
			if ( r3 != kNodeInvalid ) st.push( r3 );
			if ( r2 != kNodeInvalid ) st.push( r2 );
			if ( r1 != kNodeInvalid ) st.push( r1 );
			if ( r0 != kNodeInvalid )
			{
				node = r0;
				continue;
			}
		}
		else if ( inst != kNodeInvalid )
		{
			// TrianglePairNode: v0..v3, padding, primIndex0, primIndex1, flags.
			const char*	 lp	  = prim_nodes + static_cast<size_t>( ( node & kFatLeafMask ) >> 3 ) * 64u;
			const float4 a	  = trace_ld4( lp );
			const float4 b	  = trace_ld4( lp + 16 );
			const float4 c	  = trace_ld4( lp + 32 );
			const uint4	 e	  = trace_ldu4( lp + 48 );
			const float3 v0{ a.x, a.y, a.z };
			const float3 v1{ a.w, b.x, b.y };
			const float3 v2{ b.z, b.w, c.x };
			const float3 v3{ c.y, c.z, c.w };
			float		 t, u, v, den;
			bool		 h0 = trace_triangle( o, d, minT, maxT, v0, v1, v2, e.w, t, u, v, den );
			if ( h0 && use_filter )
			{
				if ( trace_backface( e.w, den ) ) h0 = false;
				else if ( kAnyHit && !geom_is_opaque( material_params, texture_info, inst ) )
				{
					*saw_transparent = 1;
					h0				 = false;
				}
			}
			if ( kAnyHit && h0 )
			{
				out = { t, u, v, e.y, inst };
				return true;
			}
			if ( e.y != e.z )
			{
				float t1, u1, v1_, den1;
				bool  h1 = trace_triangle( o, d, minT, maxT, v1, v3, v2, e.w >> 8, t1, u1, v1_, den1 );
				if ( h1 && use_filter )
				{
					if ( trace_backface( e.w >> 8, den1 ) ) h1 = false;
					else if ( kAnyHit && !geom_is_opaque( material_params, texture_info, inst ) )
					{
						*saw_transparent = 1;
						h1				 = false;
					}
				}
				if ( kAnyHit && h1 )
				{
					out = { t1, u1, v1_, e.z, inst };
					return true;
				}
				if ( !kAnyHit && h1 && ( !h0 || t > t1 ) )
				{
					maxT	= t1;
					out		= { t1, u1, v1_, e.z, inst };
					has_hit = true;
					h0		= false;
				}
			}
			if ( !kAnyHit && h0 )
			{
				maxT	= t;
				out		= { t, u, v, e.y, inst };
				has_hit = true;
			}
		}
		else
		{
			// UserInstanceNode: matrix[3][4] (or transform header), geometry
			// pointer, mask, primIndex:24 | type:1 | static:1 | identity:1.
			const char*	 ip = tlas_ins + static_cast<size_t>( ( node & kFatLeafMask ) >> 4 ) * 64u;
			// Fetch the whole 64 B node at once; the matrix rows do not depend
			// on the flag word, so this removes one dependent round trip.
			const uint4	 w	= trace_ldu4( ip + 48 );
			const float4 m0 = trace_ld4( ip );
			const float4 m1 = trace_ld4( ip + 16 );
			const float4 m2 = trace_ld4( ip + 32 );
			// w.z is the instance mask. A ray with a world mask enters only the instances of its own
			// world (mask = world + 1) and the ones every world sees (full mask); world_mask 0
			// disables the test. This is how one TLAS holds all the worlds of a batched simulation:
			// Newton's per-world BVH groups plus its global group.
			if ( w.z != 0u && ( world_mask == 0u || w.z == world_mask || w.z == 0xffffffffu ) )
			{
				if ( kTraceStackSize - st.top < 1u ) break;
				const char* geom =
					reinterpret_cast<const char*>( ( static_cast<uint64_t>( w.y ) << 32 ) | static_cast<uint64_t>( w.x ) );
				const uint4 gh = trace_ldu4( geom );
				if ( ( ( w.w >> 26 ) & 1u ) == 0u )
				{
					if ( ( w.w >> 25 ) & 1u )
					{
						o = { m0.x * wo.x + m0.y * wo.y + m0.z * wo.z, m1.x * wo.x + m1.y * wo.y + m1.z * wo.z,
							  m2.x * wo.x + m2.y * wo.y + m2.z * wo.z };
						o = add3( o, { m0.w, m1.w, m2.w } );
						d = { m0.x * wd.x + m0.y * wd.y + m0.z * wd.z, m1.x * wd.x + m1.y * wd.y + m1.z * wd.z,
							  m2.x * wd.x + m2.y * wd.y + m2.z * wd.z };
					}
					else
					{
						const hiprt::Transform tr( sh->m_frames, __float_as_uint( m0.x ), __float_as_uint( m0.y ) );
						hiprtRay			   r;
						r.origin	= wo;
						r.direction = wd;
						r.minT		= minT;
						r.maxT		= maxT;
						r			= tr.transformRay( r, 0.0f );
						o			= r.origin;
						d			= r.direction;
					}
					inv = trace_rcp( d );
					oi	= { -o.x * inv.x, -o.y * inv.y, -o.z * inv.z };
				}
				inst	   = w.w & 0x00ffffffu;
				box_nodes  = reinterpret_cast<const char*>( ( static_cast<uint64_t>( gh.y ) << 32 ) | gh.x );
				prim_nodes = reinterpret_cast<const char*>( ( static_cast<uint64_t>( gh.w ) << 32 ) | gh.z );
				node	   = kNodeRoot;
				st.push( kNodeInvalid );
				continue;
			}
		}

		node = st.pop();
		while ( node == kNodeInvalid && st.top != 0u )
		{
			inst	  = kNodeInvalid;
			node	  = st.pop();
			box_nodes = tlas_box;
			o		  = wo;
			d		  = wd;
			inv		  = trace_rcp( wd );
			oi		  = { -o.x * inv.x, -o.y * inv.y, -o.z * inv.z };
		}
	}
	return has_hit;
}

__device__ inline bool closest_hit(
	const hiprtScene* scenes,
	int				  scene_count,
	hiprtRay		  ray,
	hiprtHit&		  hit,
	int&			  hit_scene,
	hiprtFuncTable	  func_table = nullptr,
	uint32_t		  world_mask = 0u )
{
	// The bridge builds one TLAS holding every instance, so a single
	// traversal covers the whole scene (scene_count is 1).
	(void)scene_count;
	TraceHit th;
	hit = hiprtHit{};
	if ( trace_scene<false>(
			 scenes[0], ray.origin, ray.direction, ray.minT, ray.maxT, func_table != nullptr, nullptr, nullptr,
			 nullptr, th, world_mask ) )
	{
		// Keep the explicit maxT check; without it shadow rays run past point
		// lights and the wall behind them self-shadows.
		if ( th.t <= ray.maxT )
		{
			hit.t		   = th.t;
			hit.uv.x	   = th.u;
			hit.uv.y	   = th.v;
			hit.primID	   = th.primID;
			hit.instanceID = th.instanceID;
		}
	}
	hit_scene = hit.hasHit() ? 0 : -1;
	return hit.hasHit();
}

__device__ inline float ggx_d( float ndh, float a2 )
{
	const float d = ndh * ndh * ( a2 - 1.0f ) + 1.0f;
	return a2 / ( 3.14159265f * d * d );
}

__device__ inline float smith_g1( float ndx, float k )
{
	return ndx / fmaxf( ndx * ( 1.0f - k ) + k, 1.0e-5f );
}

__device__ inline float3 shade_pbr(
	float3 albedo,
	float  roughness,
	float  metallic,
	float  specular,
	float3 n,
	float3 v,
	float3 p,
	const float3* light_vec,
	const float3* light_color,
	const int*	  light_kind,
	int			  light_count,
	float		  ambient,
	float		  diffuse,
	int			  enable_shadow,
	const hiprtScene* scenes,
	int				  scene_count,
	const unsigned char* texture_data,
	const long long*	 texture_info,
	const float*		 material_params,
	const int*			 faces,
	const float2*		 texcoords,
	const long long*	 vertex_offsets,
	const long long*	 face_offsets,
	int					 instances_per_scene,
	hiprtFuncTable		 func_table = nullptr )
{
	roughness = fminf( 1.0f, fmaxf( 0.04f, roughness ) );
	metallic  = fminf( 1.0f, fmaxf( 0.0f, metallic ) );
	// glTF dielectric F0 is 0.08 * specular. specular 0.5 is the usual 0.04;
	// SAPIEN's table, wall and ground are specular 0, so their F0 is 0.
	const float	 dielectric = 0.08f * fminf( 1.0f, fmaxf( 0.0f, specular ) );
	const float3 f0			= mix3( { dielectric, dielectric, dielectric }, albedo, metallic );
	const float3 diffuse_color = mul3( albedo, 1.0f - metallic );
	float3		 shade		   = mul3( diffuse_color, ambient );
	shade					   = add3( shade, mul3( f0, ambient * 0.15f ) );

	const float a	= roughness * roughness;
	const float a2	= a * a;
	const float k	= ( roughness + 1.0f ) * ( roughness + 1.0f ) * 0.125f;
	const float ndv = fmaxf( 0.0f, -dot3( n, v ) );

	for ( int light_idx = 0; light_idx < light_count; ++light_idx )
	{
		const float3 vec	  = light_vec[light_idx];
		const bool	 is_point = light_kind[light_idx] != 0;
		float3		 to_light = vec;
		float		 distance = 1.0e5f;
		float		 atten	  = 1.0f;
		if ( is_point )
		{
			to_light = sub3( vec, p );
			distance = sqrtf( fmaxf( 1.0e-12f, dot3( to_light, to_light ) ) );
			to_light = mul3( to_light, 1.0f / distance );
			// SAPIEN's RT point light divides by distance squared.
			atten = 1.0f / fmaxf( distance * distance, 1.0e-4f );
		}
		const float ndl = fmaxf( 0.0f, dot3( n, to_light ) );
		if ( ndl <= 0.0f ) continue;

		float visibility = 1.0f;
		if ( enable_shadow )
		{
			// Center tap keeps a solid umbra; the ring softens the edge the
			// way SAPIEN's shadow-map PCF does. Spread is an angle (radians).
			const float3 helper =
				fabsf( to_light.z ) < 0.9f ? float3{ 0.0f, 0.0f, 1.0f } : float3{ 1.0f, 0.0f, 0.0f };
			const float3 axis_x = nrm3( cross3( helper, to_light ) );
			const float3 axis_y = cross3( to_light, axis_x );
			const float	 ang0	= fabsf( sinf( p.x * 91.7f + p.y * 47.3f + p.z * 13.1f ) ) * 6.2831853f;
			const float	 ca		= cosf( ang0 );
			const float	 sa		= sinf( ang0 );
			constexpr int kTaps = 5;
			const float	  ox[kTaps] = { 0.0f, 0.55f, -0.55f, 0.85f, -0.85f };
			const float	  oy[kTaps] = { 0.0f, 0.85f, -0.85f, -0.45f, 0.45f };
			// Small cone: SAPIEN's PCF only feathers the edge. A wider cone
			// turned the thin gripper into a 1-of-5-tap haze (~239 instead of ~230).
			const float	  spread = is_point ? ( 0.008f / fmaxf( distance, 0.05f ) ) : 0.006f;
			constexpr float bias = 1.5e-3f;
			visibility			 = 0.0f;
			for ( int tap = 0; tap < kTaps; ++tap )
			{
				const float rx = ( ca * ox[tap] - sa * oy[tap] ) * spread;
				const float ry = ( sa * ox[tap] + ca * oy[tap] ) * spread;
				const float3 sdir =
					nrm3( add3( to_light, add3( mul3( axis_x, rx ), mul3( axis_y, ry ) ) ) );
				hiprtRay sray;
				sray.origin	   = add3( p, mul3( n, bias ) );
				sray.direction = sdir;
				sray.minT	   = 0.0f;
				if ( is_point )
				{
					const float align = fmaxf( dot3( sdir, to_light ), 0.25f );
					sray.maxT		  = fmaxf( ( distance / align ) - bias, bias );
				}
				else
					sray.maxT = 1.0e5f;
				float transmit = 1.0f;
				for ( int skip = 0; skip < 5 && transmit > 0.04f; ++skip )
				{
					hiprtHit sh;
					int		 sh_scene = -1;
					if ( !closest_hit( scenes, scene_count, sray, sh, sh_scene, func_table ) ) break;
					const uint32_t sh_geom =
						static_cast<uint32_t>( sh_scene * instances_per_scene ) + sh.instanceID;
					float opacity = material_value( material_params, sh_geom, 2 );
					const float2 sh_uv = hit_uv(
						faces, texcoords, vertex_offsets, face_offsets, sh_geom, sh );
					opacity = sample_slot(
								  texture_data,
								  texture_info,
								  sh_geom,
								  kSlotOpacity,
								  sh_uv,
								  { opacity, opacity, opacity } )
								  .x;
					opacity = fminf( 1.0f, fmaxf( 0.0f, opacity ) );
					transmit *= 1.0f - opacity;
					sray.minT = sh.t + bias;
				}
				visibility += transmit;
			}
			visibility /= static_cast<float>( kTaps );
			if ( visibility <= 0.02f ) continue;
		}

		const float3 h	  = nrm3( sub3( to_light, v ) );
		const float	 ndh  = fmaxf( 0.0f, dot3( n, h ) );
		const float	 vdh  = fmaxf( 0.0f, -dot3( v, h ) );
		const float	 D	  = ggx_d( ndh, a2 );
		const float	 G	  = smith_g1( ndv, k ) * smith_g1( ndl, k );
		const float	 fres = powf( 1.0f - vdh, 5.0f );
		const float3 F	  = add3( f0, mul3( sub3( { 1.0f, 1.0f, 1.0f }, f0 ), fres ) );
		const float3 spec = mul3( F, D * G / fmaxf( 4.0f * ndv * ndl, 1.0e-4f ) );
		const float3 kd	  = mul3( sub3( { 1.0f, 1.0f, 1.0f }, F ), 1.0f - metallic );
		const float3 diff = mul3( mul3( kd, diffuse_color ), 1.0f / 3.14159265f );
		const float3 light =
			mul3( light_color[light_idx], diffuse * ndl * atten * visibility * 3.14159265f );
		shade = add3( shade, mul3( add3( diff, spec ), light ) );
	}
	return shade;
}

// Newton warp_raytrace shading (render.py and lighting.py, unchanged from newton 1.2 to 1.6):
// see HIPRT_LOOK_NEWTON.
// light_kind bit 0 clear: directional (light_vec points toward the light); set: positional light
// at light_vec. Bit 1: the light casts shadows. Bit 2 (positional lights only): spot light whose
// axis is in light_color; its cone falls off between cos 0.95 and 0.85. Light colors scale N.L
// per channel; Newton's own lights are white (1, 1, 1), and so is a spot light.
__device__ inline float3 shade_newton(
	float3			  albedo,
	float3			  n,
	float3			  p,
	const float3*	  light_vec,
	const float3*	  light_color,
	const int*		  light_kind,
	int				  light_count,
	float			  ambient,
	float			  diffuse,
	int				  enable_shadow,
	const hiprtScene* scenes,
	int				  scene_count,
	hiprtFuncTable	  func_table,
	uint32_t		  world_mask = 0u )
{
	(void)func_table;
	float3 shade{ 0.0f, 0.0f, 0.0f };
	if ( ambient > 0.0f )
	{
		const float	 hemi = 0.5f * ( n.z + 1.0f );
		const float3 sky{ 0.4f, 0.4f, 0.45f };
		const float3 ground{ 0.1f, 0.1f, 0.12f };
		const float3 amb = add3( mul3( sky, hemi ), mul3( ground, 1.0f - hemi ) );
		shade			 = mul3( albedo, mul3( amb, ambient ) );
	}
	for ( int light_idx = 0; light_idx < light_count; ++light_idx )
	{
		// light_kind bit 0: point light; bit 1: casts shadows (Newton's per-light cast_shadow).
		const bool is_point = ( light_kind[light_idx] & 1 ) != 0;
		const bool casts	= ( light_kind[light_idx] & 2 ) != 0;
		const bool is_spot	= is_point && ( light_kind[light_idx] & 4 ) != 0;
		float3	   to_light = light_vec[light_idx];
		float	   distance = 1.0e8f;
		float	   atten	= 1.0f;
		if ( is_point )
		{
			to_light = sub3( light_vec[light_idx], p );
			distance = sqrtf( fmaxf( 1.0e-12f, dot3( to_light, to_light ) ) );
			to_light = mul3( to_light, 1.0f / distance );
			atten	 = 1.0f / ( 1.0f + 0.02f * distance * distance );
			if ( is_spot )
			{
				const float cos_theta = -dot3( to_light, nrm3( light_color[light_idx] ) );
				atten *= fminf( 1.0f, fmaxf( 0.0f, ( cos_theta - 0.85f ) / ( 0.95f - 0.85f ) ) );
			}
		}
		else
			to_light = nrm3( to_light );
		const float ndl = fmaxf( 0.0f, dot3( n, to_light ) );
		if ( ndl == 0.0f ) continue;
		float visible = 1.0f;
		if ( enable_shadow && casts )
		{
			// Newton: one shadow ray from p + 1e-4 n, any hit (no back-face culling) dims to 0.3.
			hiprtRay sray;
			sray.origin	   = add3( p, mul3( n, 1.0e-4f ) );
			sray.direction = to_light;
			sray.minT	   = 0.0f;
			sray.maxT	   = is_point ? fmaxf( 1.0e-4f, distance - 1.0e-3f ) : 1.0e8f;
			hiprtHit sh;
			int		 sh_scene = -1;
			if ( closest_hit( scenes, scene_count, sray, sh, sh_scene, nullptr, world_mask ) ) visible = 0.3f;
		}
		const float3 tint = is_spot ? float3{ 1.0f, 1.0f, 1.0f } : light_color[light_idx];
		shade = add3( shade, mul3( mul3( albedo, tint ), diffuse * ndl * atten * visible ) );
	}
	return shade;
}

__device__ inline uint32_t pcg_hash( uint32_t& state )
{
	const uint32_t x = state;
	state			 = x * 747796405u + 2891336453u;
	const uint32_t word = ( ( x >> ( ( x >> 28u ) + 4u ) ) ^ x ) * 277803737u;
	return ( word >> 22u ) ^ word;
}

__device__ inline float rand01( uint32_t& state )
{
	return static_cast<float>( pcg_hash( state ) >> 8 ) * ( 1.0f / 16777216.0f );
}

// Force-inline: as an out-of-line call the ABI spills caller-saved VGPRs and
// adds a scratch frame on every shadow ray (scratch 2176 -> 1504 B/thread).
__device__ __attribute__( ( always_inline ) ) inline float shadow_transmit_one(
	const hiprtScene*	 scenes,
	int					 scene_count,
	float3				 origin,
	float3				 direction,
	float				 max_t,
	const unsigned char* texture_data,
	const long long*	 texture_info,
	const float*		 material_params,
	const int*			 faces,
	const float2*		 texcoords,
	const long long*	 vertex_offsets,
	const long long*	 face_offsets,
	int					 instances_per_scene,
	hiprtFuncTable		 func_table = nullptr )
{
	hiprtRay sray;
	sray.origin	   = origin;
	sray.direction = direction;
	sray.minT	   = 0.0f;
	sray.maxT	   = max_t;
	float transmit = 1.0f;
	constexpr float bias = 1.5e-3f;
	{
		// Any-hit pre-pass: stop at the first opaque occluder. Transparent or
		// textured-opacity hits are rejected and flagged; if one was seen and no
		// opaque occluder exists, run the exact closest-hit transparency loop.
		int		 saw_transparent = 0;
		TraceHit th;
		const bool opaque_hit = trace_scene<true>(
									scenes[0], origin, direction, 0.0f, max_t, func_table != nullptr, material_params,
									texture_info, &saw_transparent, th ) &&
								th.t <= max_t;
		if ( opaque_hit ) return 0.0f;
		if ( !saw_transparent ) return 1.0f;
	}
	for ( int skip = 0; skip < 5 && transmit > 0.04f; ++skip )
	{
		hiprtHit sh;
		int		 sh_scene = -1;
		if ( !closest_hit( scenes, scene_count, sray, sh, sh_scene, func_table ) ) break;
		const uint32_t sh_geom =
			static_cast<uint32_t>( sh_scene * instances_per_scene ) + sh.instanceID;
		float opacity = material_value( material_params, sh_geom, 2 );
		const float2 sh_uv =
			hit_uv( faces, texcoords, vertex_offsets, face_offsets, sh_geom, sh );
		opacity = sample_slot(
					  texture_data, texture_info, sh_geom, kSlotOpacity, sh_uv,
					  { opacity, opacity, opacity } )
					  .x;
		opacity = fminf( 1.0f, fmaxf( 0.0f, opacity ) );
		transmit *= 1.0f - opacity;
		sray.minT = sh.t + bias;
	}
	return transmit;
}

// Average a few rays across a cone so a point or directional light grows a
// penumbra. spread is the cone angle in radians; zero keeps a hard shadow.
__device__ inline float shadow_visibility(
	const hiprtScene*	 scenes,
	int					 scene_count,
	float3				 origin,
	float3				 to_light,
	float				 max_t,
	float				 spread,
	uint32_t&			 rng,
	const unsigned char* texture_data,
	const long long*	 texture_info,
	const float*		 material_params,
	const int*			 faces,
	const float2*		 texcoords,
	const long long*	 vertex_offsets,
	const long long*	 face_offsets,
	int					 instances_per_scene,
	hiprtFuncTable		 func_table = nullptr )
{
	if ( spread <= 1.0e-5f )
		return shadow_transmit_one(
			scenes, scene_count, origin, to_light, max_t, texture_data, texture_info,
			material_params, faces, texcoords, vertex_offsets, face_offsets, instances_per_scene,
			func_table );

	const float3 helper =
		fabsf( to_light.z ) < 0.9f ? float3{ 0.0f, 0.0f, 1.0f } : float3{ 1.0f, 0.0f, 0.0f };
	const float3 axis_x = nrm3( cross3( helper, to_light ) );
	const float3 axis_y = cross3( to_light, axis_x );
	const float	 ang	= rand01( rng ) * 6.2831853f;
	const float	 ca		= cosf( ang );
	const float	 sa		= sinf( ang );
	constexpr int kTaps = 5;
	const float	  ox[kTaps] = { 0.0f, 0.55f, -0.55f, 0.85f, -0.85f };
	const float	  oy[kTaps] = { 0.0f, 0.85f, -0.85f, -0.45f, 0.45f };
	float visibility = 0.0f;
	for ( int tap = 0; tap < kTaps; ++tap )
	{
		const float rx = ( ca * ox[tap] - sa * oy[tap] ) * spread;
		const float ry = ( sa * ox[tap] + ca * oy[tap] ) * spread;
		const float3 sdir = nrm3( add3( to_light, add3( mul3( axis_x, rx ), mul3( axis_y, ry ) ) ) );
		const float align = fmaxf( dot3( sdir, to_light ), 0.25f );
		visibility += shadow_transmit_one(
			scenes, scene_count, origin, sdir, fmaxf( max_t / align, 1.5e-3f ), texture_data,
			texture_info, material_params, faces, texcoords, vertex_offsets, face_offsets,
			instances_per_scene, func_table );
	}
	return visibility / static_cast<float>( kTaps );
}

__device__ inline float3 sample_cosine( float3 n, uint32_t& rng )
{
	const float u1	= rand01( rng );
	const float u2	= rand01( rng );
	const float r	= sqrtf( u1 );
	const float phi = 6.2831853f * u2;
	const float x	= r * cosf( phi );
	const float y	= r * sinf( phi );
	const float z	= sqrtf( fmaxf( 0.0f, 1.0f - u1 ) );
	const float3 helper =
		fabsf( n.z ) < 0.9f ? float3{ 0.0f, 0.0f, 1.0f } : float3{ 1.0f, 0.0f, 0.0f };
	const float3 t = nrm3( cross3( helper, n ) );
	const float3 b = cross3( n, t );
	return nrm3( add3( add3( mul3( t, x ), mul3( b, y ) ), mul3( n, z ) ) );
}

// glTF metallic-roughness BSDF: Lambert base weighted by (1 - F)(1 - metallic)
// plus GGX specular with height-uncorrelated Smith masking. alpha = roughness^2.
struct Bsdf
{
	float3 diffuse;
	float3 f0;
	float  alpha;
};

__device__ inline Bsdf make_bsdf( float3 albedo, float roughness, float metallic, float specular )
{
	Bsdf b;
	b.diffuse = mul3( albedo, 1.0f - metallic );
	const float dielectric = 0.08f * fminf( 1.0f, fmaxf( 0.0f, specular ) );
	b.f0				   = mix3( { dielectric, dielectric, dielectric }, albedo, metallic );
	b.alpha	  = fmaxf( roughness * roughness, 1.0e-3f );
	return b;
}

__device__ inline float luminance( float3 c ) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }

__device__ inline float3 fresnel_schlick( float3 f0, float cos_theta )
{
	const float m = powf( 1.0f - fminf( 1.0f, fmaxf( 0.0f, cos_theta ) ), 5.0f );
	return add3( f0, mul3( sub3( { 1.0f, 1.0f, 1.0f }, f0 ), m ) );
}

__device__ inline float smith_g1_ggx( float ndx, float a2 )
{
	return 2.0f * ndx / fmaxf( ndx + sqrtf( a2 + ( 1.0f - a2 ) * ndx * ndx ), 1.0e-7f );
}

__device__ inline float smith_visibility_correlated_ggx( float ndv, float ndl, float a2 )
{
	const float lambda_v = ndl * sqrtf( a2 + ( 1.0f - a2 ) * ndv * ndv );
	const float lambda_l = ndv * sqrtf( a2 + ( 1.0f - a2 ) * ndl * ndl );
	return 0.5f / fmaxf( lambda_v + lambda_l, 1.0e-7f );
}

// Probability of picking the specular lobe, from the view-dependent energy of
// each lobe so metals sample mostly GGX and rough dielectrics mostly Lambert.
__device__ inline float specular_prob( const Bsdf& b, float ndv )
{
	const float3 f	= fresnel_schlick( b.f0, ndv );
	const float	 ws = luminance( f );
	const float	 wd = luminance( mul3( b.diffuse, sub3( { 1.0f, 1.0f, 1.0f }, f ) ) );
	return ws / fmaxf( ws + wd, 1.0e-6f );
}

// Returns f(wo, wi) * cos(theta_i). wo points away from the surface.
__device__ inline float3 bsdf_eval( const Bsdf& b, float3 n, float3 wo, float3 wi )
{
	const float ndl = dot3( n, wi );
	// SAPIEN keeps interpolated normals at silhouettes even when they face
	// slightly away from the camera. Clamp N.V instead of discarding the
	// whole BSDF; otherwise rough black gripper faces become exactly black.
	const float ndv = fmaxf( 1.0e-6f, dot3( n, wo ) );
	if ( ndl <= 0.0f ) return { 0.0f, 0.0f, 0.0f };
	const float3 h	 = nrm3( add3( wo, wi ) );
	const float	 ndh = fmaxf( 0.0f, dot3( n, h ) );
	const float	 vdh = fmaxf( 0.0f, dot3( wo, h ) );
	const float	 a2	 = b.alpha * b.alpha;
	const float3 F	 = fresnel_schlick( b.f0, vdh );
	const float	 D	 = ggx_d( ndh, a2 );
	const float	 V	 = smith_visibility_correlated_ggx( ndv, ndl, a2 );
	const float3 spec = mul3( F, D * V );
	const float3 diff = mul3( mul3( b.diffuse, sub3( { 1.0f, 1.0f, 1.0f }, F ) ), 1.0f / 3.14159265f );
	return mul3( add3( diff, spec ), ndl );
}

// Mixture pdf of the lobe-selection sampler below (solid angle measure).
__device__ inline float bsdf_pdf( const Bsdf& b, float3 n, float3 wo, float3 wi )
{
	const float ndl = dot3( n, wi );
	const float ndv = dot3( n, wo );
	if ( ndl <= 0.0f || ndv <= 0.0f ) return 0.0f;
	const float3 h	   = nrm3( add3( wo, wi ) );
	const float	 a2	   = b.alpha * b.alpha;
	const float	 pdf_s = smith_g1_ggx( ndv, a2 ) * ggx_d( fmaxf( 0.0f, dot3( n, h ) ), a2 ) / ( 4.0f * ndv );
	const float	 pdf_d = ndl / 3.14159265f;
	const float	 ps	   = specular_prob( b, ndv );
	return ps * pdf_s + ( 1.0f - ps ) * pdf_d;
}

// Heitz 2018 visible-normal sampling of GGX, then reflect wo about the normal.
__device__ inline float3 sample_ggx_vndf( float3 n, float3 wo, float alpha, uint32_t& rng )
{
	const float3 helper =
		fabsf( n.z ) < 0.9f ? float3{ 0.0f, 0.0f, 1.0f } : float3{ 1.0f, 0.0f, 0.0f };
	const float3 t	= nrm3( cross3( helper, n ) );
	const float3 bt = cross3( n, t );
	const float3 vl{ dot3( wo, t ), dot3( wo, bt ), dot3( wo, n ) };
	const float3 vh = nrm3( { alpha * vl.x, alpha * vl.y, vl.z } );
	const float	 lensq = vh.x * vh.x + vh.y * vh.y;
	const float3 t1 =
		lensq > 0.0f ? mul3( float3{ -vh.y, vh.x, 0.0f }, 1.0f / sqrtf( lensq ) ) : float3{ 1.0f, 0.0f, 0.0f };
	const float3 t2	 = cross3( vh, t1 );
	const float	 u1	 = rand01( rng );
	const float	 u2	 = rand01( rng );
	const float	 r	 = sqrtf( u1 );
	const float	 phi = 6.2831853f * u2;
	const float	 p1	 = r * cosf( phi );
	float		 p2	 = r * sinf( phi );
	const float	 s	 = 0.5f * ( 1.0f + vh.z );
	p2				 = ( 1.0f - s ) * sqrtf( fmaxf( 0.0f, 1.0f - p1 * p1 ) ) + s * p2;
	const float3 nh	 = add3(
		 add3( mul3( t1, p1 ), mul3( t2, p2 ) ), mul3( vh, sqrtf( fmaxf( 0.0f, 1.0f - p1 * p1 - p2 * p2 ) ) ) );
	const float3 hl = nrm3( { alpha * nh.x, alpha * nh.y, fmaxf( 0.0f, nh.z ) } );
	const float3 h	= add3( add3( mul3( t, hl.x ), mul3( bt, hl.y ) ), mul3( n, hl.z ) );
	return sub3( mul3( h, 2.0f * dot3( wo, h ) ), wo );
}

// Karis' analytic fit of the split-sum environment BRDF: the fraction of a
// uniform ambient that the specular lobe reflects toward wo.
__device__ inline float3 ambient_response( const Bsdf& b, float ndv )
{
	const float roughness = sqrtf( b.alpha );
	const float c0[4]	  = { -1.0f, -0.0275f, -0.572f, 0.022f };
	const float c1[4]	  = { 1.0f, 0.0425f, 1.04f, -0.04f };
	const float r[4]	  = { roughness * c0[0] + c1[0], roughness * c0[1] + c1[1], roughness * c0[2] + c1[2],
			  roughness * c0[3] + c1[3] };
	const float a004	  = fminf( r[0] * r[0], powf( 2.0f, -9.28f * ndv ) ) * r[0] + r[1];
	const float scale	  = a004 * -1.04f + r[2];
	const float bias	  = a004 * 1.04f + r[3];
	const float3 spec	  = add3( mul3( b.f0, scale ), { bias, bias, bias } );
	const float3 kd		  = sub3( { 1.0f, 1.0f, 1.0f }, spec );
	return add3( mul3( b.diffuse, kd ), spec );
}

// The bridge launches 8x8 (one wave64) workgroups. Declaring that size sizes
// promoted allocas for 64 lanes instead of 1024 (60 KB of LDS otherwise). The
// 16 KB LDS stack caps residency at 2 waves/SIMD, so the allocator keeps the
// whole path state in VGPRs (205, no VGPR spills; scratch 1248 -> 124 B/lane).
extern "C" __global__ __attribute__( ( amdgpu_flat_work_group_size( 64, 64 ) ) ) void HiprtTraceKernel(
	const hiprtScene* scenes,
	int				  scene_count,
	float*			  image,
	int				  width,
	int				  height,
	CameraSet		  cameras,
	const float3*	  light_vec,
	const float3*	  light_color,
	const int*		  light_kind,
	int				  light_count,
	float			  ambient,
	float			  diffuse,
	const float3*	  albedo,
	const int*		  faces,
	const float3*	  verts,
	const float3*	  normals,
	const long long*  vertex_offsets,
	const long long*  face_offsets,
	const float2*	  texcoords,
	const unsigned char* texture_data,
	const long long*	 texture_info,
	const float3*		 texture_factors,
	const float*		 material_params,
	int					 instances_per_scene,
	float3				 background,
	int					 enable_shadow,
	float				 shadow_spread,
	int					 path_samples,
	int					 path_depth,
	int					 linear_output,
	float*				 albedo_image,
	float*				 normal_image,
	hiprtFuncTable		 func_table,
	const uint32_t*		 sched,
	int					 unit_count,
	uint32_t*			 tile_cost,
	const float*		 camera_ext,
	const uint32_t*		 camera_world,
	int					 camera_ext_count )
{
	// Tile remap: block b of a 1-D grid runs unit sched[2 + b] (camera 31..28,
	// ty 27..18, tx 17..8); sched == nullptr keeps the classic 3-D grid.
	uint32_t code = ( blockIdx.z << 28 ) | ( blockIdx.y << 18 ) | ( blockIdx.x << 8 ) | 8u;
	if ( sched != nullptr ) code = __builtin_amdgcn_readfirstlane( sched[2u + blockIdx.x] );
	const int x = static_cast<int>( ( ( code >> 8 ) & 1023u ) * blockDim.x + threadIdx.x );
	const int y = static_cast<int>( ( ( code >> 18 ) & 1023u ) * blockDim.y + threadIdx.y );
	// camera_ext (classic grid only): the cameras are rows of a device buffer instead of the
	// by-value CameraSet, so one launch can cover every camera of every world of a batched
	// simulation (blockIdx.z, not the 4 camera bits of the tile code). Each row is kCameraExtFloats
	// floats: the 13 of a CameraSet row, then the far limit of the primary rays (0: default).
	// camera_world[camera] is the instance mask the camera's rays match (see trace_scene).
	const bool	   ext_cameras	= camera_ext != nullptr;
	const int	   camera		= ext_cameras ? static_cast<int>( blockIdx.z ) : static_cast<int>( code >> 28 );
	const int	   camera_count = ext_cameras ? camera_ext_count : cameras.count;
	// Row band [r0, r1) of the tile (a heavy tile can be split over several blocks).
	if ( threadIdx.y < ( ( code >> 4 ) & 15u ) || threadIdx.y >= ( code & 15u ) ) return;
	const uint64_t sched_t0 = tile_cost ? __builtin_amdgcn_s_memrealtime() : 0ull;
	if ( x >= width || y >= height || camera >= camera_count ) return;
	const uint32_t world_mask = ( ext_cameras && camera_world != nullptr ) ? camera_world[camera] : 0u;
	const int index = y * width + x;
	// Cameras are stacked (camera, height, width, 3); the RNG seed stays per-camera
	// so a camera renders the same image alone or in a batch.
	const long long plane = static_cast<long long>( camera ) * width * height * 3;
	image += plane;
	if ( albedo_image ) albedo_image += plane;
	if ( normal_image ) normal_image += plane;
	const float* cam = ext_cameras ? camera_ext + static_cast<long long>( camera ) * kCameraExtFloats
								   : cameras.data + camera * kCameraFloats;
	const float3 eye		   = { cam[0], cam[1], cam[2] };
	const float3 rightv		   = { cam[3], cam[4], cam[5] };
	const float3 upv		   = { cam[6], cam[7], cam[8] };
	const float3 forward	   = { cam[9], cam[10], cam[11] };
	const float	 tan_half_fovy = cam[12];

	if ( path_samples > 1 )
	{
		// Path tracing: next-event direct light plus cosine-sampled indirect.
		// Seed ignores the frame index so the noise pattern does not flicker.
		uint32_t rng = static_cast<uint32_t>( index ) * 9781u + 0x9e3779b9u;
		float3	 accum{ 0.0f, 0.0f, 0.0f };
		float3	 aux_albedo{ 0.0f, 0.0f, 0.0f };
		float3	 aux_normal{ 0.0f, 0.0f, 0.0f };
		int		 aux_hits = 0;
		const float aspect = static_cast<float>( width ) / static_cast<float>( height );
		const int	depth  = path_depth < 1 ? 1 : path_depth;
		// One flattened loop over (sample, bounce): a lane whose path ends
		// starts its own next sample right away instead of idling until the
		// longest path of the wave finishes. Each lane still runs its samples
		// and bounces in the original order, so its RNG stream and results are
		// unchanged; only the interleaving across lanes differs.
		int		 sample = 0;
		int		 bounce = 0;
		bool	 start	= true;
		hiprtRay ray;
		float3	 dir{ 0.0f, 0.0f, 0.0f };
		float3	 throughput{ 1.0f, 1.0f, 1.0f };
		while ( true )
		{
			if ( start )
			{
			if ( sample >= path_samples ) break;
			const float jx = rand01( rng ) - 0.5f;
			const float jy = rand01( rng ) - 0.5f;
			const float ndc_x =
				( 2.0f * ( static_cast<float>( x ) + 0.5f + jx ) / static_cast<float>( width ) ) - 1.0f;
			const float ndc_y =
				1.0f - ( 2.0f * ( static_cast<float>( y ) + 0.5f + jy ) / static_cast<float>( height ) );
			dir = nrm3( {
				rightv.x * ( ndc_x * tan_half_fovy * aspect ) + upv.x * ( ndc_y * tan_half_fovy ) + forward.x,
				rightv.y * ( ndc_x * tan_half_fovy * aspect ) + upv.y * ( ndc_y * tan_half_fovy ) + forward.y,
				rightv.z * ( ndc_x * tan_half_fovy * aspect ) + upv.z * ( ndc_y * tan_half_fovy ) + forward.z } );
			ray.origin	  = eye;
			ray.direction = dir;
			ray.minT	  = 0.0f;
			ray.maxT	  = 1.0e5f;
			throughput	  = { 1.0f, 1.0f, 1.0f };
			bounce		  = 0;
			start		  = false;
			}
			bool end_path = false;
			do
			{
				hiprtHit hit;
				int		 hit_scene = -1;
				if ( !closest_hit( scenes, scene_count, ray, hit, hit_scene, func_table ) )
				{
					if ( bounce == 0 )
					{
						accum.x += background.x;
						accum.y += background.y;
						accum.z += background.z;
					}
					else
					{
						// SAPIEN returns the scene ambient when a ray misses.
						// The path throughput carries that fill back to the hit.
						accum.x += throughput.x * ambient;
						accum.y += throughput.y * ambient;
						accum.z += throughput.z * ambient;
					}
					end_path = true;
					break;
				}
				const uint32_t geom =
					static_cast<uint32_t>( hit_scene * instances_per_scene ) + hit.instanceID;
				hiprtScene		 scene	= scenes[hit_scene];
				const long long	 face	= face_offsets[geom] + hit.primID;
				const long long	 vertex = vertex_offsets[geom];
				const int		 i0		= faces[face * 3];
				const int		 i1		= faces[face * 3 + 1];
				const int		 i2		= faces[face * 3 + 2];
				const float		 bw		= 1.0f - hit.uv.x - hit.uv.y;
				const float2	 uv{
					   bw * texcoords[vertex + i0].x + hit.uv.x * texcoords[vertex + i1].x +
						   hit.uv.y * texcoords[vertex + i2].x,
					   bw * texcoords[vertex + i0].y + hit.uv.x * texcoords[vertex + i1].y +
						   hit.uv.y * texcoords[vertex + i2].y };
				float3 n = add3(
					add3( mul3( normals[vertex + i0], bw ), mul3( normals[vertex + i1], hit.uv.x ) ),
					mul3( normals[vertex + i2], hit.uv.y ) );
				n		   = nrm3( hiprtVectorObjectToWorld( n, scene, hit.instanceID ) );
				float3 ng  = nrm3( hiprtVectorObjectToWorld(
					 cross3(
						 sub3( verts[vertex + i1], verts[vertex + i0] ),
						 sub3( verts[vertex + i2], verts[vertex + i0] ) ),
					 scene,
					 hit.instanceID ) );
				const bool geometric_backface = dot3( ng, dir ) > 0.0f;
				if ( geometric_backface ) ng	= mul3( ng, -1.0f );
				// SAPIEN keeps a shading normal that faces away from the
				// winding. Replacing it with the geometric normal made the
				// gripper a lit black plastic; the reversed normal sends the
				// next sample into the shell, and back-face culling lets that
				// sample see the table behind it.
				if ( dot3( n, n ) < 1.0e-8f ) n = ng;
				const bool winding_reversed = dot3( n, ng ) < 0.0f;
				const bool view_reversed	 = dot3( n, dir ) > 0.0f;
				const bool reversed_normal	 = winding_reversed || view_reversed;
				// hit.t is along the current ray. After a back-face skip the
				// origin is no longer the camera, so bounce 0 cannot use eye.
				const float3 hit_p{ ray.origin.x + dir.x * hit.t, ray.origin.y + dir.y * hit.t,
									ray.origin.z + dir.z * hit.t };
				float3 a = sample_slot( texture_data, texture_info, geom, kSlotAlbedo, uv, albedo[geom] );
				a		 = mul3( a, texture_factors[geom] );
				const float roughness_v = material_value( material_params, geom, 0 );
				const float metallic_v	= material_value( material_params, geom, 1 );
				const float opacity_v	= material_value( material_params, geom, 2 );
				const float emission_v	= material_value( material_params, geom, 3 );
				const float specular_v	= material_value( material_params, geom, 4 );
				float		roughness	=
					sample_slot( texture_data, texture_info, geom, kSlotRoughness, uv, { roughness_v, roughness_v, roughness_v } )
						.x;
				float metallic =
					sample_slot( texture_data, texture_info, geom, kSlotMetallic, uv, { metallic_v, metallic_v, metallic_v } )
						.x;
				roughness = fminf( 1.0f, fmaxf( 0.04f, roughness ) );
				metallic  = fminf( 1.0f, fmaxf( 0.0f, metallic ) );
				float opacity =
					sample_slot(
						texture_data, texture_info, geom, kSlotOpacity, uv,
						{ opacity_v, opacity_v, opacity_v } )
						.x;
				opacity = fminf( 1.0f, fmaxf( 0.0f, opacity ) );
				// Opaque back faces are rejected in closest_hit via
				// SapienOpaqueBackfaceFilter (SAPIEN camera.rahit).
				(void)geometric_backface;
				n = apply_normal_map(
					n, texture_data, texture_info, geom, uv, verts[vertex + i0], verts[vertex + i1],
					verts[vertex + i2], texcoords[vertex + i0], texcoords[vertex + i1],
					texcoords[vertex + i2], scene, hit.instanceID );
				if ( linear_output && bounce == 0 )
				{
					aux_albedo = add3( aux_albedo, a );
					aux_normal = add3( aux_normal, n );
					aux_hits += 1;
				}
				const Bsdf	 bsdf = make_bsdf( a, roughness, metallic, specular_v );
				const float3 wo	  = mul3( dir, -1.0f );
				const float	 ndv  = fmaxf( 1.0e-4f, dot3( n, wo ) );
				// Direct light only. Ambient arrives when a later ray misses,
				// so a shadow ray can still darken the surface.
				float3 lit{ 0.0f, 0.0f, 0.0f };
				for ( int light_idx = 0; light_idx < light_count; ++light_idx )
				{
					const float3 vec	  = light_vec[light_idx];
					const bool	 is_point = light_kind[light_idx] != 0;
					float3		 to_light = vec;
					float		 distance = 1.0e5f;
					float		 atten	  = 1.0f;
					if ( is_point )
					{
						to_light = sub3( vec, hit_p );
						distance = sqrtf( fmaxf( 1.0e-12f, dot3( to_light, to_light ) ) );
						to_light = mul3( to_light, 1.0f / distance );
						atten	 = 1.0f / fmaxf( distance * distance, 1.0e-4f );
					}
					const float3 f_cos = bsdf_eval( bsdf, n, wo, to_light );
					if ( f_cos.x <= 0.0f && f_cos.y <= 0.0f && f_cos.z <= 0.0f ) continue;
					float vis = 1.0f;
					if ( enable_shadow )
					{
						constexpr float bias = 1.5e-3f;
						vis					 = shadow_visibility(
							 scenes, scene_count, add3( hit_p, mul3( n, bias ) ), to_light,
							 is_point ? fmaxf( distance - bias, bias ) : 1.0e5f, shadow_spread, rng,
							 texture_data, texture_info, material_params, faces, texcoords,
							 vertex_offsets, face_offsets, instances_per_scene, func_table );
					}
					// f_cos already has the Lambert 1/pi. SAPIEN multiplies that by
					// emission/d^2 and does not cancel the pi; cancelling it
					// pushed the table past the tonemap and hid the shadow.
					const float3 light = mul3( light_color[light_idx], diffuse * atten * vis );
					lit = add3( lit, mul3( f_cos, light ) );
				}
				lit		 = add3( lit, mul3( a, emission_v ) );
				accum.x += throughput.x * opacity * lit.x;
				accum.y += throughput.y * opacity * lit.y;
				accum.z += throughput.z * opacity * lit.z;
				if ( opacity < 0.98f )
				{
					ray.origin = add3( hit_p, mul3( dir, 2.0e-3f ) );
					ray.minT   = 0.0f;
					throughput = mul3( throughput, 1.0f - opacity );
					break; // next bounce
				}
				if ( bounce + 1 >= depth )
				{
#if HIPRT_AMBIENT_CLOSE
					const float3 fill = mul3( ambient_response( bsdf, ndv ), ambient * opacity );
					accum.x += throughput.x * fill.x;
					accum.y += throughput.y * fill.y;
					accum.z += throughput.z * fill.z;
#endif
					end_path = true;
					break;
				}
				float3 next;
				if ( reversed_normal )
				{
					next = sample_cosine( n, rng );
					if ( winding_reversed )
					{
						// The normal really points into the shell. Follow its
						// Lambert lobe; SapienOpaqueBackfaceFilter culls the
						// opaque exit back face the way SAPIEN does.
						throughput = mul3( throughput, bsdf.diffuse );
					}
					else
					{
						// A smoothed silhouette normal can face away from the
						// view while remaining above the geometric surface.
						const float pdf = fmaxf( 1.0e-6f, dot3( n, next ) * ( 1.0f / 3.14159265f ) );
						throughput = mul3(
							throughput, mul3( bsdf_eval( bsdf, n, wo, next ), 1.0f / pdf ) );
					}
				}
				else
				{
					next = rand01( rng ) < specular_prob( bsdf, ndv )
							   ? sample_ggx_vndf( n, wo, bsdf.alpha, rng )
							   : sample_cosine( n, rng );
					if ( dot3( next, ng ) <= 0.0f )
					{
						end_path = true;
						break;
					}
					const float pdf = bsdf_pdf( bsdf, n, wo, next );
					if ( pdf <= 1.0e-6f )
					{
						end_path = true;
						break;
					}
					throughput = mul3( throughput, mul3( bsdf_eval( bsdf, n, wo, next ), 1.0f / pdf ) );
				}
				if ( bounce >= 2 )
				{
					const float survive = fminf( 0.95f, fmaxf( throughput.x, fmaxf( throughput.y, throughput.z ) ) );
					if ( rand01( rng ) > survive )
					{
						end_path = true;
						break;
					}
					throughput = mul3( throughput, 1.0f / fmaxf( survive, 1.0e-3f ) );
				}
				ray.origin	 = view_reversed ? add3( hit_p, mul3( next, 1.5e-3f ) )
											 : add3( hit_p, mul3( n, 1.5e-3f ) );
				ray.direction = next;
				ray.minT	  = 0.0f;
				dir			  = next;
			} while ( false );
			++bounce;
			if ( end_path || bounce >= depth )
			{
				++sample;
				start = true;
			}
		}
		const float inv_samples = 1.0f / static_cast<float>( path_samples );
		if ( linear_output )
		{
			// Leave the beauty in linear HDR for OIDN. Tonemap happens after denoise.
			image[index * 3 + 0] = fmaxf( 0.0f, accum.x * inv_samples );
			image[index * 3 + 1] = fmaxf( 0.0f, accum.y * inv_samples );
			image[index * 3 + 2] = fmaxf( 0.0f, accum.z * inv_samples );
			if ( albedo_image != nullptr && normal_image != nullptr )
			{
				const float inv_hits = aux_hits > 0 ? 1.0f / static_cast<float>( aux_hits ) : 0.0f;
				float3		aa		 = mul3( aux_albedo, inv_hits );
				float3		nn		 = mul3( aux_normal, inv_hits );
				const float nlen	 = sqrtf( fmaxf( 0.0f, dot3( nn, nn ) ) );
				nn					 = nlen > 1.0e-6f ? mul3( nn, 1.0f / nlen ) : float3{ 0.0f, 0.0f, 0.0f };
				albedo_image[index * 3 + 0] = aa.x;
				albedo_image[index * 3 + 1] = aa.y;
				albedo_image[index * 3 + 2] = aa.z;
				normal_image[index * 3 + 0] = nn.x;
				normal_image[index * 3 + 1] = nn.y;
				normal_image[index * 3 + 2] = nn.z;
			}
		}
		else
		{
			image[index * 3 + 0] =
				fminf( 1.0f, linear_to_display( accum.x * inv_samples ) );
			image[index * 3 + 1] =
				fminf( 1.0f, linear_to_display( accum.y * inv_samples ) );
			image[index * 3 + 2] =
				fminf( 1.0f, linear_to_display( accum.z * inv_samples ) );
		}
		if ( tile_cost )
		{
			// Wave time of this unit; the first active lane adds it to the tile's cost.
			const uint32_t ticks = static_cast<uint32_t>( __builtin_amdgcn_s_memrealtime() - sched_t0 );
			const uint32_t tile =
				( static_cast<uint32_t>( camera ) * ( ( height + 7u ) >> 3 ) + ( ( code >> 18 ) & 1023u ) ) *
					( ( width + 7u ) >> 3 ) +
				( ( code >> 8 ) & 1023u );
			if ( __builtin_amdgcn_mbcnt_hi( ~0u, __builtin_amdgcn_mbcnt_lo( ~0u, 0u ) ) ==
				 static_cast<uint32_t>( __builtin_ctzll( __builtin_amdgcn_read_exec() ) ) )
				atomicAdd( tile_cost + tile, ticks );
		}
		return;
	}

	const float ndc_x  = ( 2.0f * ( x + 0.5f ) / static_cast<float>( width ) ) - 1.0f;
	const float ndc_y  = 1.0f - ( 2.0f * ( y + 0.5f ) / static_cast<float>( height ) );
	const float aspect = static_cast<float>( width ) / static_cast<float>( height );
	float3		dir{
		 rightv.x * ( ndc_x * tan_half_fovy * aspect ) + upv.x * ( ndc_y * tan_half_fovy ) + forward.x,
		 rightv.y * ( ndc_x * tan_half_fovy * aspect ) + upv.y * ( ndc_y * tan_half_fovy ) + forward.y,
		 rightv.z * ( ndc_x * tan_half_fovy * aspect ) + upv.z * ( ndc_y * tan_half_fovy ) + forward.z };
	dir = nrm3( dir );

	hiprtRay ray;
	ray.origin	  = eye;
	ray.direction = dir;
	ray.minT	  = 0.0f;
#if HIPRT_LOOK_NEWTON
	// RenderConfig.max_distance: farther hits are misses. The host may pass it at run time in
	// shadow_spread, which the Newton look has no other use for; 0 keeps the compiled-in default.
	ray.maxT = shadow_spread > 0.0f ? shadow_spread : HIPRT_NEWTON_MAX_DISTANCE;
	if ( ext_cameras && cam[13] > 0.0f ) ray.maxT = cam[13];  // per camera
#else
	ray.maxT	  = 1.0e5f;
#endif

	float3 color{ 0.0f, 0.0f, 0.0f };
	float  throughput = 1.0f;
	bool   hit_any	  = false;
	for ( int bounce = 0; bounce < 3 && throughput > 0.02f; ++bounce )
	{
		hiprtHit hit;
		int		 hit_scene = -1;
#if HIPRT_LOOK_NEWTON && !HIPRT_NEWTON_CULL
		// enable_backface_culling = False: warp_raytrace keeps the closest hit of either side.
		const hiprtFuncTable primary_filter = nullptr;
#else
		const hiprtFuncTable primary_filter = func_table;
#endif
		if ( !closest_hit( scenes, scene_count, ray, hit, hit_scene, primary_filter, world_mask ) )
		{
			if ( !hit_any ) color = background;
			else
			{
				color.x += throughput * background.x;
				color.y += throughput * background.y;
				color.z += throughput * background.z;
			}
			break;
		}
		const uint32_t geom =
			static_cast<uint32_t>( hit_scene * instances_per_scene ) + hit.instanceID;
		hiprtScene scene = scenes[hit_scene];
		const long long face   = face_offsets[geom] + hit.primID;
		const long long vertex = vertex_offsets[geom];
		const int		i0	   = faces[face * 3];
		const int		i1	   = faces[face * 3 + 1];
		const int		i2	   = faces[face * 3 + 2];
		const float		bw	   = 1.0f - hit.uv.x - hit.uv.y;
		const float2	uv{
			   bw * texcoords[vertex + i0].x + hit.uv.x * texcoords[vertex + i1].x +
				   hit.uv.y * texcoords[vertex + i2].x,
			   bw * texcoords[vertex + i0].y + hit.uv.x * texcoords[vertex + i1].y +
				   hit.uv.y * texcoords[vertex + i2].y };

		float3 n = add3(
			add3( mul3( normals[vertex + i0], bw ), mul3( normals[vertex + i1], hit.uv.x ) ),
			mul3( normals[vertex + i2], hit.uv.y ) );
		n = hiprtVectorObjectToWorld( n, scene, hit.instanceID );
		float3 ng = hiprtVectorObjectToWorld(
			cross3(
				sub3( verts[vertex + i1], verts[vertex + i0] ),
				sub3( verts[vertex + i2], verts[vertex + i0] ) ),
			scene,
			hit.instanceID );
		ng = nrm3( ng );
		const float3 ng_face			= ng;  // as wound: wp.mesh_query_ray's face normal
		const bool	 geometric_backface = dot3( ng, dir ) > 0.0f;
		if ( geometric_backface ) ng = mul3( ng, -1.0f );
		if ( dot3( n, n ) < 1.0e-10f ) n = ng;
		n = nrm3( n );
		// Orient by the true face side; a smoothed normal can face away from
		// the camera at grazing angles even though the surface does not.
		if ( dot3( n, ng ) < 0.0f ) n = mul3( n, -1.0f );

		n = apply_normal_map(
			n, texture_data, texture_info, geom, uv, verts[vertex + i0], verts[vertex + i1],
			verts[vertex + i2], texcoords[vertex + i0], texcoords[vertex + i1],
			texcoords[vertex + i2], scene, hit.instanceID );
		if ( dot3( n, ng ) < 0.0f ) n = mul3( n, -1.0f );

		const float3 p{ ray.origin.x + dir.x * hit.t, ray.origin.y + dir.y * hit.t,
						ray.origin.z + dir.z * hit.t };
		float3		 a = albedo[geom];
#if HIPRT_LOOK_NEWTON
		// material_params channel 1 is the UV source of the Newton look: 0 the mesh's UVs,
		// 1 warp_raytrace's cubic projection for a textured mesh without UVs
		// (textures.sample_texture_cubic_projection_local): the two local axes across the
		// dominant axis of the local normal, then flip_v.
		float2 uv_newton = uv;
		if ( material_value( material_params, geom, 1 ) > 0.5f )
		{
			const float3 pl = add3(
				add3( mul3( verts[vertex + i0], bw ), mul3( verts[vertex + i1], hit.uv.x ) ),
				mul3( verts[vertex + i2], hit.uv.y ) );
			float3 nl = add3(
				add3( mul3( normals[vertex + i0], bw ), mul3( normals[vertex + i1], hit.uv.x ) ),
				mul3( normals[vertex + i2], hit.uv.y ) );
			if ( dot3( nl, nl ) < 1.0e-10f )
				nl = cross3(
					sub3( verts[vertex + i1], verts[vertex + i0] ), sub3( verts[vertex + i2], verts[vertex + i0] ) );
			const float ax = fabsf( nl.x ), ay = fabsf( nl.y ), az = fabsf( nl.z );
			if ( ax >= ay && ax >= az ) uv_newton = { pl.y, 1.0f - pl.z };
			else if ( ay >= az ) uv_newton = { pl.x, 1.0f - pl.z };
			else uv_newton = { pl.x, 1.0f - pl.y };
		}
		// render.py: albedo = shape_color, times the texture when the shape has one. The host keeps
		// texture_factors at 1 so a shape color changed at run time (albedo[]) reaches textured
		// shapes too.
		const bool textured = texture_info[( static_cast<long long>( geom ) * kSlotCount + kSlotAlbedo ) * 3] >= 0;
		if ( textured )
		{
			const long long tex_base = ( static_cast<long long>( geom ) * kSlotCount + kSlotAlbedo ) * 3;
			float3			tex		 = sample_texture_newton(
				 texture_data, texture_info[tex_base], static_cast<int>( texture_info[tex_base + 1] ),
				 static_cast<int>( texture_info[tex_base + 2] ), uv_newton );
#if HIPRT_NEWTON_SRGB
			tex = { srgb_to_linear( tex.x ), srgb_to_linear( tex.y ), srgb_to_linear( tex.z ) };
#endif
			a = mul3( a, tex );
		}
#else
		a			   = sample_slot( texture_data, texture_info, geom, kSlotAlbedo, uv, a );
#endif
		const float3 factor = texture_factors[geom];
		a					= mul3( a, factor );
		const float roughness_v = material_value( material_params, geom, 0 );
		const float metallic_v	= material_value( material_params, geom, 1 );
		const float opacity_v	= material_value( material_params, geom, 2 );
		const float emission_v	= material_value( material_params, geom, 3 );
		const float specular_v	= material_value( material_params, geom, 4 );
		const float roughness =
			sample_slot( texture_data, texture_info, geom, kSlotRoughness, uv, { roughness_v, roughness_v, roughness_v } ).x;
		const float metallic =
			sample_slot( texture_data, texture_info, geom, kSlotMetallic, uv, { metallic_v, metallic_v, metallic_v } ).x;
		float opacity =
			sample_slot( texture_data, texture_info, geom, kSlotOpacity, uv, { opacity_v, opacity_v, opacity_v } ).x;
		opacity = fminf( 1.0f, fmaxf( 0.0f, opacity ) );
		(void)geometric_backface;
		hit_any = true;

#if HIPRT_LOOK_NEWTON
		// Newton shades with the interpolated vertex normal as stored (it does not turn it
		// toward the camera); the face normal only replaces a missing one.
		float3 n_newton = add3(
			add3( mul3( normals[vertex + i0], bw ), mul3( normals[vertex + i1], hit.uv.x ) ),
			mul3( normals[vertex + i2], hit.uv.y ) );
		// A curved primitive is tessellated here but analytic in warp_raytrace. material_params
		// channel 0 holds its newton.GeoType and channels 3, 4 its shape parameters, so the
		// normal is evaluated from the local hit point with raycast.py's formulas instead of
		// being interpolated across the facet.
		const int prim_kind = static_cast<int>( material_value( material_params, geom, 0 ) + 0.5f );
		if ( prim_kind >= 3 )
		{
			const float3 pl = add3(
				add3( mul3( verts[vertex + i0], bw ), mul3( verts[vertex + i1], hit.uv.x ) ),
				mul3( verts[vertex + i2], hit.uv.y ) );
			const float pa = material_value( material_params, geom, 3 );
			const float pb = material_value( material_params, geom, 4 );
			if ( prim_kind == 3 ) n_newton = pl;  // sphere
			else if ( prim_kind == 4 )			  // capsule: pa = half height
				n_newton = { pl.x, pl.y, pl.z - fminf( pa, fmaxf( -pa, pl.z ) ) };
			else if ( prim_kind == 5 )  // ellipsoid: pa, pb = (rz / rx)^2, (rz / ry)^2
				n_newton = { pl.x * pa, pl.y * pb, pl.z };
			else if ( prim_kind == 6 )  // cylinder: the facet's stored normal tells cap from side
			{
				if ( fabsf( n_newton.z ) > 0.5f ) n_newton = { 0.0f, 0.0f, n_newton.z > 0.0f ? 1.0f : -1.0f };
				else n_newton = { pl.x, pl.y, 0.0f };
			}
			else if ( prim_kind == 9 )  // cone: pa = radius / (2 * half height)
			{
				const float radial = sqrtf( pl.x * pl.x + pl.y * pl.y );
				if ( n_newton.z < -0.5f ) n_newton = { 0.0f, 0.0f, -1.0f };
				else if ( radial <= 1.0e-6f ) n_newton = { 0.0f, 0.0f, 1.0f };
				else n_newton = { pl.x, pl.y, pa * radial };
			}
		}
		// Without culling the face normal stays as wound (it can face away from the camera).
		n_newton = dot3( n_newton, n_newton ) < 1.0e-10f
					   ? ( HIPRT_NEWTON_CULL ? ng : ng_face )
					   : nrm3( hiprtVectorObjectToWorld( n_newton, scene, hit.instanceID ) );
		float3 lit = shade_newton(
			a, n_newton, p, light_vec, light_color, light_kind, light_count, ambient, diffuse, enable_shadow,
			scenes, scene_count, func_table, world_mask );
		(void)roughness;
		(void)metallic;
		(void)specular_v;
#else
		float3 lit = shade_pbr(
			a,
			roughness,
			metallic,
			specular_v,
			n,
			dir,
			p,
			light_vec,
			light_color,
			light_kind,
			light_count,
			ambient,
			diffuse,
			enable_shadow,
			scenes,
			scene_count,
			texture_data,
			texture_info,
			material_params,
			faces,
			texcoords,
			vertex_offsets,
			face_offsets,
			instances_per_scene,
			func_table );
#endif
#if !HIPRT_LOOK_NEWTON
		lit		 = add3( lit, mul3( a, emission_v ) );
#else
		(void)emission_v;  // channels 3 and 4 carry primitive parameters in the Newton look
#endif
#if HIPRT_LOOK_NEWTON && HIPRT_NEWTON_SRGB
		// newton 1.6: linear_to_srgb_wp before pack_rgba_to_uint32.
		color.x += throughput * opacity * linear_to_srgb( lit.x );
		color.y += throughput * opacity * linear_to_srgb( lit.y );
		color.z += throughput * opacity * linear_to_srgb( lit.z );
#elif HIPRT_LOOK_NEWTON
		// newton <= 1.2 writes linear values straight to 8 bits (no display transform).
		color.x += throughput * opacity * lit.x;
		color.y += throughput * opacity * lit.y;
		color.z += throughput * opacity * lit.z;
#else
		color.x += throughput * opacity * linear_to_display( lit.x );
		color.y += throughput * opacity * linear_to_display( lit.y );
		color.z += throughput * opacity * linear_to_display( lit.z );
#endif
		throughput *= 1.0f - opacity;
		if ( opacity >= 0.98f || throughput <= 0.02f ) break;
		ray.origin = add3( p, mul3( dir, 2.0e-3f ) );
		ray.minT   = 0.0f;
	}

	image[index * 3 + 0] = fminf( 1.0f, fmaxf( 0.0f, color.x ) );
	image[index * 3 + 1] = fminf( 1.0f, fmaxf( 0.0f, color.y ) );
	image[index * 3 + 2] = fminf( 1.0f, fmaxf( 0.0f, color.z ) );
}
