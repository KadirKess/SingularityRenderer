#pragma once
#include <cuda_runtime.h>
#include <math.h>

#include "cuda/cuda_noise.cuh"
#include "cuda/cuda_types.cuh"
#include "cuda/cuda_vec3.cuh"
#include "cuda/cuda_worley.cuh"

__device__ __forceinline__ float cuda_scale_height(float r,
												   const CDiskConfig& cfg)
{
	return cfg.h0 * powf(r / cfg.r_inner, cfg.flare);
}

__device__ __forceinline__ bool cuda_disk_contains(const CVec3& pos,
												   const CDiskConfig& cfg)
{
	float r = sqrtf(pos.x * pos.x + pos.y * pos.y);
	// Extend outer boundary by 10% to allow wispy material past the nominal
	// edge.
	if (r < cfg.r_inner || r > cfg.r_outer * 1.10f)
		return false;
	float h = cuda_scale_height(r, cfg);
	return fabsf(pos.z) < 3.5f * h; // extended envelope for cloud wisps
}

__device__ __forceinline__ float
cuda_disk_temperature(float r, float phi, float t, const CDiskConfig& cfg)
{
	constexpr float T_max = 7000.f;
	float base = T_max * powf(r / cfg.r_inner, -0.75f);
	if (cfg.no_noise)
		return base;
	// noise_space_coords equivalent
	float nx = r * cosf(phi);
	float ny = r * sinf(phi);
	float ang = cfg.t_speed * t;
	float ca = cosf(ang), sa = sinf(ang);
	float ux = ca * nx - sa * ny;
	float uy = sa * nx + ca * ny;
	float n = cuda_fbm_normalized(cfg.temp_noise_r_freq * ux,
								  cfg.temp_noise_phi_freq * uy, 6, 2.f, 0.5f);
	return base * (1.f + cfg.temp_noise_amplitude * (2.f * n - 1.f));
}

// Linear remap: rescales v from [in_lo, in_hi] to [out_lo, out_hi].
// Matches the Schneider cloud-erosion remap in disk.cpp.
__device__ __forceinline__ float cuda_remap(float v, float in_lo, float in_hi,
											float out_lo, float out_hi)
{
	float denom = in_hi - in_lo;
	if (fabsf(denom) < 1e-7f)
		return out_lo;
	return out_lo + (v - in_lo) * (out_hi - out_lo) / denom;
}

// Fake 3D Perlin fbm: average three orthogonal 2D slices (matches perlin_fbm3).
__device__ __forceinline__ float cuda_perlin_fbm3(float x, float y, float z)
{
	float a = cuda_fbm_normalized(x, y, 5, 2.f, 0.5f);
	float b =
		cuda_fbm_normalized(y + 19.7f, z + x * 0.3f + 31.3f, 5, 2.f, 0.5f);
	float c =
		cuda_fbm_normalized(x + 47.1f, z + y * 0.3f + 11.9f, 5, 2.f, 0.5f);
	return (a + b + c) / 3.f;
}

// Ridged multifractal (two slices per octave for cheap z-variation).
__device__ __forceinline__ float cuda_ridged_fbm3(float x, float y, float z,
												  int octaves)
{
	float sum = 0.f, amp = 0.5f, freq = 1.f, norm = 0.f;
	for (int i = 0; i < octaves; ++i)
	{
		float p1 = cuda_fbm_normalized(x * freq, y * freq, 1, 2.f, 0.5f);
		float p2 = cuda_fbm_normalized(
			y * freq + 5.1f, z * freq + x * 0.3f + 7.3f, 1, 2.f, 0.5f);
		float p = 0.5f * (p1 + p2);
		float ridge = 1.f - fabsf(2.f * p - 1.f);
		sum += amp * ridge * ridge;
		norm += amp;
		freq *= 2.03f;
		amp *= 0.55f;
	}
	return fmaxf(0.f, fminf(sum / norm, 1.f));
}

// Noisy fade for the outer disk edge (r from ~70% of r_outer to 110% r_outer).
// Returns a [0,1] multiplier: 1 deep inside, decays to 0 at the extended edge
// with angular gaps and fine wisps so the boundary is subtly frayed.
__device__ __forceinline__ float
cuda_outer_edge_fade(float r, float phi, float t, const CDiskConfig& cfg)
{
	// Fade zone: [r_fade_start, r_outer * 1.10]
	constexpr float FADE_INNER_FRAC = 0.70f;
	constexpr float FADE_OUTER_FRAC = 1.10f;
	float r_start = cfg.r_outer * FADE_INNER_FRAC;
	float r_max = cfg.r_outer * FADE_OUTER_FRAC;

	if (r <= r_start)
		return 1.f;
	if (r > r_max)
		return 0.f;

	// Smooth base fade 1 -> 0 over the zone (smoothstep)
	float ft = (r - r_start) / (r_max - r_start);
	ft = fmaxf(0.f, fminf(ft, 1.f));
	float base = 1.f - ft * ft * (3.f - 2.f * ft);

	// Time-rotated noise-space coords (same rotation as disk_density)
	float nx = r * cosf(phi);
	float ny = r * sinf(phi);
	float ang = cfg.t_speed * t;
	float ca = cosf(ang), sa = sinf(ang);
	float ux = (ca * nx - sa * ny) * cfg.noise_r_freq * 0.28f;
	float uy = (sa * nx + ca * ny) * cfg.noise_r_freq * 0.28f;

	// Low-frequency angular structure: creates 3-5 gentle gaps around the rim
	float n_gap = cuda_fbm_normalized(ux, uy, 4, 2.f, 0.5f);
	float gap_factor = cuda_remap(n_gap, 0.32f, 0.68f, 0.f, 1.f);
	gap_factor = fmaxf(0.f, fminf(gap_factor, 1.f));

	// Fine-scale wisps that poke through the sparse zones
	float n_wisp =
		cuda_fbm_normalized(ux * 1.8f + 9.4f, uy * 1.8f + 2.6f, 3, 2.f, 0.5f);
	float wisp_factor = fmaxf(0.f, n_wisp - 0.52f) * (1.f / 0.48f);
	wisp_factor = fminf(wisp_factor, 1.f);

	float edge_factor = fmaxf(gap_factor, wisp_factor * 0.45f);
	return base * edge_factor;
}

// Full Perlin-Worley Schneider cloud density -- matches disk.cpp
// disk_density().
__device__ __forceinline__ float
cuda_disk_density(float r, float phi, float z, float t, const CDiskConfig& cfg)
{
	// Radial power-law base (exponent -1.5, matches updated disk.cpp)
	float base_r = powf(r / cfg.r_inner, -1.5f);

	if (cfg.no_noise)
	{
		float smooth = base_r * cuda_outer_edge_fade(r, phi, t, cfg);
		return fmaxf(0.f, fminf(smooth, 1.f));
	}

	// Time-rotated noise-space coordinates
	float nx = r * cosf(phi);
	float ny = r * sinf(phi);
	float ang = cfg.t_speed * t;
	float ca = cosf(ang), sa = sinf(ang);
	float ux = ca * nx - sa * ny;
	float uy = sa * nx + ca * ny;

	float fr = cfg.noise_r_freq;
	// Single isotropic spatial scale (matches CPU disk_density).
	float f_low = 0.85f * fr;
	float f_med = 1.7f * fr;
	float f_high = 3.8f * fr;

	float wx =
		cuda_fbm_normalized(0.4f * f_low * ux, 0.4f * f_low * uy, 3, 2.f, 0.5f);
	float wy = cuda_fbm_normalized(0.4f * f_low * ux + 17.3f,
								   0.4f * f_low * uy + 4.7f, 3, 2.f, 0.5f);
	constexpr float WARP = 0.6f;
	float px = ux + WARP * (2.f * wx - 1.f);
	float py = uy + WARP * (2.f * wy - 1.f);
	constexpr float Z_STRETCH = 8.f;
	float pz = z * Z_STRETCH;

	// Perlin-Worley base shape
	float w_base = cuda_worley_fbm3(f_low * px, f_low * py, f_low * pz, 3);
	float p_base = cuda_perlin_fbm3(f_low * px, f_low * py, f_low * pz);
	float pw_base = cuda_remap(p_base, 1.f - w_base, 1.f, 0.f, 1.f);
	pw_base = fmaxf(0.f, fminf(pw_base, 1.f));

	// Schneider erosion
	float detail = cuda_worley_fbm3(f_high * px, f_high * py, f_high * pz, 2);
	float cloud = cuda_remap(pw_base, detail * 0.32f, 1.f, 0.f, 1.f);
	cloud = fmaxf(0.f, fminf(cloud, 1.f));

	// Sharpen + filaments
	float cloud_sharp = powf(cloud, 0.6f);
	float ridge = cuda_ridged_fbm3(f_med * px, f_med * py, f_med * pz, 4);
	float filament = 1.f + 0.85f * ridge * ridge;

	float amp = fmaxf(0.f, fminf(cfg.noise_amplitude, 1.f));
	float turb = (0.45f + amp * 3.f * cloud_sharp) * filament;

	float outer_fade = cuda_outer_edge_fade(r, phi, t, cfg);
	return fmaxf(0.f, fminf(base_r * turb * outer_fade, 1.f));
}

__device__ __forceinline__ CVec3 cuda_temperature_to_color(float T)
{
	float t = fmaxf(0.f, fminf((T - 1000.f) / 9000.f, 1.f));
	float r = fmaxf(0.f, fminf(t * 3.f, 1.f));
	float g = fmaxf(0.f, fminf(t * t * 2.5f, 1.f));
	float b = fmaxf(0.f, fminf((t - 0.4f) * 2.f, 1.f));
	return { r, g, b };
}

__device__ __forceinline__ CDiskSample cuda_sample_disk(const CVec3& pos,
														const CDiskConfig& cfg,
														float GM, float t)
{
	float r = sqrtf(pos.x * pos.x + pos.y * pos.y);
	float phi = atan2f(pos.y, pos.x);
	float v_mag = sqrtf(GM / r);
	CVec3 velocity(-v_mag * sinf(phi), v_mag * cosf(phi), 0.f);
	float density = cuda_disk_density(r, phi, pos.z, t, cfg);
	float temperature = cuda_disk_temperature(r, phi, t, cfg);
	return CDiskSample{ pos, velocity, density, temperature };
}

__device__ __forceinline__ float cuda_doppler_factor(const CDiskSample& sample,
													 const CVec3& ray_dir)
{
	float vlen2 = sample.velocity.dot(sample.velocity);
	vlen2 = fminf(vlen2, 0.999f);
	float gamma = rsqrtf(1.f - vlen2);
	CVec3 n = ray_dir.normalized() * (-1.f);
	float v_dot_n = sample.velocity.dot(n);
	float g = 1.f / (gamma * (1.f - v_dot_n));
	return fmaxf(0.1f, fminf(g, 5.f));
}

__device__ __forceinline__ float cuda_vertical_weight(float z, float r,
													  const CDiskConfig& cfg)
{
	float h = cuda_scale_height(r, cfg);
	return expf(-(z * z) / (2.f * h * h));
}
