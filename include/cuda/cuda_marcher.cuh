#pragma once
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <math.h>

#include "cuda/cuda_disk.cuh"
#include "cuda/cuda_rk4.cuh"
#include "cuda/cuda_types.cuh"
#include "cuda/cuda_vec3.cuh"

static constexpr float CUDA_EMISSION_SCALE = 0.5f;
static constexpr float CUDA_HG_G = 0.5f;
static constexpr float CUDA_SCATTER_STEP_SCALE = 2.f;
static constexpr int CUDA_PHOTON_FIXED_SUBSTEPS = 8;
static constexpr int CUDA_SCATTER_SAMPLES = 2;
static constexpr uint8_t CUDA_MARCH_STATUS_ESCAPED = 2;

// Photon-ring boost (mirrors CPU apply_photon_ring_boost).
// orders = floor(total_phi / 2pi) clamped to [0, params.max_orders].
// gain   = 1 + sum of base_boost * exp(-falloff * k) for k in [0, orders).
__device__ __forceinline__ CVec3 cuda_apply_photon_ring_boost(
	const CMarchResult& result, const CPhotonRingParams& params)
{
	if (!params.enabled)
		return result.color;
	if ((result.status & CUDA_MARCH_STATUS_ESCAPED) == 0)
		return result.color;

	int orders = (int)floorf(result.total_phi / (2.f * CUDA_PI));
	if (orders < 0)
		orders = 0;
	if (orders > params.max_orders)
		orders = params.max_orders;

	float gain = 1.f;
	for (int k = 0; k < orders; ++k)
		gain += params.base_boost * expf(-params.falloff * (float)k);

	return result.color * gain;
}

// Henyey-Greenstein phase function
__device__ __forceinline__ float cuda_henyey_greenstein(float cos_theta,
														float g)
{
	constexpr float INV4PI = 1.f / (4.f * CUDA_PI);
	float g2 = g * g;
	float denom = 1.f + g2 - 2.f * g * cos_theta;
	return INV4PI * (1.f - g2) / (denom * sqrtf(denom));
}

// Sample skybox using equirectangular mapping (matches CPU Skybox::sample)
__device__ __forceinline__ CVec3 cuda_skybox_sample(const CVec3& dir,
													const CSkyboxGPU& sky)
{
	if (sky.pixels == nullptr || sky.width == 0)
		return { 0.f, 0.f, 0.f };

	CVec3 d = dir.normalized();
	float phi = atan2f(d.x, d.z);
	float theta = acosf(fmaxf(-1.f, fminf(d.y, 1.f)));
	float u = (phi + CUDA_PI) / (2.f * CUDA_PI);
	float v = theta / CUDA_PI;

	// Wrap u, clamp v
	u = u - floorf(u);
	v = fmaxf(0.f, fminf(v, 1.f));

	float fx = u * (sky.width - 1);
	float fy = v * (sky.height - 1);
	int x0 = (int)fx, y0 = (int)fy;
	int x1 = min(x0 + 1, sky.width - 1);
	int y1 = min(y0 + 1, sky.height - 1);
	float tx = fx - x0, ty = fy - y0;

	auto px = [&](int x, int y) -> CVec3 {
		int idx = (y * sky.width + x) * 4;
		return { sky.pixels[idx], sky.pixels[idx + 1], sky.pixels[idx + 2] };
	};

	CVec3 c00 = px(x0, y0), c10 = px(x1, y0);
	CVec3 c01 = px(x0, y1), c11 = px(x1, y1);
	CVec3 top = c00 * (1.f - tx) + c10 * tx;
	CVec3 bot = c01 * (1.f - tx) + c11 * tx;
	return top * (1.f - ty) + bot * ty;
}

__device__ __forceinline__ bool
cuda_should_substep_photon_sphere(const CRay& current, float step_dl,
								  const CKerrMetric& metric,
								  bool photon_sphere_substeps)
{
	if (!photon_sphere_substeps)
		return false;
	float r_curr = current.origin.length();
	float r_trigger = CUDA_PHOTON_SPHERE_TRIGGER * metric.r_s;
	if (r_curr < r_trigger)
		return true;
	CRay probe = cuda_rk4_step(current, step_dl, metric);
	return probe.origin.length() < r_trigger;
}

__device__ CMarchResult cuda_march_detailed(
	const CRay& ray, int max_steps, float dl, const CKerrMetric& metric,
	const CDiskConfig& disk, float GM, const CSkyboxGPU& skybox,
	curandState* rng_state, bool adaptive, bool multiple_scattering, float t,
	bool photon_sphere_substeps, bool no_curvature = false,
	bool no_disk = false, bool no_doppler = false)
{
	CRay current = ray;
	float current_dl = dl;
	CVec3 L(0.f, 0.f, 0.f);
	float transmittance = 1.f;
	float total_phi = 0.f;
	float prev_phi = atan2f(current.origin.y, current.origin.x);
	uint8_t status = 0;

	auto accumulate_phi = [&]() {
		float phi = atan2f(current.origin.y, current.origin.x);
		float dphi = atan2f(sinf(phi - prev_phi), cosf(phi - prev_phi));
		total_phi += fabsf(dphi);
		prev_phi = phi;
	};

	// Flat-space (no-curvature) demo path: straight ray, optional disk
	// emission, no capture. Mirrors CPU marcher.hpp branch.
	if (no_curvature)
	{
		for (int i = 0; i < max_steps; ++i)
		{
			float r_now = current.origin.length();
			if (r_now > metric.r_max)
			{
				status |= 2;
				CVec3 sky = cuda_skybox_sample(current.direction, skybox);
				return CMarchResult{ L + sky * transmittance, 0.f, i, status,
									 current.direction };
			}

			current.origin = current.origin + current.direction * dl;

			if (!no_disk && cuda_disk_contains(current.origin, disk))
			{
				CDiskSample sample =
					cuda_sample_disk(current.origin, disk, GM, t);
				float r = sqrtf(current.origin.x * current.origin.x
								+ current.origin.y * current.origin.y);
				float vw = cuda_vertical_weight(current.origin.z, r, disk);
				float g = no_doppler
					? 1.f
					: cuda_doppler_factor(sample, current.direction);
				CVec3 emission_color =
					cuda_temperature_to_color(sample.temperature * g);
				float g4 = no_doppler ? 1.f : (g * g * g * g);
				float eff_density = sample.density * vw;
				L += emission_color
					* (eff_density * CUDA_EMISSION_SCALE * g4 * transmittance
					   * dl);
				transmittance *= expf(-eff_density * dl);
				status |= 4;
			}
		}
		CVec3 sky = cuda_skybox_sample(current.direction, skybox);
		return CMarchResult{ L + sky * transmittance, 0.f, max_steps, status,
							 current.direction };
	}

	for (int i = 0; i < max_steps; ++i)
	{
		if (cuda_is_captured(current, metric))
		{
			status |= 1;
			return CMarchResult{ L, total_phi, i, status, current.direction };
		}
		// Predictive capture inside the photon-sphere shell (mirrors CPU):
		// once a ray is inside 1.5*r_s and moving inward, declare captured
		// so it can't leak skybox stars through the silhouette.
		{
			float r_now = current.origin.length();
			if (r_now < 1.5f * metric.r_s
				&& current.origin.dot(current.direction) < 0.f)
			{
				status |= 1;
				return CMarchResult{ L, total_phi, i, status,
									 current.direction };
			}
		}
		if (cuda_is_escaped(current, metric))
		{
			status |= 2;
			CVec3 sky = cuda_skybox_sample(current.direction, skybox);
			return CMarchResult{ L + sky * transmittance, total_phi, i, status,
								 current.direction };
		}

		float step_size = dl;
		if (adaptive)
		{
			float r_curr = sqrtf(current.origin.x * current.origin.x
								 + current.origin.y * current.origin.y);
			float h_curr = cuda_scale_height(r_curr, disk);
			float dist_to_plane =
				fmaxf(fabsf(current.origin.z) - 3.5f * h_curr, 0.f);
			step_size = fminf(current_dl, fmaxf(dist_to_plane, dl));

			if (cuda_should_substep_photon_sphere(current, step_size, metric,
												  photon_sphere_substeps))
			{
				float sub_dl = step_size / (float)CUDA_PHOTON_FIXED_SUBSTEPS;
				for (int sub = 0; sub < CUDA_PHOTON_FIXED_SUBSTEPS; ++sub)
				{
					CRay next_ray;
					float next_dl;
					cuda_rk4_adaptive_step(current, sub_dl, metric, 1e-4f,
										   1e-3f, 2.f, photon_sphere_substeps,
										   next_ray, next_dl);
					current_dl = next_dl;
					current = next_ray;
					accumulate_phi();
				}
			}
			else
			{
				CRay next_ray;
				float next_dl;
				cuda_rk4_adaptive_step(current, step_size, metric, 1e-4f, 1e-3f,
									   2.f, photon_sphere_substeps, next_ray,
									   next_dl);
				current_dl = next_dl;
				current = next_ray;
				accumulate_phi();
			}
		}
		else
		{
			if (cuda_should_substep_photon_sphere(current, dl, metric,
												  photon_sphere_substeps))
			{
				float sub_dl = dl / (float)CUDA_PHOTON_FIXED_SUBSTEPS;
				for (int sub = 0; sub < CUDA_PHOTON_FIXED_SUBSTEPS; ++sub)
				{
					current = cuda_rk4_step(current, sub_dl, metric);
					accumulate_phi();
				}
			}
			else
			{
				current = cuda_rk4_step(current, dl, metric);
				accumulate_phi();
			}
		}

		if (!no_disk && cuda_disk_contains(current.origin, disk))
		{
			CDiskSample sample = cuda_sample_disk(current.origin, disk, GM, t);
			float r = sqrtf(current.origin.x * current.origin.x
							+ current.origin.y * current.origin.y);
			float vw = cuda_vertical_weight(current.origin.z, r, disk);
			float g = no_doppler
				? 1.f
				: cuda_doppler_factor(sample, current.direction);
			CVec3 emission_color =
				cuda_temperature_to_color(sample.temperature * g);
			float g4 = no_doppler ? 1.f : (g * g * g * g);
			float eff_density = sample.density * vw;
			L += emission_color
				* (eff_density * CUDA_EMISSION_SCALE * g4 * transmittance
				   * step_size);
			transmittance *= expf(-eff_density * step_size);
			status |= 4;

			if (multiple_scattering)
			{
				CVec3 accum(0.f, 0.f, 0.f);
				for (int s = 0; s < CUDA_SCATTER_SAMPLES; ++s)
				{
					float rx = curand_uniform(rng_state) * 2.f - 1.f;
					float ry = curand_uniform(rng_state) * 2.f - 1.f;
					float rz = curand_uniform(rng_state) * 2.f - 1.f;
					CVec3 rand_dir(rx, ry, rz);
					float rlen = rand_dir.length();
					if (rlen < 1e-7f)
						continue;
					rand_dir = rand_dir / rlen;
					float cos_theta =
						rand_dir.dot(current.direction.normalized());
					cos_theta = fmaxf(-1.f, fminf(cos_theta, 1.f));
					CVec3 sec_pos = current.origin
						+ rand_dir * (step_size * CUDA_SCATTER_STEP_SCALE);
					CDiskSample sec = cuda_sample_disk(sec_pos, disk, GM, t);
					float phase = cuda_henyey_greenstein(cos_theta, CUDA_HG_G);
					accum += cuda_temperature_to_color(sec.temperature)
						* (sec.density * CUDA_EMISSION_SCALE * phase
						   * transmittance * step_size);
				}
				L += accum;
			}
		}
	}

	// Photon-sphere timeout backstop: if max_steps ran out while the ray is
	// still trapped near the BH, treat as captured rather than letting it
	// escape and paint stars through the silhouette. Mirrors the CPU path.
	if (current.origin.length() < 1.5f * metric.r_s)
	{
		return CMarchResult{ L, total_phi, max_steps, (uint8_t)(status | 1),
							 current.direction };
	}
	CVec3 sky = cuda_skybox_sample(current.direction, skybox);
	return CMarchResult{ L + sky * transmittance, total_phi, max_steps, status,
						 current.direction };
}
