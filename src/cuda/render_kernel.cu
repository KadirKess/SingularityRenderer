// Main CUDA render kernel for SingularityRenderer.
// Targets NVIDIA Blackwell (RTX 5090, sm_100) but compiles for any CUDA GPU.
// Uses float (not double) throughout for ~32-64x throughput vs FP64 on
// consumer GPUs.

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <device_launch_parameters.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#include "cuda/cuda_marcher.cuh"
#include "cuda/cuda_rk4.cuh"
#include "cuda/cuda_types.cuh"
#include "cuda/cuda_vec3.cuh"

// cuRAND state initialisation (one state per pixel, seeded with pixel index)
__global__ void init_rng_kernel(curandState* states, int n,
								unsigned long long seed)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= n)
		return;
	// Each thread gets a unique sequence; same seed, different sequence id.
	curand_init(seed, idx, 0, &states[idx]);
}

// Camera ray generation (mirrors Camera::generate_ray from camera/camera.hpp).
// Float sub-pixel version: fpx/fpy are pixel coordinates (centre of sub-cell).
__device__ __forceinline__ CRay cuda_generate_ray_f(
	float fpx, float fpy, int width, int height, const CVec3& pos,
	const CVec3& forward, const CVec3& up, float fov_deg, float aspect)
{
	float half_tan = tanf(fov_deg * CUDA_DEG2RAD * 0.5f);
	float nx = (2.f * fpx / width - 1.f) * aspect * half_tan;
	float ny = (1.f - 2.f * fpy / height) * half_tan;

	CVec3 right = forward.cross(up).normalized();
	CVec3 up_basis = right.cross(forward).normalized();
	CVec3 dir = (forward + right * nx + up_basis * ny).normalized();

	CRay ray;
	ray.origin = pos;
	ray.direction = dir;
	ray.t = 0.f;
	ray.dt_lambda = 0.f;
	return ray;
}

__device__ __forceinline__ CRay cuda_generate_ray(int px, int py, int width,
												  int height, const CVec3& pos,
												  const CVec3& forward,
												  const CVec3& up,
												  float fov_deg, float aspect)
{
	return cuda_generate_ray_f(px + 0.5f, py + 0.5f, width, height, pos,
							   forward, up, fov_deg, aspect);
}

// Block size 16x16 = 256 threads. With heavy register use from the Kerr
// Christoffel computation (~160 float registers/thread), occupancy is
// ~1-2 blocks/SM; compile with --maxrregcount=96 to trade spills for
// higher occupancy if needed.
__global__ void
render_kernel(float* __restrict__ output, // width*height*3 floats
			  int width, int height, CVec3 cam_pos, CVec3 cam_fwd, CVec3 cam_up,
			  float cam_fov, float cam_aspect, CKerrMetric metric,
			  CDiskConfig disk, float GM, CSkyboxGPU skybox,
			  curandState* rng_states, int max_steps, float dl, float t,
			  bool adaptive, bool multiple_scattering,
			  bool photon_sphere_substeps, CPhotonRingParams ring,
			  bool no_curvature, bool no_disk, bool no_doppler)
{
	int px = blockIdx.x * blockDim.x + threadIdx.x;
	int py = blockIdx.y * blockDim.y + threadIdx.y;
	if (px >= width || py >= height)
		return;

	int idx = py * width + px;
	curandState local_rng = rng_states[idx];

	CRay ray = cuda_generate_ray(px, py, width, height, cam_pos, cam_fwd,
								 cam_up, cam_fov, cam_aspect);

	CMarchResult result = cuda_march_detailed(
		ray, max_steps, dl, metric, disk, GM, skybox, &local_rng, adaptive,
		multiple_scattering, t, photon_sphere_substeps, no_curvature, no_disk,
		no_doppler);

	CVec3 color = cuda_apply_photon_ring_boost(result, ring);

	// Write back updated RNG state
	rng_states[idx] = local_rng;

	// Write RGB result (clamped to avoid NaN propagation into post-process)
	int out = idx * 3;
	output[out + 0] = fmaxf(0.f, color.x);
	output[out + 1] = fmaxf(0.f, color.y);
	output[out + 2] = fmaxf(0.f, color.z);
}

// Host-callable launch functions (declared extern "C" for clean linkage)
extern "C"
{
	void cuda_launch_init_rng(curandState* d_states, int n,
							  unsigned long long seed, cudaStream_t stream)
	{
		int threads = 256;
		int blocks = (n + threads - 1) / threads;
		init_rng_kernel<<<blocks, threads, 0, stream>>>(d_states, n, seed);
	}

	void cuda_launch_render(
		float* d_output, int width, int height, const float* cam_pos_f,
		const float* cam_fwd_f, const float* cam_up_f, float cam_fov,
		float cam_aspect, float rs, float r_max, float a, float r_inner,
		float r_outer, float thickness, float h0, float flare,
		float noise_amplitude, float noise_r_freq, float t_speed,
		float temp_noise_amplitude, float temp_noise_r_freq,
		float temp_noise_phi_freq, float GM, const float* d_skybox_pixels,
		int sky_w, int sky_h, curandState* d_rng, int max_steps, float dl,
		float t, bool adaptive, bool multiple_scattering,
		bool photon_sphere_substeps, bool ring_enabled, float ring_base_boost,
		float ring_falloff, int ring_max_orders, bool no_curvature,
		bool no_disk, bool no_doppler, bool no_noise, cudaStream_t stream)
	{
		CKerrMetric metric{ rs, r_max, a };
		CDiskConfig disk{ r_inner,
						  r_outer,
						  thickness,
						  h0,
						  flare,
						  noise_amplitude,
						  noise_r_freq,
						  t_speed,
						  temp_noise_amplitude,
						  temp_noise_r_freq,
						  temp_noise_phi_freq,
						  no_noise };
		CSkyboxGPU skybox{ d_skybox_pixels, sky_w, sky_h };
		CPhotonRingParams ring{ ring_enabled, ring_base_boost, ring_falloff,
								ring_max_orders };

		CVec3 cam_pos(cam_pos_f[0], cam_pos_f[1], cam_pos_f[2]);
		CVec3 cam_fwd(cam_fwd_f[0], cam_fwd_f[1], cam_fwd_f[2]);
		CVec3 cam_up(cam_up_f[0], cam_up_f[1], cam_up_f[2]);

		dim3 block(16, 16);
		dim3 grid((width + 15) / 16, (height + 15) / 16);

		render_kernel<<<grid, block, 0, stream>>>(
			d_output, width, height, cam_pos, cam_fwd, cam_up, cam_fov,
			cam_aspect, metric, disk, GM, skybox, d_rng, max_steps, dl, t,
			adaptive, multiple_scattering, photon_sphere_substeps, ring,
			no_curvature, no_disk, no_doppler);
	}

	// AA gradient mask -- marks pixels whose 8-neighbour L1 colour diff >
	// threshold
	__global__ void gradient_mask_kernel(const float* __restrict__ hdr,
										 uint8_t* __restrict__ mask, int width,
										 int height, float threshold)
	{
		int px = blockIdx.x * blockDim.x + threadIdx.x;
		int py = blockIdx.y * blockDim.y + threadIdx.y;
		if (px >= width || py >= height)
			return;

		int idx = py * width + px;
		float r0 = hdr[idx * 3], g0 = hdr[idx * 3 + 1], b0 = hdr[idx * 3 + 2];
		float max_diff = 0.f;

		for (int dy = -1; dy <= 1; ++dy)
		{
			for (int dx = -1; dx <= 1; ++dx)
			{
				if (dx == 0 && dy == 0)
					continue;
				int nx = px + dx, ny = py + dy;
				if (nx < 0 || nx >= width || ny < 0 || ny >= height)
					continue;
				int nidx = ny * width + nx;
				float diff = fabsf(r0 - hdr[nidx * 3])
					+ fabsf(g0 - hdr[nidx * 3 + 1])
					+ fabsf(b0 - hdr[nidx * 3 + 2]);
				max_diff = fmaxf(max_diff, diff);
			}
		}
		mask[idx] = (max_diff > threshold) ? 1u : 0u;
	}

	// AA supersampling -- re-renders flagged pixels with subdivisions x
	// subdivisions
	__global__ void aa_supersample_kernel(
		float* __restrict__ output, const uint8_t* __restrict__ mask, int width,
		int height, CVec3 cam_pos, CVec3 cam_fwd, CVec3 cam_up, float cam_fov,
		float cam_aspect, CKerrMetric metric, CDiskConfig disk, float GM,
		CSkyboxGPU skybox, curandState* rng_states, int max_steps, float dl,
		float t, bool adaptive, bool multiple_scattering,
		bool photon_sphere_substeps, int subdivisions, CPhotonRingParams ring,
		bool no_curvature, bool no_disk, bool no_doppler)
	{
		int px = blockIdx.x * blockDim.x + threadIdx.x;
		int py = blockIdx.y * blockDim.y + threadIdx.y;
		if (px >= width || py >= height)
			return;

		int idx = py * width + px;
		if (!mask[idx])
			return;

		curandState local_rng = rng_states[idx];
		CVec3 color_sum(0.f, 0.f, 0.f);
		int n = subdivisions;

		for (int sy = 0; sy < n; ++sy)
		{
			for (int sx = 0; sx < n; ++sx)
			{
				float fpx = px + (sx + 0.5f) / n;
				float fpy = py + (sy + 0.5f) / n;
				CRay ray =
					cuda_generate_ray_f(fpx, fpy, width, height, cam_pos,
										cam_fwd, cam_up, cam_fov, cam_aspect);
				CMarchResult result = cuda_march_detailed(
					ray, max_steps, dl, metric, disk, GM, skybox, &local_rng,
					adaptive, multiple_scattering, t, photon_sphere_substeps,
					no_curvature, no_disk, no_doppler);
				color_sum =
					color_sum + cuda_apply_photon_ring_boost(result, ring);
			}
		}

		rng_states[idx] = local_rng;
		float inv = 1.f / (float)(n * n);
		output[idx * 3 + 0] = fmaxf(0.f, color_sum.x * inv);
		output[idx * 3 + 1] = fmaxf(0.f, color_sum.y * inv);
		output[idx * 3 + 2] = fmaxf(0.f, color_sum.z * inv);
	}

	void cuda_launch_aa_mask(const float* d_hdr, uint8_t* d_mask, int width,
							 int height, float threshold, cudaStream_t stream)
	{
		dim3 block(16, 16);
		dim3 grid((width + 15) / 16, (height + 15) / 16);
		gradient_mask_kernel<<<grid, block, 0, stream>>>(d_hdr, d_mask, width,
														 height, threshold);
	}

	void cuda_launch_aa_supersample(
		float* d_output, const uint8_t* d_mask, int width, int height,
		const float* cam_pos_f, const float* cam_fwd_f, const float* cam_up_f,
		float cam_fov, float cam_aspect, float rs, float r_max, float a,
		float r_inner, float r_outer, float thickness, float h0, float flare,
		float noise_amplitude, float noise_r_freq, float t_speed,
		float temp_noise_amplitude, float temp_noise_r_freq,
		float temp_noise_phi_freq, float GM, const float* d_skybox_pixels,
		int sky_w, int sky_h, curandState* d_rng, int max_steps, float dl,
		float t, bool adaptive, bool multiple_scattering,
		bool photon_sphere_substeps, int subdivisions, bool ring_enabled,
		float ring_base_boost, float ring_falloff, int ring_max_orders,
		bool no_curvature, bool no_disk, bool no_doppler, bool no_noise,
		cudaStream_t stream)
	{
		CKerrMetric metric{ rs, r_max, a };
		CDiskConfig disk{ r_inner,
						  r_outer,
						  thickness,
						  h0,
						  flare,
						  noise_amplitude,
						  noise_r_freq,
						  t_speed,
						  temp_noise_amplitude,
						  temp_noise_r_freq,
						  temp_noise_phi_freq,
						  no_noise };
		CSkyboxGPU skybox{ d_skybox_pixels, sky_w, sky_h };
		CPhotonRingParams ring{ ring_enabled, ring_base_boost, ring_falloff,
								ring_max_orders };

		CVec3 cam_pos(cam_pos_f[0], cam_pos_f[1], cam_pos_f[2]);
		CVec3 cam_fwd(cam_fwd_f[0], cam_fwd_f[1], cam_fwd_f[2]);
		CVec3 cam_up(cam_up_f[0], cam_up_f[1], cam_up_f[2]);

		dim3 block(16, 16);
		dim3 grid((width + 15) / 16, (height + 15) / 16);

		aa_supersample_kernel<<<grid, block, 0, stream>>>(
			d_output, d_mask, width, height, cam_pos, cam_fwd, cam_up, cam_fov,
			cam_aspect, metric, disk, GM, skybox, d_rng, max_steps, dl, t,
			adaptive, multiple_scattering, photon_sphere_substeps, subdivisions,
			ring, no_curvature, no_disk, no_doppler);
	}

} // extern "C"
