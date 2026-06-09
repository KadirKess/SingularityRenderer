// Host-side CUDA renderer: device memory management, kernel dispatch.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <stdexcept>
#include <string>

#include "camera/camera.hpp"
#include "core/marcher.hpp"
#include "cuda/cuda_renderer.hpp"
#include "geometry/disk.hpp"
#include "physics/kerr_metric.hpp"
#include "utils/skybox.hpp"

// Forward declarations of the C-linkage launch functions in render_kernel.cu
// and postprocess_kernel.cu
extern "C"
{
	void cuda_launch_init_rng(curandState* d_states, int n,
							  unsigned long long seed, cudaStream_t stream);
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
		bool no_disk, bool no_doppler, bool no_noise, cudaStream_t stream);
	void cuda_launch_aa_mask(const float* d_hdr, uint8_t* d_mask, int width,
							 int height, float threshold, cudaStream_t stream);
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
		cudaStream_t stream);
}

#define CUDA_CHECK(call)                                                       \
	do                                                                         \
	{                                                                          \
		cudaError_t err = (call);                                              \
		if (err != cudaSuccess)                                                \
		{                                                                      \
			char buf[256];                                                     \
			std::snprintf(buf, sizeof(buf), "CUDA error at %s:%d: %s",         \
						  __FILE__, __LINE__, cudaGetErrorString(err));        \
			throw std::runtime_error(buf);                                     \
		}                                                                      \
	} while (0)

std::string CudaRenderer::device_name()
{
	int dev = 0;
	cudaGetDevice(&dev);
	cudaDeviceProp prop{};
	cudaGetDeviceProperties(&prop, dev);
	return prop.name;
}

void CudaRenderer::init(int width, int height, const Skybox& skybox)
{
	shutdown();
	fb_width_ = width;
	fb_height_ = height;

	// Framebuffer: RGB float32
	CUDA_CHECK(
		cudaMalloc(&d_pixels_, (size_t)width * height * 3 * sizeof(float)));

	// Skybox pixels (RGBA float32)
	skybox_w_ = skybox.get_width();
	skybox_h_ = skybox.get_height();
	if (skybox_w_ > 0 && skybox_h_ > 0)
	{
		size_t sky_bytes = (size_t)skybox_w_ * skybox_h_ * 4 * sizeof(float);
		CUDA_CHECK(cudaMalloc(&d_skybox_, sky_bytes));
		CUDA_CHECK(cudaMemcpy(d_skybox_, skybox.get_pixels().data(), sky_bytes,
							  cudaMemcpyHostToDevice));
	}

	// AA edge mask: one byte per pixel
	CUDA_CHECK(
		cudaMalloc(&d_aa_mask_, (size_t)width * height * sizeof(uint8_t)));

	// cuRAND states: one per pixel
	int n = width * height;
	CUDA_CHECK(cudaMalloc(&d_rng_, (size_t)n * sizeof(curandState)));

	// Initialise RNG states (seed = 42, deterministic for reproducibility)
	cuda_launch_init_rng(static_cast<curandState*>(d_rng_), n, 42ULL, nullptr);
	CUDA_CHECK(cudaDeviceSynchronize());

	printf("[CUDA] Using GPU: %s\n", device_name().c_str());
	printf("[CUDA] Framebuffer %.1f MB, skybox %.1f MB, RNG %.1f MB\n",
		   (double)(width * height * 3 * 4) / 1e6,
		   d_skybox_ ? (double)(skybox_w_ * skybox_h_ * 4 * 4) / 1e6 : 0.0,
		   (double)(n * sizeof(curandState)) / 1e6);
}

void CudaRenderer::render_frame(
	float* output_rgb, int width, int height, const KerrMetric& metric,
	const DiskConfig& disk, double GM, const Camera& camera, double t,
	bool adaptive, bool multiple_scattering, const PhotonRingParams& ring,
	int max_steps, double dl, bool aa_enabled, float aa_threshold,
	int aa_subdivisions, bool no_curvature, bool no_disk, bool no_doppler)
{
	if (!d_pixels_ || !d_rng_)
		throw std::runtime_error("CudaRenderer::init() not called");
	if (width != fb_width_ || height != fb_height_)
		throw std::runtime_error("CudaRenderer: width/height mismatch");

	// Build camera vectors
	Vec3 pos = camera.get_position();
	Vec3 fwd = camera.get_forward();
	Vec3 up = camera.get_up();
	float fov = static_cast<float>(camera.get_fov());
	float aspect = static_cast<float>(width) / static_cast<float>(height);

	float cam_pos[3] = { (float)pos.x, (float)pos.y, (float)pos.z };
	float cam_fwd[3] = { (float)fwd.x, (float)fwd.y, (float)fwd.z };
	float cam_up[3] = { (float)up.x, (float)up.y, (float)up.z };

	cuda_launch_render(
		static_cast<float*>(d_pixels_), width, height, cam_pos, cam_fwd, cam_up,
		fov, aspect,
		/* metric */ (float)metric.r_s, (float)metric.r_max, (float)metric.a,
		/* disk   */ (float)disk.r_inner, (float)disk.r_outer,
		(float)disk.thickness, (float)disk.h0, (float)disk.flare,
		(float)disk.noise_amplitude, (float)disk.noise_r_freq,
		(float)disk.t_speed, (float)disk.temp_noise_amplitude,
		(float)disk.temp_noise_r_freq, (float)disk.temp_noise_phi_freq,
		/* physics */ (float)GM,
		/* skybox  */
		d_skybox_ ? static_cast<const float*>(d_skybox_) : nullptr, skybox_w_,
		skybox_h_,
		/* rng */ static_cast<curandState*>(d_rng_), max_steps, (float)dl,
		(float)t, adaptive, multiple_scattering,
		/* photon_sphere_substeps */ true,
		/* photon ring */ ring.enabled, (float)ring.base_boost,
		(float)ring.falloff, ring.max_orders,
		/* demo flags */ no_curvature, no_disk, no_doppler, disk.no_noise,
		/* stream */ nullptr);

	CUDA_CHECK(cudaDeviceSynchronize());

	// AA pass: detect edges, supersample flagged pixels with NxN sub-rays.
	if (aa_enabled && aa_subdivisions > 1)
	{
		cuda_launch_aa_mask(static_cast<const float*>(d_pixels_),
							static_cast<uint8_t*>(d_aa_mask_), width, height,
							aa_threshold, nullptr);
		cuda_launch_aa_supersample(
			static_cast<float*>(d_pixels_),
			static_cast<const uint8_t*>(d_aa_mask_), width, height, cam_pos,
			cam_fwd, cam_up, fov, aspect, (float)metric.r_s,
			(float)metric.r_max, (float)metric.a, (float)disk.r_inner,
			(float)disk.r_outer, (float)disk.thickness, (float)disk.h0,
			(float)disk.flare, (float)disk.noise_amplitude,
			(float)disk.noise_r_freq, (float)disk.t_speed,
			(float)disk.temp_noise_amplitude, (float)disk.temp_noise_r_freq,
			(float)disk.temp_noise_phi_freq, (float)GM,
			d_skybox_ ? static_cast<const float*>(d_skybox_) : nullptr,
			skybox_w_, skybox_h_, static_cast<curandState*>(d_rng_), max_steps,
			(float)dl, (float)t, adaptive, multiple_scattering, true,
			aa_subdivisions, ring.enabled, (float)ring.base_boost,
			(float)ring.falloff, ring.max_orders, no_curvature, no_disk,
			no_doppler, disk.no_noise, nullptr);
		CUDA_CHECK(cudaDeviceSynchronize());
	}

	// Copy result to host
	CUDA_CHECK(cudaMemcpy(output_rgb, d_pixels_,
						  (size_t)width * height * 3 * sizeof(float),
						  cudaMemcpyDeviceToHost));
}

void CudaRenderer::shutdown()
{
	if (d_pixels_)
	{
		cudaFree(d_pixels_);
		d_pixels_ = nullptr;
	}
	if (d_skybox_)
	{
		cudaFree(d_skybox_);
		d_skybox_ = nullptr;
	}
	if (d_rng_)
	{
		cudaFree(d_rng_);
		d_rng_ = nullptr;
	}
	if (d_aa_mask_)
	{
		cudaFree(d_aa_mask_);
		d_aa_mask_ = nullptr;
	}
	fb_width_ = fb_height_ = 0;
}
