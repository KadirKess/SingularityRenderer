#pragma once
#include <cstdint>
#include <string>

// Forward declarations (avoid pulling CUDA headers into CPU translation units)
struct KerrMetric;
struct DiskConfig;
struct PhotonRingParams;
class Camera;
class Skybox;

// Host-side CUDA renderer. Manages device memory and kernel launches.
// Usage:
//   CudaRenderer r;
//   r.init(width, height, skybox);
//   r.render_frame(output_rgb, width, height, metric, disk, GM, camera, t,
//                  adaptive, scattering);
//   r.shutdown();
class CudaRenderer
{
public:
	CudaRenderer() = default;
	~CudaRenderer()
	{
		shutdown();
	}

	// Allocate device buffers and upload skybox. Call once before rendering.
	void init(int width, int height, const Skybox& skybox);

	// Render one frame. output_rgb must have width*height*3 floats (host).
	// aa_subdivisions <= 1 disables the AA pass.
	void render_frame(float* output_rgb, int width, int height,
					  const KerrMetric& metric, const DiskConfig& disk,
					  double GM, const Camera& camera, double t, bool adaptive,
					  bool multiple_scattering, const PhotonRingParams& ring,
					  int max_steps = 5000, double dl = 0.1,
					  bool aa_enabled = false, float aa_threshold = 0.08f,
					  int aa_subdivisions = 2, bool no_curvature = false,
					  bool no_disk = false, bool no_doppler = false);

	// Free all device resources.
	void shutdown();

	// Returns device name string (e.g. "NVIDIA GeForce RTX 5090")
	static std::string device_name();

private:
	void* d_pixels_ = nullptr; // float3 framebuffer on device
	void* d_skybox_ = nullptr; // float skybox RGBA on device
	void* d_rng_ = nullptr; // curandState array on device
	void* d_aa_mask_ = nullptr; // uint8_t edge mask for AA on device
	int skybox_w_ = 0;
	int skybox_h_ = 0;
	int fb_width_ = 0;
	int fb_height_ = 0;
};
