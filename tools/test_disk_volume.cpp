// Standalone test for the volumetric/cloudy accretion disk.
// Renders a single still from a near-edge-on camera angle — the orientation
// that best reveals vertical volume and wispy structure.
//
// Build & run via scripts/render_disk_volume_test.sh.

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>

#include "camera/camera.hpp"
#include "core/marcher.hpp"
#include "physics/kerr_metric.hpp"
#include "postprocess/pipeline.hpp"
#include "postprocess/tonemapping.hpp"
#include "utils/image.hpp"
#include "utils/skybox.hpp"

namespace
{
	constexpr int WIDTH = 1280;
	constexpr int HEIGHT = 720;
	constexpr int MAX_STEPS = 5000;
	constexpr double STEP_DL = 0.1;
	constexpr double SHOWCASE_T = 0.0;
	constexpr const char* OUT_DIR = "output/disk_volume_test";
	constexpr const char* SKYBOX_PATH = "assets/skybox/skybox_8K.exr";
} // namespace

int main()
{
	std::filesystem::create_directories(OUT_DIR);

	KerrMetric metric{ 1.0, 50.0, 0.0 };

	// Disk tuned for showcasing volume and cloudy turbulence:
	// - thicker mid-plane (thickness, h0)
	// - gentler flare so the whole disk reads as a substantial torus
	// - high noise amplitudes for strong turbulent contrast
	DiskConfig disk{
		3.0 * metric.r_s, // r_inner
		12.0 * metric.r_s, // r_outer
		0.18, // thickness — flat disk, Gargantua-style
		0.15, // h0 — thin slab (h/r_inner ≈ 0.05)
		0.55, // flare
		0.9, // noise_amplitude
		0.4, // noise_r_freq
		3.0, // noise_phi_freq
		0.1, // t_speed
		0.35, // temp_noise_amplitude
		0.6, // temp_noise_r_freq
		5.0, // temp_noise_phi_freq
	};

	const double GM = 0.5 * metric.r_s;
	const double aspect = static_cast<double>(WIDTH) / HEIGHT;

	Skybox skybox;
	skybox.load(SKYBOX_PATH);

	struct View
	{
		const char* name;
		Vec3 pos;
		double fov;
	};

	const Vec3 target(0.0, 0.0, 0.0);
	const Vec3 world_up(0.0, 0.0, 1.0);

	// Four POVs for the volumetric showcase.
	const View views[] = {
		// Near-edge-on: exposes the disk's vertical profile and 3D wisps.
		{ "edge_on", Vec3(1.0, 19.0, 3.5), 38.0 },
		// Three-quarter elevated: classic Interstellar Gargantua framing,
		// shows top of disk and the lensing arc together.
		{ "three_quarter", Vec3(11.0, -11.0, 9.0), 42.0 },
		// High top-down: the disk read as a flat ring with the BH shadow
		// in the middle — useful to see radial turbulence patterns.
		{ "top_down", Vec3(2.5, 2.5, 17.0), 45.0 },
		// Close approach, low altitude: dramatic plunging perspective
		// where lensing and disk thickness intermingle.
		{ "close_low", Vec3(-7.0, -6.0, 2.0), 55.0 },
	};

	for (const View& v : views)
	{
		Camera camera = Camera::look_at(v.pos, target, world_up, v.fov, aspect);
		Image hdr(WIDTH, HEIGHT);

		auto t_start = std::chrono::high_resolution_clock::now();
		std::printf("Rendering %s (%dx%d)...\n", v.name, WIDTH, HEIGHT);

#ifdef _OPENMP
#	pragma omp parallel for schedule(dynamic, 16)
#endif
		for (int y = 0; y < HEIGHT; ++y)
		{
			for (int x = 0; x < WIDTH; ++x)
			{
				Ray ray = camera.generate_ray(x, y, WIDTH, HEIGHT);
				Vec3 color =
					march(ray, MAX_STEPS, STEP_DL, metric, disk, GM, skybox,
						  /*adaptive=*/false,
						  /*multiple_scattering=*/true, SHOWCASE_T);
				hdr.set_pixel(x, y, color);
			}
		}

		double secs = std::chrono::duration<double>(
						  std::chrono::high_resolution_clock::now() - t_start)
						  .count();
		std::printf("  %s render: %.2fs\n", v.name, secs);

		double max_lum = 0.0;
		for (const auto& px : hdr.pixels)
		{
			max_lum = std::max(max_lum, luminance(px));
		}

		const std::string base =
			std::string(OUT_DIR) + "/disk_volume_" + v.name;
		hdr.save_exr(base + ".exr");

		PostProcessConfig pp;
		pp.bloom_threshold = max_lum * 0.6;
		pp.bloom_strength = 0.3;
		pp.diffraction_threshold = max_lum * 0.85;
		pp.diffraction_spikes = 4;
		Image ldr = postprocess(hdr, pp);
		ldr.save_png(base + ".png");

		std::printf("  Wrote %s.png\n", base.c_str());
	}
	return 0;
}
