#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "camera/camera.hpp"
#include "camera/trajectory.hpp"
#include "core/antialiasing.hpp"
#include "core/marcher.hpp"
#include "physics/kerr_metric.hpp"
#include "postprocess/pipeline.hpp"
#include "postprocess/tonemapping.hpp"
#include "utils/image.hpp"
#include "utils/skybox.hpp"

#ifdef USE_CUDA
#	include "cuda/cuda_renderer.hpp"
#endif

// Render configuration

// Resolution (set at runtime; defaults to 1080p)
static int WIDTH = 1920;
static int HEIGHT = 1080;
#define FPS 24

struct ResPreset
{
	int width;
	int height;
	const char* name;
};
static constexpr ResPreset RES_PRESETS[] = {
	{ 1280, 720, "720p" },
	{ 1920, 1080, "1080p" },
	{ 2560, 1440, "2k" },
	{ 3840, 2160, "4k" },
};
static ResPreset parse_resolution(const char* s)
{
	for (const auto& p : RES_PRESETS)
		if (std::string(s) == p.name)
			return p;
	std::fprintf(stderr, "Unknown resolution '%s', defaulting to 1080p\n", s);
	return RES_PRESETS[1];
}

// Motion blur sub-frames (1 = off, 6 = cinematic 180 deg shutter)
#define N_SUBFRAMES 1
#define SHUTTER_TIME (0.5 / FPS)

// Render quality defaults (now runtime in DemoFlags below)
constexpr double AA_THRESHOLD_DEFAULT = 0.08;
constexpr int AA_SUBDIVISIONS = 2;
constexpr bool ADAPTIVE_STEPS = true;
constexpr int MAX_STEPS = 8000;
constexpr double STEP_SIZE = 0.08;

// Photon ring: per-loop boost on escaped rays with high accumulated winding.
// Multi-order series sums base_boost * exp(-falloff * k) for k = 0 .. orders-1.
constexpr double PHOTON_RING_BASE_BOOST = 0.75;
constexpr double PHOTON_RING_FALLOFF = 1.0;
constexpr int PHOTON_RING_MAX_ORDERS = 6;

#define SAVE_EXR true
#define SAVE_PNG true

// Demo flags toggled from the CLI to enable/disable individual features for
// the progressive-build-up presentation (see the README). Defaults reproduce
// the full-quality production render.
struct DemoFlags
{
	// Marcher-side toggles
	bool no_curvature = false; // straight-line rays, skip RK4
	bool no_disk = false; // skip all in-disk volumetric sampling
	bool no_noise = false; // disk_density returns smooth base_r*outer_fade
	bool no_doppler = false; // g = 1 (no frequency shift, no g^4 beaming)
	bool no_scattering = false; // drop the HG secondary-ray accumulation
	bool no_photon_ring = false; // skip apply_photon_ring_boost
	bool no_aa = false; // skip gradient-mask + supersample pass

	// Post-process toggles
	bool no_bloom = false;
	bool no_diffraction = false;
	bool no_grade = false; // use plain gamma 2.2 instead of shader grade
	bool no_post =
		false; // master: equivalent to --no-bloom --no-diffraction --no-grade

	// Output base name override (default = "snapshot_<res>" or "frame_NNNN")
	std::string out_name;
};

static void print_usage(const char* argv0)
{
	std::fprintf(
		stderr,
		"Usage: %s [static|cinematic|snapshot] [720p|1080p|2k|4k] [flags]\n"
		"\n"
		"Modes:\n"
		"  static       single-camera loop (default)\n"
		"  cinematic    multi-keyframe arc, one full noise period\n"
		"  snapshot     single frame at t=0 (res only meaningful here)\n"
		"\n"
		"Render flags (default = full quality):\n"
		"  --no-curvature      walk rays in straight lines (skip RK4)\n"
		"  --no-disk           skip disk volumetric sampling\n"
		"  --no-noise          smooth disk (no Perlin/Worley/ridge/temp "
		"noise)\n"
		"  --no-doppler        g = 1, no frequency shift, no g^4 beaming\n"
		"  --no-scattering     drop the Henyey-Greenstein secondary rays\n"
		"  --no-photon-ring    skip the photon-ring multi-order boost\n"
		"  --no-aa             skip the adaptive-AA supersample pass\n"
		"\n"
		"Post-process flags:\n"
		"  --no-bloom          skip the Gaussian-pyramid bloom pass\n"
		"  --no-diffraction    skip the 4-arm diffraction spike pass\n"
		"  --no-grade          plain gamma 2.2 (skip shader colour grade)\n"
		"  --no-post           shorthand for --no-bloom --no-diffraction "
		"--no-grade\n"
		"\n"
		"Other:\n"
		"  --out NAME          override output filename base\n"
		"  --help              this message\n",
		argv0);
}

// Tiny argv parser: returns true on success, false on bad input.
static bool parse_flags(int argc, char** argv, int start_idx, DemoFlags& f)
{
	for (int i = start_idx; i < argc; ++i)
	{
		std::string a = argv[i];
		if (a == "--no-curvature")
			f.no_curvature = true;
		else if (a == "--no-disk")
			f.no_disk = true;
		else if (a == "--no-noise")
			f.no_noise = true;
		else if (a == "--no-doppler")
			f.no_doppler = true;
		else if (a == "--no-scattering")
			f.no_scattering = true;
		else if (a == "--no-photon-ring")
			f.no_photon_ring = true;
		else if (a == "--no-aa")
			f.no_aa = true;
		else if (a == "--no-bloom")
			f.no_bloom = true;
		else if (a == "--no-diffraction")
			f.no_diffraction = true;
		else if (a == "--no-grade")
			f.no_grade = true;
		else if (a == "--no-post")
			f.no_post = true;
		else if (a == "--out" && i + 1 < argc)
			f.out_name = argv[++i];
		else if (a == "--help" || a == "-h")
		{
			print_usage(argv[0]);
			return false;
		}
		else
		{
			std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
			print_usage(argv[0]);
			return false;
		}
	}
	return true;
}

// Loop duration: one full noise-pattern rotation (t_speed=0.1 ->
// period=2pi/0.1) Both renders use this so first and last frame are identical
// for a seamless loop.
static const double LOOP_DURATION = 2.0 * M_PI / 0.1; // ~62.83 s

// Static trajectory: fixed front view, slightly above the disk plane.
// Camera at (0, -22, 3): elevation ~7.8 deg, nearly edge-on.
static Trajectory make_static_trajectory()
{
	Trajectory traj;
	const Vec3 pos(0.0, -22.0, 3.0);
	const Vec3 target(0.0, 0.0, 0.0);
	const Vec3 world_up(0.0, 0.0, 1.0);
	traj.add_keyframe(CameraKeyframe{ pos, target, world_up, 0.0, 45.0 });
	traj.add_keyframe(
		CameraKeyframe{ pos, target, world_up, LOOP_DURATION, 45.0 });
	return traj;
}

// Cinematic trajectory: a 7-keyframe arc authored at 10 s, stretched to the
// loop period so one noise rotation completes per sweep. First and last
// keyframes match for a seamless loop.
static Trajectory make_cinematic_trajectory()
{
	Trajectory traj;
	const Vec3 target(0.0, 0.0, 0.0);
	const Vec3 up(0.0, 0.0, 1.0);
	const double D = LOOP_DURATION; // ~62.83 s

	// Scale original 10-second times by D/10
	auto add = [&](double t_orig, Vec3 pos, double fov) {
		traj.add_keyframe(
			CameraKeyframe{ pos, target, up, t_orig * D / 10.0, fov });
	};

	add(0.0, Vec3(18.0, -5.0, 13.0), 50.0); // wide overhead
	add(2.0, Vec3(13.0, 9.0, 6.0), 46.0); // descend, orbit inward
	add(4.0, Vec3(-3.0, 14.5, 1.2), 40.0); // near edge-on, Doppler asymmetry
	add(6.0, Vec3(-12.5, 1.0, 0.5), 36.0); // behind hole, photon ring centred
	add(7.5, Vec3(-6.5, -5.5, 3.2), 72.0); // extreme close plunge
	add(9.0, Vec3(10.5, -9.5, 5.5), 48.0); // pull-back to 3/4 view
	add(10.0, Vec3(18.0, -5.0, 13.0), 50.0); // back to start -- seamless loop

	return traj;
}

// Per-frame progress display (updates in place via \r)
struct ProgressDisplay
{
	int n_frames = 0;
	int n_rows = 0;
	int n_sub = 0;
	bool show_rows = true; // false on GPU: kernel runs opaquely, no row count

	void draw(int frame_idx, int rows, int sub, double f_sec, double w_sec,
			  double eta) const
	{
		if (show_rows)
		{
			int pct = n_rows > 0 ? rows * 100 / n_rows : 0;
			std::printf("\r[%3d/%d] sub=%d/%d  row=%4d/%d (%3d%%)  "
						"frame=%5.1fs  total=%6.1fs  ETA=%6.1fs   ",
						frame_idx + 1, n_frames, sub + 1, n_sub, rows, n_rows,
						pct, f_sec, w_sec, eta);
		}
		else
		{
			std::printf("\r[%3d/%d] sub=%d/%d  GPU rendering  "
						"frame=%5.1fs  total=%6.1fs  ETA=%6.1fs   ",
						frame_idx + 1, n_frames, sub + 1, n_sub, f_sec, w_sec,
						eta);
		}
		std::fflush(stdout);
	}

	void finish(int frames, double total_sec) const
	{
		std::printf("\n%d frames in %.1fs (%.2f s/frame)\n", frames, total_sec,
					total_sec / frames);
	}
};

static Image render_frame_cpu(double t_frame, const Trajectory& traj,
							  const KerrMetric& metric, const DiskConfig& disk,
							  double GM, const Skybox& skybox,
							  const PhotonRingParams& ring, double aspect_ratio,
							  const DemoFlags& flags,
							  std::atomic<int>& rows_done,
							  std::atomic<int>& sub_idx)
{
	Image accum(WIDTH, HEIGHT);

	const int n_sub = N_SUBFRAMES;
	const double shutter = (n_sub > 1) ? SHUTTER_TIME : 0.0;
	const bool aa_active = !flags.no_aa && (n_sub == 1);
	const bool scattering = !flags.no_scattering;

	for (int s = 0; s < n_sub; ++s)
	{
		sub_idx.store(s, std::memory_order_relaxed);
		rows_done.store(0, std::memory_order_relaxed);

		double sub_t = (n_sub == 1) ? t_frame
									: t_frame - shutter * 0.5
				+ (s + 0.5) * shutter / static_cast<double>(n_sub);

		Camera camera = traj.camera_at(sub_t, aspect_ratio);
		Image sub(WIDTH, HEIGHT);

#ifdef _OPENMP
#	pragma omp parallel for schedule(dynamic, 16)
#endif
		for (int y = 0; y < HEIGHT; ++y)
		{
			for (int x = 0; x < WIDTH; ++x)
			{
				Ray ray = camera.generate_ray(x, y, WIDTH, HEIGHT);
				MarchResult result = march_detailed(
					ray, MAX_STEPS, STEP_SIZE, metric, disk, GM, skybox,
					ADAPTIVE_STEPS, scattering, sub_t, true, flags.no_curvature,
					flags.no_disk, flags.no_doppler);
				sub.set_pixel(x, y, apply_photon_ring_boost(result, ring));
			}
			rows_done.fetch_add(1, std::memory_order_relaxed);
		}

		if (aa_active)
		{
			std::vector<bool> mask =
				compute_gradient_mask(sub, AA_THRESHOLD_DEFAULT);
#ifdef _OPENMP
#	pragma omp parallel for schedule(dynamic, 16)
#endif
			for (int y = 0; y < HEIGHT; ++y)
			{
				for (int x = 0; x < WIDTH; ++x)
				{
					if (mask[y * WIDTH + x])
					{
						Vec3 c = supersample_pixel(
							x, y, WIDTH, HEIGHT, AA_SUBDIVISIONS, camera,
							MAX_STEPS, STEP_SIZE, metric, disk, GM, skybox,
							ADAPTIVE_STEPS, scattering, sub_t, true, ring,
							flags.no_curvature, flags.no_disk,
							flags.no_doppler);
						sub.set_pixel(x, y, c);
					}
				}
			}
		}

		const double w = 1.0 / static_cast<double>(n_sub);
		for (int i = 0; i < WIDTH * HEIGHT; ++i)
			accum.pixels[i] = accum.pixels[i] + sub.pixels[i] * w;
	}

	return accum;
}

#ifdef USE_CUDA
static Image render_frame_cuda(double t_frame, const Trajectory& traj,
							   const KerrMetric& metric, const DiskConfig& disk,
							   double GM, const PhotonRingParams& ring,
							   double aspect_ratio, const DemoFlags& flags,
							   CudaRenderer& gpu)
{
	const int n_sub = N_SUBFRAMES;
	const double shutter = (n_sub > 1) ? SHUTTER_TIME : 0.0;
	const bool scattering = !flags.no_scattering;

	std::vector<float> accum(WIDTH * HEIGHT * 3, 0.f);
	std::vector<float> sub_buf(WIDTH * HEIGHT * 3);

	for (int s = 0; s < n_sub; ++s)
	{
		double sub_t = (n_sub == 1) ? t_frame
									: t_frame - shutter * 0.5
				+ (s + 0.5) * shutter / static_cast<double>(n_sub);

		Camera camera = traj.camera_at(sub_t, aspect_ratio);

		gpu.render_frame(sub_buf.data(), WIDTH, HEIGHT, metric, disk, GM,
						 camera, sub_t, ADAPTIVE_STEPS, scattering, ring,
						 MAX_STEPS, STEP_SIZE, !flags.no_aa && (n_sub == 1),
						 static_cast<float>(AA_THRESHOLD_DEFAULT),
						 AA_SUBDIVISIONS, flags.no_curvature, flags.no_disk,
						 flags.no_doppler);

		const float w = 1.f / static_cast<float>(n_sub);
		for (int i = 0; i < WIDTH * HEIGHT * 3; ++i)
			accum[i] += sub_buf[i] * w;
	}

	Image img(WIDTH, HEIGHT);
	for (int i = 0; i < WIDTH * HEIGHT; ++i)
		img.pixels[i] = Vec3(accum[i * 3], accum[i * 3 + 1], accum[i * 3 + 2]);
	return img;
}
#endif // USE_CUDA

int main(int argc, char** argv)
{
	// Positional: [static|cinematic|snapshot] [res?]. Then --flags.
	int next_arg = 1;
	const bool snapshot = (argc > 1 && std::string(argv[1]) == "snapshot");
	const bool cinematic = (argc > 1 && std::string(argv[1]) == "cinematic");
	const bool stat_mode = (argc > 1 && std::string(argv[1]) == "static");
	if (snapshot || cinematic || stat_mode)
		++next_arg;

	std::string res_name = "1080p";
	if (snapshot && next_arg < argc && argv[next_arg][0] != '-')
	{
		ResPreset res = parse_resolution(argv[next_arg]);
		WIDTH = res.width;
		HEIGHT = res.height;
		res_name = res.name;
		++next_arg;
	}

	DemoFlags flags;
	if (!parse_flags(argc, argv, next_arg, flags))
		return 1;

	const std::string output_dir = snapshot ? "output/snapshot"
		: cinematic							? "output/cinematic"
											: "output/static";
	const std::string mode_name = snapshot ? "snapshot"
		: cinematic						   ? "cinematic"
										   : "static";

	std::filesystem::create_directories(output_dir);

	KerrMetric metric{ 1.0, 60.0, 0.0 };

	DiskConfig disk{
		3.0 * metric.r_s, // r_inner  -- ISCO
		12.0 * metric.r_s, // r_outer
		0.18, // thickness
		0.15, // h0       -- scale height at r_inner
		0.55, // flare
		0.85, // noise_amplitude
		0.4, // noise_r_freq
		0.1, // t_speed  -- one rotation per ~62.83 s loop
		0.3, // temp_noise_amplitude
		0.6, // temp_noise_r_freq
		5.0, // temp_noise_phi_freq
		flags.no_noise, // no_noise (demo)
	};

	const double GM = 0.5 * metric.r_s;
	const double aspect = static_cast<double>(WIDTH) / HEIGHT;

	PhotonRingParams photon_ring{};
	photon_ring.enabled = !flags.no_photon_ring;
	photon_ring.base_boost = PHOTON_RING_BASE_BOOST;
	photon_ring.falloff = PHOTON_RING_FALLOFF;
	photon_ring.max_orders = PHOTON_RING_MAX_ORDERS;

	Skybox skybox;
	skybox.load("assets/skybox/skybox_8K.exr");

	Trajectory traj =
		cinematic ? make_cinematic_trajectory() : make_static_trajectory();
	const int n_frames = snapshot ? 1 : static_cast<int>(LOOP_DURATION * FPS);

#ifdef USE_CUDA
	CudaRenderer gpu;
	gpu.init(WIDTH, HEIGHT, skybox);
	std::printf("Rendering [%s] %d frames (%.0fs @ %dfps, %dx%d) on GPU: %s\n",
				mode_name.c_str(), n_frames, LOOP_DURATION, FPS, WIDTH, HEIGHT,
				CudaRenderer::device_name().c_str());
#else
	std::printf("Rendering [%s] %d frames (%.0fs @ %dfps, %dx%d) on CPU\n",
				mode_name.c_str(), n_frames, LOOP_DURATION, FPS, WIDTH, HEIGHT);
#endif
	std::printf("  steps=%d  step=%.3f  mblur=%dx\n\n", MAX_STEPS, STEP_SIZE,
				N_SUBFRAMES);

	ProgressDisplay progress;
	progress.n_frames = n_frames;
	progress.n_rows = HEIGHT;
	progress.n_sub = N_SUBFRAMES;
#ifdef USE_CUDA
	progress.show_rows = false;
#endif

	std::atomic<int> rows_done{ 0 };
	std::atomic<int> sub_idx{ 0 };
	std::atomic<bool> frame_running{ false };

	auto wall_start = std::chrono::high_resolution_clock::now();

	for (int frame_idx = 0; frame_idx < n_frames; ++frame_idx)
	{
		double t = snapshot ? 0.0 : static_cast<double>(frame_idx) / FPS;

		rows_done.store(0);
		sub_idx.store(0);

		auto frame_start = std::chrono::high_resolution_clock::now();

		// Kick off a per-frame monitor (reuse the same atomic flags)
		frame_running.store(true);
		std::thread frame_monitor([&, frame_idx]() {
			while (frame_running.load())
			{
				auto now = std::chrono::high_resolution_clock::now();
				double f_sec =
					std::chrono::duration<double>(now - frame_start).count();
				double w_sec =
					std::chrono::duration<double>(now - wall_start).count();
				double eta = frame_idx > 0
					? (w_sec / frame_idx) * (n_frames - frame_idx)
					: 0.0;
				progress.draw(frame_idx, rows_done.load(), sub_idx.load(),
							  f_sec, w_sec, eta);
				std::this_thread::sleep_for(std::chrono::milliseconds(100));
			}
		});

		Image hdr =
#ifdef USE_CUDA
			render_frame_cuda(t, traj, metric, disk, GM, photon_ring, aspect,
							  flags, gpu);
#else
			render_frame_cpu(t, traj, metric, disk, GM, skybox, photon_ring,
							 aspect, flags, rows_done, sub_idx);
#endif

		frame_running.store(false);
		frame_monitor.join();

		// Final authoritative draw for this frame (100 %)
		{
			auto now = std::chrono::high_resolution_clock::now();
			double f_sec =
				std::chrono::duration<double>(now - frame_start).count();
			double w_sec =
				std::chrono::duration<double>(now - wall_start).count();
			double eta = (w_sec / (frame_idx + 1)) * (n_frames - frame_idx - 1);
			rows_done.store(HEIGHT);
			sub_idx.store(N_SUBFRAMES - 1);
			progress.draw(frame_idx, HEIGHT, N_SUBFRAMES - 1, f_sec, w_sec,
						  eta);
		}

		double max_lum = 0.0;
		for (const auto& px : hdr.pixels)
			max_lum = std::max(max_lum, luminance(px));

		char base[256];
		if (!flags.out_name.empty() && snapshot)
			std::snprintf(base, sizeof(base), "%s/%s", output_dir.c_str(),
						  flags.out_name.c_str());
		else if (snapshot)
			std::snprintf(base, sizeof(base), "%s/snapshot_%s",
						  output_dir.c_str(), res_name.c_str());
		else
			std::snprintf(base, sizeof(base), "%s/frame_%04d",
						  output_dir.c_str(), frame_idx + 1);

		if (SAVE_EXR)
			hdr.save_exr(std::string(base) + ".exr");

		if (SAVE_PNG)
		{
			PostProcessConfig pp;
			// Wider 8-octave bloom with shader-style non-monotonic weights
			// (active when bloom_levels == 8 in bloom.cpp).
			pp.bloom_enabled = !(flags.no_bloom || flags.no_post);
			pp.bloom_threshold = 0.0;
			pp.bloom_levels = 8;
			pp.bloom_strength = 0.08;
			pp.diffraction_enabled = !(flags.no_diffraction || flags.no_post);
			pp.diffraction_threshold = max_lum * 0.85;
			pp.diffraction_spikes = 4;
			// Shadertoy-style color grade replaces the final gamma stage.
			pp.color_grade_enabled = !(flags.no_grade || flags.no_post);
			Image ldr = postprocess(hdr, pp);
			ldr.save_png(std::string(base) + ".png");
		}
	}

	{
		double total_sec =
			std::chrono::duration<double>(
				std::chrono::high_resolution_clock::now() - wall_start)
				.count();
		progress.finish(n_frames, total_sec);
	}

	if (!snapshot)
	{
		std::printf("\nAssemble with:\n");
		std::printf("  ffmpeg -framerate %d -i %s/frame_%%04d.png"
					" -c:v libx264 -preset slow -crf 16 -pix_fmt yuv420p"
					" -vf scale=%d:%d output/%s.mp4\n",
					FPS, output_dir.c_str(), WIDTH, HEIGHT, mode_name.c_str());
	}
	return 0;
}
