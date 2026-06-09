#include <cmath>

#include "doctest.h"
#include "geometry/disk.hpp"

// Build a DiskSample at (r, 0, 0) with Keplerian velocity
static DiskSample make_sample(double r, double GM)
{
	double phi = 0.0;
	double v_mag = std::sqrt(GM / r);
	Vec3 pos(r, 0.0, 0.0);
	Vec3 vel(-v_mag * std::sin(phi), v_mag * std::cos(phi), 0.0);
	return DiskSample{ pos, vel, 1.0f, 5000.0f };
}

// ─── doppler_factor
// ───────────────────────────────────────────────────────────

TEST_CASE("doppler_factor: perpendicular velocity gives g ≈ 1")
{
	// Sample at (r, 0, 0): velocity is (0, v, 0) — purely tangential.
	// Ray pointing radially inward: (-1, 0, 0).
	// v · (-ray_dir) = (0,v,0)·(1,0,0) = 0  →  g = 1/gamma ≈ 1 for small v.
	double GM = 0.01; // small v so gamma ≈ 1
	double r = 10.0;
	DiskSample s = make_sample(r, GM);
	Vec3 ray_dir(-1.0, 0.0, 0.0); // radially inward

	double g = doppler_factor(s, ray_dir);
	CHECK(g == doctest::Approx(1.0).epsilon(0.01));
}

TEST_CASE("doppler_factor: approaching gas gives g > 1 (blueshift)")
{
	// Sample at (r, 0, 0): velocity is (0, v, 0).
	// Ray pointing in -y direction: (0, -1, 0).
	// -ray_dir = (0, 1, 0).  v · (0,1,0) = v > 0  →  g > 1.
	double GM = 0.05;
	double r = 10.0;
	DiskSample s = make_sample(r, GM);
	Vec3 ray_dir(0.0, -1.0, 0.0); // gas moves toward camera

	double g = doppler_factor(s, ray_dir);
	CHECK(g > 1.0);
}

TEST_CASE("doppler_factor: receding gas gives g < 1 (redshift)")
{
	// Same setup but ray points in +y: gas moves away from camera.
	double GM = 0.05;
	double r = 10.0;
	DiskSample s = make_sample(r, GM);
	Vec3 ray_dir(0.0, 1.0, 0.0); // gas moves away from camera

	double g = doppler_factor(s, ray_dir);
	CHECK(g < 1.0);
}

TEST_CASE("doppler_factor: blue/red sides are symmetric")
{
	// Approaching and receding samples should give g_blue * g_red ≈ 1
	// (exact for non-relativistic; close for mildly relativistic).
	double GM = 0.05;
	double r = 10.0;
	DiskSample s = make_sample(r, GM);

	double g_blue = doppler_factor(s, Vec3(0.0, -1.0, 0.0));
	double g_red = doppler_factor(s, Vec3(0.0, 1.0, 0.0));

	// g_blue > 1, g_red < 1, and g_blue * g_red ≈ 1/(gamma^2*(1-v^2)) ≈ 1
	CHECK(g_blue > 1.0);
	CHECK(g_red < 1.0);
	CHECK(g_blue * g_red == doctest::Approx(1.0).epsilon(0.05));
}

TEST_CASE("doppler_factor: 180 deg camera flip inverts blue and red")
{
	// Flipping the camera 180° around z swaps the approaching/receding sides.
	double GM = 0.05;
	double r = 10.0;
	DiskSample s = make_sample(r, GM);

	Vec3 ray_a(0.0, -1.0, 0.0);
	Vec3 ray_b(0.0, 1.0, 0.0); // 180° flip

	double g_a = doppler_factor(s, ray_a);
	double g_b = doppler_factor(s, ray_b);

	// The two factors should be each other's "mirror": one >1, one <1
	bool flipped = (g_a > 1.0 && g_b < 1.0) || (g_a < 1.0 && g_b > 1.0);
	CHECK(flipped);
}
