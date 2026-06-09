#include <cmath>

#include "doctest.h"
#include "physics/coordinates_change.hpp"
#include "physics/kerr_metric.hpp"
#include "physics/rk4.hpp"

static constexpr double RS = 2.0;
static constexpr double R_MAX = 1000.0;

// a=0.0 : Schwarzschild limit
static const KerrMetric METRIC{ RS, R_MAX, 0.0 };

// a=0.9 : spinning Kerr black hole
static constexpr double A_KERR = 0.9;
static const KerrMetric METRIC_KERR{ RS, R_MAX, A_KERR };

static double radius(const Vec3& v)
{
	return sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

TEST_CASE("radial ray toward black hole is captured")
{
	Ray ray(Vec3(10, 0, 0), Vec3(-1, 0, 0));

	for (int i = 0; i < 10000; ++i)
	{
		ray = rk4_step(ray, 0.05, METRIC);
		if (radius(ray.origin) < RS)
			break;
	}

	CHECK(radius(ray.origin) < RS);
}

TEST_CASE("ray far from black hole travels in a straight line")
{
	Vec3 start(500, 0, 0);
	Vec3 dir(0, 1, 0);
	Ray ray(start, dir);

	for (int i = 0; i < 200; ++i)
		ray = rk4_step(ray, 0.1, METRIC);

	// Should have moved mostly in y, negligible x deflection
	CHECK(ray.origin.y == doctest::Approx(20.0).epsilon(0.1));
	CHECK(ray.origin.x == doctest::Approx(500.0).epsilon(0.5));
}

TEST_CASE(
	"deflection angle matches weak-field prediction for large impact parameter")
{
	// Weak-field deflection: delta_phi ~ 2*rs / b for large b
	double b = 100.0;
	Vec3 start(b, -300.0, 0);
	Vec3 dir(0, 1, 0);
	Ray ray(start, dir);

	for (int i = 0; i < 20000; ++i)
	{
		ray = rk4_step(ray, 0.1, METRIC);
		if (ray.origin.y > 300.0)
			break;
	}

	double deflection = std::abs(atan2(ray.direction.x, ray.direction.y));
	double expected = 2.0 * RS / b;

	CHECK(deflection == doctest::Approx(expected).epsilon(0.01));
}

TEST_CASE("photon sphere orbit persists for multiple revolutions")
{
	// Place photon at r = 1.5*rs in the equatorial plane, tangential velocity
	double r = 1.5 * RS;
	Vec3 start(r, 0, 0);
	Vec3 dir(0, 1, 0); // tangential

	Ray ray(start, dir);
	double min_r = r, max_r = r;

	for (int i = 0; i < 5000; ++i)
	{
		ray = rk4_step(ray, 0.005, METRIC);
		double rr = radius(ray.origin);
		min_r = std::min(min_r, rr);
		max_r = std::max(max_r, rr);
	}

	// Should stay close to the photon sphere radius
	CHECK(min_r > 0.8 * r);
	CHECK(max_r < 1.2 * r);
}

TEST_CASE("null condition is preserved through integration")
{
	Ray ray(Vec3(15, 5, 0), Vec3(-0.8, 0.6, 0));

	for (int i = 0; i < 500; ++i)
		ray = rk4_step(ray, 0.05, METRIC);

	Vec3 sph_pos = cartesian_to_spherical(ray.origin);
	Vec3 sph_vel = velocity_cart_to_spherical(sph_pos, ray.direction);
	double r = sph_pos.x;
	double theta = sph_pos.y;
	double f = 1.0 - RS / r;
	double st = sin(theta);

	double dt = ray.dt_lambda;
	double ds2 = -f * dt * dt + (1.0 / f) * sph_vel.x * sph_vel.x
		+ r * r * sph_vel.y * sph_vel.y
		+ r * r * st * st * sph_vel.z * sph_vel.z;

	CHECK(ds2 == doctest::Approx(0.0).epsilon(0.1));
}

TEST_CASE("symmetric rays deflect symmetrically")
{
	double b = 20.0;
	Ray ray_up(Vec3(b, -100, 0), Vec3(0, 1, 0));
	Ray ray_down(Vec3(-b, -100, 0), Vec3(0, 1, 0));

	for (int i = 0; i < 5000; ++i)
	{
		ray_up = rk4_step(ray_up, 0.05, METRIC);
		ray_down = rk4_step(ray_down, 0.05, METRIC);
	}

	// x-deflection should be equal and opposite
	double dx_up = ray_up.direction.x;
	double dx_down = ray_down.direction.x;
	CHECK(dx_up == doctest::Approx(-dx_down).epsilon(0.01));
}

TEST_CASE("ray along z-axis does not produce NaN")
{
	Ray ray(Vec3(0, 0, 10), Vec3(0, 0, -1));

	for (int i = 0; i < 100; ++i)
		ray = rk4_step(ray, 0.05, METRIC);

	CHECK(!std::isnan(ray.origin.x));
	CHECK(!std::isnan(ray.origin.y));
	CHECK(!std::isnan(ray.origin.z));
}

TEST_CASE("ray inside horizon stays frozen")
{
	Ray ray(Vec3(1.0, 0, 0), Vec3(-1, 0, 0));
	Ray stepped = rk4_step(ray, 0.05, METRIC);

	CHECK(stepped.origin.x == ray.origin.x);
	CHECK(stepped.origin.y == ray.origin.y);
	CHECK(stepped.origin.z == ray.origin.z);
}

TEST_CASE("near-horizon ray does not explode")
{
	double r = RS * 1.001;
	Ray ray(Vec3(r, 0, 0), Vec3(0, 1, 0));

	for (int i = 0; i < 200; ++i)
	{
		ray = rk4_step(ray, 0.01, METRIC);
		CHECK(!std::isnan(radius(ray.origin)));
		CHECK(!std::isinf(radius(ray.origin)));
	}
}

// Kerr (a = 0.9) rk4_step integration tests

TEST_CASE("Kerr rk4: radially infalling ray is captured")
{
	Ray ray(Vec3(10, 0, 0), Vec3(-1, 0, 0));

	for (int i = 0; i < 10000; ++i)
	{
		ray = rk4_step(ray, 0.05, METRIC_KERR);
		if (radius(ray.origin) < RS)
			break;
	}

	CHECK(radius(ray.origin) < RS);
}

TEST_CASE("Kerr rk4: ray far from black hole travels approximately straight")
{
	Ray ray(Vec3(500, 0, 0), Vec3(0, 1, 0));

	for (int i = 0; i < 200; ++i)
		ray = rk4_step(ray, 0.1, METRIC_KERR);

	CHECK(ray.origin.y == doctest::Approx(20.0).epsilon(0.1));
	CHECK(ray.origin.x == doctest::Approx(500.0).epsilon(0.5));
}

TEST_CASE("Kerr rk4: ray inside horizon stays frozen")
{
	// rk4_step freezes integration for r <= r_s (implementation uses r_s, not
	// r_+)
	Ray ray(Vec3(1.0, 0, 0), Vec3(-1, 0, 0));
	Ray stepped = rk4_step(ray, 0.05, METRIC_KERR);

	CHECK(stepped.origin.x == ray.origin.x);
	CHECK(stepped.origin.y == ray.origin.y);
	CHECK(stepped.origin.z == ray.origin.z);
}

TEST_CASE("Kerr rk4: no NaN along z-axis (polar direction)")
{
	Ray ray(Vec3(0, 0, 10), Vec3(0, 0, -1));

	for (int i = 0; i < 100; ++i)
		ray = rk4_step(ray, 0.05, METRIC_KERR);

	CHECK(!std::isnan(ray.origin.x));
	CHECK(!std::isnan(ray.origin.y));
	CHECK(!std::isnan(ray.origin.z));
}

TEST_CASE("Kerr rk4: near-horizon ray does not explode")
{
	// r just above r_s — should remain finite for all steps
	double r = RS * 1.001;
	Ray ray(Vec3(r, 0, 0), Vec3(0, 1, 0));

	for (int i = 0; i < 200; ++i)
	{
		ray = rk4_step(ray, 0.01, METRIC_KERR);
		CHECK(!std::isnan(radius(ray.origin)));
		CHECK(!std::isinf(radius(ray.origin)));
	}
}

TEST_CASE("Kerr rk4: prograde and retrograde rays deflect asymmetrically")
{
	// In Kerr, frame dragging means rays at +b and -b (equatorial, opposite
	// sides) experience different gravitational pulls.  The deflection angles
	// must differ — unlike Schwarzschild where they are exactly equal and
	// opposite.
	double b = 50.0;

	Ray pro(Vec3(b, -300, 0), Vec3(0, 1, 0));
	Ray retro(Vec3(-b, -300, 0), Vec3(0, 1, 0));

	for (int i = 0; i < 20000; ++i)
	{
		pro = rk4_step(pro, 0.05, METRIC_KERR);
		retro = rk4_step(retro, 0.05, METRIC_KERR);
		if (pro.origin.y > 300.0 && retro.origin.y > 300.0)
			break;
	}

	double def_pro = std::abs(std::atan2(pro.direction.x, pro.direction.y));
	double def_retro =
		std::abs(std::atan2(retro.direction.x, retro.direction.y));

	CHECK(std::abs(def_pro - def_retro) > 1e-5);
}

TEST_CASE("Kerr rk4: null condition ds²=0 is preserved through integration")
{
	// This test specifically covers the bug where rk4_step used the
	// Schwarzschild compute_dt_dlambda for Kerr rays, making photons
	// massive in Kerr spacetime.
	Ray ray(Vec3(15, 5, 0), Vec3(-0.8, 0.6, 0));

	for (int i = 0; i < 500; ++i)
		ray = rk4_step(ray, 0.05, METRIC_KERR);

	Vec3 sph_pos = cartesian_to_spherical(ray.origin);
	Vec3 sph_vel = velocity_cart_to_spherical(sph_pos, ray.direction);
	double r = sph_pos.x;
	double theta = sph_pos.y;
	double st = std::sin(theta);
	double ct = std::cos(theta);
	double a2 = A_KERR * A_KERR;
	double r2 = r * r;
	double Sig = r2 + a2 * ct * ct;
	double Del = r2 - RS * r + a2;

	double g_tt = -(1.0 - RS * r / Sig);
	double g_tphi = -RS * A_KERR * r * st * st / Sig;
	double g_rr = Sig / Del;
	double g_thth = Sig;
	double g_pp = st * st * (r2 + a2 + RS * a2 * r * st * st / Sig);

	double dt = ray.dt_lambda;
	double dr = sph_vel.x;
	double dth = sph_vel.y;
	double dph = sph_vel.z;

	double ds2 = g_tt * dt * dt + 2.0 * g_tphi * dt * dph + g_rr * dr * dr
		+ g_thth * dth * dth + g_pp * dph * dph;

	CHECK(ds2 == doctest::Approx(0.0).epsilon(0.1));
}

TEST_CASE("adaptive rk4: next step stays within configured bounds")
{
	Ray ray(Vec3(15, 5, 0), Vec3(-0.8, 0.6, 0));
	double dl = 0.1;

	for (int i = 0; i < 200; ++i)
	{
		auto [next_ray, next_dl] =
			rk4_adaptive_step(ray, dl, METRIC_KERR, 1e-4, 1e-3, 0.25);

		double r = radius(ray.origin);
		double expected_min = (r < 1.6 * RS) ? 1e-4 : 1e-3;
		CHECK(next_dl >= expected_min);
		CHECK(next_dl <= 0.25);
		CHECK(std::isfinite(next_ray.origin.x));
		CHECK(std::isfinite(next_ray.origin.y));
		CHECK(std::isfinite(next_ray.origin.z));

		ray = next_ray;
		dl = next_dl;
	}
}

TEST_CASE("adaptive rk4: photon sphere lowers local minimum step")
{
	Ray ray(Vec3(1.55 * RS, 0.0, 0.0), Vec3(0.0, 1.0, 0.0));

	auto [next_ray, next_dl] =
		rk4_adaptive_step(ray, 0.5, METRIC, 1e-24, 1e-3, 0.25);

	CHECK(std::isfinite(next_ray.origin.x));
	CHECK(std::isfinite(next_ray.origin.y));
	CHECK(std::isfinite(next_ray.origin.z));
	CHECK(next_dl < 1e-3);
	CHECK(next_dl >= 1e-4);
}

TEST_CASE("adaptive rk4: returned state matches two half-steps")
{
	Ray ray(Vec3(20, -8, 1), Vec3(-0.5, 1.0, 0.1).normalized());
	double dl = 0.05;

	auto [adaptive_ray, next_dl] =
		rk4_adaptive_step(ray, dl, METRIC, 1e-4, 1e-3, 2.0);
	Ray manual_ray =
		rk4_step(rk4_step(ray, dl * 0.5, METRIC), dl * 0.5, METRIC);

	CHECK(adaptive_ray.origin.x
		  == doctest::Approx(manual_ray.origin.x).epsilon(1e-10));
	CHECK(adaptive_ray.origin.y
		  == doctest::Approx(manual_ray.origin.y).epsilon(1e-10));
	CHECK(adaptive_ray.origin.z
		  == doctest::Approx(manual_ray.origin.z).epsilon(1e-10));
	CHECK(adaptive_ray.direction.x
		  == doctest::Approx(manual_ray.direction.x).epsilon(1e-10));
	CHECK(adaptive_ray.direction.y
		  == doctest::Approx(manual_ray.direction.y).epsilon(1e-10));
	CHECK(adaptive_ray.direction.z
		  == doctest::Approx(manual_ray.direction.z).epsilon(1e-10));
	CHECK(next_dl > 0.0);
}
