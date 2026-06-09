#include "physics/rk4.hpp"

#include <algorithm>
#include <cmath>

#include "physics/coordinates_change.hpp"
#include "physics/kerr.hpp"

// Polar-singularity avoidance: Boyer-Lindquist diverges at theta = 0, pi
// (both the coordinate conversion and the geodesic terms blow up there).
// Smaller sub-steps don't help; the explosion is at the conversion, before
// any integration. Fix: rotate the Cartesian frame 90 deg around x so the
// polar axis is far from the ray, integrate, then rotate back.
// Exact for Schwarzschild (spherically symmetric). For Kerr it mislabels
// the spin axis near the pole, giving a bounded O(a * dl) error per step --
// acceptable since near-pole photons carry little angular momentum anyway.

static constexpr double POLE_ANGLE_THRESH = 0.15; // ~8.6 deg from the BL pole
static constexpr double PHOTON_DL_MIN_SCALE = 0.1;

static bool near_pole(const Vec3& pos)
{
	double r = pos.length();
	if (r < 1e-12)
		return true;
	// cos(POLE_ANGLE_THRESH) ~ 0.9888
	return (std::abs(pos.z) / r) > std::cos(POLE_ANGLE_THRESH);
}

// Rotate 90 deg around x: (x, y, z) -> (x, z, -y).
// Maps the z-pole to the y-axis, guaranteeing sin(theta') ~ 1 for any
// ray that was within POLE_ANGLE_THRESH of the original pole.
static Vec3 rotate_away(const Vec3& v)
{
	return Vec3(v.x, v.z, -v.y);
}

// Inverse rotation: (x, y, z) -> (x, -z, y).
static Vec3 rotate_back(const Vec3& v)
{
	return Vec3(v.x, -v.z, v.y);
}

// Single BL-frame RK4 step (no pole avoidance -- caller must ensure the ray
// is not near the BL pole before calling this).
static Ray rk4_step_core(const Ray& ray, double dl, const KerrMetric& metric)
{
	Vec3 sph_pos = cartesian_to_spherical(ray.origin);
	double r = sph_pos.x;

	// Freeze only inside the true outer Kerr horizon r+, not at rs.
	// For a > 0, r+ < rs and the shell (r+, rs] contains the equatorial
	// ergoregion where rays must still be integrated.
	double rs = metric.r_s;
	double a_max = 0.5 * rs - 1e-6;
	double a = std::clamp(metric.a, -a_max, a_max);
	double r_plus =
		0.5 * (rs + std::sqrt(std::max(0.0, rs * rs - 4.0 * a * a)));
	if (r <= r_plus)
		return ray;

	Vec3 sph_vel = velocity_cart_to_spherical(sph_pos, ray.direction);
	double dt_dl = compute_dt_dlambda(r, sph_pos.y, metric, sph_vel.x,
									  sph_vel.y, sph_vel.z);

	State8 state{ Vec4(ray.t, r, sph_pos.y, sph_pos.z),
				  Vec4(dt_dl, sph_vel.x, sph_vel.y, sph_vel.z) };

	State8 k1 = kerr_geodesic(state, metric) * dl;
	State8 k2 = kerr_geodesic(state + k1 * 0.5, metric) * dl;
	State8 k3 = kerr_geodesic(state + k2 * 0.5, metric) * dl;
	State8 k4 = kerr_geodesic(state + k3, metric) * dl;

	State8 next = state + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (1.0 / 6.0);

	next.position.z = clamp_theta(next.position.z);

	Vec3 new_sph_pos(next.position.y, next.position.z, next.position.w);
	Vec3 new_sph_vel(next.velocity.y, next.velocity.z, next.velocity.w);
	Vec3 new_cart_pos = spherical_to_cartesian(new_sph_pos);
	Vec3 new_cart_dir = velocity_spherical_to_cart(new_sph_pos, new_sph_vel);

	return Ray(new_cart_pos, new_cart_dir, next.position.x, next.velocity.x);
}

Ray rk4_step(const Ray& ray, double dl, const KerrMetric& metric)
{
	if (near_pole(ray.origin))
	{
		// Rotate the Cartesian frame so the ray sits near the equator
		// (theta' ~ pi/2), integrate there, rotate back.
		// See top-of-file comment for the Kerr approximation note.
		Vec3 rot_pos = rotate_away(ray.origin);
		Vec3 rot_dir = rotate_away(ray.direction);
		Ray rot_ray(rot_pos, rot_dir, ray.t, ray.dt_lambda);

		Ray result = rk4_step_core(rot_ray, dl, metric);

		return Ray(rotate_back(result.origin), rotate_back(result.direction),
				   result.t, result.dt_lambda);
	}

	return rk4_step_core(ray, dl, metric);
}

std::pair<Ray, double> rk4_adaptive_step(const Ray& ray, double dl,
										 const KerrMetric& metric, double tol,
										 double dl_min, double dl_max,
										 bool photon_sphere_substeps)
{
	double r = ray.origin.length();
	double local_dl_min = dl_min;
	if (photon_sphere_substeps
		&& r < PHOTON_SPHERE_TRIGGER_R_FACTOR * metric.r_s)
	{
		local_dl_min = std::max(1e-6, dl_min * PHOTON_DL_MIN_SCALE);
	}

	// One full step
	Ray y_full = rk4_step(ray, dl, metric);

	// Two half steps (more accurate by O(h^5))
	Ray y_half = rk4_step(ray, dl * 0.5, metric);
	Ray y_two = rk4_step(y_half, dl * 0.5, metric);

	// Position error estimate (Cartesian L2 norm)
	double ex = y_full.origin.x - y_two.origin.x;
	double ey = y_full.origin.y - y_two.origin.y;
	double ez = y_full.origin.z - y_two.origin.z;
	double err = std::sqrt(ex * ex + ey * ey + ez * ez);

	// Next step size via RK4 order-4 scaling, safety factor 0.9
	double dl_next;
	if (err > 1e-14)
		dl_next = dl * 0.9 * std::pow(tol / err, 0.25);
	else
		dl_next = dl * 1.5; // essentially zero error: grow at capped rate

	// Limit growth to 1.5x per step to prevent sudden jumps that cause banding
	dl_next = std::min(dl_next, dl * 1.5);
	dl_next = std::clamp(dl_next, local_dl_min, dl_max);

	// Return the more accurate two-half-step result
	return { y_two, dl_next };
}
