#pragma once

#include <algorithm>
#include <cmath>

#include "physics/kerr_metric.hpp"
#include "utils/vec3.hpp"

static constexpr double THETA_EPS = 1e-8;

// Clamps theta away from 0 and pi to avoid sin(theta)=0 singularities.
inline double clamp_theta(double theta)
{
	return std::clamp(theta, THETA_EPS, M_PI - THETA_EPS);
}

inline Vec3 cartesian_to_spherical(const Vec3& cart)
{
	double r = sqrt(cart.x * cart.x + cart.y * cart.y + cart.z * cart.z);
	double theta = clamp_theta(acos(cart.z / r));
	double phi = atan2(cart.y, cart.x);
	return Vec3(r, theta, phi);
}

inline Vec3 spherical_to_cartesian(const Vec3& sph)
{
	double r = sph.x;
	double theta = sph.y;
	double phi = sph.z;
	return Vec3(r * sin(theta) * cos(phi), r * sin(theta) * sin(phi),
				r * cos(theta));
}

// Transforms velocity from Cartesian to spherical using the inverse Jacobian.
// sph_pos must already be in spherical (r, theta, phi).
inline Vec3 velocity_cart_to_spherical(const Vec3& sph_pos,
									   const Vec3& cart_vel)
{
	double r = sph_pos.x;
	double theta = sph_pos.y;
	double st = sin(theta);
	double ct = cos(theta);
	double sp = sin(sph_pos.z);
	double cp = cos(sph_pos.z);

	double dr = st * cp * cart_vel.x + st * sp * cart_vel.y + ct * cart_vel.z;
	double dtheta = (1.0 / r)
		* (ct * cp * cart_vel.x + ct * sp * cart_vel.y - st * cart_vel.z);
	double dphi = (1.0 / (r * st)) * (-sp * cart_vel.x + cp * cart_vel.y);

	return Vec3(dr, dtheta, dphi);
}

// Transforms velocity from spherical to Cartesian using the Jacobian.
// sph_pos must already be in spherical (r, theta, phi).
inline Vec3 velocity_spherical_to_cart(const Vec3& sph_pos, const Vec3& sph_vel)
{
	double r = sph_pos.x;
	double theta = sph_pos.y;
	double st = sin(theta);
	double ct = cos(theta);
	double sp = sin(sph_pos.z);
	double cp = cos(sph_pos.z);

	double vr = sph_vel.x;
	double vtheta = sph_vel.y;
	double vphi = sph_vel.z;

	double vx = st * cp * vr + r * ct * cp * vtheta - r * st * sp * vphi;
	double vy = st * sp * vr + r * ct * sp * vtheta + r * st * cp * vphi;
	double vz = ct * vr - r * st * vtheta;

	return Vec3(vx, vy, vz);
}

// Derives dt/dlambda from the Kerr null geodesic condition ds^2=0.
// Solves: g_tt*dt^2 + 2*g_tphi*dt*dphi + S = 0  (positive/future root).
// Valid for a=0 (Schwarzschild) and a!=0 (Kerr), outside the outer horizon.
inline double compute_dt_dlambda(double r, double theta,
								 const KerrMetric& metric, double dr,
								 double dtheta, double dphi)
{
	double rs = metric.r_s;
	double a_max = 0.5 * rs - 1e-6;
	double a = std::clamp(metric.a, -a_max, a_max);
	double st = std::sin(theta);
	double ct = std::cos(theta);
	double a2 = a * a;
	double r2 = r * r;
	double Sig = r2 + a2 * ct * ct;
	double Del = r2 - rs * r + a2;

	if (Del <= 0.0)
		return 0.0;

	double g_tt = -(1.0 - rs * r / Sig);
	double g_tphi = -rs * a * r * st * st / Sig;
	double g_rr = Sig / Del;
	double g_thth = Sig;
	double g_pp = st * st * (r2 + a2 + rs * a2 * r * st * st / Sig);

	// Solve g_tt*dt^2 + 2*g_tphi*dphi*dt + S = 0 for dt > 0 (future-directed).
	// Valid both outside and INSIDE the ergosphere; the previous early bail on
	// g_tt >= 0 froze rays through the equatorial ergoregion (H1).
	double S = g_rr * dr * dr + g_thth * dtheta * dtheta + g_pp * dphi * dphi;
	double radicand = (g_tphi * dphi) * (g_tphi * dphi) - g_tt * S;
	if (radicand < 0.0)
		return 0.0; // non-physical (e.g. spacelike); caller treats as freeze
	double disc = std::sqrt(radicand);

	if (g_tt < 0.0)
	{
		// Outside ergosphere: standard root.
		return (-g_tphi * dphi - disc) / g_tt;
	}
	// Inside ergosphere (g_tt >= 0): pick the future-directed root.
	// Quadratic dt = (-g_tphi*dphi +/- disc) / g_tt; with g_tt > 0, the
	// '+' branch is the larger (positive) root for co-rotating photons.
	if (g_tt > 0.0)
		return (-g_tphi * dphi + disc) / g_tt;
	// g_tt == 0 exactly (boundary): linearize -> dt = -S / (2*g_tphi*dphi).
	double denom = 2.0 * g_tphi * dphi;
	if (std::abs(denom) < 1e-14)
		return 0.0;
	return -S / denom;
}
