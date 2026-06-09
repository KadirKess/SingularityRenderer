#pragma once
#include <cuda_runtime.h>
#include <math.h>

#include "cuda/cuda_types.cuh"
#include "cuda/cuda_vec3.cuh"

static constexpr float CUDA_THETA_EPS = 1e-7f;

__device__ __forceinline__ float cuda_clamp_theta(float theta)
{
	return fmaxf(CUDA_THETA_EPS,
				 fminf(theta, 3.14159265358979323846f - CUDA_THETA_EPS));
}

// Returns (r, theta, phi)
__device__ __forceinline__ CVec3 cuda_cartesian_to_spherical(const CVec3& c)
{
	float r = c.length();
	float theta = cuda_clamp_theta(acosf(c.z / r));
	float phi = atan2f(c.y, c.x);
	return { r, theta, phi };
}

// sph = (r, theta, phi)
__device__ __forceinline__ CVec3 cuda_spherical_to_cartesian(const CVec3& sph)
{
	float r = sph.x, theta = sph.y, phi = sph.z;
	float st = sinf(theta), ct = cosf(theta);
	float sp = sinf(phi), cp = cosf(phi);
	return { r * st * cp, r * st * sp, r * ct };
}

// sph_pos = (r, theta, phi); returns (dr, dtheta, dphi)
__device__ __forceinline__ CVec3
cuda_velocity_cart_to_spherical(const CVec3& sph_pos, const CVec3& cart_vel)
{
	float r = sph_pos.x, theta = sph_pos.y, phi = sph_pos.z;
	float st = sinf(theta), ct = cosf(theta);
	float sp = sinf(phi), cp = cosf(phi);
	float dr = st * cp * cart_vel.x + st * sp * cart_vel.y + ct * cart_vel.z;
	float dtheta = (1.f / r)
		* (ct * cp * cart_vel.x + ct * sp * cart_vel.y - st * cart_vel.z);
	float dphi = (1.f / (r * st)) * (-sp * cart_vel.x + cp * cart_vel.y);
	return { dr, dtheta, dphi };
}

// sph_pos = (r, theta, phi); sph_vel = (dr, dtheta, dphi)
__device__ __forceinline__ CVec3
cuda_velocity_spherical_to_cart(const CVec3& sph_pos, const CVec3& sph_vel)
{
	float r = sph_pos.x, theta = sph_pos.y, phi = sph_pos.z;
	float st = sinf(theta), ct = cosf(theta);
	float sp = sinf(phi), cp = cosf(phi);
	float vr = sph_vel.x, vtheta = sph_vel.y, vphi = sph_vel.z;
	float vx = st * cp * vr + r * ct * cp * vtheta - r * st * sp * vphi;
	float vy = st * sp * vr + r * ct * sp * vtheta + r * st * cp * vphi;
	float vz = ct * vr - r * st * vtheta;
	return { vx, vy, vz };
}

__device__ __forceinline__ float
cuda_compute_dt_dlambda(float r, float theta, const CKerrMetric& metric,
						float dr, float dtheta, float dphi)
{
	float rs = metric.r_s;
	float a_max = 0.5f * rs - 1e-5f;
	float a = fmaxf(-a_max, fminf(metric.a, a_max));
	float st = sinf(theta), ct = cosf(theta);
	float a2 = a * a, r2 = r * r;
	float Sig = r2 + a2 * ct * ct;
	float Del = r2 - rs * r + a2;
	if (Del <= 0.f)
		return 0.f;
	float g_tt = -(1.f - rs * r / Sig);
	float g_tphi = -rs * a * r * st * st / Sig;
	float g_rr = Sig / Del;
	float g_thth = Sig;
	float g_pp = st * st * (r2 + a2 + rs * a2 * r * st * st / Sig);
	float S = g_rr * dr * dr + g_thth * dtheta * dtheta + g_pp * dphi * dphi;
	float radicand = (g_tphi * dphi) * (g_tphi * dphi) - g_tt * S;
	if (radicand < 0.f)
		return 0.f;
	float disc = sqrtf(radicand);

	// Outside ergosphere: g_tt < 0, take the '-' root for future-directed dt.
	if (g_tt < 0.f)
		return (-g_tphi * dphi - disc) / g_tt;
	// Inside ergosphere: g_tt > 0, take the '+' root (matches CPU H1 fix).
	if (g_tt > 0.f)
		return (-g_tphi * dphi + disc) / g_tt;
	// Boundary: g_tt == 0 exactly. Linearise.
	float denom = 2.f * g_tphi * dphi;
	if (fabsf(denom) < 1e-12f)
		return 0.f;
	return -S / denom;
}
