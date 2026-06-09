#pragma once
#include <cuda_runtime.h>
#include <math.h>

#include "cuda/cuda_coordinates.cuh"
#include "cuda/cuda_kerr.cuh"
#include "cuda/cuda_types.cuh"
#include "cuda/cuda_vec3.cuh"

static constexpr float CUDA_POLE_THRESH = 0.15f; // ~8.6 deg
static constexpr float CUDA_PHOTON_SPHERE_TRIGGER = 1.6f;

__device__ __forceinline__ bool cuda_near_pole(const CVec3& pos)
{
	float r = pos.length();
	if (r < 1e-10f)
		return true;
	return (fabsf(pos.z) / r) > cosf(CUDA_POLE_THRESH);
}

// Rotate 90 deg around x: (x,y,z) -> (x,z,-y)
__device__ __forceinline__ CVec3 cuda_rotate_away(const CVec3& v)
{
	return { v.x, v.z, -v.y };
}
// Inverse: (x,y,z) -> (x,-z,y)
__device__ __forceinline__ CVec3 cuda_rotate_back(const CVec3& v)
{
	return { v.x, -v.z, v.y };
}

__device__ __forceinline__ CRay cuda_rk4_step_core(const CRay& ray, float dl,
												   const CKerrMetric& metric)
{
	CVec3 sph_pos = cuda_cartesian_to_spherical(ray.origin);
	float r = sph_pos.x;
	if (r <= metric.r_s)
		return ray;

	CVec3 sph_vel = cuda_velocity_cart_to_spherical(sph_pos, ray.direction);
	float dt_dl = cuda_compute_dt_dlambda(r, sph_pos.y, metric, sph_vel.x,
										  sph_vel.y, sph_vel.z);

	CState8 state;
	state.pos[0] = ray.t;
	state.pos[1] = r;
	state.pos[2] = sph_pos.y;
	state.pos[3] = sph_pos.z;
	state.vel[0] = dt_dl;
	state.vel[1] = sph_vel.x;
	state.vel[2] = sph_vel.y;
	state.vel[3] = sph_vel.z;

	CState8 k1 = cuda_kerr_geodesic(state, metric) * dl;
	CState8 k2 = cuda_kerr_geodesic(state + k1 * 0.5f, metric) * dl;
	CState8 k3 = cuda_kerr_geodesic(state + k2 * 0.5f, metric) * dl;
	CState8 k4 = cuda_kerr_geodesic(state + k3, metric) * dl;

	CState8 next = state + (k1 + k2 * 2.f + k3 * 2.f + k4) * (1.f / 6.f);
	next.pos[2] = cuda_clamp_theta(next.pos[2]);

	CVec3 new_sph_pos(next.pos[1], next.pos[2], next.pos[3]);
	CVec3 new_sph_vel(next.vel[1], next.vel[2], next.vel[3]);
	CVec3 new_cart_pos = cuda_spherical_to_cartesian(new_sph_pos);
	CVec3 new_cart_dir =
		cuda_velocity_spherical_to_cart(new_sph_pos, new_sph_vel);

	CRay out;
	out.origin = new_cart_pos;
	out.direction = new_cart_dir;
	out.t = next.pos[0];
	out.dt_lambda = next.vel[0];
	return out;
}

__device__ __forceinline__ CRay cuda_rk4_step(const CRay& ray, float dl,
											  const CKerrMetric& metric)
{
	if (cuda_near_pole(ray.origin))
	{
		CRay rot;
		rot.origin = cuda_rotate_away(ray.origin);
		rot.direction = cuda_rotate_away(ray.direction);
		rot.t = ray.t;
		rot.dt_lambda = ray.dt_lambda;
		CRay result = cuda_rk4_step_core(rot, dl, metric);
		CRay out;
		out.origin = cuda_rotate_back(result.origin);
		out.direction = cuda_rotate_back(result.direction);
		out.t = result.t;
		out.dt_lambda = result.dt_lambda;
		return out;
	}
	return cuda_rk4_step_core(ray, dl, metric);
}

// Returns {stepped_ray, next_dl}
__device__ __forceinline__ void
cuda_rk4_adaptive_step(const CRay& ray, float dl, const CKerrMetric& metric,
					   float tol, float dl_min, float dl_max,
					   bool photon_substeps, CRay& out_ray, float& out_dl)
{
	float r = ray.origin.length();
	float local_dl_min = dl_min;
	if (photon_substeps && r < CUDA_PHOTON_SPHERE_TRIGGER * metric.r_s)
		local_dl_min = fmaxf(1e-6f, dl_min * 0.1f);

	CRay y_full = cuda_rk4_step(ray, dl, metric);
	CRay y_half = cuda_rk4_step(ray, dl * 0.5f, metric);
	CRay y_two = cuda_rk4_step(y_half, dl * 0.5f, metric);

	float ex = y_full.origin.x - y_two.origin.x;
	float ey = y_full.origin.y - y_two.origin.y;
	float ez = y_full.origin.z - y_two.origin.z;
	float err = sqrtf(ex * ex + ey * ey + ez * ez);

	float dl_next;
	if (err > 1e-12f)
		dl_next = dl * 0.9f * powf(tol / err, 0.25f);
	else
		dl_next = dl * 1.5f;

	dl_next = fminf(dl_next, dl * 1.5f);
	dl_next = fmaxf(local_dl_min, fminf(dl_next, dl_max));

	out_ray = y_two;
	out_dl = dl_next;
}

__device__ __forceinline__ bool cuda_is_captured(const CRay& ray,
												 const CKerrMetric& metric)
{
	// Rigorous: capture iff r <= outer Kerr horizon r+. Matches CPU
	// is_captured. The shell-based predictive capture lives in
	// cuda_march_detailed so it can also observe the Cartesian dr sign.
	float r = ray.origin.length();
	float rs = metric.r_s;
	float a_max = 0.5f * rs - 1e-5f;
	float a = fmaxf(-a_max, fminf(metric.a, a_max));
	float disc = fmaxf(0.f, rs * rs - 4.f * a * a);
	float r_plus = 0.5f * (rs + sqrtf(disc));
	const float eps = 1e-3f * rs;
	return r <= r_plus + eps;
}

__device__ __forceinline__ bool cuda_is_escaped(const CRay& ray,
												const CKerrMetric& metric)
{
	float r = ray.origin.length();
	if (r < metric.r_max)
		return false;
	float rdot = ray.origin.dot(ray.direction);
	return rdot > 0.f;
}
