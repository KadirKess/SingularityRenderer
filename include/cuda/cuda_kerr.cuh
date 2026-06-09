#pragma once
#include <cuda_runtime.h>
#include <math.h>

#include "cuda/cuda_types.cuh"

// Computes the geodesic derivative State8 for the Kerr metric.
// Faithful float port of src/physics/kerr.cpp.
__device__ __forceinline__ CState8 cuda_kerr_geodesic(const CState8& state,
													  const CKerrMetric& metric)
{
	float r = state.pos[1];
	float theta = state.pos[2];
	float dt = state.vel[0];
	float dr = state.vel[1];
	float dtheta = state.vel[2];
	float dphi = state.vel[3];

	float rs = metric.r_s;
	float a_max = 0.5f * rs - 1e-5f;
	float spin = fmaxf(-a_max, fminf(metric.a, a_max));
	float a2 = spin * spin;
	float r2 = r * r;

	float st = sinf(theta), ct = cosf(theta);
	float st2 = st * st, ct2 = ct * ct;

	float Sigma = r2 + a2 * ct2;
	float Delta = r2 - rs * r + a2;

	// Outer horizon guard
	float r_plus = (rs + sqrtf(fmaxf(0.f, rs * rs - 4.f * a2))) * 0.5f;
	if (r <= r_plus || Sigma <= 1e-10f || fabsf(Delta) <= 1e-10f)
	{
		CState8 zero;
		zero.pos[0] = dt;
		zero.pos[1] = dr;
		zero.pos[2] = dtheta;
		zero.pos[3] = dphi;
		zero.vel[0] = zero.vel[1] = zero.vel[2] = zero.vel[3] = 0.f;
		return zero;
	}

	// Metric components
	float g_tt = -(1.f - rs * r / Sigma);
	float g_tphi = -(rs * spin * r * st2 / Sigma);
	float g_rr = Sigma / Delta;
	float g_thth = Sigma;
	float g_phiphi = st2 * (r2 + a2 + rs * a2 * r * st2 / Sigma);

	// Metric partial derivatives wrt r (index 1) and theta (index 2)
	float dSigma_dr = 2.f * r;
	float dSigma_dt = -2.f * a2 * st * ct;
	float dDelta_dr = 2.f * r - rs;

	float Sig2 = Sigma * Sigma;

	float dg_tt_dr = rs * (Sigma - r * dSigma_dr) / Sig2;
	float dg_tt_dt = -rs * r * dSigma_dt / Sig2;

	float dg_tp_dr =
		-(rs * spin * st2 / Sigma) + (rs * spin * r * st2 * dSigma_dr) / Sig2;
	float dg_tp_dt = -(2.f * rs * spin * r * st * ct / Sigma)
		- (2.f * rs * spin * a2 * r * st2 * st * ct) / Sig2;

	float Del2 = Delta * Delta;
	float dg_rr_dr = (dSigma_dr * Delta - Sigma * dDelta_dr) / Del2;
	float dg_rr_dt = dSigma_dt / Delta;

	float dg_thth_dr = dSigma_dr;
	float dg_thth_dt = dSigma_dt;

	float d_coupling_dr =
		rs * a2 * st2 / Sigma - (rs * a2 * r * st2 * dSigma_dr) / Sig2;
	float d_coupling_dt = (2.f * rs * a2 * r * st * ct / Sigma)
		+ (2.f * rs * a2 * a2 * r * st2 * st * ct) / Sig2;

	float dg_pp_dr = st2 * (2.f * r + d_coupling_dr);
	float coupling = rs * a2 * r * st2 / Sigma;
	float dg_pp_dt = 2.f * st * ct * (r2 + a2 + coupling) + st2 * d_coupling_dt;

	// dg[k][i][j]: only k=1 (r) and k=2 (theta) are non-zero
	float dg[4][4][4] = {};
	dg[1][0][0] = dg_tt_dr;
	dg[1][0][3] = dg_tp_dr;
	dg[1][1][1] = dg_rr_dr;
	dg[1][2][2] = dg_thth_dr;
	dg[1][3][0] = dg_tp_dr;
	dg[1][3][3] = dg_pp_dr;

	dg[2][0][0] = dg_tt_dt;
	dg[2][0][3] = dg_tp_dt;
	dg[2][1][1] = dg_rr_dt;
	dg[2][2][2] = dg_thth_dt;
	dg[2][3][0] = dg_tp_dt;
	dg[2][3][3] = dg_pp_dt;

	// Inverse metric (only non-zero blocks)
	float inv_g[4][4] = {};
	float det_tphi = g_tt * g_phiphi - g_tphi * g_tphi;
	if (fabsf(det_tphi) <= 1e-12f || fabsf(g_rr) <= 1e-12f
		|| fabsf(g_thth) <= 1e-12f)
	{
		CState8 zero;
		zero.pos[0] = dt;
		zero.pos[1] = dr;
		zero.pos[2] = dtheta;
		zero.pos[3] = dphi;
		zero.vel[0] = zero.vel[1] = zero.vel[2] = zero.vel[3] = 0.f;
		return zero;
	}
	inv_g[0][0] = g_phiphi / det_tphi;
	inv_g[0][3] = -g_tphi / det_tphi;
	inv_g[1][1] = 1.f / g_rr;
	inv_g[2][2] = 1.f / g_thth;
	inv_g[3][0] = -g_tphi / det_tphi;
	inv_g[3][3] = g_tt / det_tphi;

	// Christoffel symbols: gamma[mu][alpha][beta]
	float gamma[4][4][4] = {};
#pragma unroll
	for (int mu = 0; mu < 4; ++mu)
	{
#pragma unroll
		for (int alpha = 0; alpha < 4; ++alpha)
		{
#pragma unroll
			for (int beta = 0; beta < 4; ++beta)
			{
				float sum = 0.f;
#pragma unroll
				for (int sigma = 0; sigma < 4; ++sigma)
				{
					sum += inv_g[mu][sigma]
						* (dg[alpha][sigma][beta] + dg[beta][sigma][alpha]
						   - dg[sigma][alpha][beta]);
				}
				gamma[mu][alpha][beta] = 0.5f * sum;
			}
		}
	}

	float u[4] = { dt, dr, dtheta, dphi };
	float ddu[4] = { 0.f, 0.f, 0.f, 0.f };
#pragma unroll
	for (int alpha = 0; alpha < 4; ++alpha)
	{
#pragma unroll
		for (int beta = 0; beta < 4; ++beta)
		{
			float fac = u[alpha] * u[beta];
#pragma unroll
			for (int mu = 0; mu < 4; ++mu)
				ddu[mu] -= gamma[mu][alpha][beta] * fac;
		}
	}

	CState8 deriv;
	deriv.pos[0] = dt;
	deriv.pos[1] = dr;
	deriv.pos[2] = dtheta;
	deriv.pos[3] = dphi;
	deriv.vel[0] = ddu[0];
	deriv.vel[1] = ddu[1];
	deriv.vel[2] = ddu[2];
	deriv.vel[3] = ddu[3];
	return deriv;
}
