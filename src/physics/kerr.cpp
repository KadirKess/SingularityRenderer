#include "physics/kerr.hpp"

#include <algorithm>
#include <cmath>

State8 kerr_geodesic(const State8& state, const KerrMetric& metric)
{
	double r = state.position.y;
	double theta = state.position.z;

	double dt = state.velocity.x;
	double dr = state.velocity.y;
	double dtheta = state.velocity.z;
	double dphi = state.velocity.w;

	double rs = metric.r_s;
	double a_max = 0.5 * rs - 1e-6;
	double spin = std::clamp(metric.a, -a_max, a_max);
	double a2 = spin * spin;
	double r2 = r * r;

	double st = std::sin(theta);
	double ct = std::cos(theta);
	double st2 = st * st;
	double ct2 = ct * ct;

	// Boyer-Lindquist variables
	double Sigma = r2 + a2 * ct2;
	double Delta = r2 - rs * r + a2;

	// Guard against horizon singularity
	double r_plus = (rs + std::sqrt(std::max(0.0, rs * rs - 4.0 * a2))) / 2.0;
	if (r <= r_plus)
	{
		return State8{ Vec4(dt, dr, dtheta, dphi), Vec4(0, 0, 0, 0) };
	}

	if (Sigma <= 1e-12 || std::abs(Delta) <= 1e-12)
	{
		return State8{ Vec4(dt, dr, dtheta, dphi), Vec4(0, 0, 0, 0) };
	}

	// Metric components in Boyer-Lindquist coordinates, signature (-,+,+,+)
	double g_tt = -(1.0 - rs * r / Sigma);
	double g_tphi = -(rs * spin * r * st2 / Sigma);
	double g_rr = Sigma / Delta;
	double g_thetatheta = Sigma;
	double g_phiphi = st2 * (r2 + a2 + rs * a2 * r * st2 / Sigma);

	// Partial derivatives wrt r and theta of non-zero metric components
	double dSigma_dr = 2.0 * r;
	double dSigma_dtheta = -2.0 * a2 * st * ct;
	double dDelta_dr = 2.0 * r - rs;

	double dg_tt_dr = rs * (Sigma - r * dSigma_dr) / (Sigma * Sigma);
	double dg_tt_dtheta = -rs * r * dSigma_dtheta / (Sigma * Sigma);

	double dg_tphi_dr = -(rs * spin * st2 / Sigma)
		+ (rs * spin * r * st2 * dSigma_dr) / (Sigma * Sigma);
	double dg_tphi_dtheta = -(2.0 * rs * spin * r * st * ct / Sigma)
		- (2.0 * rs * spin * a2 * r * st2 * st * ct) / (Sigma * Sigma);

	double dg_rr_dr = (dSigma_dr * Delta - Sigma * dDelta_dr) / (Delta * Delta);
	double dg_rr_dtheta = dSigma_dtheta / Delta;

	double dg_thetatheta_dr = dSigma_dr;
	double dg_thetatheta_dtheta = dSigma_dtheta;

	double d_coupling_dr = rs * a2 * st2 / Sigma
		- (rs * a2 * r * st2 * dSigma_dr) / (Sigma * Sigma);
	double d_coupling_dtheta = (2.0 * rs * a2 * r * st * ct / Sigma)
		+ (2.0 * rs * a2 * a2 * r * st2 * st * ct) / (Sigma * Sigma);

	double dg_phiphi_dr = st2 * (2.0 * r + d_coupling_dr);
	double coupling = rs * a2 * r * st2 / Sigma;
	double dg_phiphi_dtheta =
		2.0 * st * ct * (r2 + a2 + coupling) + st2 * d_coupling_dtheta;

	double g[4][4] = {};
	g[0][0] = g_tt;
	g[0][3] = g_tphi;
	g[1][1] = g_rr;
	g[2][2] = g_thetatheta;
	g[3][0] = g_tphi;
	g[3][3] = g_phiphi;

	// dg[k][i][j] = partial_k g_ij, where k=1 -> r, k=2 -> theta.
	double dg[4][4][4] = {};

	dg[1][0][0] = dg_tt_dr;
	dg[1][0][3] = dg_tphi_dr;
	dg[1][1][1] = dg_rr_dr;
	dg[1][2][2] = dg_thetatheta_dr;
	dg[1][3][0] = dg_tphi_dr;
	dg[1][3][3] = dg_phiphi_dr;

	dg[2][0][0] = dg_tt_dtheta;
	dg[2][0][3] = dg_tphi_dtheta;
	dg[2][1][1] = dg_rr_dtheta;
	dg[2][2][2] = dg_thetatheta_dtheta;
	dg[2][3][0] = dg_tphi_dtheta;
	dg[2][3][3] = dg_phiphi_dtheta;

	// Symmetry g_ij = g_ji and therefore partial_k g_ij = partial_k g_ji.
	dg[1][3][0] = dg[1][0][3];
	dg[2][3][0] = dg[2][0][3];

	// Inverse metric: only the (t,phi) block is non-diagonal.
	double inv_g[4][4] = {};
	double det_tphi = g_tt * g_phiphi - g_tphi * g_tphi;
	if (std::abs(det_tphi) <= 1e-14 || std::abs(g_rr) <= 1e-14
		|| std::abs(g_thetatheta) <= 1e-14)
	{
		return State8{ Vec4(dt, dr, dtheta, dphi), Vec4(0, 0, 0, 0) };
	}

	inv_g[0][0] = g_phiphi / det_tphi;
	inv_g[0][3] = -g_tphi / det_tphi;
	inv_g[1][1] = 1.0 / g_rr;
	inv_g[2][2] = 1.0 / g_thetatheta;
	inv_g[3][0] = -g_tphi / det_tphi;
	inv_g[3][3] = g_tt / det_tphi;

	double gamma[4][4][4] = {};
	for (int mu = 0; mu < 4; ++mu)
	{
		for (int alpha = 0; alpha < 4; ++alpha)
		{
			for (int beta = 0; beta < 4; ++beta)
			{
				double sum = 0.0;
				for (int sigma = 0; sigma < 4; ++sigma)
				{
					sum += inv_g[mu][sigma]
						* (dg[alpha][sigma][beta] + dg[beta][sigma][alpha]
						   - dg[sigma][alpha][beta]);
				}
				gamma[mu][alpha][beta] = 0.5 * sum;
			}
		}
	}

	double u[4] = { dt, dr, dtheta, dphi };

	double ddt = 0.0;
	double ddr = 0.0;
	double ddtheta = 0.0;
	double ddphi = 0.0;

	for (int alpha = 0; alpha < 4; ++alpha)
	{
		for (int beta = 0; beta < 4; ++beta)
		{
			double factor = u[alpha] * u[beta];
			ddt -= gamma[0][alpha][beta] * factor;
			ddr -= gamma[1][alpha][beta] * factor;
			ddtheta -= gamma[2][alpha][beta] * factor;
			ddphi -= gamma[3][alpha][beta] * factor;
		}
	}

	State8 deriv;
	deriv.position = Vec4(dt, dr, dtheta, dphi);
	deriv.velocity = Vec4(ddt, ddr, ddtheta, ddphi);
	return deriv;
}