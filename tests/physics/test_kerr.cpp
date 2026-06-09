#include <cmath>

#include "doctest.h"
#include "physics/kerr.hpp"
#include "physics/kerr_metric.hpp"

// Black hole parameters: rs=2, spin a=0.9 (sub-maximal, a_max = rs/2 = 1.0)
// KerrMetric field order: {r_s, r_max, a}
static constexpr double RS = 2.0;
static constexpr double A = 0.9;
static constexpr double R_MAX = 1000.0;

static const KerrMetric METRIC_KERR{ RS, R_MAX, A };
static const KerrMetric METRIC_SCHWARZ{ RS, R_MAX, 0.0 };

// Outer horizon: r_+ = (rs + sqrt(rs² - 4a²)) / 2 ≈ 1.436 for rs=2, a=0.9
static const double R_PLUS = (RS + std::sqrt(RS * RS - 4.0 * A * A)) / 2.0;

// Compute dt/dl from the Kerr null condition ds^2=0.
// Solves: g_tt*dt² + 2*g_tphi*dt*dphi + S = 0
// Only valid outside the ergosphere (g_tt < 0); returns positive (future) root.
static double kerr_dt(double r, double theta, double dr, double dtheta,
					  double dphi, double rs = RS, double a = A)
{
	double st = std::sin(theta);
	double ct = std::cos(theta);
	double a2 = a * a;
	double r2 = r * r;
	double Sig = r2 + a2 * ct * ct;
	double Del = r2 - rs * r + a2;

	double g_tt = -(1.0 - rs * r / Sig);
	double g_tphi = -rs * a * r * st * st / Sig;
	double g_rr = Sig / Del;
	double g_thth = Sig;
	double g_pp = st * st * (r2 + a2 + rs * a2 * r * st * st / Sig);

	double S = g_rr * dr * dr + g_thth * dtheta * dtheta + g_pp * dphi * dphi;
	double disc = std::sqrt((g_tphi * dphi) * (g_tphi * dphi) - g_tt * S);
	return (-g_tphi * dphi - disc) / g_tt;
}

static State8 make_kerr_state(double r, double theta, double dr, double dtheta,
							  double dphi, double rs = RS, double a = A)
{
	double dt = kerr_dt(r, theta, dr, dtheta, dphi, rs, a);
	return State8{ Vec4(0, r, theta, 0), Vec4(dt, dr, dtheta, dphi) };
}

TEST_CASE(
	"Kerr: equatorial plane confinement (theta=pi/2, dtheta=0 → ddtheta=0)")
{
	State8 state = make_kerr_state(10.0, M_PI / 2.0, -0.5, 0.0, 0.3);
	State8 deriv = kerr_geodesic(state, METRIC_KERR);

	CHECK(deriv.velocity.z == doctest::Approx(0.0).epsilon(1e-8));
}

TEST_CASE(
	"Kerr: frame dragging induces phi drift for radially infalling photon")
{
	// A photon with dphi=0 in Kerr acquires angular velocity due to frame
	// dragging (Γ^phi_{tr} ≠ 0 for a≠0). Same setup in Schwarzschild must give
	// ddphi=0.
	double r = 5.0;
	double theta = M_PI / 2.0;
	double dr = -1.0;

	State8 k_state = make_kerr_state(r, theta, dr, 0.0, 0.0, RS, A);
	State8 s_state = make_kerr_state(r, theta, dr, 0.0, 0.0, RS, 0.0);

	State8 k_deriv = kerr_geodesic(k_state, METRIC_KERR);
	State8 s_deriv = kerr_geodesic(s_state, METRIC_SCHWARZ);

	CHECK(s_deriv.velocity.w == doctest::Approx(0.0).epsilon(1e-10));
	CHECK(std::abs(k_deriv.velocity.w) > 1e-6);
}

TEST_CASE(
	"Kerr: prograde vs retrograde photon have asymmetric radial acceleration")
{
	// Schwarzschild: ddr is symmetric under dphi → -dphi (dphi only appears
	// squared). Kerr: g_tphi coupling changes dt via null condition, breaking
	// the symmetry.
	double r = 5.0;
	double theta = M_PI / 2.0;
	double dphi = 1.0;

	State8 k_pro = make_kerr_state(r, theta, 0.0, 0.0, dphi);
	State8 k_ret = make_kerr_state(r, theta, 0.0, 0.0, -dphi);
	State8 s_pro = make_kerr_state(r, theta, 0.0, 0.0, dphi, RS, 0.0);
	State8 s_ret = make_kerr_state(r, theta, 0.0, 0.0, -dphi, RS, 0.0);

	State8 dk_pro = kerr_geodesic(k_pro, METRIC_KERR);
	State8 dk_ret = kerr_geodesic(k_ret, METRIC_KERR);
	State8 ds_pro = kerr_geodesic(s_pro, METRIC_SCHWARZ);
	State8 ds_ret = kerr_geodesic(s_ret, METRIC_SCHWARZ);

	// Kerr: asymmetric
	CHECK(dk_pro.velocity.y
		  != doctest::Approx(dk_ret.velocity.y).epsilon(1e-6));

	// Schwarzschild: symmetric
	CHECK(ds_pro.velocity.y
		  == doctest::Approx(ds_ret.velocity.y).epsilon(1e-8));
}

TEST_CASE("Kerr: null condition ds²=0 is satisfied by initial state")
{
	double r = 8.0;
	double theta = M_PI / 3.0;
	double dr = -0.3;
	double dtheta = 0.05;
	double dphi = 0.4;

	State8 state = make_kerr_state(r, theta, dr, dtheta, dphi);

	double a2 = A * A;
	double ct = std::cos(theta);
	double st = std::sin(theta);
	double r2 = r * r;
	double Sig = r2 + a2 * ct * ct;
	double Del = r2 - RS * r + a2;

	double g_tt = -(1.0 - RS * r / Sig);
	double g_tphi = -RS * A * r * st * st / Sig;
	double g_rr = Sig / Del;
	double g_thth = Sig;
	double g_pp = st * st * (r2 + a2 + RS * a2 * r * st * st / Sig);

	double dt = state.velocity.x;
	double dr_ = state.velocity.y;
	double dth = state.velocity.z;
	double dph = state.velocity.w;

	double ds2 = g_tt * dt * dt + 2.0 * g_tphi * dt * dph + g_rr * dr_ * dr_
		+ g_thth * dth * dth + g_pp * dph * dph;

	CHECK(ds2 == doctest::Approx(0.0).epsilon(1e-10));
}

TEST_CASE("Kerr: acceleration is zero inside the outer horizon")
{
	double r_inside = R_PLUS * 0.9; // well inside r_+
	// State constructed directly (kerr_dt not valid inside ergosphere/horizon)
	State8 state{ Vec4(0, r_inside, M_PI / 2.0, 0), Vec4(1, -1, 0, 0) };
	State8 deriv = kerr_geodesic(state, METRIC_KERR);

	CHECK(deriv.velocity.x == doctest::Approx(0.0));
	CHECK(deriv.velocity.y == doctest::Approx(0.0));
	CHECK(deriv.velocity.z == doctest::Approx(0.0));
	CHECK(deriv.velocity.w == doctest::Approx(0.0));
}

TEST_CASE("Kerr: no NaN just outside the outer horizon")
{
	// Construct state directly (r is inside ergosphere where g_tt > 0,
	// so kerr_dt discriminant would be complex for typical spatial momenta).
	double r = R_PLUS * 1.01;
	State8 state{ Vec4(0, r, M_PI / 2.0, 0), Vec4(5.0, -0.5, 0.0, 2.0) };
	State8 deriv = kerr_geodesic(state, METRIC_KERR);

	CHECK(!std::isnan(deriv.velocity.x));
	CHECK(!std::isnan(deriv.velocity.y));
	CHECK(!std::isnan(deriv.velocity.z));
	CHECK(!std::isnan(deriv.velocity.w));
}

TEST_CASE("Kerr: flat space limit — acceleration vanishes at large r")
{
	double r = 1e6;
	State8 state = make_kerr_state(r, M_PI / 2.0, -1.0, 0.0, 0.0);
	State8 deriv = kerr_geodesic(state, METRIC_KERR);

	CHECK(deriv.velocity.y == doctest::Approx(0.0).epsilon(1e-3));
	CHECK(deriv.velocity.z == doctest::Approx(0.0).epsilon(1e-14));
	CHECK(deriv.velocity.w == doctest::Approx(0.0).epsilon(1e-14));
}

TEST_CASE("Kerr: stronger spin → stronger frame dragging")
{
	// For a purely radial photon, |ddphi| must grow with spin parameter a.
	double r = 5.0;
	double theta = M_PI / 2.0;
	double dr = -1.0;

	double a_low = 0.3;
	double a_high = 0.9;
	KerrMetric m_low{ RS, R_MAX, a_low };
	KerrMetric m_high{ RS, R_MAX, a_high };

	State8 s_low = make_kerr_state(r, theta, dr, 0.0, 0.0, RS, a_low);
	State8 s_high = make_kerr_state(r, theta, dr, 0.0, 0.0, RS, a_high);

	State8 d_low = kerr_geodesic(s_low, m_low);
	State8 d_high = kerr_geodesic(s_high, m_high);

	CHECK(std::abs(d_high.velocity.w) > std::abs(d_low.velocity.w));
}
