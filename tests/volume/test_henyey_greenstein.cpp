#include <cmath>

#include "doctest.h"
#include "volume/henyey_greenstein.hpp"

TEST_CASE("henyey_greenstein: isotropic when g is zero")
{
	const double expected = 1.0 / (4.0 * std::acos(-1.0));
	CHECK(henyey_greenstein(-1.0, 0.0) == doctest::Approx(expected));
	CHECK(henyey_greenstein(-0.25, 0.0) == doctest::Approx(expected));
	CHECK(henyey_greenstein(0.5, 0.0) == doctest::Approx(expected));
	CHECK(henyey_greenstein(1.0, 0.0) == doctest::Approx(expected));
}

TEST_CASE("henyey_greenstein: forward anisotropy for positive g")
{
	const double g = 0.8;
	const double p_backward = henyey_greenstein(-1.0, g);
	const double p_side = henyey_greenstein(0.0, g);
	const double p_forward = henyey_greenstein(1.0, g);

	CHECK(p_forward > p_side);
	CHECK(p_side > p_backward);
}

TEST_CASE("henyey_greenstein: back anisotropy for negative g")
{
	const double g = -0.8;
	const double p_backward = henyey_greenstein(-1.0, g);
	const double p_side = henyey_greenstein(0.0, g);
	const double p_forward = henyey_greenstein(1.0, g);

	CHECK(p_backward > p_side);
	CHECK(p_side > p_forward);
}

TEST_CASE("henyey_greenstein: integrates to one over sphere")
{
	const double g = 0.8;
	const int n = 40000;
	const double dmu = 2.0 / static_cast<double>(n);
	double integral_mu = 0.0;

	for (int i = 0; i < n; ++i)
	{
		double mu = -1.0 + (i + 0.5) * dmu;
		integral_mu += henyey_greenstein(mu, g) * dmu;
	}

	double integral_sphere = 2.0 * std::acos(-1.0) * integral_mu;
	CHECK(integral_sphere == doctest::Approx(1.0).epsilon(1e-3));
}