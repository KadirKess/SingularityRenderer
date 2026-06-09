#include <cmath>

#include "core/marcher.hpp"
#include "doctest.h"

TEST_CASE("photon ring boost: disabled mode is a no-op")
{
	MarchResult result{ Vec3(1.0, 2.0, 3.0), 10.0 * M_PI, 0,
						MARCH_STATUS_ESCAPED, Vec3(0.0, 1.0, 0.0) };
	PhotonRingParams params;
	params.enabled = false;

	Vec3 boosted = apply_photon_ring_boost(result, params);

	CHECK(boosted.x == doctest::Approx(result.color.x));
	CHECK(boosted.y == doctest::Approx(result.color.y));
	CHECK(boosted.z == doctest::Approx(result.color.z));
}

TEST_CASE("photon ring boost: requires escaped rays")
{
	MarchResult result{ Vec3(0.8, 0.6, 0.4), 12.0 * M_PI, 0, 0,
						Vec3(0.0, 1.0, 0.0) };
	PhotonRingParams params;
	params.enabled = true;
	params.base_boost = 1.0;
	params.falloff = 0.0;
	params.max_orders = 6;

	Vec3 boosted = apply_photon_ring_boost(result, params);

	CHECK(boosted.x == doctest::Approx(result.color.x));
	CHECK(boosted.y == doctest::Approx(result.color.y));
	CHECK(boosted.z == doctest::Approx(result.color.z));
}

TEST_CASE("photon ring boost: applies expected multi-order gain")
{
	MarchResult result{ Vec3(1.0, 2.0, 4.0), 5.3 * (2.0 * M_PI), 0,
						MARCH_STATUS_ESCAPED, Vec3(0.0, 1.0, 0.0) };
	PhotonRingParams params;
	params.enabled = true;
	params.base_boost = 0.5;
	params.falloff = 0.2;
	params.max_orders = 3;

	double expected_gain = 1.0;
	for (int k = 0; k < params.max_orders; ++k)
		expected_gain += params.base_boost * std::exp(-params.falloff * k);

	Vec3 boosted = apply_photon_ring_boost(result, params);

	CHECK(boosted.x == doctest::Approx(result.color.x * expected_gain));
	CHECK(boosted.y == doctest::Approx(result.color.y * expected_gain));
	CHECK(boosted.z == doctest::Approx(result.color.z * expected_gain));
}
