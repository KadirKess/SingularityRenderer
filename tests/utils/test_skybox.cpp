#include <cmath>
#include <stdexcept>

#include "doctest.h"
#include "utils/skybox.hpp"

TEST_CASE("Skybox: unloaded returns black")
{
	Skybox sky;
	Vec3 c = sky.sample(Vec3(0.0, 0.0, 1.0));
	CHECK(c.x == doctest::Approx(0.0));
	CHECK(c.y == doctest::Approx(0.0));
	CHECK(c.z == doctest::Approx(0.0));
}

TEST_CASE("Skybox: is_loaded false before load")
{
	Skybox sky;
	CHECK(!sky.is_loaded());
}

TEST_CASE("Skybox: load fails gracefully on bad path")
{
	Skybox sky;
	CHECK_THROWS_AS(sky.load("/nonexistent/path.exr"), std::runtime_error);
}

TEST_CASE("Skybox: load succeeds on bundled asset")
{
	Skybox sky;
	REQUIRE_NOTHROW(sky.load("assets/skybox/skybox_8K.exr"));
	CHECK(sky.is_loaded());
}

TEST_CASE("Skybox: opposite directions give different colours")
{
	Skybox sky;
	sky.load("assets/skybox/skybox_8K.exr");

	Vec3 a = sky.sample(Vec3(1.0, 0.0, 0.0));
	Vec3 b = sky.sample(Vec3(-1.0, 0.0, 0.0));

	// Highly unlikely two antipodal directions map to identical HDR pixels.
	bool same = (a.x == doctest::Approx(b.x).epsilon(1e-3)
				 && a.y == doctest::Approx(b.y).epsilon(1e-3)
				 && a.z == doctest::Approx(b.z).epsilon(1e-3));
	CHECK(!same);
}

TEST_CASE("Skybox: sample returns finite non-negative values")
{
	Skybox sky;
	sky.load("assets/skybox/skybox_8K.exr");

	// Sample a handful of directions
	Vec3 dirs[] = {
		Vec3(1.0, 0.0, 0.0),  Vec3(0.0, 1.0, 0.0),	Vec3(0.0, 0.0, 1.0),
		Vec3(-1.0, 0.0, 0.0), Vec3(0.0, -1.0, 0.0), Vec3(0.0, 0.0, -1.0),
	};

	for (const auto& d : dirs)
	{
		Vec3 c = sky.sample(d);
		CHECK(std::isfinite(c.x));
		CHECK(std::isfinite(c.y));
		CHECK(std::isfinite(c.z));
		CHECK(c.x >= 0.0);
		CHECK(c.y >= 0.0);
		CHECK(c.z >= 0.0);
	}
}
