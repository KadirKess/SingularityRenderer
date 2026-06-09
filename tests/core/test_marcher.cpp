#include <cmath>

#include "core/marcher.hpp"
#include "doctest.h"

static double luminance(const Vec3& c)
{
	return c.x + c.y + c.z;
}

TEST_CASE("march: direct emission inside disk is finite")
{
	KerrMetric metric{ 1.0, 200.0, 0.0 };
	DiskConfig disk{ 3.0, 20.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
	double GM = 0.5;
	Skybox skybox;
	Ray ray(Vec3(8.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0));

	Vec3 L = march(ray, 32, 0.05, metric, disk, GM, skybox, false, false);

	CHECK(std::isfinite(L.x));
	CHECK(std::isfinite(L.y));
	CHECK(std::isfinite(L.z));
	CHECK(L.x >= 0.0);
	CHECK(L.y >= 0.0);
	CHECK(L.z >= 0.0);
	CHECK(luminance(L) > 0.0);
}

TEST_CASE("march: multiple scattering increases radiance")
{
	KerrMetric metric{ 1.0, 200.0, 0.0 };
	DiskConfig disk{ 3.0, 20.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
	double GM = 0.5;
	Skybox skybox;
	Ray ray(Vec3(8.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0));

	Vec3 L_direct =
		march(ray, 32, 0.05, metric, disk, GM, skybox, false, false);
	Vec3 L_scattered =
		march(ray, 32, 0.05, metric, disk, GM, skybox, false, true);

	CHECK(std::isfinite(L_scattered.x));
	CHECK(std::isfinite(L_scattered.y));
	CHECK(std::isfinite(L_scattered.z));
	CHECK(L_scattered.x + 1e-12 >= L_direct.x);
	CHECK(L_scattered.y + 1e-12 >= L_direct.y);
	CHECK(L_scattered.z + 1e-12 >= L_direct.z);
	CHECK(luminance(L_scattered) + 1e-12 >= luminance(L_direct));
}

TEST_CASE("march: photon sphere substeps toggle affects near-threshold rays")
{
	KerrMetric metric{ 1.0, 200.0, 0.0 };
	DiskConfig disk{ 3.0, 20.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
	double GM = 0.5;
	Skybox skybox;
	Ray ray(Vec3(1.59, 0.0, 0.0), Vec3(-0.05, 1.0, 0.0).normalized());

	MarchResult without_substeps = march_detailed(
		ray, 128, 0.2, metric, disk, GM, skybox, false, false, 0.0, false);
	MarchResult with_substeps = march_detailed(ray, 128, 0.2, metric, disk, GM,
											   skybox, false, false, 0.0, true);

	CHECK(std::isfinite(without_substeps.total_phi));
	CHECK(std::isfinite(with_substeps.total_phi));
	CHECK(std::abs(without_substeps.total_phi - with_substeps.total_phi)
		  > 1e-7);
}