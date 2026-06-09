#include "camera/camera.hpp"
#include "core/antialiasing.hpp"
#include "doctest.h"
#include "physics/kerr_metric.hpp"

TEST_CASE("compute_gradient_mask: uniform image produces empty mask")
{
	Image image(3, 3);
	auto mask = compute_gradient_mask(image, 0.1);

	for (bool flagged : mask)
		CHECK(!flagged);
}

TEST_CASE("compute_gradient_mask: strong local contrast is detected")
{
	Image image(3, 3);
	image.set_pixel(1, 1, Vec3(1.0, 1.0, 1.0));

	auto mask = compute_gradient_mask(image, 0.5);
	int flagged = 0;
	for (bool is_flagged : mask)
	{
		if (is_flagged)
			flagged++;
	}

	CHECK(mask[1 * image.width + 1]);
	CHECK(flagged >= 5);
}

TEST_CASE("camera: integer sample matches centered double sample")
{
	Camera camera(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0), Vec3(0.0, 1.0, 0.0),
				  45.0, 1.0);

	Ray from_int = camera.generate_ray(3, 2, 8, 6);
	Ray from_double = camera.generate_ray(3.5, 2.5, 8, 6);

	CHECK(from_int.direction.x
		  == doctest::Approx(from_double.direction.x).epsilon(1e-12));
	CHECK(from_int.direction.y
		  == doctest::Approx(from_double.direction.y).epsilon(1e-12));
	CHECK(from_int.direction.z
		  == doctest::Approx(from_double.direction.z).epsilon(1e-12));
}

TEST_CASE("supersample_pixel: adaptive and non-adaptive paths both execute")
{
	Camera camera(Vec3(0.0, 0.0, 20.0), Vec3(0.0, 0.0, 1.0),
				  Vec3(0.0, 1.0, 0.0), 45.0, 1.0);
	KerrMetric metric{ 1.0, 5.0, 0.0 };
	DiskConfig disk{ 3.0 * metric.r_s,
					 12.0 * metric.r_s,
					 0.15,
					 0.0,
					 0.0,
					 0.0,
					 0.0,
					 0.0,
					 0.0,
					 0.0,
					 0.0 };
	double GM = 0.5 * metric.r_s;
	Skybox skybox;

	Vec3 fixed = supersample_pixel(0, 0, 2, 2, 2, camera, 8, 0.1, metric, disk,
								   GM, skybox, false);
	Vec3 adaptive = supersample_pixel(0, 0, 2, 2, 2, camera, 8, 0.1, metric,
									  disk, GM, skybox, true);

	CHECK(fixed.x == doctest::Approx(0.0));
	CHECK(fixed.y == doctest::Approx(0.0));
	CHECK(fixed.z == doctest::Approx(0.0));
	CHECK(adaptive.x == doctest::Approx(0.0));
	CHECK(adaptive.y == doctest::Approx(0.0));
	CHECK(adaptive.z == doctest::Approx(0.0));
}
