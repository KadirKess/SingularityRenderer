#include <algorithm>
#include <cmath>

#include "doctest.h"
#include "geometry/disk.hpp"
#include "procedural/noise.hpp"

TEST_CASE("perlin noise stays within expected amplitude")
{
	double max_abs = 0.0;

	for (int iy = 0; iy <= 200; ++iy)
	{
		for (int ix = 0; ix <= 200; ++ix)
		{
			double x = -8.0 + 16.0 * (static_cast<double>(ix) / 200.0);
			double y = -8.0 + 16.0 * (static_cast<double>(iy) / 200.0);
			double v = perlin_noise(x, y);
			max_abs = std::max(max_abs, std::abs(v));
		}
	}

	CHECK(max_abs <= 1.0);
}

TEST_CASE("disk noise is continuous across angular seam")
{
	DiskConfig disk{
		3.0, 12.0, 0.15, 0.15, 0.75, 0.6, 0.4, 0.1, 0.3, 0.6, 5.0,
	};

	constexpr double PI = 3.14159265358979323846;
	const double eps = 1e-6;
	const double r = 6.0;
	const double t = 0.0;

	double density_left = disk_density(r, PI - eps, 0.0, t, disk);
	double density_right = disk_density(r, -PI + eps, 0.0, t, disk);
	double temp_left = disk_temperature(r, PI - eps, t, disk);
	double temp_right = disk_temperature(r, -PI + eps, t, disk);

	CHECK(std::abs(density_left - density_right) < 1e-3);
	CHECK(std::abs(temp_left - temp_right) < 5.0);
}
