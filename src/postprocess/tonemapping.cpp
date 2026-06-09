#include "postprocess/tonemapping.hpp"

#include <algorithm>
#include <cmath>

double luminance(const Vec3& c)
{
	return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

Vec3 aces_filmic(Vec3 hdr)
{
	const double a = 2.51;
	const double b = 0.03;
	const double c = 2.43;
	const double d = 0.59;
	const double e = 0.14;

	Vec3 out;
	out.x = (hdr.x * (a * hdr.x + b)) / (hdr.x * (c * hdr.x + d) + e);
	out.y = (hdr.y * (a * hdr.y + b)) / (hdr.y * (c * hdr.y + d) + e);
	out.z = (hdr.z * (a * hdr.z + b)) / (hdr.z * (c * hdr.z + d) + e);
	return out;
}

Vec3 reinhard_extended(Vec3 hdr, float l_white)
{
	double L = luminance(hdr);
	if (L < 1e-10)
		return Vec3(0, 0, 0);
	double L_mapped = L * (1.0 + L / (l_white * l_white)) / (1.0 + L);
	return hdr * (L_mapped / L);
}

Vec3 gamma_correct(Vec3 linear, float gamma)
{
	Vec3 out;
	out.x = std::pow(std::clamp(linear.x, 0.0, 1.0), 1.0 / gamma);
	out.y = std::pow(std::clamp(linear.y, 0.0, 1.0), 1.0 / gamma);
	out.z = std::pow(std::clamp(linear.z, 0.0, 1.0), 1.0 / gamma);
	return out;
}

int to8bit(double x)
{
	return static_cast<int>(std::clamp(x, 0.0, 1.0) * 255.0 + 0.5);
}
