#include "utils/skybox.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "tinyexr.h"

void Skybox::load(const std::string& path)
{
	float* out = nullptr;
	int width = 0, height = 0;
	const char* err = nullptr;

	int ret = LoadEXR(&out, &width, &height, path.c_str(), &err);
	if (ret != TINYEXR_SUCCESS)
	{
		std::string msg = err ? err : "unknown error";
		FreeEXRErrorMessage(err);
		throw std::runtime_error("Skybox::load failed for '" + path
								 + "': " + msg);
	}

	width_ = width;
	height_ = height;
	// LoadEXR returns RGBA (4 floats per pixel)
	pixels_.assign(out, out + static_cast<size_t>(width) * height * 4);
	free(out);
}

Vec3 Skybox::bilinear(double u, double v) const
{
	// Wrap u, clamp v
	u = u - std::floor(u);
	v = std::clamp(v, 0.0, 1.0);

	double fx = u * (width_ - 1);
	double fy = v * (height_ - 1);

	int x0 = static_cast<int>(fx);
	int y0 = static_cast<int>(fy);
	int x1 = std::min(x0 + 1, width_ - 1);
	int y1 = std::min(y0 + 1, height_ - 1);

	double tx = fx - x0;
	double ty = fy - y0;

	auto px = [&](int x, int y) -> Vec3 {
		int idx = (y * width_ + x) * 4;
		return Vec3(pixels_[idx], pixels_[idx + 1], pixels_[idx + 2]);
	};

	Vec3 c00 = px(x0, y0);
	Vec3 c10 = px(x1, y0);
	Vec3 c01 = px(x0, y1);
	Vec3 c11 = px(x1, y1);

	Vec3 top = c00 * (1.0 - tx) + c10 * tx;
	Vec3 bottom = c01 * (1.0 - tx) + c11 * tx;
	return top * (1.0 - ty) + bottom * ty;
}

Vec3 Skybox::sample(const Vec3& dir) const
{
	if (pixels_.empty())
		return Vec3(0.0, 0.0, 0.0);

	if (dir.dot(dir) < 1e-30)
		return Vec3(0.0, 0.0, 0.0);

	Vec3 d = dir.normalized();

	// Equirectangular: u from azimuth, v from polar angle
	// Convention: x=right, y=up, z=toward viewer
	double phi = std::atan2(d.x, d.z); // azimuth in (-pi, pi]
	double theta = std::acos(std::clamp(d.y, -1.0, 1.0)); // polar in [0, pi]

	double u = (phi + M_PI) / (2.0 * M_PI); // [0, 1)
	double v = theta / M_PI; // [0, 1]

	return bilinear(u, v);
}
