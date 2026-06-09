#pragma once

#include <string>
#include <vector>

#include "utils/vec3.hpp"

class Skybox
{
public:
	Skybox() = default;

	// Load equirectangular EXR. Throws std::runtime_error on failure.
	void load(const std::string& path);

	bool is_loaded() const
	{
		return !pixels_.empty();
	}
	int get_width() const
	{
		return width_;
	}
	int get_height() const
	{
		return height_;
	}
	const std::vector<float>& get_pixels() const
	{
		return pixels_;
	}

	// Sample skybox for a given normalised direction.
	// Returns black if not loaded.
	Vec3 sample(const Vec3& dir) const;

private:
	std::vector<float> pixels_; // RGBA floats, row-major
	int width_ = 0;
	int height_ = 0;

	Vec3 bilinear(double u, double v) const;
};
