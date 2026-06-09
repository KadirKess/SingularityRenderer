#pragma once

#include "utils/ray.hpp"
#include "utils/vec3.hpp"

class Camera
{
private:
	Vec3 pos;
	Vec3 forward;
	Vec3 up;
	double fov; // in degrees
	double aspectRatio;

public:
	Camera(Vec3 pos, Vec3 forward, Vec3 up, double fov, double aspectRatio)
		: pos(pos)
		, forward(forward)
		, up(up)
		, fov(fov)
		, aspectRatio(aspectRatio)
	{}

	Ray generate_ray(double px, double py, int width, int height) const
	{
		double fov_rad = fov * M_PI / 180.0;
		double x = (2.0 * px / width - 1.0) * aspectRatio * tan(fov_rad / 2.0);
		double y = (1.0 - 2.0 * py / height) * tan(fov_rad / 2.0);

		Vec3 right = forward.cross(up).normalized();
		Vec3 up_basis = right.cross(forward).normalized();

		Vec3 ray_dir = (forward + right * x + up_basis * y).normalized();

		return Ray(pos, ray_dir);
	}

	Ray generate_ray(int px, int py, int width, int height) const
	{
		return generate_ray(px + 0.5, py + 0.5, width, height);
	}

	static Camera look_at(Vec3 pos, Vec3 target, Vec3 world_up, double fov,
						  double aspect)
	{
		Vec3 forward = (target - pos).normalized();
		Vec3 right = forward.cross(world_up).normalized();
		Vec3 up = right.cross(forward).normalized();
		return Camera(pos, forward, up, fov, aspect);
	}

	Vec3 get_position() const
	{
		return pos;
	}

	Vec3 get_forward() const
	{
		return forward;
	}

	Vec3 get_up() const
	{
		return up;
	}

	double get_fov() const
	{
		return fov;
	}
};