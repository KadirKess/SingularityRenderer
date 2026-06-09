#include "camera/trajectory.hpp"

#include <algorithm>

void Trajectory::add_keyframe(const CameraKeyframe& keyframe)
{
	keys.push_back(keyframe);
}

Vec3 Trajectory::catmull_rom(const Vec3& p0, const Vec3& p1, const Vec3& p2,
							 const Vec3& p3, double u)
{
	double u2 = u * u;
	double u3 = u2 * u;
	return 0.5
		* ((2.0 * p1) + (-p0 + p2) * u
		   + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
		   + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3);
}

double Trajectory::catmull_rom(double p0, double p1, double p2, double p3,
							   double u)
{
	double u2 = u * u;
	double u3 = u2 * u;
	return 0.5
		* ((2.0 * p1) + (-p0 + p2) * u
		   + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
		   + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3);
}

CameraKeyframe Trajectory::sample(double t) const
{
	if (keys.empty())
		return CameraKeyframe{ Vec3(0, 0, 0), Vec3(0, 0, -1), Vec3(0, 1, 0),
							   0.0, 90.0 };

	if (keys.size() == 1)
		return keys.front();

	t = std::clamp(t, keys.front().time, keys.back().time);

	// Find segment [i1, i2] such that keys[i1].time <= t <= keys[i2].time.
	size_t i2 = 1;
	for (; i2 < keys.size(); ++i2)
	{
		if (keys[i2].time >= t)
			break;
	}
	if (i2 >= keys.size())
		i2 = keys.size() - 1;
	size_t i1 = i2 - 1;

	// Neighbors for Catmull-Rom, clamped at the trajectory bounds.
	size_t i0 = (i1 == 0) ? i1 : i1 - 1;
	size_t i3 = (i2 + 1 >= keys.size()) ? i2 : i2 + 1;

	const CameraKeyframe& k0 = keys[i0];
	const CameraKeyframe& k1 = keys[i1];
	const CameraKeyframe& k2 = keys[i2];
	const CameraKeyframe& k3 = keys[i3];

	double dt = k2.time - k1.time;
	double alpha = (dt > 0.0) ? (t - k1.time) / dt : 0.0;

	CameraKeyframe result;
	result.pos = catmull_rom(k0.pos, k1.pos, k2.pos, k3.pos, alpha);
	result.target =
		catmull_rom(k0.target, k1.target, k2.target, k3.target, alpha);
	result.up = catmull_rom(k0.up, k1.up, k2.up, k3.up, alpha);
	result.fov = catmull_rom(k0.fov, k1.fov, k2.fov, k3.fov, alpha);
	result.time = t;
	return result;
}

Camera Trajectory::camera_at(double t, double aspect) const
{
	CameraKeyframe kf = sample(t);
	return Camera::look_at(kf.pos, kf.target, kf.up, kf.fov, aspect);
}
