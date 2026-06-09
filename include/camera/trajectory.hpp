#pragma once

#include <vector>

#include "camera/camera.hpp"

struct CameraKeyframe
{
	Vec3 pos;
	Vec3 target;
	Vec3 up;
	double time;
	double fov;
};

class Trajectory
{
private:
	std::vector<CameraKeyframe> keys;

public:
	void add_keyframe(const CameraKeyframe& keyframe);

	CameraKeyframe sample(double t) const;

	Camera camera_at(double t, double aspect) const;

	static Vec3 catmull_rom(const Vec3& p0, const Vec3& p1, const Vec3& p2,
							const Vec3& p3, double u);

	static double catmull_rom(double p0, double p1, double p2, double p3,
							  double u);
};
