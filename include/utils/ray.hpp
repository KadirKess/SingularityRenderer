#pragma once

#include "utils/vec3.hpp"

class Ray
{
public:
	Vec3 origin;
	Vec3 direction;

	double t;
	double dt_lambda;

	Ray(const Vec3& origin, const Vec3& direction, double t = 0.0,
		double dt_lambda = 0.0)
		: origin(origin)
		, direction(direction)
		, t(t)
		, dt_lambda(dt_lambda)
	{}
};
