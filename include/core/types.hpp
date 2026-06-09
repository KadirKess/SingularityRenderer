#pragma once

#include "utils/vec3.hpp"

struct DiskSample
{
	Vec3 pos;
	Vec3 velocity;
	float density;
	float temperature;
};