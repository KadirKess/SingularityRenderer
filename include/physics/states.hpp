#pragma once

#include "utils/vec4.hpp"

struct State8
{
	Vec4 position; // (t, r, theta, phi)
	Vec4 velocity; // (dt/dl, dr/dl, dtheta/dl, dphi/dl)

	State8 operator+(const State8& other) const
	{
		return State8{ position + other.position, velocity + other.velocity };
	}

	State8 operator*(double s) const
	{
		return State8{ position * s, velocity * s };
	}

	friend State8 operator*(double s, const State8& st)
	{
		return st * s;
	}
};