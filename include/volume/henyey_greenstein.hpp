#pragma once

#include <cmath>

inline double henyey_greenstein(double cos_theta, double g)
{
	double numerator = 1.0 - g * g;
	double denominator = std::pow(1.0 + g * g - 2.0 * g * cos_theta, 1.5);
	return (1.0 / (4.0 * M_PI)) * (numerator / denominator);
}