#pragma once

#include <algorithm>
#include <cmath>

#include "physics/kerr_metric.hpp"
#include "utils/ray.hpp"

inline bool is_captured(const Ray& ray, const KerrMetric& metric)
{
	// Capture iff the ray actually crosses the outer Kerr horizon r+.
	// Trusting the integrator here (rather than a predictive photon-orbit
	// test) avoids an asymmetric capture notch for spinning a != 0 holes.
	double r = sqrt(ray.origin.dot(ray.origin));
	double rs = metric.r_s;
	double a_max = 0.5 * rs - 1e-6;
	double a = std::clamp(metric.a, -a_max, a_max);
	double disc = std::max(0.0, rs * rs - 4.0 * a * a);
	double r_plus = 0.5 * (rs + std::sqrt(disc));
	const double eps = 1e-3 * rs;
	return r <= r_plus + eps;
}

inline bool is_escaped(const Ray& ray, const KerrMetric& metric)
{
	double r = sqrt(ray.origin.dot(ray.origin));
	if (r <= metric.r_max)
		return false;
	double radial_velocity = ray.origin.dot(ray.direction) / r;
	return radial_velocity > 0.0;
}
