#pragma once

inline constexpr double PHOTON_SPHERE_TRIGGER_R_FACTOR = 1.6;

struct KerrMetric
{
	double r_s; // Schwarzschild radius
	double r_max; // Maximum radius for integration (beyond which we consider
				  // the ray escaped)
	double a; // Spin parameter (0 for Schwarzschild, up to r_s/2 for extremal
			  // Kerr)
};
