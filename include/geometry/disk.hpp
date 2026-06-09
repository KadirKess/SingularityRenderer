#pragma once

#include "core/types.hpp"
#include "utils/vec3.hpp"

struct DiskConfig
{
	double r_inner; // ISCO (Innermost Stable Circular Orbit) radius
	double r_outer; // Outer edge of the disk
	double thickness; // Half-thickness of the disk

	double h0; // Scale height at r_inner
	double flare; // Flaring exponent (how thickness increases with radius)

	double noise_amplitude; // Amplitude of procedural noise for
							// density/temperature
	double noise_r_freq; // Radial frequency of noise (used as isotropic
						 // spatial scale; the disk density carves features
						 // in 3D so a separate azimuthal frequency is moot)
	double t_speed; // Temporal frequency of noise (for animation)

	double temp_noise_amplitude; // Amplitude of temperature noise
	double temp_noise_r_freq; // Radial frequency of temperature noise
	double temp_noise_phi_freq; // Azimuthal frequency of temperature noise

	// Demo flag: when true, disk_density returns base_r * outer_edge_fade only
	// (no Perlin/Worley/ridged/warp), and disk_temperature returns the radial
	// power law only. Used by the --no-noise demo step.
	bool no_noise = false;
};

bool disk_contains(const Vec3& pos, const DiskConfig& cfg);
double disk_temperature(double r, double phi, double t, const DiskConfig& cfg);
double disk_density(double r, double phi, double z, double t,
					const DiskConfig& cfg);
// Convert a temperature `T` to an RGB color for visualization
Vec3 temperature_to_color(double T);
// Sample the disk at position `pos`
DiskSample sample_disk(const Vec3& pos, const DiskConfig& cfg, double GM,
					   double t);
// Doppler function
double doppler_factor(const DiskSample& sample, const Vec3& ray_dir);
// Gaussian vertical falloff
double vertical_weight(double z, double r, const DiskConfig& cfg);
