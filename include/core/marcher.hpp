#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>

#include "geometry/disk.hpp"
#include "physics/ray_state.hpp"
#include "physics/rk4.hpp"
#include "utils/ray.hpp"
#include "utils/skybox.hpp"
#include "utils/vec3.hpp"
#include "volume/henyey_greenstein.hpp"

struct MarchResult
{
	Vec3 color;
	double total_phi; // Total accumulated azimuthal angle
	int num_steps; // Number of integration steps taken
	uint8_t status; // 1 = captured, 2 = escaped, 4 = hit disk
	Vec3 final_dir; // Ray direction at termination
};

struct PhotonRingParams
{
	bool enabled = false;
	double base_boost = 0.75;
	double falloff = 1.0;
	int max_orders = 6;
};

constexpr double EMISSION_SCALE = 0.5;
constexpr double HG_G = 0.5;
constexpr double SCATTERING_STEP_SCALE = 2.0;
constexpr int PHOTON_FIXED_SUBSTEPS = 8;
constexpr int SCATTER_SAMPLES = 2;
constexpr uint8_t MARCH_STATUS_CAPTURED = 1;
constexpr uint8_t MARCH_STATUS_ESCAPED = 2;
constexpr uint8_t MARCH_STATUS_HIT_DISK = 4;

inline Vec3 apply_photon_ring_boost(const MarchResult& result,
									const PhotonRingParams& params)
{
	if (!params.enabled)
		return result.color;
	if ((result.status & MARCH_STATUS_ESCAPED) == 0)
		return result.color;

	int orders = static_cast<int>(std::floor(result.total_phi / (2.0 * M_PI)));
	orders = std::max(0, std::min(orders, params.max_orders));

	double gain = 1.0;
	for (int k = 0; k < orders; ++k)
		gain += params.base_boost * std::exp(-params.falloff * k);

	return result.color * gain;
}

inline MarchResult
march_detailed(const Ray& ray, int max_steps, double dl,
			   const KerrMetric& metric, const DiskConfig& disk, double GM,
			   const Skybox& skybox, bool adaptive = false,
			   bool multiple_scattering = false, double t = 0.0,
			   bool photon_sphere_substeps = true, bool no_curvature = false,
			   bool no_disk = false, bool no_doppler = false)
{
	thread_local std::mt19937 gen(std::random_device{}());
	thread_local std::uniform_real_distribution<> dis(-1.0, 1.0);

	Ray current = ray;
	double current_dl = dl;
	Vec3 L(0.0, 0.0, 0.0);
	double transmittance = 1.0;
	double total_phi = 0.0;
	double prev_phi = std::atan2(current.origin.y, current.origin.x);
	uint8_t status = 0; // 1 = captured, 2 = escaped, 4 = hit disk

	// Flat-space (no-curvature) demo path: walk a straight ray, still doing
	// volumetric emission through the disk if no_disk == false. No capture
	// since there is no horizon when gravity is off.
	if (no_curvature)
	{
		for (int i = 0; i < max_steps; ++i)
		{
			double r_now = current.origin.length();
			if (r_now > metric.r_max)
			{
				status |= 2;
				return { L + skybox.sample(current.direction) * transmittance,
						 0.0, i, status, current.direction };
			}

			current.origin = current.origin + current.direction * dl;

			if (!no_disk && disk_contains(current.origin, disk))
			{
				DiskSample sample = sample_disk(current.origin, disk, GM, t);
				double r = std::sqrt(current.origin.x * current.origin.x
									 + current.origin.y * current.origin.y);
				double vw = vertical_weight(current.origin.z, r, disk);
				double g = no_doppler
					? 1.0
					: doppler_factor(sample, current.direction);
				Vec3 emission_color =
					temperature_to_color(sample.temperature * g);
				double g4 = no_doppler ? 1.0 : (g * g * g * g);
				double effective_density = sample.density * vw;
				L = L
					+ emission_color
						* (effective_density * EMISSION_SCALE * g4
						   * transmittance * dl);
				transmittance *= std::exp(-effective_density * dl);
				status |= 4;
			}
		}
		return { L + skybox.sample(current.direction) * transmittance, 0.0,
				 max_steps, status, current.direction };
	}

	auto accumulate_phi = [&]() {
		double phi = std::atan2(current.origin.y, current.origin.x);
		double dphi =
			std::atan2(std::sin(phi - prev_phi), std::cos(phi - prev_phi));
		total_phi += std::abs(dphi);
		prev_phi = phi;
	};

	auto should_substep_photon_sphere = [&](double step_dl) {
		if (!photon_sphere_substeps)
		{
			return false;
		}
		double r_curr = current.origin.length();
		double r_trigger = PHOTON_SPHERE_TRIGGER_R_FACTOR * metric.r_s;
		if (r_curr < r_trigger)
		{
			return true;
		}
		Ray probe = rk4_step(current, step_dl, metric);
		return probe.origin.length() < r_trigger;
	};

	for (int i = 0; i < max_steps; ++i)
	{
		if (is_captured(current, metric))
		{
			status |= 1;
			return { L, total_phi, i, status, current.direction };
		}
		// Predictive capture inside the photon-sphere shell. The integrator
		// can't reliably reach r+ for rays asymptoting to the photon sphere;
		// they instead leak out via is_escaped and paint skybox stars through
		// the silhouette. So once a ray is inside 1.5*rs (the spin-invariant
		// Schwarzschild photon radius) and moving inward, declare it captured.
		{
			double r_now = current.origin.length();
			if (r_now < 1.5 * metric.r_s
				&& current.origin.dot(current.direction) < 0.0)
			{
				status |= 1;
				return { L, total_phi, i, status, current.direction };
			}
		}
		if (is_escaped(current, metric))
		{
			status |= 2;
			return { L + skybox.sample(current.direction) * transmittance,
					 total_phi, i, status, current.direction };
		}

		double step_size = dl;
		if (adaptive)
		{
			double r_curr = std::sqrt(current.origin.x * current.origin.x
									  + current.origin.y * current.origin.y);
			double h_curr =
				disk.h0 * std::pow(r_curr / disk.r_inner, disk.flare);
			double dist_to_plane =
				std::max(std::abs(current.origin.z) - 3.5 * h_curr, 0.0);
			step_size = std::min(current_dl, std::max(dist_to_plane, dl));

			if (should_substep_photon_sphere(step_size))
			{
				double sub_dl =
					step_size / static_cast<double>(PHOTON_FIXED_SUBSTEPS);
				for (int sub = 0; sub < PHOTON_FIXED_SUBSTEPS; ++sub)
				{
					auto [next_ray, next_dl] =
						rk4_adaptive_step(current, sub_dl, metric, 1e-4, 1e-3,
										  2.0, photon_sphere_substeps);
					current_dl = next_dl;
					current = next_ray;
					accumulate_phi();
				}
			}
			else
			{
				auto [next_ray, next_dl] =
					rk4_adaptive_step(current, step_size, metric, 1e-4, 1e-3,
									  2.0, photon_sphere_substeps);
				current_dl = next_dl;
				current = next_ray;
				accumulate_phi();
			}
		}
		else
		{
			if (should_substep_photon_sphere(dl))
			{
				double sub_dl = dl / static_cast<double>(PHOTON_FIXED_SUBSTEPS);
				for (int sub = 0; sub < PHOTON_FIXED_SUBSTEPS; ++sub)
				{
					current = rk4_step(current, sub_dl, metric);
					accumulate_phi();
				}
			}
			else
			{
				current = rk4_step(current, dl, metric);
				accumulate_phi();
			}
		}

		if (!no_disk && disk_contains(current.origin, disk))
		{
			DiskSample sample = sample_disk(current.origin, disk, GM, t);
			double r = std::sqrt(current.origin.x * current.origin.x
								 + current.origin.y * current.origin.y);
			double vw = vertical_weight(current.origin.z, r, disk);
			double g =
				no_doppler ? 1.0 : doppler_factor(sample, current.direction);
			Vec3 emission_color = temperature_to_color(sample.temperature * g);
			double g4 = no_doppler ? 1.0 : (g * g * g * g);
			double effective_density = sample.density * vw;
			L = L
				+ emission_color
					* (effective_density * EMISSION_SCALE * g4 * transmittance
					   * step_size);
			transmittance *= std::exp(-effective_density * step_size);
			status |= 4;

			// Multiple scattering for volumetric rendering
			if (multiple_scattering)
			{
				Vec3 accumulation(0, 0, 0);

				for (int s = 0; s < SCATTER_SAMPLES; ++s)
				{
					Vec3 rand_dir(dis(gen), dis(gen), dis(gen));
					if (rand_dir.length() == 0.0)
					{
						continue;
					}
					rand_dir = rand_dir.normalized();
					double cos_theta =
						rand_dir.dot(current.direction.normalized());
					cos_theta = std::clamp(cos_theta, -1.0, 1.0);
					Vec3 sec_pos = current.origin
						+ rand_dir * (step_size * SCATTERING_STEP_SCALE);
					DiskSample sec = sample_disk(sec_pos, disk, GM, t);
					double phase = henyey_greenstein(cos_theta, HG_G);
					accumulation += temperature_to_color(sec.temperature)
						* (sec.density * EMISSION_SCALE * phase * transmittance
						   * step_size);
				}

				L = L + accumulation;
			}
		}
	}

	// Photon-sphere timeout backstop: if max_steps runs out while the ray is
	// still trapped near the BH (typically asymptoting to the photon sphere),
	// treat it as captured rather than letting the fallback paint skybox.
	// Without this guard, rays at impact parameters near b_c spiral N times
	// before timing out and exit in discrete directions, producing the
	// structured pinprick-stars-through-the-silhouette pattern.
	if (current.origin.length() < 1.5 * metric.r_s)
	{
		return { L, total_phi, max_steps, static_cast<uint8_t>(status | 1),
				 current.direction };
	}
	return {
		L + skybox.sample(current.direction) * transmittance,
		total_phi,
		max_steps,
		status,
		current.direction,
	};
}

inline Vec3 march(const Ray& ray, int max_steps, double dl,
				  const KerrMetric& metric, const DiskConfig& disk, double GM,
				  const Skybox& skybox, bool adaptive = false,
				  bool multiple_scattering = false, double t = 0.0,
				  bool photon_sphere_substeps = true, bool no_curvature = false,
				  bool no_disk = false, bool no_doppler = false)
{
	return march_detailed(ray, max_steps, dl, metric, disk, GM, skybox,
						  adaptive, multiple_scattering, t,
						  photon_sphere_substeps, no_curvature, no_disk,
						  no_doppler)
		.color;
}

inline Vec3 march_with_photon_ring(
	const Ray& ray, int max_steps, double dl, const KerrMetric& metric,
	const DiskConfig& disk, double GM, const Skybox& skybox,
	bool adaptive = false, bool multiple_scattering = false, double t = 0.0,
	bool photon_sphere_substeps = true,
	const PhotonRingParams& photon_ring_params = PhotonRingParams{},
	bool no_curvature = false, bool no_disk = false, bool no_doppler = false)
{
	MarchResult result =
		march_detailed(ray, max_steps, dl, metric, disk, GM, skybox, adaptive,
					   multiple_scattering, t, photon_sphere_substeps,
					   no_curvature, no_disk, no_doppler);
	return apply_photon_ring_boost(result, photon_ring_params);
}
