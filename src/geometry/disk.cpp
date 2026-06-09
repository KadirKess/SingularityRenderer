#include "geometry/disk.hpp"

#include <algorithm>
#include <cmath>

#include "procedural/noise.hpp"
#include "procedural/worley.hpp"

static double scale_height(double r, const DiskConfig& cfg)
{
	return cfg.h0 * std::pow(r / cfg.r_inner, cfg.flare);
}

static Vec3 noise_space_coords(double r, double phi, double angular_phase)
{
	double x = r * std::cos(phi);
	double y = r * std::sin(phi);
	double c = std::cos(angular_phase);
	double s = std::sin(angular_phase);
	return Vec3(c * x - s * y, s * x + c * y, 0.0);
}

bool disk_contains(const Vec3& pos, const DiskConfig& cfg)
{
	double r = std::sqrt(pos.x * pos.x + pos.y * pos.y);
	// Extend outer boundary by 10% to allow wispy material past the nominal
	// edge; the density function fades it out smoothly via outer_edge_fade.
	if (r < cfg.r_inner || r > cfg.r_outer * 1.10)
	{
		return false;
	}
	double h = scale_height(r, cfg);
	// Slightly extended envelope so the volumetric integrator captures
	// wisps that puff above and below the geometric mid-plane.
	return std::abs(pos.z) < 3.5 * h;
}

double disk_temperature(double r, double phi, double t, const DiskConfig& cfg)
{
	constexpr double T_max =
		7000.0; // Maximum temperature at the inner edge (in K)
	double base = T_max * std::pow(r / cfg.r_inner, -0.75);
	if (cfg.no_noise)
		return base;
	Vec3 uv = noise_space_coords(r, phi, cfg.t_speed * t);
	double n = fbm_normalized(cfg.temp_noise_r_freq * uv.x,
							  cfg.temp_noise_phi_freq * uv.y, 6, 2.0, 0.5);
	return base * (1.0 + cfg.temp_noise_amplitude * (2.0 * n - 1.0));
}

// Linear remap helper: rescales `v` from [in_lo, in_hi] to [out_lo, out_hi].
// This is the operator behind Schneider's "Nubis" cloud erosion -- non-linear
// rescaling carves wisps out of a base shape, while plain multiplication or
// subtraction smooths them away.
static inline double remap(double v, double in_lo, double in_hi, double out_lo,
						   double out_hi)
{
	double denom = in_hi - in_lo;
	if (std::abs(denom) < 1e-9)
	{
		return out_lo;
	}
	return out_lo + (v - in_lo) * (out_hi - out_lo) / denom;
}

// Fake 3D Perlin fbm: average three 2D fbm slices in orthogonal coordinate
// pairs so the result varies in all three axes. Cheaper than implementing a
// proper 3D Perlin and good enough as the "soft" component of Perlin-Worley.
static double perlin_fbm3(double x, double y, double z)
{
	double a = fbm_normalized(x, y, 5, 2.0, 0.5);
	// The cross-terms (x*0.3, y*0.3) keep both slices varying in their second
	// axis at z~0; without them the disk shows a visible + pattern face-on.
	double b = fbm_normalized(y + 19.7, z + x * 0.3 + 31.3, 5, 2.0, 0.5);
	double c = fbm_normalized(x + 47.1, z + y * 0.3 + 11.9, 5, 2.0, 0.5);
	return (a + b + c) / 3.0;
}

// Ridged multifractal: produces sharp filament-like ridges instead of the
// rounded blobs of standard fbm. Used to add bright streaks reminiscent of
// the shocks visible in Gargantua's accretion disk under Doppler beaming.
static double ridged_fbm3(double x, double y, double z, int octaves)
{
	double sum = 0.0;
	double amp = 0.5;
	double freq = 1.0;
	double norm = 0.0;
	for (int i = 0; i < octaves; ++i)
	{
		// Average two slices to get cheap z-variation.
		double p1 = fbm_normalized(x * freq, y * freq, 1, 2.0, 0.5);
		// Same fix as perlin_fbm3: add x*0.3 so the YZ slice varies with x
		// at z=0 instead of producing horizontal-only stripes.
		double p2 = fbm_normalized(y * freq + 5.1, z * freq + x * 0.3 + 7.3, 1,
								   2.0, 0.5);
		double p = 0.5 * (p1 + p2);
		double ridge = 1.0 - std::abs(2.0 * p - 1.0);
		sum += amp * ridge * ridge;
		norm += amp;
		freq *= 2.03;
		amp *= 0.55;
	}
	return std::clamp(sum / norm, 0.0, 1.0);
}

// Noisy fade for the outer disk edge (r from ~70% of r_outer to 110% r_outer).
// Returns a [0,1] multiplier: 1 deep inside, decays to 0 at the extended edge
// with angular gaps and fine wisps so the boundary is subtly frayed.
static double outer_edge_fade(double r, double phi, double t,
							  const DiskConfig& cfg)
{
	constexpr double FADE_INNER_FRAC = 0.70;
	constexpr double FADE_OUTER_FRAC = 1.10;
	double r_start = cfg.r_outer * FADE_INNER_FRAC;
	double r_end = cfg.r_outer * FADE_OUTER_FRAC;

	if (r <= r_start)
		return 1.0;
	if (r > r_end)
		return 0.0;

	double ft = (r - r_start) / (r_end - r_start);
	ft = std::clamp(ft, 0.0, 1.0);
	double base = 1.0 - ft * ft * (3.0 - 2.0 * ft); // smoothstep 1 -> 0

	Vec3 uv = noise_space_coords(r, phi, cfg.t_speed * t);
	double ux = uv.x * cfg.noise_r_freq * 0.28;
	double uy = uv.y * cfg.noise_r_freq * 0.28;

	// Low-frequency angular structure: 3-5 gentle gaps around the rim.
	double n_gap = fbm_normalized(ux, uy, 4, 2.0, 0.5);
	double gap_factor = std::clamp((n_gap - 0.32) / (0.68 - 0.32), 0.0, 1.0);

	// Fine-scale wisps poking through the sparse zones.
	double n_wisp = fbm_normalized(ux * 1.8 + 9.4, uy * 1.8 + 2.6, 3, 2.0, 0.5);
	double wisp_factor = std::clamp((n_wisp - 0.52) / 0.48, 0.0, 1.0);

	double edge_factor = std::max(gap_factor, wisp_factor * 0.45);
	return base * edge_factor;
}

double disk_density(double r, double phi, double z, double t,
					const DiskConfig& cfg)
{
	// Radial power-law base. Exponent -1.5 (less aggressive than the
	// thin-disk -2 profile) keeps outer regions visibly opaque rather
	// than fading to transparent gas.
	double base_r = std::pow(r / cfg.r_inner, -1.5);

	if (cfg.no_noise)
	{
		double smooth = base_r * outer_edge_fade(r, phi, t, cfg);
		return std::clamp(smooth, 0.0, 1.0);
	}

	// Sample-space coordinates (Cartesian, time-rotated for orbital motion).
	Vec3 uv = noise_space_coords(r, phi, cfg.t_speed * t);
	double fr = cfg.noise_r_freq;

	// Single isotropic spatial scale, applied uniformly so features are
	// consistent in (x, y, z).
	double f_low = 0.85 * fr; // Cloud body -- between v1 (0.6) and v2 (1.1)
	double f_med = 1.7 * fr; // Mid-frequency filaments
	double f_high = 3.8 * fr; // High-frequency erosion detail

	double wx =
		fbm_normalized(0.4 * f_low * uv.x, 0.4 * f_low * uv.y, 3, 2.0, 0.5);
	double wy = fbm_normalized(0.4 * f_low * uv.x + 17.3,
							   0.4 * f_low * uv.y + 4.7, 3, 2.0, 0.5);
	constexpr double WARP = 0.6;
	double px = uv.x + WARP * (2.0 * wx - 1.0);
	double py = uv.y + WARP * (2.0 * wy - 1.0);
	constexpr double Z_STRETCH = 8.0;
	double pz = z * Z_STRETCH;

	// Worley fbm gives billowy cell-like puffs; Perlin fbm pulled toward
	// Worley produces a soft cumulus-like base.
	double w_base = worley_fbm3(f_low * px, f_low * py, f_low * pz, 3);
	double p_base = perlin_fbm3(f_low * px, f_low * py, f_low * pz);
	double pw_base = remap(p_base, 1.0 - w_base, 1.0, 0.0, 1.0);
	pw_base = std::clamp(pw_base, 0.0, 1.0);

	// Schneider-style erosion. 0.32 carves enough contour to make cloud
	// structure clearly visible across the disk without isolating the
	// puffs into discrete clumps.
	double detail = worley_fbm3(f_high * px, f_high * py, f_high * pz, 2);
	double cloud = remap(pw_base, detail * 0.32, 1.0, 0.0, 1.0);
	cloud = std::clamp(cloud, 0.0, 1.0);

	// Sharpen contrast: a gamma curve pushes mid values toward extremes so
	// bright pockets read as brighter and dim regions as dimmer, without
	// changing the [0, 1] range or fully zeroing.
	double cloud_sharp = std::pow(cloud, 0.6);

	double ridge = ridged_fbm3(f_med * px, f_med * py, f_med * pz, 4);
	double filament = 1.0 + 0.85 * ridge * ridge;

	// Combine.
	//   turb = floor + amp * gain * cloud_sharp
	// floor=0.25 keeps gas continuous everywhere (no voids) but is low
	// enough that bright cloud puffs (cloud -> 1, turb -> 3.0) clearly stand
	// out against thinner regions.
	double amp = std::clamp(cfg.noise_amplitude, 0.0, 1.0);
	double turb = 0.45 + amp * 3.0 * cloud_sharp;
	turb *= filament;

	double modulated = base_r * turb * outer_edge_fade(r, phi, t, cfg);
	return std::clamp(modulated, 0.0, 1.0);
}

Vec3 temperature_to_color(double T)
{
	// Attempt at smooth blackbody-inspired mapping (1000K-10000K range)
	double t = std::clamp((T - 1000.0) / 9000.0, 0.0, 1.0);
	// Red: rises quickly, saturates early
	double r = std::clamp(t * 3.0, 0.0, 1.0);
	// Green: slower rise, peaks around mid-range
	double g = std::clamp(t * t * 2.5, 0.0, 1.0);
	// Blue: only appears at high temperatures
	double b = std::clamp((t - 0.4) * 2.0, 0.0, 1.0);
	return Vec3(r, g, b);
}

DiskSample sample_disk(const Vec3& pos, const DiskConfig& cfg, double GM,
					   double t)
{
	double r = std::sqrt(pos.x * pos.x + pos.y * pos.y);
	double phi = std::atan2(pos.y, pos.x);
	double v_mag = std::sqrt(GM / r);
	Vec3 velocity(-v_mag * std::sin(phi), v_mag * std::cos(phi), 0.0);
	float density = disk_density(r, phi, pos.z, t, cfg);
	float temperature = disk_temperature(r, phi, t, cfg);
	return DiskSample{ pos, velocity, density, temperature };
}

double doppler_factor(const DiskSample& sample, const Vec3& ray_dir)
{
	double v2 =
		std::min(sample.velocity.length() * sample.velocity.length(), 0.999);
	double gamma = 1.0 / std::sqrt(1.0 - v2);
	Vec3 n = ray_dir.normalized() * -1.0;
	double v_dot_n = sample.velocity.dot(n);
	double g = 1.0 / (gamma * (1.0 - v_dot_n));
	return std::clamp(g, 0.1, 5.0);
}

double vertical_weight(double z, double r, const DiskConfig& cfg)
{
	double h = scale_height(r, cfg);
	return std::exp(-(z * z) / (2.0 * h * h));
}
