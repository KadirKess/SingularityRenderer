#include "postprocess/pipeline.hpp"

#include <algorithm>
#include <cmath>

#include "postprocess/bloom.hpp"
#include "postprocess/diffraction.hpp"
#include "postprocess/tonemapping.hpp"

static inline double clamp01(double x)
{
	return std::clamp(x, 0.0, 1.0);
}

static inline double smoothstep01(double x)
{
	double c = clamp01(x);
	return c * c * (3.0 - 2.0 * c);
}

static Vec3 color_grade(Vec3 c, const PostProcessConfig& cfg)
{
	if (cfg.grade_smoothstep_contrast)
		c = Vec3(smoothstep01(c.x), smoothstep01(c.y), smoothstep01(c.z));
	// Per-channel gamma encode (shader: pow(color, vec3(gx,gy,gz))).
	c.x = std::pow(clamp01(c.x), cfg.grade_per_channel_gamma.x);
	c.y = std::pow(clamp01(c.y), cfg.grade_per_channel_gamma.y);
	c.z = std::pow(clamp01(c.z), cfg.grade_per_channel_gamma.z);
	// Exposure bump + clamp (saturate).
	c.x = clamp01(c.x * cfg.grade_exposure);
	c.y = clamp01(c.y * cfg.grade_exposure);
	c.z = clamp01(c.z * cfg.grade_exposure);
	// Final output gamma (shader uses 0.7/2.2, not 1/2.2).
	c.x = std::pow(c.x, cfg.grade_output_gamma);
	c.y = std::pow(c.y, cfg.grade_output_gamma);
	c.z = std::pow(c.z, cfg.grade_output_gamma);
	return c;
}

Image postprocess(const Image& hdr, const PostProcessConfig& cfg)
{
	Image result = hdr;

	if (cfg.bloom_enabled)
		result = apply_bloom(result, cfg.bloom_threshold, cfg.bloom_strength,
							 cfg.bloom_levels);

	if (cfg.diffraction_enabled)
		result = apply_diffraction(
			result, cfg.diffraction_spikes, cfg.diffraction_kernel_size,
			cfg.diffraction_falloff, cfg.diffraction_threshold,
			cfg.diffraction_strength);

	for (auto& px : result.pixels)
	{
		if (cfg.tone_mapper == ToneMapper::ACES)
			px = aces_filmic(px);
		else
			px = reinhard_extended(px, cfg.reinhard_white);
		if (cfg.color_grade_enabled)
			px = color_grade(px, cfg);
		else
			px = gamma_correct(px, cfg.gamma);
	}
	return result;
}