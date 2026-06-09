#pragma once

#include "utils/image.hpp"
#include "utils/vec3.hpp"

enum class ToneMapper
{
	ACES,
	REINHARD_EXTENDED
};

struct PostProcessConfig
{
	ToneMapper tone_mapper = ToneMapper::ACES;
	double reinhard_white = 4.0;

	bool bloom_enabled = true;
	double bloom_threshold = 1.5;
	double bloom_strength = 0.08;
	int bloom_levels = 4;

	bool diffraction_enabled = true;
	double diffraction_threshold = 3.0;
	int diffraction_spikes = 4;
	int diffraction_kernel_size = 101;
	double diffraction_falloff = 0.01;
	double diffraction_strength = 0.3;

	double gamma = 2.2;

	// Shader-style color grade. When enabled, replaces the final gamma stage
	// with: smoothstep S-curve -> per-channel gamma (encode) -> *exposure
	// saturate -> output gamma. Matches Gargantua-style Shadertoy grading.
	bool color_grade_enabled = false;
	bool grade_smoothstep_contrast = true;
	Vec3 grade_per_channel_gamma{ 1.3, 1.20, 1.0 };
	double grade_exposure = 1.01;
	double grade_output_gamma = 0.7 / 2.2;
};

// Full chain: bloom -> diffraction -> tone map -> gamma -> LDR [0,1]
Image postprocess(const Image& hdr, const PostProcessConfig& cfg);
