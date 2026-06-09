#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

#include "cuda/cuda_vec3.cuh"

// GPU-side metric parameters (float, no virtual functions, POD)
struct CKerrMetric
{
	float r_s;
	float r_max;
	float a;
};

// GPU-side disk configuration
struct CDiskConfig
{
	float r_inner;
	float r_outer;
	float thickness;
	float h0;
	float flare;
	float noise_amplitude;
	float noise_r_freq;
	float t_speed;
	float temp_noise_amplitude;
	float temp_noise_r_freq;
	float temp_noise_phi_freq;
	// Demo flag: bypass Perlin/Worley/ridge/warp; density = base_r *
	// outer_fade.
	bool no_noise;
};

// Per-ray state (Boyer-Lindquist 8-vector)
struct CState8
{
	float pos[4]; // t, r, theta, phi
	float vel[4]; // dt/dl, dr/dl, dtheta/dl, dphi/dl

	__device__ __forceinline__ CState8 operator+(const CState8& o) const
	{
		CState8 r;
#pragma unroll
		for (int i = 0; i < 4; ++i)
		{
			r.pos[i] = pos[i] + o.pos[i];
			r.vel[i] = vel[i] + o.vel[i];
		}
		return r;
	}
	__device__ __forceinline__ CState8 operator*(float s) const
	{
		CState8 r;
#pragma unroll
		for (int i = 0; i < 4; ++i)
		{
			r.pos[i] = pos[i] * s;
			r.vel[i] = vel[i] * s;
		}
		return r;
	}
};

// Ray for GPU
struct CRay
{
	CVec3 origin;
	CVec3 direction;
	float t; // coordinate time
	float dt_lambda; // dt/dlambda
};

// Disk sample result
struct CDiskSample
{
	CVec3 pos;
	CVec3 velocity;
	float density;
	float temperature;
};

// March result
struct CMarchResult
{
	CVec3 color;
	float total_phi;
	int num_steps;
	uint8_t status; // 1=captured, 2=escaped, 4=hit disk
	CVec3 final_dir;
};

// Photon-ring boost configuration (mirrors CPU PhotonRingParams).
struct CPhotonRingParams
{
	bool enabled;
	float base_boost;
	float falloff;
	int max_orders;
};

// Skybox descriptor (device pointer + dims)
struct CSkyboxGPU
{
	const float* pixels; // RGBA floats, row-major
	int width;
	int height;
};
