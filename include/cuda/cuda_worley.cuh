#pragma once
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Faithful float port of src/procedural/worley.cpp.

__device__ __forceinline__ uint32_t cuda_hash3(int x, int y, int z)
{
	uint32_t h = 0x9E3779B9u;
	h ^= (uint32_t)x * 0x85EBCA6Bu;
	h = (h << 13) | (h >> 19);
	h ^= (uint32_t)y * 0xC2B2AE35u;
	h = (h << 13) | (h >> 19);
	h ^= (uint32_t)z * 0x27D4EB2Fu;
	h ^= h >> 16;
	h *= 0x85EBCA6Bu;
	h ^= h >> 13;
	return h;
}

__device__ __forceinline__ float cuda_hash_unit(uint32_t seed)
{
	return (float)(seed & 0xFFFFFFu) / (float)0x1000000u;
}

__device__ __forceinline__ void
cuda_cell_feature(int ix, int iy, int iz, float& fx, float& fy, float& fz)
{
	fx = cuda_hash_unit(cuda_hash3(ix, iy, iz));
	fy = cuda_hash_unit(cuda_hash3(ix + 7919, iy + 5147, iz + 3833));
	fz = cuda_hash_unit(cuda_hash3(ix - 4129, iy + 1259, iz - 6781));
}

__device__ __forceinline__ float cuda_worley3(float x, float y, float z)
{
	int ix = (int)floorf(x);
	int iy = (int)floorf(y);
	int iz = (int)floorf(z);
	float fx = x - ix, fy = y - iy, fz = z - iz;

	float min_d2 = 1e9f;
	for (int dz = -1; dz <= 1; ++dz)
	{
		for (int dy = -1; dy <= 1; ++dy)
		{
			for (int dx = -1; dx <= 1; ++dx)
			{
				float pfx, pfy, pfz;
				cuda_cell_feature(ix + dx, iy + dy, iz + dz, pfx, pfy, pfz);
				float rx = (dx + pfx) - fx;
				float ry = (dy + pfy) - fy;
				float rz = (dz + pfz) - fz;
				float d2 = rx * rx + ry * ry + rz * rz;
				if (d2 < min_d2)
					min_d2 = d2;
			}
		}
	}
	return sqrtf(min_d2);
}

__device__ __forceinline__ float cuda_worley_fbm3(float x, float y, float z,
												  int octaves)
{
	float sum = 0.f, amp = 0.5f, freq = 1.f, norm = 0.f;
	for (int i = 0; i < octaves; ++i)
	{
		float v = 1.f - fminf(cuda_worley3(x * freq, y * freq, z * freq), 1.f);
		sum += amp * v;
		norm += amp;
		freq *= 2.02f;
		amp *= 0.5f;
	}
	return fmaxf(0.f, fminf(sum / norm, 1.f));
}
