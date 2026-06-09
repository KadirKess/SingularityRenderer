#pragma once
#include <cuda_runtime.h>
#include <math.h>

// Perlin permutation table in constant memory (512 ints, 2 KB,
// broadcast-cached)
__constant__ int c_perm[512] = {
	151, 160, 137, 91, 90, 15, 131, 13, 201, 95, 96, 53, 194, 233, 7, 225, 140,
	36, 103, 30, 69, 142, 8, 99, 37, 240, 21, 10, 23, 190, 6, 148, 247, 120,
	234, 75, 0, 26, 197, 62, 94, 252, 219, 203, 117, 35, 11, 32, 57, 177, 33,
	88, 237, 149, 56, 87, 174, 20, 125, 136, 171, 168, 68, 175, 74, 165, 71,
	134, 139, 48, 27, 166, 77, 146, 158, 231, 83, 111, 229, 122, 60, 211, 133,
	230, 220, 105, 92, 41, 55, 46, 245, 40, 244, 102, 143, 54, 65, 25, 63, 161,
	1, 216, 80, 73, 209, 76, 132, 187, 208, 89, 18, 169, 200, 196, 135, 130,
	116, 188, 159, 86, 164, 100, 109, 198, 173, 186, 3, 64, 52, 217, 226, 250,
	124, 123, 5, 202, 38, 147, 118, 126, 255, 82, 85, 212, 207, 206, 59, 227,
	47, 16, 58, 17, 182, 189, 28, 42, 223, 183, 170, 213, 119, 248, 152, 2, 44,
	154, 163, 70, 221, 153, 101, 155, 167, 43, 172, 9, 129, 22, 39, 253, 19, 98,
	108, 110, 79, 113, 224, 232, 178, 185, 112, 104, 218, 246, 97, 228, 251, 34,
	242, 193, 238, 210, 144, 12, 191, 179, 162, 241, 81, 51, 145, 235, 249, 14,
	239, 107, 49, 192, 214, 31, 181, 199, 106, 157, 184, 84, 204, 176, 115, 121,
	50, 45, 127, 4, 150, 254, 138, 236, 205, 93, 222, 114, 67, 29, 24, 72, 243,
	141, 128, 195, 78, 66, 215, 61, 156, 180,
	// duplicate for wrap-around
	151, 160, 137, 91, 90, 15, 131, 13, 201, 95, 96, 53, 194, 233, 7, 225, 140,
	36, 103, 30, 69, 142, 8, 99, 37, 240, 21, 10, 23, 190, 6, 148, 247, 120,
	234, 75, 0, 26, 197, 62, 94, 252, 219, 203, 117, 35, 11, 32, 57, 177, 33,
	88, 237, 149, 56, 87, 174, 20, 125, 136, 171, 168, 68, 175, 74, 165, 71,
	134, 139, 48, 27, 166, 77, 146, 158, 231, 83, 111, 229, 122, 60, 211, 133,
	230, 220, 105, 92, 41, 55, 46, 245, 40, 244, 102, 143, 54, 65, 25, 63, 161,
	1, 216, 80, 73, 209, 76, 132, 187, 208, 89, 18, 169, 200, 196, 135, 130,
	116, 188, 159, 86, 164, 100, 109, 198, 173, 186, 3, 64, 52, 217, 226, 250,
	124, 123, 5, 202, 38, 147, 118, 126, 255, 82, 85, 212, 207, 206, 59, 227,
	47, 16, 58, 17, 182, 189, 28, 42, 223, 183, 170, 213, 119, 248, 152, 2, 44,
	154, 163, 70, 221, 153, 101, 155, 167, 43, 172, 9, 129, 22, 39, 253, 19, 98,
	108, 110, 79, 113, 224, 232, 178, 185, 112, 104, 218, 246, 97, 228, 251, 34,
	242, 193, 238, 210, 144, 12, 191, 179, 162, 241, 81, 51, 145, 235, 249, 14,
	239, 107, 49, 192, 214, 31, 181, 199, 106, 157, 184, 84, 204, 176, 115, 121,
	50, 45, 127, 4, 150, 254, 138, 236, 205, 93, 222, 114, 67, 29, 24, 72, 243,
	141, 128, 195, 78, 66, 215, 61, 156, 180
};

__device__ __forceinline__ float cuda_fade(float t)
{
	return t * t * t * (t * (t * 6.f - 15.f) + 10.f);
}

__device__ __forceinline__ float cuda_lerp(float a, float b, float t)
{
	return a + t * (b - a);
}

__device__ __forceinline__ float cuda_grad(int hash, float x, float y)
{
	int h = hash & 3;
	float u = (h < 2) ? x : y;
	float v = (h < 2) ? y : x;
	return ((h & 1) == 0 ? u : -u) + ((h & 2) == 0 ? v : -v);
}

__device__ __forceinline__ float cuda_perlin(float x, float y)
{
	int X = static_cast<int>(floorf(x)) & 255;
	int Y = static_cast<int>(floorf(y)) & 255;
	x -= floorf(x);
	y -= floorf(y);
	float u = cuda_fade(x);
	float v = cuda_fade(y);
	int aa = c_perm[c_perm[X] + Y];
	int ab = c_perm[c_perm[X] + Y + 1];
	int ba = c_perm[c_perm[X + 1] + Y];
	int bb = c_perm[c_perm[X + 1] + Y + 1];
	float x1 = cuda_lerp(cuda_grad(aa, x, y), cuda_grad(ba, x - 1.f, y), u);
	float x2 = cuda_lerp(cuda_grad(ab, x, y - 1.f),
						 cuda_grad(bb, x - 1.f, y - 1.f), u);
	return cuda_lerp(x1, x2, v);
}

__device__ __forceinline__ float cuda_fbm(float x, float y, int octaves,
										  float lacunarity, float gain)
{
	float amplitude = 1.f;
	float frequency = 1.f;
	float value = 0.f;
	float norm = 0.f;
	for (int i = 0; i < octaves; ++i)
	{
		value += amplitude * cuda_perlin(x * frequency, y * frequency);
		norm += amplitude;
		amplitude *= gain;
		frequency *= lacunarity;
	}
	return value / norm;
}

__device__ __forceinline__ float
cuda_fbm_normalized(float x, float y, int octaves, float lacunarity, float gain)
{
	return (cuda_fbm(x, y, octaves, lacunarity, gain) + 1.f) * 0.5f;
}
