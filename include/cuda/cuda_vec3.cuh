#pragma once
#include <cuda_runtime.h>
#include <math.h>

static constexpr float CUDA_PI = 3.14159265358979f;
static constexpr float CUDA_DEG2RAD = CUDA_PI / 180.f;

struct CVec3
{
	float x, y, z;

	__host__ __device__ __forceinline__ CVec3()
		: x(0.f)
		, y(0.f)
		, z(0.f)
	{}
	__host__ __device__ __forceinline__ CVec3(float x, float y, float z)
		: x(x)
		, y(y)
		, z(z)
	{}

	__host__ __device__ __forceinline__ CVec3 operator+(const CVec3& o) const
	{
		return { x + o.x, y + o.y, z + o.z };
	}
	__host__ __device__ __forceinline__ CVec3& operator+=(const CVec3& o)
	{
		x += o.x;
		y += o.y;
		z += o.z;
		return *this;
	}
	__host__ __device__ __forceinline__ CVec3 operator-(const CVec3& o) const
	{
		return { x - o.x, y - o.y, z - o.z };
	}
	__host__ __device__ __forceinline__ CVec3 operator*(float s) const
	{
		return { x * s, y * s, z * s };
	}
	__host__ __device__ __forceinline__ CVec3 operator*(const CVec3& o) const
	{
		return { x * o.x, y * o.y, z * o.z };
	}
	__host__ __device__ __forceinline__ CVec3 operator/(float s) const
	{
		float inv = 1.f / s;
		return { x * inv, y * inv, z * inv };
	}
	__host__ __device__ __forceinline__ CVec3 operator-() const
	{
		return { -x, -y, -z };
	}

	__host__ __device__ __forceinline__ float dot(const CVec3& o) const
	{
		return x * o.x + y * o.y + z * o.z;
	}
	__host__ __device__ __forceinline__ CVec3 cross(const CVec3& o) const
	{
		return { y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x };
	}
	__host__ __device__ __forceinline__ float length() const
	{
		return sqrtf(x * x + y * y + z * z);
	}
	__host__ __device__ __forceinline__ CVec3 normalized() const
	{
		float inv = rsqrtf(x * x + y * y + z * z);
		return { x * inv, y * inv, z * inv };
	}
};

__host__ __device__ __forceinline__ CVec3 operator*(float s, const CVec3& v)
{
	return { v.x * s, v.y * s, v.z * s };
}
