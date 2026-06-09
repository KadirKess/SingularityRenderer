#include "procedural/worley.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace
{
	inline uint32_t hash3(int x, int y, int z)
	{
		uint32_t h = 0x9E3779B9u;
		h ^= static_cast<uint32_t>(x) * 0x85EBCA6Bu;
		h = (h << 13) | (h >> 19);
		h ^= static_cast<uint32_t>(y) * 0xC2B2AE35u;
		h = (h << 13) | (h >> 19);
		h ^= static_cast<uint32_t>(z) * 0x27D4EB2Fu;
		h ^= h >> 16;
		h *= 0x85EBCA6Bu;
		h ^= h >> 13;
		return h;
	}

	inline double hash_unit(uint32_t seed)
	{
		return static_cast<double>(seed & 0xFFFFFF)
			/ static_cast<double>(0x1000000);
	}

	// One feature point per cell, position in [0, 1)^3.
	inline void cell_feature(int ix, int iy, int iz, double& fx, double& fy,
							 double& fz)
	{
		fx = hash_unit(hash3(ix, iy, iz));
		fy = hash_unit(hash3(ix + 7919, iy + 5147, iz + 3833));
		fz = hash_unit(hash3(ix - 4129, iy + 1259, iz - 6781));
	}
} // namespace

double worley3(double x, double y, double z)
{
	int ix = static_cast<int>(std::floor(x));
	int iy = static_cast<int>(std::floor(y));
	int iz = static_cast<int>(std::floor(z));

	double fx = x - ix;
	double fy = y - iy;
	double fz = z - iz;

	double min_d2 = 1e9;
	for (int dz = -1; dz <= 1; ++dz)
	{
		for (int dy = -1; dy <= 1; ++dy)
		{
			for (int dx = -1; dx <= 1; ++dx)
			{
				double pfx, pfy, pfz;
				cell_feature(ix + dx, iy + dy, iz + dz, pfx, pfy, pfz);
				double rx = (dx + pfx) - fx;
				double ry = (dy + pfy) - fy;
				double rz = (dz + pfz) - fz;
				double d2 = rx * rx + ry * ry + rz * rz;
				if (d2 < min_d2)
				{
					min_d2 = d2;
				}
			}
		}
	}

	// F1 distance. With one point per cell, the maximum possible F1 is
	// ~sqrt(3)/2 at a corner equidistant from all neighbours; in practice it
	// sits near 1.
	return std::sqrt(min_d2);
}

double worley_fbm3(double x, double y, double z, int octaves)
{
	double sum = 0.0;
	double amp = 0.5;
	double freq = 1.0;
	double norm = 0.0;
	for (int i = 0; i < octaves; ++i)
	{
		// Invert so feature centers are bright (1) and edges are dark (0).
		double v = 1.0 - std::min(worley3(x * freq, y * freq, z * freq), 1.0);
		sum += amp * v;
		norm += amp;
		freq *= 2.02;
		amp *= 0.5;
	}
	return std::clamp(sum / norm, 0.0, 1.0);
}
