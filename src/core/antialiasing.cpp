#include "core/antialiasing.hpp"

#include <cstdlib>

#include "core/marcher.hpp"
#include "utils/vec3.hpp"

std::vector<bool> compute_gradient_mask(const Image& image, double threshold)
{
	int width = image.width;
	int height = image.height;
	std::vector<bool> mask(width * height, false);

	for (int y = 0; y < height; ++y)
	{
		for (int x = 0; x < width; ++x)
		{
			Vec3 current = image.pixels[y * width + x];
			double max_diff = 0;

			// Largest colour delta over the 8 surrounding pixels (edge
			// strength)
			for (int dy = -1; dy <= 1; ++dy)
			{
				for (int dx = -1; dx <= 1; ++dx)
				{
					if (dx == 0 && dy == 0)
						continue; // Skip self
					int nx = x + dx;
					int ny = y + dy;
					if (nx >= 0 && nx < width && ny >= 0 && ny < height)
					{
						Vec3 neighbor = image.pixels[ny * width + nx];
						double diff = std::abs(current.x - neighbor.x)
							+ std::abs(current.y - neighbor.y)
							+ std::abs(current.z - neighbor.z);
						max_diff = std::max(max_diff, diff);
					}
				}
			}

			if (max_diff > threshold)
				mask[y * width + x] = true;
		}
	}

	return mask;
}

Vec3 supersample_pixel(int px, int py, int width, int height, int subdivisions,
					   const Camera& camera, int max_steps, double dl,
					   const KerrMetric& metric, const DiskConfig& disk,
					   double GM, const Skybox& skybox, bool adaptive_steps,
					   bool multiple_scattering, double t,
					   bool photon_sphere_substeps,
					   const PhotonRingParams& photon_ring, bool no_curvature,
					   bool no_disk, bool no_doppler)
{
	Vec3 color_sum = Vec3(0, 0, 0);
	int n = subdivisions;

	for (int sy = 0; sy < n; ++sy)
	{
		for (int sx = 0; sx < n; ++sx)
		{
			double sub_px = px + (sx + 0.5) / n;
			double sub_py = py + (sy + 0.5) / n;
			Ray ray = camera.generate_ray(sub_px, sub_py, width, height);
			MarchResult result = march_detailed(
				ray, max_steps, dl, metric, disk, GM, skybox, adaptive_steps,
				multiple_scattering, t, photon_sphere_substeps, no_curvature,
				no_disk, no_doppler);
			color_sum += apply_photon_ring_boost(result, photon_ring);
		}
	}
	return color_sum / (n * n);
}