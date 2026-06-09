#include "postprocess/diffraction.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "postprocess/tonemapping.hpp"

// One-sided Gaussian decay: kernel[0] = 1 (at bright source), decays outward.
std::vector<double> make_spike_kernel(int size, double falloff)
{
	std::vector<double> kernel(size);
	double sum = 0.0;
	for (int i = 0; i < size; ++i)
	{
		kernel[i] = std::exp(-falloff * static_cast<double>(i * i));
		sum += kernel[i];
	}
	for (double& v : kernel)
		v /= sum;
	return kernel;
}

Image apply_diffraction(const Image& hdr, int num_spikes, int kernel_size,
						double falloff, double threshold, double strength)
{
	constexpr double PI = 3.14159265358979323846;
	std::vector<double> kernel = make_spike_kernel(kernel_size, falloff);
	Image out = hdr;
	for (int y = 0; y < hdr.height; ++y)
	{
		for (int x = 0; x < hdr.width; ++x)
		{
			Vec3 c = hdr.pixels[y * hdr.width + x];
			if (luminance(c) > threshold)
			{
				for (int s = 0; s < num_spikes; ++s)
				{
					double angle = s * (2.0 * PI / num_spikes);
					double dir_x = std::cos(angle);
					double dir_y = std::sin(angle);
					for (int k = 0; k < kernel_size; ++k)
					{
						int sample_x = std::clamp(
							static_cast<int>(std::round(x + dir_x * k)), 0,
							hdr.width - 1);
						int sample_y = std::clamp(
							static_cast<int>(std::round(y + dir_y * k)), 0,
							hdr.height - 1);
						out.set_pixel(
							sample_x, sample_y,
							out.pixels[sample_y * out.width + sample_x]
								+ c * kernel[k] * strength);
					}
				}
			}
		}
	}
	return out;
}
