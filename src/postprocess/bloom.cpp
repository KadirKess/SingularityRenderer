#include "postprocess/bloom.hpp"

#include <algorithm>
#include <cmath>

#include "postprocess/tonemapping.hpp"

std::vector<double> make_gaussian_kernel(double sigma)
{
	// +/-3 sigma radius keeps truncation error below 0.3%; minimum radius 1
	int r = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
	int size = 2 * r + 1;
	std::vector<double> k(size);
	double inv_2sigma2 = 1.0 / (2.0 * sigma * sigma);
	double sum = 0.0;
	for (int i = 0; i < size; ++i)
	{
		double x = static_cast<double>(i - r);
		k[i] = std::exp(-x * x * inv_2sigma2);
		sum += k[i];
	}
	for (double& v : k)
		v /= sum;
	return k;
}

Image extract_bright(const Image& src, double threshold)
{
	Image out(src.width, src.height);
	for (int y = 0; y < src.height; ++y)
	{
		for (int x = 0; x < src.width; ++x)
		{
			Vec3 c = src.pixels[y * src.width + x];
			if (luminance(c) > threshold)
				out.set_pixel(x, y, c);
			else
				out.set_pixel(x, y, Vec3(0, 0, 0));
		}
	}
	return out;
}

Image downsample(const Image& src)
{
	int w = src.width / 2;
	int h = src.height / 2;
	Image out(w, h);
	for (int y = 0; y < h; ++y)
	{
		for (int x = 0; x < w; ++x)
		{
			Vec3 c1 = src.pixels[(2 * y) * src.width + (2 * x)];
			Vec3 c2 = src.pixels[(2 * y) * src.width + (2 * x + 1)];
			Vec3 c3 = src.pixels[(2 * y + 1) * src.width + (2 * x)];
			Vec3 c4 = src.pixels[(2 * y + 1) * src.width + (2 * x + 1)];
			out.set_pixel(x, y, (c1 + c2 + c3 + c4) / 4.0);
		}
	}
	return out;
}

Image upsample(const Image& src, int target_w, int target_h)
{
	Image out(target_w, target_h);
	for (int y = 0; y < target_h; ++y)
	{
		for (int x = 0; x < target_w; ++x)
		{
			double sx = x * (src.width - 1.0) / (target_w - 1.0);
			double sy = y * (src.height - 1.0) / (target_h - 1.0);
			int x0 = (int)sx, x1 = std::min(x0 + 1, src.width - 1);
			int y0 = (int)sy, y1 = std::min(y0 + 1, src.height - 1);
			double dx = sx - x0, dy = sy - y0;
			Vec3 c00 = src.pixels[y0 * src.width + x0];
			Vec3 c10 = src.pixels[y0 * src.width + x1];
			Vec3 c01 = src.pixels[y1 * src.width + x0];
			Vec3 c11 = src.pixels[y1 * src.width + x1];
			Vec3 c0 = c00 * (1 - dx) + c10 * dx;
			Vec3 c1 = c01 * (1 - dx) + c11 * dx;
			Vec3 c = c0 * (1 - dy) + c1 * dy;
			out.set_pixel(x, y, c);
		}
	}
	return out;
}

Image gaussian_blur(const Image& src, double sigma)
{
	// two pass separable Gaussian blur
	std::vector<double> kernel = make_gaussian_kernel(sigma);
	int ksize = kernel.size();
	Image out(src.width, src.height);
	for (int y = 0; y < src.height; ++y)
	{
		for (int x = 0; x < src.width; ++x)
		{
			Vec3 c(0, 0, 0);
			for (int i = 0; i < ksize; ++i)
			{
				int offset = i - ksize / 2;
				int sample_x = std::clamp(x + offset, 0, src.width - 1);
				c += kernel[i] * src.pixels[y * src.width + sample_x];
			}
			out.set_pixel(x, y, c);
		}
	}
	Image final_out(src.width, src.height);
	for (int y = 0; y < src.height; ++y)
	{
		for (int x = 0; x < src.width; ++x)
		{
			Vec3 c(0, 0, 0);
			for (int i = 0; i < ksize; ++i)
			{
				int offset = i - ksize / 2;
				int sample_y = std::clamp(y + offset, 0, src.height - 1);
				c += kernel[i] * out.pixels[sample_y * out.width + x];
			}
			final_out.set_pixel(x, y, c);
		}
	}
	return final_out;
}

Image apply_bloom(const Image& hdr, double threshold, double strength,
				  int levels)
{
	Image bright = extract_bright(hdr, threshold);

	std::vector<Image> pyramids;
	pyramids.reserve(levels);
	pyramids.push_back(bright);
	for (int i = 1; i < levels; ++i)
		pyramids.push_back(downsample(pyramids[i - 1]));
	for (int i = 0; i < levels; ++i)
		pyramids[i] = gaussian_blur(pyramids[i], 2.0);

	std::vector<Image> upsampled;
	for (int i = 0; i < levels; ++i)
	{
		upsampled.push_back(upsample(pyramids[i], hdr.width, hdr.height));
	}

	// Octave weights. For levels==8 use the Shadertoy "Gargantua" weights
	// (non-monotonic, mid-octave-boosted) for a wider/softer halo.
	// Otherwise fall back to the dyadic 1/2^i scheme.
	static const double SHADER_W8[8] = {
		1.0, 1.5, 1.0, 1.5, 1.8, 1.0, 1.0, 1.0
	};
	std::vector<double> weights(levels);
	if (levels == 8)
		for (int i = 0; i < 8; ++i)
			weights[i] = SHADER_W8[i];
	else
		for (int i = 0; i < levels; ++i)
			weights[i] = 1.0 / static_cast<double>(1 << i);
	double total_weight = 0.0;
	for (double w : weights)
		total_weight += w;

	Image bloom(hdr.width, hdr.height);
	for (int y = 0; y < bloom.height; ++y)
	{
		for (int x = 0; x < bloom.width; ++x)
		{
			Vec3 c(0, 0, 0);
			for (int i = 0; i < levels; ++i)
			{
				double w = weights[i] / total_weight;
				c += upsampled[i].pixels[y * bloom.width + x] * w;
			}
			bloom.set_pixel(x, y, c);
		}
	}

	Image result(hdr.width, hdr.height);
	for (int i = 0; i < hdr.width * hdr.height; ++i)
		result.pixels[i] = hdr.pixels[i] + bloom.pixels[i] * strength;
	return result;
}
