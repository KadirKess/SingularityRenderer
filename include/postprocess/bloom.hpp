#pragma once

#include <vector>

#include "utils/image.hpp"

std::vector<double> make_gaussian_kernel(double sigma);

Image extract_bright(const Image& src, double threshold);

Image downsample(const Image& src);

Image upsample(const Image& src, int target_w, int target_h);

Image gaussian_blur(const Image& src, double sigma);

Image apply_bloom(const Image& hdr, double threshold, double strength,
				  int levels = 4);
