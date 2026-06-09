#pragma once

#include <vector>

#include "utils/image.hpp"

std::vector<double> make_spike_kernel(int size, double falloff);

Image apply_diffraction(const Image& hdr, int num_spikes, int kernel_size,
						double falloff, double threshold, double strength);
