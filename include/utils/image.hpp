#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "external/stb_image_write.h"
#include "external/tinyexr.h"
#include "postprocess/tonemapping.hpp"
#include "utils/vec3.hpp"

class Image
{
public:
	int width;
	int height;
	std::vector<Vec3> pixels;

	Image(int width, int height)
		: width(width)
		, height(height)
		, pixels(width * height)
	{}

	void set_pixel(int x, int y, const Vec3& color)
	{
		if (x >= 0 && x < width && y >= 0 && y < height)
		{
			pixels[y * width + x] = color;
		}
	}

	void save_png(const std::string& filename) const
	{
		std::vector<uint8_t> buffer(width * height * 3);
		for (int i = 0; i < width * height; ++i)
		{
			buffer[i * 3 + 0] = static_cast<uint8_t>(to8bit(pixels[i].x));
			buffer[i * 3 + 1] = static_cast<uint8_t>(to8bit(pixels[i].y));
			buffer[i * 3 + 2] = static_cast<uint8_t>(to8bit(pixels[i].z));
		}
		if (!stbi_write_png(filename.c_str(), width, height, 3, buffer.data(),
							width * 3))
		{
			throw std::runtime_error("save_png failed: " + filename);
		}
	}

	void save_exr(const std::string& filename) const
	{
		std::vector<float> buffer(width * height * 3);
		for (int i = 0; i < width * height; ++i)
		{
			buffer[i * 3 + 0] = static_cast<float>(pixels[i].x);
			buffer[i * 3 + 1] = static_cast<float>(pixels[i].y);
			buffer[i * 3 + 2] = static_cast<float>(pixels[i].z);
		}
		const char* err = nullptr;
		int ret = SaveEXR(buffer.data(), width, height, 3, /*fp16=*/1,
						  filename.c_str(), &err);
		if (ret != TINYEXR_SUCCESS)
		{
			std::string msg = err ? err : "unknown EXR error";
			if (err)
				FreeEXRErrorMessage(err);
			throw std::runtime_error("save_exr failed: " + msg);
		}
	}
};
