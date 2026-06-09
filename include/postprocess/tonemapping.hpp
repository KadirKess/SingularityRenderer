#pragma once

#include "utils/vec3.hpp"

double luminance(const Vec3& hdr);

Vec3 aces_filmic(Vec3 hdr);

Vec3 reinhard_extended(Vec3 hdr, float l_white);

Vec3 gamma_correct(Vec3 linear, float gamma = 2.2f);

int to8bit(double x);