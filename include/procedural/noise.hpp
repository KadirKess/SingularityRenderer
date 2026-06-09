#pragma once

double perlin_noise(double x, double y);

double fbm(double x, double y, int octaves, double lacunarity, double gain);

double fbm_normalized(double x, double y, int octaves, double lacunarity,
					  double gain);