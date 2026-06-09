#pragma once

// 3D Worley (cellular) noise -- F1 distance to closest feature point.
// Returns roughly [0, 1]: 0 at a feature point, ~1 at cell-edge midpoints.
double worley3(double x, double y, double z);

// Inverted Worley fbm: bright at feature points, dark at cell edges.
// Produces the billowy "puff" shape characteristic of cumulus clouds.
double worley_fbm3(double x, double y, double z, int octaves);
