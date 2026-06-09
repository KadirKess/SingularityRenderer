#pragma once

#include <vector>

#include "camera/camera.hpp"
#include "core/marcher.hpp"
#include "geometry/disk.hpp"
#include "physics/kerr_metric.hpp"
#include "utils/image.hpp"
#include "utils/skybox.hpp"

std::vector<bool> compute_gradient_mask(const Image& image, double threshold);
Vec3 supersample_pixel(int px, int py, int width, int height, int subdivisions,
					   const Camera& camera, int max_steps, double dl,
					   const KerrMetric& metric, const DiskConfig& disk,
					   double GM, const Skybox& skybox,
					   bool adaptive_steps = false,
					   bool multiple_scattering = false, double t = 0.0,
					   bool photon_sphere_substeps = true,
					   const PhotonRingParams& photon_ring = {},
					   bool no_curvature = false, bool no_disk = false,
					   bool no_doppler = false);
