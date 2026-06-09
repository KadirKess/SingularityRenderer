#pragma once

#include <utility>

#include "physics/kerr_metric.hpp"
#include "utils/ray.hpp"

Ray rk4_step(const Ray& ray, double dl, const KerrMetric& metric);

std::pair<Ray, double>
rk4_adaptive_step(const Ray& ray, double dl, const KerrMetric& metric,
				  double tol = 1e-4, double dl_min = 1e-3, double dl_max = 2.0,
				  bool photon_sphere_substeps = true);
