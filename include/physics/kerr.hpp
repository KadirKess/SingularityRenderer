#pragma once

#include "physics/kerr_metric.hpp"
#include "physics/states.hpp"

State8 kerr_geodesic(const State8& state, const KerrMetric& metric);