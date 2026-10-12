// ------------------------------------------------------------------------
//
// SPDX-License-Identifier: LGPL-2.1-or-later
// Copyright (C) 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Part of the source code is dual licensed under Apache-2.0 WITH
// LLVM-exception OR LGPL-2.1-or-later. Detailed license information
// governing the source code and code contributions can be found in
// LICENSE.md and CONTRIBUTING.md at the top level directory of deal.II.
//
// ------------------------------------------------------------------------

#include <deal.II/base/config.h>

#include <deal.II/lac/vector.h>

#include <deal.II/sundials/arkode.h>
#include <deal.II/sundials/arkode_stepper.h>

#include <cmath>

#include "../tests.h"

// Test ExtSTSStepper on the periodic advection-diffusion equation
//   u_t + c u_x = nu u_xx
// with the initial condition sin(k x). The diffusion is integrated by
// super-time-stepping and the upwind advection by MRIStep. For a single
// Fourier mode, the semi-discrete problem has the exact solution
// exp(alpha t) sin(k x_j + beta t).

#if DEAL_II_SUNDIALS_VERSION_GTE(7, 9, 0)

using VectorType = Vector<double>;

constexpr unsigned int N  = 32;
constexpr double       dx = 1.0 / N;
constexpr double       c  = 1.0;
constexpr double       nu = 0.05;
constexpr double       k  = 2.0 * numbers::PI;

static double
run(const std::string &method_name)
{
  SUNDIALS::ExtSTSStepper<VectorType>::AdditionalData stepper_data;
  stepper_data.sts.method_name = method_name;
  SUNDIALS::ExtSTSStepper<VectorType> stepper(stepper_data);

  stepper.sts_function =
    [](const double, const VectorType &y, VectorType &ydot) {
      for (unsigned int j = 0; j < N; ++j)
        ydot[j] =
          nu * (y[(j + N - 1) % N] - 2.0 * y[j] + y[(j + 1) % N]) / (dx * dx);
    };
  stepper.explicit_function =
    [](const double, const VectorType &y, VectorType &ydot) {
      for (unsigned int j = 0; j < N; ++j)
        ydot[j] = -c * (y[j] - y[(j + N - 1) % N]) / dx;
    };
  stepper.dominant_eigenvalue_function =
    [](const double, const VectorType &, const VectorType &) {
      return std::complex<double>(-4.0 * nu / (dx * dx), 0.0);
    };

  SUNDIALS::ARKode<VectorType>::AdditionalData data;
  data.initial_time       = 0.0;
  data.final_time         = 0.2;
  data.initial_step_size  = 1e-3;
  data.output_period      = 0.1;
  data.absolute_tolerance = 1e-8;
  data.relative_tolerance = 1e-5;

  SUNDIALS::ARKode<VectorType> ode(stepper, data);

  VectorType y(N);
  for (unsigned int j = 0; j < N; ++j)
    y[j] = std::sin(k * j * dx);
  ode.solve_ode(y);

  const double theta = k * dx;
  const double alpha =
    -(2.0 * nu / (dx * dx) + c / dx) * (1.0 - std::cos(theta));
  const double beta = -c / dx * std::sin(theta);

  double error = 0.0;
  for (unsigned int j = 0; j < N; ++j)
    error = std::max(error,
                     std::abs(y[j] -
                              std::exp(alpha * data.final_time) *
                                std::sin(k * j * dx + beta * data.final_time)));
  return error;
}

int
main()
{
  initlog();
  deallog << std::boolalpha;

  deallog << "Default method, error is below 1e-3: " << (run("") < 1e-3)
          << std::endl;
  deallog << "RKL2, error is below 1e-3: " << (run("ARKODE_LSRK_RKL_2") < 1e-3)
          << std::endl;
}

#else

int
main()
{
  return 0;
}

#endif
