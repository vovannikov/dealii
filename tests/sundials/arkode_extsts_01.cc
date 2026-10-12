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

// Test ExtSTSStepper on the scalar problem y' = -a y - b y with y(0) = 1. The
// stiff part -a y is integrated by super-time-stepping, the slow part -b y by
// MRIStep. A fixed outer step must converge with order two, and an adaptive
// run must meet the requested tolerance.

#if DEAL_II_SUNDIALS_VERSION_GTE(7, 9, 0)

using VectorType = Vector<double>;

constexpr double a = 5.0;
constexpr double b = 1.0;

static double
solve(const bool adaptive, const double h)
{
  SUNDIALS::ExtSTSStepper<VectorType> stepper;

  stepper.sts_function      = [](const double,
                            const VectorType &y,
                            VectorType       &ydot) { ydot[0] = -a * y[0]; };
  stepper.explicit_function = [](const double,
                                 const VectorType &y,
                                 VectorType &ydot) { ydot[0] = -b * y[0]; };
  stepper.dominant_eigenvalue_function =
    [](const double, const VectorType &, const VectorType &) {
      return std::complex<double>(-a, 0.0);
    };

  SUNDIALS::ARKode<VectorType>::AdditionalData data;
  data.initial_time       = 0.0;
  data.final_time         = 1.0;
  data.initial_step_size  = h;
  data.output_period      = 0.5;
  data.absolute_tolerance = 1e-8;
  data.relative_tolerance = 1e-5;

  SUNDIALS::ARKode<VectorType> ode(stepper, data);

  if (!adaptive)
    ode.custom_setup = [h](void *arkode_mem) {
      const int status = ARKodeSetFixedStep(arkode_mem, h);
      AssertThrow(status == 0, ExcInternalError());
    };

  VectorType y(1);
  y[0] = 1.0;
  ode.solve_ode(y);

  return std::abs(y[0] - std::exp(-(a + b)));
}

int
main()
{
  initlog();

  const double e1 = solve(false, 0.1);
  const double e2 = solve(false, 0.05);
  const double e3 = solve(false, 0.025);

  deallog << std::boolalpha;
  deallog << "Error decreases: " << (e1 > e2 && e2 > e3) << std::endl;
  deallog << "Observed order is at least 1.8: "
          << (std::log2(e1 / e2) > 1.8 && std::log2(e2 / e3) > 1.8)
          << std::endl;

  const double e_adaptive = solve(true, 1e-3);
  deallog << "Adaptive error is below 1e-4: " << (e_adaptive < 1e-4)
          << std::endl;
}

#else

int
main()
{
  return 0;
}

#endif
