// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include "arkode_restart_common.h"

// Test ARKode::solver_should_restart() with ExtSTSStepper. The ODE y' = -y is
// split into the parts y' = -y/2 that are integrated by super-time-stepping and
// by the explicit slow part of MRIStep. The outer step is fixed.

#if DEAL_II_SUNDIALS_VERSION_GTE(7, 9, 0)

static void
half_rate(double, const VectorType &y, VectorType &ydot)
{
  ydot = y;
  ydot *= -0.5;
}

int
main()
{
  initlog();

  const double step_size = 0.125;

  run_restart_test_with(
    "ExtSTSStepper",
    [&] {
      auto stepper = std::make_unique<SUNDIALS::ExtSTSStepper<VectorType>>();
      stepper->sts_function = half_rate;
      stepper->dominant_eigenvalue_function =
        [](double, const VectorType &, const VectorType &) {
          return std::complex<double>(-0.5, 0.);
        };
      stepper->explicit_function = half_rate;
      return stepper;
    },
    step_size);
}

#else

int
main()
{
  return 0;
}

#endif
