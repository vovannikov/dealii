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

// Test that a recoverable error in the implicit slow function of
// ExtSTSStepper makes ARKODE retry the step with a smaller step size so that
// the solve succeeds. SUNDIALS cannot recover from a recoverable error in
// sts_function() or explicit_function().

#if DEAL_II_SUNDIALS_VERSION_GTE(7, 9, 0)

using VectorType = Vector<double>;

constexpr double a = 5.0;
constexpr double e = 2.0;

int
main()
{
  initlog();
  deallog << std::boolalpha;

  unsigned int n_throws = 0;
  unsigned int n_calls  = 0;

  SUNDIALS::ExtSTSStepper<VectorType> stepper;

  stepper.sts_function = [](const double,
                            const VectorType &y,
                            VectorType       &ydot) { ydot[0] = -a * y[0]; };
  stepper.dominant_eigenvalue_function =
    [](const double, const VectorType &, const VectorType &) {
      return std::complex<double>(-a, 0.0);
    };
  stepper.implicit_function =
    [&](const double, const VectorType &y, VectorType &ydot) {
      ++n_calls;
      if (n_calls == 10)
        {
          ++n_throws;
          throw RecoverableUserCallbackError();
        }
      ydot[0] = -e * y[0];
    };
  stepper.jacobian_times_vector = [](const VectorType &v,
                                     VectorType       &Jv,
                                     const double,
                                     const VectorType &,
                                     const VectorType &) { Jv[0] = -e * v[0]; };

  SUNDIALS::ARKode<VectorType>::AdditionalData data;
  data.initial_time       = 0.0;
  data.final_time         = 1.0;
  data.initial_step_size  = 1e-3;
  data.output_period      = 0.5;
  data.absolute_tolerance = 1e-8;
  data.relative_tolerance = 1e-5;

  SUNDIALS::ARKode<VectorType> ode(stepper, data);

  VectorType y(1);
  y[0] = 1.0;
  ode.solve_ode(y);

  deallog << "implicit_function threw: " << (n_throws == 1) << std::endl;
  deallog << "Error is below 1e-4: "
          << (std::abs(y[0] - std::exp(-(a + e))) < 1e-4) << std::endl;
}

#else

int
main()
{
  return 0;
}

#endif
