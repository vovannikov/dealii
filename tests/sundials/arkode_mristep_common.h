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

#ifndef dealii_tests_sundials_arkode_mristep_common_h
#define dealii_tests_sundials_arkode_mristep_common_h

// Common driver of the arkode_mristep_* tests. The scalar problem
// y' = -(slow + fast) y with y(0) = 1 is split into a slow part that is
// integrated by MRIStepper, and a fast part that is integrated by the inner
// stepper.

#include <deal.II/lac/vector.h>

#include <deal.II/sundials/arkode.h>
#include <deal.II/sundials/arkode_stepper.h>

#include <cmath>
#include <memory>

#include "../tests.h"

using VectorType = Vector<double>;

inline void
linear_rhs(const double rate, const VectorType &y, VectorType &ydot)
{
  ydot[0] = -rate * y[0];
}


// Integrate up to t = 1 with `stepper`, which solves a problem with total
// rate `rate`. A positive `fixed_step` selects a fixed outer step.
inline double
integrate(SUNDIALS::ARKodeStepper<VectorType> &stepper,
          const double                         rate,
          const double                         fixed_step = 0.0)
{
  SUNDIALS::ARKode<VectorType>::AdditionalData data;
  data.initial_time       = 0.0;
  data.final_time         = 1.0;
  data.initial_step_size  = fixed_step > 0.0 ? fixed_step : 1e-3;
  data.output_period      = 0.5;
  data.absolute_tolerance = 1e-8;
  data.relative_tolerance = 1e-5;

  SUNDIALS::ARKode<VectorType> ode(stepper, data);

  if (fixed_step > 0.0)
    ode.custom_setup = [fixed_step](void *arkode_mem) {
      const int status = ARKodeSetFixedStep(arkode_mem, fixed_step);
      AssertThrow(status == 0, ExcInternalError());
    };

  VectorType y(1);
  y[0] = 1.0;
  ode.solve_ode(y);

  return std::abs(y[0] - std::exp(-rate));
}

#endif
