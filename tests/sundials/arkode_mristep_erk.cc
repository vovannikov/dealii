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

#include "arkode_mristep_common.h"

// Test MRIStepper with an ERKStepper as inner integrator, using a fixed and an
// adaptive outer step, and a fixed and an adaptive inner step.

#if DEAL_II_SUNDIALS_VERSION_GTE(7, 9, 0)

constexpr double slow = 1.0;
constexpr double fast = 20.0;

static double
run(const bool adaptive_outer, const bool adaptive_inner, const double H)
{
  auto inner = std::make_shared<SUNDIALS::ERKStepper<VectorType>>();
  inner->explicit_function =
    [](const double, const VectorType &y, VectorType &ydot) {
      linear_rhs(fast, y, ydot);
    };
  inner->custom_setup = [adaptive_inner](void *arkode_mem) {
    int status = ARKodeSStolerances(arkode_mem, 1e-10, 1e-12);
    AssertThrow(status == 0, ExcInternalError());
    if (!adaptive_inner)
      {
        status = ARKodeSetFixedStep(arkode_mem, 1e-3);
        AssertThrow(status == 0, ExcInternalError());
      }
  };

  SUNDIALS::MRIStepper<VectorType> stepper(inner);
  stepper.explicit_function =
    [](const double, const VectorType &y, VectorType &ydot) {
      linear_rhs(slow, y, ydot);
    };

  return integrate(stepper, slow + fast, adaptive_outer ? 0.0 : H);
}

int
main()
{
  initlog();
  deallog << std::boolalpha;

  const double e1 = run(false, false, 0.1);
  const double e2 = run(false, false, 0.05);
  deallog << "Fixed outer step, observed order is at least 1.8: "
          << (std::log2(e1 / e2) > 1.8) << std::endl;

  deallog << "Adaptive outer step, fixed inner step, error is below 1e-4: "
          << (run(true, false, 0.0) < 1e-4) << std::endl;
  deallog << "Adaptive outer step, adaptive inner step, error is below 1e-4: "
          << (run(true, true, 0.0) < 1e-4) << std::endl;
}

#else

int
main()
{
  return 0;
}

#endif
