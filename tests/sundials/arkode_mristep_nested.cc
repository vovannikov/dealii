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

// Test MRIStepper with an LSRKStepperSTS as inner integrator, which requires
// LSRKStep to accept forcing, and with an ExtSTSStepper as inner integrator of
// an MRIStepper to obtain a problem with three partitions.

#if DEAL_II_SUNDIALS_VERSION_GTE(7, 9, 0)

constexpr double slow   = 1.0;
constexpr double medium = 3.0;
constexpr double fast   = 40.0;

static std::shared_ptr<SUNDIALS::LSRKStepperSTS<VectorType>>
make_sts(const double rate)
{
  auto sts = std::make_shared<SUNDIALS::LSRKStepperSTS<VectorType>>();
  sts->explicit_function =
    [rate](const double, const VectorType &y, VectorType &ydot) {
      linear_rhs(rate, y, ydot);
    };
  sts->dominant_eigenvalue_function =
    [rate](const double, const VectorType &, const VectorType &) {
      return std::complex<double>(-rate, 0.0);
    };
  sts->custom_setup = [](void *arkode_mem) {
    const int status = ARKodeSStolerances(arkode_mem, 1e-9, 1e-11);
    AssertThrow(status == 0, ExcInternalError());
  };
  return sts;
}

int
main()
{
  initlog();
  deallog << std::boolalpha;

  {
    SUNDIALS::MRIStepper<VectorType> stepper(make_sts(fast));
    stepper.explicit_function =
      [](const double, const VectorType &y, VectorType &ydot) {
        linear_rhs(slow, y, ydot);
      };

    deallog << "LSRK inner stepper, error is below 1e-4: "
            << (integrate(stepper, slow + fast) < 1e-4) << std::endl;
  }

  {
    SUNDIALS::ExtSTSStepper<VectorType>::AdditionalData data;
    auto inner = std::make_shared<SUNDIALS::ExtSTSStepper<VectorType>>(data);
    inner->sts_function = [](const double, const VectorType &y, VectorType &f) {
      linear_rhs(fast, y, f);
    };
    inner->dominant_eigenvalue_function =
      [](const double, const VectorType &, const VectorType &) {
        return std::complex<double>(-fast, 0.0);
      };
    inner->explicit_function = [](const double,
                                  const VectorType &y,
                                  VectorType &f) { linear_rhs(medium, y, f); };
    inner->custom_setup      = [](void *arkode_mem) {
      // The inner MRI step is fixed by the outer one, so only the tolerances
      // and the controller of the inner integrator matter.
      const int status = ARKodeSStolerances(arkode_mem, 1e-9, 1e-11);
      AssertThrow(status == 0, ExcInternalError());
    };

    SUNDIALS::MRIStepper<VectorType> stepper(inner);
    stepper.explicit_function =
      [](const double, const VectorType &y, VectorType &ydot) {
        linear_rhs(slow, y, ydot);
      };

    deallog << "Nested ExtSTS inner stepper, error is below 1e-3: "
            << (integrate(stepper, slow + medium + fast) < 1e-3) << std::endl;
  }
}

#else

int
main()
{
  return 0;
}

#endif
