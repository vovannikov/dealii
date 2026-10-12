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

#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/vector.h>

#include <deal.II/sundials/arkode.h>
#include <deal.II/sundials/arkode_stepper.h>

#include <cmath>

#include "../tests.h"

// Test ExtSTSStepper on y' = -a y - b y - e y with y(0) = 1. The first term is
// integrated by super-time-stepping, the second one by the explicit slow part,
// and the third one by the implicit slow part with a user-provided linear
// solver (IMEX coupling). The same problem is also solved with the slow part
// given by an ERK Butcher table converted to an MRI coupling.

#if DEAL_II_SUNDIALS_VERSION_GTE(7, 9, 0)

using VectorType = Vector<double>;

constexpr double a = 5.0;
constexpr double b = 1.0;
constexpr double e = 2.0;

static void
set_sts(SUNDIALS::ExtSTSStepper<VectorType> &stepper, const double rate)
{
  stepper.sts_function = [rate](const double,
                                const VectorType &y,
                                VectorType &ydot) { ydot[0] = -rate * y[0]; };
  stepper.dominant_eigenvalue_function =
    [rate](const double, const VectorType &, const VectorType &) {
      return std::complex<double>(-rate, 0.0);
    };
}

static double
solve(SUNDIALS::ExtSTSStepper<VectorType> &stepper, const double rate)
{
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

  return std::abs(y[0] - std::exp(-rate));
}

int
main()
{
  initlog();
  deallog << std::boolalpha;

  {
    SUNDIALS::ExtSTSStepper<VectorType> stepper;
    set_sts(stepper, a);
    stepper.explicit_function = [](const double,
                                   const VectorType &y,
                                   VectorType &ydot) { ydot[0] = -b * y[0]; };

    bool solver_called = false;

    stepper.implicit_function     = [](const double,
                                   const VectorType &y,
                                   VectorType &ydot) { ydot[0] = -e * y[0]; };
    stepper.jacobian_times_vector = [](const VectorType &v,
                                       VectorType       &Jv,
                                       const double,
                                       const VectorType &,
                                       const VectorType &) {
      Jv[0] = -e * v[0];
    };
    stepper.solve_linearized_system =
      [&](SUNDIALS::SundialsOperator<VectorType>       &op,
          SUNDIALS::SundialsPreconditioner<VectorType> &prec,
          VectorType                                   &x,
          const VectorType                             &rhs,
          double                                        tol) {
        solver_called = true;
        SolverControl        control(100, tol);
        SolverCG<VectorType> solver_cg(control);
        solver_cg.solve(op, x, rhs, prec);
      };

    deallog << "IMEX, error is below 1e-4: "
            << (solve(stepper, a + b + e) < 1e-4) << std::endl;
    deallog << "Linear solver is called: " << solver_called << std::endl;
  }

  {
    SUNDIALS::ExtSTSStepper<VectorType>::AdditionalData stepper_data;
    stepper_data.slow.explicit_butcher_table = "ARKODE_HEUN_EULER_2_1_2";
    SUNDIALS::ExtSTSStepper<VectorType> stepper(stepper_data);
    set_sts(stepper, a);
    stepper.explicit_function = [](const double,
                                   const VectorType &y,
                                   VectorType &ydot) { ydot[0] = -b * y[0]; };

    deallog << "Heun-Euler coupling, error is below 1e-4: "
            << (solve(stepper, a + b) < 1e-4) << std::endl;
  }

  {
    SUNDIALS::ExtSTSStepper<VectorType>::AdditionalData stepper_data;
    stepper_data.slow.coupling_table = "ARKODE_MRI_GARK_ERK33a";
    stepper_data.slow.controller     = "I";
    SUNDIALS::ExtSTSStepper<VectorType> stepper(stepper_data);
    set_sts(stepper, a);
    stepper.explicit_function = [](const double,
                                   const VectorType &y,
                                   VectorType &ydot) { ydot[0] = -b * y[0]; };

    deallog << "ERK33a coupling, error is below 1e-4: "
            << (solve(stepper, a + b) < 1e-4) << std::endl;
  }

  {
    SUNDIALS::ExtSTSStepper<VectorType>::AdditionalData stepper_data;
    stepper_data.slow.coupling_table         = "ARKODE_MRI_GARK_ERK33a";
    stepper_data.slow.explicit_butcher_table = "ARKODE_HEUN_EULER_2_1_2";
    bool caught                              = false;
    try
      {
        SUNDIALS::ExtSTSStepper<VectorType> stepper(stepper_data);
      }
    catch (const ExceptionBase &)
      {
        caught = true;
      }
    deallog << "Conflicting tables are rejected: " << caught << std::endl;
  }
}

#else

int
main()
{
  return 0;
}

#endif
