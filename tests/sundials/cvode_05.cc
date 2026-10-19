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

#include <deal.II/lac/vector.h>

#include <deal.II/sundials/cvode.h>

#include "../tests.h"

// Test the handling of exceptions thrown in the user callbacks of CVode:
// - a single RecoverableUserCallbackError is absorbed by CVODE, which retries
//   the step with a smaller step size,
// - a RecoverableUserCallbackError thrown in the first call of rhs_function()
//   cannot be recovered by CVODE, and the exception is rethrown by
//   solve_ode(),
// - any other exception is rethrown by solve_ode() immediately.
//
// Solve the harmonic oscillator problem y' = (y_1, -y_0) with y(0) = (0, 1).

using VectorType = Vector<double>;

void
run(const std::string &mode)
{
  deallog << "Mode: " << mode << std::endl;

  SUNDIALS::CVode<VectorType>::AdditionalData data;
  data.final_time         = 1.0;
  data.output_period      = 1.0;
  data.absolute_tolerance = 1e-10;
  data.relative_tolerance = 1e-9;
  data.linear_multistep_method =
    SUNDIALS::CVode<VectorType>::AdditionalData::adams;

  SUNDIALS::CVode<VectorType> ode(data);

  bool thrown      = false;
  ode.rhs_function = [&](double t, const VectorType &y, VectorType &ydot) {
    if (mode == "recoverable at start")
      throw RecoverableUserCallbackError();
    if (t > 0.5)
      {
        if (mode == "recoverable once" && !thrown)
          {
            thrown = true;
            throw RecoverableUserCallbackError();
          }
        else if (mode == "unrecoverable")
          throw ExcMessage("Unrecoverable error in rhs_function");
      }
    ydot[0] = y[1];
    ydot[1] = -y[0];
  };

  VectorType y(2);
  y[0] = 0;
  y[1] = 1;
  try
    {
      ode.solve_ode(y);
      const double error = std::abs(y[0] - std::sin(data.final_time)) +
                           std::abs(y[1] - std::cos(data.final_time));
      deallog << "Solved, error: " << (error < 1e-6 ? "OK" : "too large")
              << std::endl;
    }
  catch (const RecoverableUserCallbackError &)
    {
      deallog << "Caught RecoverableUserCallbackError" << std::endl;
    }
  catch (const ExceptionBase &exc)
    {
      deallog << "Caught exception with expected message: " << std::boolalpha
              << (std::string(exc.what())
                    .find("Unrecoverable error in rhs_function") !=
                  std::string::npos)
              << std::endl;
    }
}



int
main()
{
  initlog();

  run("none");
  run("recoverable once");
  run("recoverable at start");
  run("unrecoverable");
}
