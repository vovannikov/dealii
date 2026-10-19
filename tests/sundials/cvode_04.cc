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

// Test CVode::solve_ode_incrementally() together with a restart of the solver
// triggered via solver_should_restart(), during which the size of the solution
// vector changes. Also checks get_local_tolerances(), custom_setup() and
// get_cvode_memory().
//
// Before the restart the harmonic oscillator y' = (y_1, -y_0) is solved. At
// the restart, a third component z with z' = -z and z(t_r) = 1 is appended to
// the solution vector, whose exact solution is exp(-(t-t_r)).
int
main()
{
  initlog();

  using VectorType = Vector<double>;

  SUNDIALS::CVode<VectorType>::AdditionalData data;
  data.initial_time       = 0.0;
  data.final_time         = 1.0; // ignored by solve_ode_incrementally()
  data.output_period      = 0.25;
  data.absolute_tolerance = 1e-10;
  data.relative_tolerance = 1e-9;
  data.linear_multistep_method =
    SUNDIALS::CVode<VectorType>::AdditionalData::adams;

  SUNDIALS::CVode<VectorType> ode(data);

  ode.rhs_function = [&](double, const VectorType &y, VectorType &ydot) {
    ydot[0] = y[1];
    ydot[1] = -y[0];
    if (y.size() == 3)
      ydot[2] = -y[2];
  };

  VectorType tolerances;
  ode.get_local_tolerances = [&]() -> VectorType & { return tolerances; };

  unsigned int n_custom_setup_calls = 0;
  ode.custom_setup                  = [&](void *cvode_mem) {
    AssertThrow(cvode_mem == ode.get_cvode_memory(), ExcInternalError());
    ++n_custom_setup_calls;
  };

  const double restart_time = 1.5;
  bool         restarted    = false;
  ode.solver_should_restart = [&](const double t, VectorType &sol) -> bool {
    if (!restarted && t >= restart_time - 1e-12)
      {
        restarted = true;
        VectorType old_sol(sol);
        sol.reinit(3);
        sol[0] = old_sol[0];
        sol[1] = old_sol[1];
        sol[2] = 1.0;
        tolerances.reinit(3);
        tolerances = 1e-10;
        return true;
      }
    return false;
  };

  ode.output_step =
    [&](const double t, const VectorType &sol, const unsigned int) {
      auto r = [](double x) { return std::round(x * 1000.0) / 1000.0; };
      deallog << t << ' ' << std::setprecision(4);
      for (const auto v : sol)
        deallog << r(v) << ' ';
      deallog << std::endl;
    };

  AssertThrow(ode.get_cvode_memory() == nullptr, ExcInternalError());

  tolerances.reinit(2);
  tolerances = 1e-10;

  VectorType y(2);
  y[0] = 0;
  y[1] = 1;
  for (const double t : {1.0, 2.0, 3.0})
    {
      deallog << "Solve until t = " << t << std::endl;
      ode.solve_ode_incrementally(y, t);
    }

  const double t_end = 3.0;
  const double error = std::abs(y[0] - std::sin(t_end)) +
                       std::abs(y[1] - std::cos(t_end)) +
                       std::abs(y[2] - std::exp(-(t_end - restart_time)));
  deallog << "Error: " << (error < 1e-6 ? "OK" : "too large") << std::endl;
  deallog << "Number of custom_setup() calls: " << n_custom_setup_calls
          << std::endl;
  AssertThrow(ode.get_cvode_memory() != nullptr, ExcInternalError());

  try
    {
      ode.solve_ode_incrementally(y, 2.0);
    }
  catch (const ExceptionBase &)
    {
      deallog << "Solving backwards in time correctly throws." << std::endl;
    }
}
