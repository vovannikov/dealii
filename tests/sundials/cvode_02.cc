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

#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/vector.h>

#include <deal.II/sundials/cvode.h>

#include "../tests.h"

// Test CVode with BDF methods and a Newton iteration using the default
// SUNDIALS linear solver (SPGMR). Provides jacobian_times_vector() and
// jacobian_times_vector_setup().
//
// Solve the harmonic oscillator problem y' = A y with A = [0, 1; -k^2, 0] and
// y(0) = (0, k), whose exact solution is y(t) = (sin(k t), k cos(k t)).
int
main()
{
  initlog();

  using VectorType = Vector<double>;

  SUNDIALS::CVode<VectorType>::AdditionalData data;
  data.final_time         = 6.28;
  data.output_period      = 0.2;
  data.absolute_tolerance = 1e-10;
  data.relative_tolerance = 1e-9;

  SUNDIALS::CVode<VectorType> ode(data);

  const double kappa = 1.0;

  FullMatrix<double> A(2, 2);
  A(0, 1) = 1.0;
  A(1, 0) = -kappa * kappa;

  ode.rhs_function = [&](double, const VectorType &y, VectorType &ydot) {
    A.vmult(ydot, y);
  };

  bool setup_called = false;
  ode.jacobian_times_vector_setup =
    [&](const double, const VectorType &, const VectorType &) {
      setup_called = true;
    };

  bool jtimes_called        = false;
  ode.jacobian_times_vector = [&](const VectorType &v,
                                  VectorType       &Jv,
                                  const double,
                                  const VectorType &,
                                  const VectorType &) {
    jtimes_called = true;
    A.vmult(Jv, v);
  };

  ode.output_step =
    [&](const double t, const VectorType &sol, const unsigned int) {
      auto r = [](double x) { return std::round(x * 1000.0) / 1000.0; };
      deallog << t << ' ' << std::setprecision(4) << r(sol[0]) << ' '
              << r(sol[1]) << std::endl;
    };

  Vector<double> y(2);
  y[0] = 0;
  y[1] = kappa;
  ode.solve_ode(y);

  deallog << std::boolalpha;
  deallog << "jacobian_times_vector_setup called: " << setup_called
          << std::endl;
  deallog << "jacobian_times_vector called: " << jtimes_called << std::endl;
}
