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
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/vector.h>

#include <deal.II/sundials/cvode.h>

#include "../tests.h"

// Test CVode with BDF methods and a Newton iteration using a custom linear
// solver provided via solve_linearized_system() and a custom preconditioner
// provided via jacobian_preconditioner_setup() and
// jacobian_preconditioner_solve(). The preconditioner is the exact inverse of
// I - gamma J.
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

  ode.jacobian_times_vector = [&](const VectorType &v,
                                  VectorType       &Jv,
                                  const double,
                                  const VectorType &,
                                  const VectorType &) { A.vmult(Jv, v); };

  bool         linear_solve_called = false;
  unsigned int n_gmres_iterations  = 0;
  unsigned int n_linear_solves     = 0;
  ode.solve_linearized_system =
    [&](SUNDIALS::SundialsOperator<VectorType>       &op,
        SUNDIALS::SundialsPreconditioner<VectorType> &prec,
        VectorType                                   &x,
        const VectorType                             &b,
        double                                        tol) {
      linear_solve_called = true;
      SolverControl           control(100, tol);
      SolverGMRES<VectorType> solver(control);
      solver.solve(op, x, b, prec);
      n_gmres_iterations += control.last_step();
      ++n_linear_solves;
    };

  // P = I - gamma A, its inverse is computed in the setup function
  FullMatrix<double> P_inv(2, 2);
  bool               preconditioner_setup_called = false;
  ode.jacobian_preconditioner_setup              = [&](const double,
                                          const VectorType &,
                                          const VectorType &,
                                          const int,
                                          int         &jcur,
                                          const double gamma) {
    preconditioner_setup_called = true;
    FullMatrix<double> P(IdentityMatrix(2));
    P.add(-gamma, A);
    P_inv.invert(P);
    jcur = 1;
  };

  bool preconditioner_solve_called  = false;
  ode.jacobian_preconditioner_solve = [&](const double,
                                          const VectorType &,
                                          const VectorType &,
                                          const VectorType &r,
                                          VectorType       &z,
                                          const double,
                                          const double,
                                          const int) {
    preconditioner_solve_called = true;
    P_inv.vmult(z, r);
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
  deallog << "solve_linearized_system called: " << linear_solve_called
          << std::endl;
  deallog << "jacobian_preconditioner_setup called: "
          << preconditioner_setup_called << std::endl;
  deallog << "jacobian_preconditioner_solve called: "
          << preconditioner_solve_called << std::endl;
  // With the exact inverse as preconditioner GMRES converges in at most one
  // iteration.
  deallog << "At most one GMRES iteration per solve: "
          << (n_gmres_iterations <= n_linear_solves) << std::endl;
}
