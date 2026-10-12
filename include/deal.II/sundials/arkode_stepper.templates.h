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


#ifndef dealii_sundials_arkode_stepper_templates_h
#define dealii_sundials_arkode_stepper_templates_h

#include <deal.II/base/config.h>

#include <deal.II/sundials/arkode_stepper.h>

#ifdef DEAL_II_WITH_SUNDIALS

#  include <deal.II/base/utilities.h>

#  include <deal.II/sundials/arkode_exception.h>
#  include <deal.II/sundials/invocation_context.h>
#  include <deal.II/sundials/n_vector.h>
#  include <deal.II/sundials/sunlinsol_wrapper.h>
#  include <deal.II/sundials/utilities.h>

#  include <arkode/arkode_arkstep.h>
#  include <arkode/arkode_erkstep.h>
#  if DEAL_II_SUNDIALS_VERSION_GTE(7, 2, 0)
#    include <arkode/arkode_lsrkstep.h>
#    include <arkode/arkode_splittingstep.h>
#  endif
#  if DEAL_II_SUNDIALS_VERSION_GTE(7, 5, 0)
#    include <sundomeigest/sundomeigest_power.h>
#  endif
#  if DEAL_II_SUNDIALS_VERSION_GTE(7, 9, 0)
#    include <arkode/arkode_butcher_dirk.h>
#    include <arkode/arkode_butcher_erk.h>
#    include <arkode/arkode_mristep.h>
#  endif
#  include <sunlinsol/sunlinsol_spgmr.h>
#  include <sunnonlinsol/sunnonlinsol_fixedpoint.h>

#  include <iostream>

#endif // DEAL_II_WITH_SUNDIALS

DEAL_II_NAMESPACE_OPEN

#ifdef DEAL_II_WITH_SUNDIALS

namespace SUNDIALS
{
  namespace internal
  {
    /**
     * Right-hand side callback that evaluates the function object `Function`,
     * a data member of `Context::stepper`.
     */
    template <typename VectorType, typename Context, auto Function>
    int
    rhs_callback(SUNDIALS::realtype tt,
                 N_Vector           yy,
                 N_Vector           yp,
                 void              *user_data)
    {
      Assert(user_data != nullptr, ExcInternalError());
      auto &callback_ctx = *static_cast<Context *>(user_data);

      auto *src_yy = unwrap_nvector_const<VectorType>(yy);
      auto *dst_yp = unwrap_nvector<VectorType>(yp);

      return Utilities::call_and_possibly_capture_exception(
        callback_ctx.stepper->*Function,
        *callback_ctx.pending_exception,
        tt,
        *src_yy,
        *dst_yp);
    }



    /**
     * Options of setup_implicit_solver().
     */
    struct ImplicitSolverOptions
    {
      bool is_linear                = false;
      bool is_time_independent      = false;
      int  max_nonlinear_iterations = 10;
      int  anderson_subspace        = 3;
    };



    inline int
    set_linear_solver(void *arkode_mem, SUNLinearSolver solver)
    {
#  if DEAL_II_SUNDIALS_VERSION_GTE(7, 1, 0)
      return ARKodeSetLinearSolver(arkode_mem, solver, nullptr);
#  else
      return ARKStepSetLinearSolver(arkode_mem, solver, nullptr);
#  endif
    }

    inline int
    set_jacobian_times_vector(void                *arkode_mem,
                              ARKLsJacTimesSetupFn setup,
                              ARKLsJacTimesVecFn   product)
    {
#  if DEAL_II_SUNDIALS_VERSION_GTE(7, 1, 0)
      return ARKodeSetJacTimes(arkode_mem, setup, product);
#  else
      return ARKStepSetJacTimes(arkode_mem, setup, product);
#  endif
    }

    inline int
    set_preconditioner(void            *arkode_mem,
                       ARKLsPrecSetupFn setup,
                       ARKLsPrecSolveFn solve)
    {
#  if DEAL_II_SUNDIALS_VERSION_GTE(7, 1, 0)
      return ARKodeSetPreconditioner(arkode_mem, setup, solve);
#  else
      return ARKStepSetPreconditioner(arkode_mem, setup, solve);
#  endif
    }

    inline int
    set_linear(void *arkode_mem, int time_dependent)
    {
#  if DEAL_II_SUNDIALS_VERSION_GTE(7, 1, 0)
      return ARKodeSetLinear(arkode_mem, time_dependent);
#  else
      return ARKStepSetLinear(arkode_mem, time_dependent);
#  endif
    }

    inline int
    set_nonlinear_solver(void *arkode_mem, SUNNonlinearSolver solver)
    {
#  if DEAL_II_SUNDIALS_VERSION_GTE(7, 1, 0)
      return ARKodeSetNonlinearSolver(arkode_mem, solver);
#  else
      return ARKStepSetNonlinearSolver(arkode_mem, solver);
#  endif
    }

    inline int
    set_max_nonlinear_iterations(void *arkode_mem, int max_iterations)
    {
#  if DEAL_II_SUNDIALS_VERSION_GTE(7, 1, 0)
      return ARKodeSetMaxNonlinIters(arkode_mem, max_iterations);
#  else
      return ARKStepSetMaxNonlinIters(arkode_mem, max_iterations);
#  endif
    }



    /**
     * Set up the (non)linear solver and preconditioners of the implicit part
     * in the ARKODE memory object based on the function objects of @p stepper.
     * The function objects are called with the user data of ARKODE, which has
     * to be a `Context` whose `stepper` member is a pointer to @p stepper.
     *
     * @param solution The solution vector which is used as a template to create
     *   new vectors.
     */
    template <typename VectorType, typename Context, typename Stepper>
    void
    setup_implicit_solver(void                              *arkode_mem,
                          const Stepper                     &stepper,
                          const VectorType                  &solution,
                          const InvocationContext           &inv_ctx,
                          const ImplicitSolverOptions       &options,
                          ImplicitSolverStorage<VectorType> &storage)
    {
      // no point in setting up a solver when there is no linear system
      if (!stepper.implicit_function)
        return;

      int status;
      (void)status;
      // Initialize solver
      // currently only iterative linear solvers are supported
      if (stepper.jacobian_times_vector)
        {
          SUNLinearSolver sun_linear_solver;

          // The solvers of the previous setup are only replaced after ARKODE
          // uses the new ones.
          std::unique_ptr<LinearSolverWrapper<VectorType>> new_linear_solver;
          SUNLinearSolverPtr new_default_linear_solver(nullptr,
                                                       free_linear_solver);
          if (stepper.solve_linearized_system)
            {
              new_linear_solver =
                std::make_unique<LinearSolverWrapper<VectorType>>(
                  stepper.solve_linearized_system,
                  inv_ctx.pending_exception
#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
                  ,
                  inv_ctx.arkode_ctx
#  endif
                );
              sun_linear_solver = *new_linear_solver;
            }
          else
            {
              // use default solver from SUNDIALS
              // TODO give user options
              auto y_template = make_nvector_view(solution
#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
                                                  ,
                                                  inv_ctx.arkode_ctx
#  endif
              );
#  if DEAL_II_SUNDIALS_VERSION_LT(6, 0, 0)
              new_default_linear_solver.reset(
                SUNLinSol_SPGMR(y_template,
                                PREC_NONE,
                                0 /*krylov subvectors, 0 uses default*/));
#  else
              new_default_linear_solver.reset(
                SUNLinSol_SPGMR(y_template,
                                SUN_PREC_NONE,
                                0 /*krylov subvectors, 0 uses default*/,
                                inv_ctx.arkode_ctx));
#  endif
              sun_linear_solver = new_default_linear_solver.get();
            }
          status = set_linear_solver(arkode_mem, sun_linear_solver);
          AssertARKode(status);

          storage.linear_solver         = std::move(new_linear_solver);
          storage.default_linear_solver = std::move(new_default_linear_solver);

          auto jacobian_times_vector_callback = [](N_Vector           v,
                                                   N_Vector           Jv,
                                                   SUNDIALS::realtype t,
                                                   N_Vector           y,
                                                   N_Vector           fy,
                                                   void              *user_data,
                                                   N_Vector) -> int {
            Assert(user_data != nullptr, ExcInternalError());
            auto &callback_ctx = *static_cast<Context *>(user_data);

            auto *src_v  = unwrap_nvector_const<VectorType>(v);
            auto *src_y  = unwrap_nvector_const<VectorType>(y);
            auto *src_fy = unwrap_nvector_const<VectorType>(fy);

            auto *dst_Jv = unwrap_nvector<VectorType>(Jv);

            return Utilities::call_and_possibly_capture_exception(
              callback_ctx.stepper->jacobian_times_vector,
              *callback_ctx.pending_exception,
              *src_v,
              *dst_Jv,
              t,
              *src_y,
              *src_fy);
          };

          auto jacobian_times_vector_setup_callback =
            [](SUNDIALS::realtype t,
               N_Vector           y,
               N_Vector           fy,
               void              *user_data) -> int {
            Assert(user_data != nullptr, ExcInternalError());
            auto &callback_ctx = *static_cast<Context *>(user_data);

            auto *src_y  = unwrap_nvector_const<VectorType>(y);
            auto *src_fy = unwrap_nvector_const<VectorType>(fy);

            return Utilities::call_and_possibly_capture_exception(
              callback_ctx.stepper->jacobian_times_vector_setup,
              *callback_ctx.pending_exception,
              t,
              *src_y,
              *src_fy);
          };
          status =
            set_jacobian_times_vector(arkode_mem,
                                      stepper.jacobian_times_vector_setup ?
                                        jacobian_times_vector_setup_callback :
                                        ARKLsJacTimesSetupFn(nullptr),
                                      jacobian_times_vector_callback);
          AssertARKode(status);
          if (stepper.jacobian_preconditioner_solve)
            {
              auto solve_with_jacobian_callback = [](SUNDIALS::realtype t,
                                                     N_Vector           y,
                                                     N_Vector           fy,
                                                     N_Vector           r,
                                                     N_Vector           z,
                                                     SUNDIALS::realtype gamma,
                                                     SUNDIALS::realtype delta,
                                                     int                lr,
                                                     void *user_data) -> int {
                Assert(user_data != nullptr, ExcInternalError());
                auto &callback_ctx = *static_cast<Context *>(user_data);

                auto *src_y  = unwrap_nvector_const<VectorType>(y);
                auto *src_fy = unwrap_nvector_const<VectorType>(fy);
                auto *src_r  = unwrap_nvector_const<VectorType>(r);

                auto *dst_z = unwrap_nvector<VectorType>(z);

                return Utilities::call_and_possibly_capture_exception(
                  callback_ctx.stepper->jacobian_preconditioner_solve,
                  *callback_ctx.pending_exception,
                  t,
                  *src_y,
                  *src_fy,
                  *src_r,
                  *dst_z,
                  gamma,
                  delta,
                  lr);
              };

              auto jacobian_solver_setup_callback =
                [](SUNDIALS::realtype  t,
                   N_Vector            y,
                   N_Vector            fy,
                   SUNDIALS::booltype  jok,
                   SUNDIALS::booltype *jcurPtr,
                   SUNDIALS::realtype  gamma,
                   void               *user_data) -> int {
                Assert(user_data != nullptr, ExcInternalError());
                auto &callback_ctx = *static_cast<Context *>(user_data);

                auto *src_y  = unwrap_nvector_const<VectorType>(y);
                auto *src_fy = unwrap_nvector_const<VectorType>(fy);

                return Utilities::call_and_possibly_capture_exception(
                  callback_ctx.stepper->jacobian_preconditioner_setup,
                  *callback_ctx.pending_exception,
                  t,
                  *src_y,
                  *src_fy,
                  jok,
                  *jcurPtr,
                  gamma);
              };

              status =
                set_preconditioner(arkode_mem,
                                   stepper.jacobian_preconditioner_setup ?
                                     jacobian_solver_setup_callback :
                                     ARKLsPrecSetupFn(nullptr),
                                   solve_with_jacobian_callback);
              AssertARKode(status);
            }
          if (options.is_linear)
            {
              status =
                set_linear(arkode_mem, options.is_time_independent ? 0 : 1);
              AssertARKode(status);
            }
        }
      else
        {
          auto y_template = make_nvector_view(solution
#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
                                              ,
                                              inv_ctx.arkode_ctx
#  endif
          );

#  if DEAL_II_SUNDIALS_VERSION_LT(6, 0, 0)
          SUNNonlinearSolverPtr new_fixed_point_solver(
            SUNNonlinSol_FixedPoint(y_template, options.anderson_subspace),
            free_nonlinear_solver);
#  else
          SUNNonlinearSolverPtr new_fixed_point_solver(
            SUNNonlinSol_FixedPoint(y_template,
                                    options.anderson_subspace,
                                    inv_ctx.arkode_ctx),
            free_nonlinear_solver);
#  endif

          status =
            set_nonlinear_solver(arkode_mem, new_fixed_point_solver.get());
          AssertARKode(status);

          storage.fixed_point_solver = std::move(new_fixed_point_solver);
        }

      status = set_max_nonlinear_iterations(arkode_mem,
                                            options.max_nonlinear_iterations);
      AssertARKode(status);
    }
  } // namespace internal



  template <typename VectorType>
  ARKStepper<VectorType>::ARKStepper(const AdditionalData &data)
    : data(data)
    , default_mass_solver(nullptr, internal::free_linear_solver)
    , arkode_mem(nullptr, [](void *mem) {
      if (mem)
        ARKStepFree(&mem);
    })
  {
#  if DEAL_II_SUNDIALS_VERSION_LT(6, 4, 0)
    AssertThrow(
      data.implicit_butcher_table.empty() &&
        data.explicit_butcher_table.empty(),
      ExcMessage(
        "Setting ARK Butcher tables by name requires SUNDIALS version 6.4.0 "
        "or later. Set the order of accuracy instead or use custom_setup "
        "callback to set the Butcher tables manually using "
        "function ARKStepSetTableNum()."));
#  endif

    AssertThrow(
      data.order == 0 || (data.implicit_butcher_table.empty() &&
                          data.explicit_butcher_table.empty()),
      ExcMessage(
        "Either the order of accuracy or the Butcher table names may be "
        "specified, but not both."));
  }



  template <typename VectorType>
  void
  ARKStepper<VectorType>::reinit(double t0, const VectorType &y0)
  {
    const auto inv_ctx = this->invocation_context();

    // All objects of the previous invocation have to be destroyed before new
    // ones are created with the same context.
    arkode_mem.reset();
    implicit_solver.reset();
    default_mass_solver.reset();
    mass_solver.reset();

    Assert(explicit_function || implicit_function,
           ExcFunctionNotProvided("explicit_function || implicit_function"));

    // just a view on the memory in solution, all write operations on yy by
    // ARKODE will automatically be mirrored to solution
    const auto initial_condition_nvector =
      internal::make_nvector_view(y0
#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
                                  ,
                                  inv_ctx.arkode_ctx
#  endif
      );

    arkode_mem.reset(ARKStepCreate(
      explicit_function ?
        &internal::rhs_callback<VectorType,
                                CallbackContext,
                                &ARKStepper<VectorType>::explicit_function> :
        ARKRhsFn(nullptr),
      implicit_function ?
        &internal::rhs_callback<VectorType,
                                CallbackContext,
                                &ARKStepper<VectorType>::implicit_function> :
        ARKRhsFn(nullptr),
      t0,
      initial_condition_nvector
#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
      ,
      inv_ctx.arkode_ctx
#  endif
      ));
    Assert(arkode_mem != nullptr, ExcInternalError());

    callback_ctx = {this, &inv_ctx.pending_exception};
    int status   = ARKStepSetUserData(arkode_mem.get(), &callback_ctx);
    AssertARKode(status);

    setup_system_solver(y0);

    setup_mass_solver(y0);

    if (data.order != 0)
      {
#  if DEAL_II_SUNDIALS_VERSION_GTE(7, 1, 0)
        status = ARKodeSetOrder(arkode_mem.get(), data.order);
#  else
        status = ARKStepSetOrder(arkode_mem.get(), data.order);
#  endif
        AssertARKode(status);
      }
    else if (!data.implicit_butcher_table.empty() ||
             !data.explicit_butcher_table.empty())
      {
#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 4, 0)
        const std::string itable = data.implicit_butcher_table.empty() ?
                                     "ARKODE_DIRK_NONE" :
                                     data.implicit_butcher_table;
        const std::string etable = data.explicit_butcher_table.empty() ?
                                     "ARKODE_ERK_NONE" :
                                     data.explicit_butcher_table;
        status =
          ARKStepSetTableName(arkode_mem.get(), itable.c_str(), etable.c_str());
        AssertARKode(status);
#  endif
      }

    if (custom_setup)
      custom_setup(arkode_mem.get());
  }



  template <typename VectorType>
  void
  ARKStepper<VectorType>::resize(double t0, const VectorType &y0, double hscale)
  {
    Assert(arkode_mem != nullptr, ExcInternalError());

    const auto y0_nvector =
      internal::make_nvector_view(y0
#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
                                  ,
                                  this->invocation_context().arkode_ctx
#  endif
      );

    const int status =
#  if DEAL_II_SUNDIALS_VERSION_GTE(7, 1, 0)
      ARKodeResize(arkode_mem.get(), y0_nvector, hscale, t0, nullptr, nullptr);
#  else
      ARKStepResize(arkode_mem.get(), y0_nvector, hscale, t0, nullptr, nullptr);
#  endif
    (void)status;
    AssertARKode(status);

    // ARKODE does not resize the vectors held by its linear solver interface
    // and by user-attached nonlinear solvers; attaching the solvers again
    // reallocates them.
    setup_system_solver(y0);

    setup_mass_solver(y0);
  }



  template <typename VectorType>
  void
  ARKStepper<VectorType>::setup_system_solver(const VectorType &solution)
  {
    internal::ImplicitSolverOptions options;
    options.is_linear           = data.implicit_function_is_linear;
    options.is_time_independent = data.implicit_function_is_time_independent;
    options.max_nonlinear_iterations = data.maximum_non_linear_iterations;
    options.anderson_subspace        = data.anderson_acceleration_subspace;

    internal::setup_implicit_solver<VectorType, CallbackContext>(
      arkode_mem.get(),
      *this,
      solution,
      this->invocation_context(),
      options,
      implicit_solver);
  }



  template <typename VectorType>
  void
  ARKStepper<VectorType>::setup_mass_solver(const VectorType &solution)
  {
    const auto inv_ctx = this->invocation_context();

    int status;
    (void)status;

    if (mass_times_vector)
      {
        SUNLinearSolver sun_mass_linear_solver;

        // The solvers of the previous setup are only replaced after ARKODE
        // uses the new ones.
        std::unique_ptr<internal::LinearSolverWrapper<VectorType>>
                                     new_mass_solver;
        internal::SUNLinearSolverPtr new_default_mass_solver(
          nullptr, internal::free_linear_solver);
        if (solve_mass)
          {
            new_mass_solver.emplace(solve_mass,
                                    inv_ctx.pending_exception
#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
                                    ,
                                    inv_ctx.arkode_ctx
#  endif
            );
            sun_mass_linear_solver = *new_mass_solver;
          }
        else
          {
            auto y_template = internal::make_nvector_view(solution
#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
                                                          ,
                                                          inv_ctx.arkode_ctx
#  endif
            );
            new_default_mass_solver.emplace(
              internal::make_spgmr_linear_solver(y_template, inv_ctx));
            sun_mass_linear_solver = *new_default_mass_solver;
          }

        SUNDIALS::booltype mass_time_dependent =
          data.mass_is_time_independent ? SUNFALSE : SUNTRUE;

        status = ARKStepSetMassLinearSolver(arkode_mem.get(),
                                            sun_mass_linear_solver,
                                            nullptr,
                                            mass_time_dependent);
        AssertARKode(status);

        mass_solver         = std::move(new_mass_solver);
        default_mass_solver = std::move(new_default_mass_solver);

        auto mass_matrix_times_vector_setup_callback =
          [](SUNDIALS::realtype t, void *mtimes_data) -> int {
          Assert(mtimes_data != nullptr, ExcInternalError());
          auto &callback_ctx = *static_cast<CallbackContext *>(mtimes_data);

          return Utilities::call_and_possibly_capture_exception(
            callback_ctx.stepper->mass_times_vector_setup,
            *callback_ctx.pending_exception,
            t);
        };

        auto mass_matrix_times_vector_callback = [](N_Vector           v,
                                                    N_Vector           Mv,
                                                    SUNDIALS::realtype t,
                                                    void *mtimes_data) -> int {
          Assert(mtimes_data != nullptr, ExcInternalError());
          auto &callback_ctx = *static_cast<CallbackContext *>(mtimes_data);

          auto *src_v  = internal::unwrap_nvector_const<VectorType>(v);
          auto *dst_Mv = internal::unwrap_nvector<VectorType>(Mv);

          return Utilities::call_and_possibly_capture_exception(
            callback_ctx.stepper->mass_times_vector,
            *callback_ctx.pending_exception,
            t,
            *src_v,
            *dst_Mv);
        };

        status = ARKStepSetMassTimes(arkode_mem.get(),
                                     mass_times_vector_setup ?
                                       mass_matrix_times_vector_setup_callback :
                                       ARKLsMassTimesSetupFn(nullptr),
                                     mass_matrix_times_vector_callback,
                                     &callback_ctx);
        AssertARKode(status);

        if (mass_preconditioner_solve)
          {
            auto mass_matrix_solver_setup_callback =
              [](SUNDIALS::realtype t, void *user_data) -> int {
              Assert(user_data != nullptr, ExcInternalError());
              auto &callback_ctx = *static_cast<CallbackContext *>(user_data);

              return Utilities::call_and_possibly_capture_exception(
                callback_ctx.stepper->mass_preconditioner_setup,
                *callback_ctx.pending_exception,
                t);
            };

            auto solve_with_mass_matrix_callback = [](SUNDIALS::realtype t,
                                                      N_Vector           r,
                                                      N_Vector           z,
                                                      SUNDIALS::realtype delta,
                                                      int                lr,
                                                      void *user_data) -> int {
              Assert(user_data != nullptr, ExcInternalError());
              auto &callback_ctx = *static_cast<CallbackContext *>(user_data);

              auto *src_r = internal::unwrap_nvector_const<VectorType>(r);
              auto *dst_z = internal::unwrap_nvector<VectorType>(z);

              return Utilities::call_and_possibly_capture_exception(
                callback_ctx.stepper->mass_preconditioner_solve,
                *callback_ctx.pending_exception,
                t,
                *src_r,
                *dst_z,
                delta,
                lr);
            };

            status =
              ARKStepSetMassPreconditioner(arkode_mem.get(),
                                           mass_preconditioner_setup ?
                                             mass_matrix_solver_setup_callback :
                                             ARKLsMassPrecSetupFn(nullptr),
                                           solve_with_mass_matrix_callback);
            AssertARKode(status);
          }
      }
  }



  template <typename VectorType>
  void *
  ARKStepper<VectorType>::get_arkode_memory() const
  {
    return arkode_mem.get();
  }


  // ---------------------------------------------------------------------------
  // ERKStepper implementation
  // ---------------------------------------------------------------------------

  template <typename VectorType>
  ERKStepper<VectorType>::ERKStepper(const AdditionalData &data)
    : data(data)
    , arkode_mem(nullptr, [](void *mem) {
      if (mem)
        ERKStepFree(&mem);
    })
  {
#  if DEAL_II_SUNDIALS_VERSION_LT(6, 4, 0)
    AssertThrow(
      data.explicit_butcher_table.empty(),
      ExcMessage(
        "Setting a ERK Butcher table by name requires SUNDIALS version 6.4.0 "
        "or later. Set the order of accuracy instead or use custom_setup "
        "callback to set the Butcher tables manually using "
        "function ERKStepSetTableNum()."));
#  endif

    AssertThrow(
      data.order == 0 || data.explicit_butcher_table.empty(),
      ExcMessage(
        "Either the order of accuracy or the Butcher table name may be "
        "specified, but not both."));
  }



  template <typename VectorType>
  void
  ERKStepper<VectorType>::reinit(double t0, const VectorType &y0)
  {
    const auto inv_ctx = this->invocation_context();

    arkode_mem.reset();

    Assert(explicit_function, ExcFunctionNotProvided("explicit_function"));

    auto explicit_function_callback = [](SUNDIALS::realtype tt,
                                         N_Vector           yy,
                                         N_Vector           yp,
                                         void              *user_data) -> int {
      Assert(user_data != nullptr, ExcInternalError());
      auto &callback_ctx = *static_cast<CallbackContext *>(user_data);

      auto *src_yy = internal::unwrap_nvector_const<VectorType>(yy);
      auto *dst_yp = internal::unwrap_nvector<VectorType>(yp);

      return Utilities::call_and_possibly_capture_exception(
        callback_ctx.stepper->explicit_function,
        *callback_ctx.pending_exception,
        tt,
        *src_yy,
        *dst_yp);
    };

    auto initial_condition_nvector =
      internal::make_nvector_view(y0
#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
                                  ,
                                  inv_ctx.arkode_ctx
#  endif
      );

    arkode_mem.reset(ERKStepCreate(explicit_function_callback,
                                   t0,
                                   initial_condition_nvector
#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
                                   ,
                                   inv_ctx.arkode_ctx
#  endif
                                   ));
    Assert(arkode_mem != nullptr, ExcInternalError());

    callback_ctx = {this, &inv_ctx.pending_exception};
    int status   = ERKStepSetUserData(arkode_mem.get(), &callback_ctx);
    AssertARKode(status);

    if (data.order != 0)
      {
#  if DEAL_II_SUNDIALS_VERSION_GTE(7, 1, 0)
        status = ARKodeSetOrder(arkode_mem.get(), data.order);
#  else
        status = ERKStepSetOrder(arkode_mem.get(), data.order);
#  endif
        AssertARKode(status);
      }
    else if (!data.explicit_butcher_table.empty())
      {
#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 4, 0)
        status = ERKStepSetTableName(arkode_mem.get(),
                                     data.explicit_butcher_table.c_str());
        AssertARKode(status);
#  endif
      }

    if (custom_setup)
      custom_setup(arkode_mem.get());
  }


  template <typename VectorType>
  void
  ERKStepper<VectorType>::resize(double t0, const VectorType &y0, double hscale)
  {
    Assert(arkode_mem != nullptr, ExcInternalError());

    const auto inv_ctx = this->invocation_context();
    (void)inv_ctx;

    const auto y0_nvector = internal::make_nvector_view(y0
#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
                                                        ,
                                                        inv_ctx.arkode_ctx
#  endif
    );

    const int status =
#  if DEAL_II_SUNDIALS_VERSION_GTE(7, 1, 0)
      ARKodeResize(arkode_mem.get(), y0_nvector, hscale, t0, nullptr, nullptr);
#  else
      ERKStepResize(arkode_mem.get(), y0_nvector, hscale, t0, nullptr, nullptr);
#  endif
    (void)status;
    AssertARKode(status);
  }


  template <typename VectorType>
  void *
  ERKStepper<VectorType>::get_arkode_memory() const
  {
    return arkode_mem.get();
  }


#  if DEAL_II_SUNDIALS_VERSION_GTE(7, 2, 0)

  // --------------------------------------------------------------------------
  // LSRKStepperSTS
  // --------------------------------------------------------------------------

  template <typename VectorType>
  LSRKStepperSTS<VectorType>::LSRKStepperSTS(const AdditionalData &data)
    : data(data)
#    if DEAL_II_SUNDIALS_VERSION_GTE(7, 5, 0)
    , dom_eig_estimator(nullptr,
                        [](void *estimator) {
                          if (estimator)
                            {
                              SUNDomEigEstimator e =
                                static_cast<SUNDomEigEstimator>(estimator);
                              SUNDomEigEstimator_Destroy(&e);
                            }
                        })
#    endif
    , arkode_mem(nullptr, [](void *mem) {
      if (mem)
        ARKodeFree(&mem);
    })
  {}


  template <typename VectorType>
  void
  LSRKStepperSTS<VectorType>::reinit(double t0, const VectorType &y0)
  {
    const auto inv_ctx = this->invocation_context();

    // The estimator of the previous invocation has to be destroyed before new
    // objects are created with the same context.
    arkode_mem.reset();
#    if DEAL_II_SUNDIALS_VERSION_GTE(7, 5, 0)
    dom_eig_estimator.reset();
#    endif

    Assert(explicit_function, ExcFunctionNotProvided("explicit_function"));
#    if !DEAL_II_SUNDIALS_VERSION_GTE(7, 5, 0)
    Assert(dominant_eigenvalue_function,
           ExcFunctionNotProvided("dominant_eigenvalue_function"));
#    endif

    auto explicit_function_callback = [](SUNDIALS::realtype tt,
                                         N_Vector           yy,
                                         N_Vector           yp,
                                         void              *user_data) -> int {
      Assert(user_data != nullptr, ExcInternalError());
      auto &ctx    = *static_cast<CallbackContext *>(user_data);
      auto *src_yy = internal::unwrap_nvector_const<VectorType>(yy);
      auto *dst_yp = internal::unwrap_nvector<VectorType>(yp);
      return Utilities::call_and_possibly_capture_exception(
        ctx.stepper->explicit_function,
        *ctx.pending_exception,
        tt,
        *src_yy,
        *dst_yp);
    };

    auto dom_eig_callback = [](SUNDIALS::realtype  tt,
                               N_Vector            yy,
                               N_Vector            fn,
                               SUNDIALS::realtype *lambdaR,
                               SUNDIALS::realtype *lambdaI,
                               void               *user_data,
                               N_Vector /*temp1*/,
                               N_Vector /*temp2*/,
                               N_Vector /*temp3*/) -> int {
      Assert(user_data != nullptr, ExcInternalError());
      auto &ctx    = *static_cast<CallbackContext *>(user_data);
      auto *src_yy = internal::unwrap_nvector_const<VectorType>(yy);
      auto *src_fn = internal::unwrap_nvector_const<VectorType>(fn);

      std::complex<double> lambda;

      const int ret = Utilities::call_and_possibly_capture_exception(
        [&]() {
          lambda =
            ctx.stepper->dominant_eigenvalue_function(tt, *src_yy, *src_fn);
        },
        *ctx.pending_exception);

      *lambdaR = static_cast<SUNDIALS::realtype>(lambda.real());
      *lambdaI = static_cast<SUNDIALS::realtype>(lambda.imag());
      return ret;
    };

    auto initial_condition_nvector =
      internal::make_nvector_view(y0, inv_ctx.arkode_ctx);

    arkode_mem.reset(LSRKStepCreateSTS(explicit_function_callback,
                                       t0,
                                       initial_condition_nvector,
                                       inv_ctx.arkode_ctx));
    Assert(arkode_mem != nullptr, ExcInternalError());

    callback_ctx = {this, &inv_ctx.pending_exception};
    int status   = ARKodeSetUserData(arkode_mem.get(), &callback_ctx);
    AssertARKode(status);

    if (dominant_eigenvalue_function)
      {
        // The user supplied an explicit dominant-eigenvalue callback, so
        // register it with the LSRKStep module.
        status = LSRKStepSetDomEigFn(arkode_mem.get(), dom_eig_callback);
        AssertARKode(status);
      }
    else
      {
#    if DEAL_II_SUNDIALS_VERSION_GTE(7, 5, 0)
        // No callback was provided. Create a SUNDIALS built-in power-iteration
        // dominant-eigenvalue estimator and attach it. The estimator obtains
        // the dominant eigenvalue internally (via a difference quotient of the
        // explicit right-hand side), so no further user input is required.
        // The state vector y0 is only used to determine the vector layout for
        // the initial guess; the estimator clones it internally.
        attach_default_dom_eig_estimator(initial_condition_nvector,
                                         inv_ctx.arkode_ctx);

        if (data.dom_eig_estimator_num_warmups != numbers::invalid_unsigned_int)
          {
            status = LSRKStepSetNumDomEigEstInitPreprocessIters(
              arkode_mem.get(), data.dom_eig_estimator_num_warmups);
            AssertARKode(status);
          }
#    else
        // Older SUNDIALS versions do not provide a built-in estimator, so a
        // dominant-eigenvalue callback is mandatory. This is also guarded by
        // the Assert at the top of this function.
        Assert(dominant_eigenvalue_function,
               ExcFunctionNotProvided("dominant_eigenvalue_function"));
#    endif
      }

    if (data.dom_eig_frequency != numbers::invalid_unsigned_int)
      {
        status =
          LSRKStepSetDomEigFrequency(arkode_mem.get(), data.dom_eig_frequency);
        AssertARKode(status);
      }

    if (data.max_num_stages > 0)
      {
        status = LSRKStepSetMaxNumStages(arkode_mem.get(),
                                         static_cast<int>(data.max_num_stages));
        AssertARKode(status);
      }

    if (!data.method_name.empty())
      {
        status = LSRKStepSetSTSMethodByName(arkode_mem.get(),
                                            data.method_name.c_str());
        AssertARKode(status);
      }

    if (custom_setup)
      custom_setup(arkode_mem.get());
  }


#    if DEAL_II_SUNDIALS_VERSION_GTE(7, 5, 0)
  template <typename VectorType>
  void
  LSRKStepperSTS<VectorType>::attach_default_dom_eig_estimator(
    N_Vector   y,
    SUNContext context)
  {
    SUNDomEigEstimator estimator =
      SUNDomEigEstimator_Power(y,
                               data.dom_eig_estimator_max_iters,
                               data.dom_eig_estimator_rel_tol,
                               context);
    Assert(estimator != nullptr, ExcInternalError());

    const int status = LSRKStepSetDomEigEstimator(arkode_mem.get(), estimator);
    AssertARKode(status);
    (void)status;

    // On resize the previous estimator is released here; LSRKStep no longer
    // references it.
    dom_eig_estimator.reset(static_cast<void *>(estimator));
  }
#    endif


  template <typename VectorType>
  void
  LSRKStepperSTS<VectorType>::resize(double            t0,
                                     const VectorType &y0,
                                     double            hscale)
  {
    Assert(arkode_mem != nullptr, ExcInternalError());

    const auto inv_ctx = this->invocation_context();

    const auto y0_nvector = internal::make_nvector_view(y0, inv_ctx.arkode_ctx);

    int status =
      ARKodeResize(arkode_mem.get(), y0_nvector, hscale, t0, nullptr, nullptr);
    AssertARKode(status);

#    if DEAL_II_SUNDIALS_VERSION_GTE(7, 5, 0)
    // The built-in estimator holds vectors cloned from the old state vector.
    // LSRKStep only initializes the estimator on the first initialization, not
    // on a resize, so this has to be done here.
    if (!dominant_eigenvalue_function)
      attach_default_dom_eig_estimator(y0_nvector, inv_ctx.arkode_ctx);
#    endif
    (void)status;
  }


  template <typename VectorType>
  void *
  LSRKStepperSTS<VectorType>::get_arkode_memory() const
  {
    return arkode_mem.get();
  }


  // --------------------------------------------------------------------------
  // LSRKStepperSSP
  // --------------------------------------------------------------------------

  template <typename VectorType>
  LSRKStepperSSP<VectorType>::LSRKStepperSSP(const AdditionalData &data)
    : data(data)
    , arkode_mem(nullptr, [](void *mem) {
      if (mem)
        ARKodeFree(&mem);
    })
  {}


  template <typename VectorType>
  void
  LSRKStepperSSP<VectorType>::reinit(double t0, const VectorType &y0)
  {
    const auto inv_ctx = this->invocation_context();

    arkode_mem.reset();

    Assert(explicit_function, ExcFunctionNotProvided("explicit_function"));

    auto explicit_function_callback = [](SUNDIALS::realtype tt,
                                         N_Vector           yy,
                                         N_Vector           yp,
                                         void              *user_data) -> int {
      Assert(user_data != nullptr, ExcInternalError());
      auto &ctx    = *static_cast<CallbackContext *>(user_data);
      auto *src_yy = internal::unwrap_nvector_const<VectorType>(yy);
      auto *dst_yp = internal::unwrap_nvector<VectorType>(yp);
      return Utilities::call_and_possibly_capture_exception(
        ctx.stepper->explicit_function,
        *ctx.pending_exception,
        tt,
        *src_yy,
        *dst_yp);
    };

    auto initial_condition_nvector =
      internal::make_nvector_view(y0, inv_ctx.arkode_ctx);

    arkode_mem.reset(LSRKStepCreateSSP(explicit_function_callback,
                                       t0,
                                       initial_condition_nvector,
                                       inv_ctx.arkode_ctx));
    Assert(arkode_mem != nullptr, ExcInternalError());

    callback_ctx = {this, &inv_ctx.pending_exception};
    int status   = ARKodeSetUserData(arkode_mem.get(), &callback_ctx);
    AssertARKode(status);

    if (!data.method_name.empty())
      {
        status = LSRKStepSetSSPMethodByName(arkode_mem.get(),
                                            data.method_name.c_str());
        AssertARKode(status);
      }

    if (data.num_stages > 0)
      {
        status = LSRKStepSetNumSSPStages(arkode_mem.get(),
                                         static_cast<int>(data.num_stages));
        AssertARKode(status);
      }

    if (custom_setup)
      custom_setup(arkode_mem.get());
  }


  template <typename VectorType>
  void
  LSRKStepperSSP<VectorType>::resize(double            t0,
                                     const VectorType &y0,
                                     double            hscale)
  {
    Assert(arkode_mem != nullptr, ExcInternalError());

    const auto inv_ctx = this->invocation_context();

    const auto y0_nvector = internal::make_nvector_view(y0, inv_ctx.arkode_ctx);

    const int status =
      ARKodeResize(arkode_mem.get(), y0_nvector, hscale, t0, nullptr, nullptr);
    (void)status;
    AssertARKode(status);
  }


  template <typename VectorType>
  void *
  LSRKStepperSSP<VectorType>::get_arkode_memory() const
  {
    return arkode_mem.get();
  }


  // ---------------------------------------------------------------------------
  // SplittingStepper implementation
  // ---------------------------------------------------------------------------

  template <typename VectorType>
  SplittingStepper<VectorType>::SplittingStepper(
    const std::vector<std::shared_ptr<ARKodeStepper<VectorType>>> &sub_steppers,
    const AdditionalData                                          &data)
    : sub_steppers(sub_steppers)
    , arkode_mem(nullptr,
                 [](void *mem) {
                   if (mem)
                     ARKodeFree(&mem);
                 })
    , data(data)
  {
    AssertThrow(data.step_size > 0,
                ExcMessage("SplittingStepper requires a positive step size."));

    AssertThrow(sub_steppers.size() > 1,
                ExcMessage(
                  "SplittingStepper requires at least two sub-steppers."));
  }


  template <typename VectorType>
  void
  SplittingStepper<VectorType>::attach(
    std::exception_ptr               &pending_exception,
    const internal::SharedSUNContext &context)
  {
    ARKodeStepper<VectorType>::attach(pending_exception, context);

    for (const auto &sub : sub_steppers)
      {
        Assert(sub != nullptr, ExcInternalError());
        sub->attach(pending_exception, context);
      }
  }


  template <typename VectorType>
  void
  SplittingStepper<VectorType>::reinit(double t0, const VectorType &y0)
  {
    const auto inv_ctx = this->invocation_context();

    arkode_mem.reset();
    sun_steppers.clear();

    // Initialize each partition sub-stepper.
    for (const auto &sub : sub_steppers)
      {
        Assert(sub != nullptr, ExcInternalError());
        sub->reinit(t0, y0);
      }

    // Wrap each sub-stepper's ARKODE memory block in a SUNStepper object.
    for (const auto &sub : sub_steppers)
      {
        SUNStepper raw = nullptr;
        const int  status =
          ARKodeCreateSUNStepper(sub->get_arkode_memory(), &raw);
        AssertARKode(status);
        sun_steppers.emplace_back(raw, [](SUNStepper s) {
          if (s)
            SUNStepper_Destroy(&s);
        });
      }

    // Collect raw handles for the C API call.
    std::vector<SUNStepper> raw_sun_steppers(sun_steppers.size());
    std::transform(sun_steppers.begin(),
                   sun_steppers.end(),
                   raw_sun_steppers.begin(),
                   [](const auto &ptr) { return ptr.get(); });

    auto initial_condition_nvector =
      internal::make_nvector_view(y0, inv_ctx.arkode_ctx);

    arkode_mem.reset(SplittingStepCreate(raw_sun_steppers.data(),
                                         raw_sun_steppers.size(),
                                         t0,
                                         initial_condition_nvector,
                                         inv_ctx.arkode_ctx));
    Assert(arkode_mem != nullptr, ExcInternalError());

    if (data.step_size > 0.0)
      {
        const int status = ARKodeSetFixedStep(arkode_mem.get(), data.step_size);
        AssertARKode(status);
      }

    if (!data.method_name.empty())
      {
        SplittingStepCoefficients coeffs =
          SplittingStepCoefficients_LoadCoefficientsByName(
            data.method_name.c_str());
        AssertThrow(
          coeffs != nullptr,
          ExcMessage(
            "SplittingStepCoefficients_LoadCoefficientsByName could not load "
            "coefficients named '" +
            data.method_name + "'."));
        const int status =
          SplittingStepSetCoefficients(arkode_mem.get(), coeffs);
        SplittingStepCoefficients_Destroy(&coeffs);
        AssertARKode(status);
      }

    if (custom_setup)
      custom_setup(arkode_mem.get());
  }


  template <typename VectorType>
  void
  SplittingStepper<VectorType>::resize(double            t0,
                                       const VectorType &y0,
                                       double            hscale)
  {
    Assert(arkode_mem != nullptr, ExcInternalError());

    // The sub-steppers are reset to the outer state at every step, so their
    // size has to match before the outer stepper is used again.
    for (const auto &sub : sub_steppers)
      {
        Assert(sub != nullptr, ExcInternalError());
        sub->resize(t0, y0, hscale);
      }

    const auto y0_nvector =
      internal::make_nvector_view(y0, this->invocation_context().arkode_ctx);

    const int status =
      ARKodeResize(arkode_mem.get(), y0_nvector, hscale, t0, nullptr, nullptr);
    (void)status;
    AssertARKode(status);
  }


  template <typename VectorType>
  void *
  SplittingStepper<VectorType>::get_arkode_memory() const
  {
    return arkode_mem.get();
  }

#  endif // DEAL_II_SUNDIALS_VERSION_GTE(7, 2, 0)


#  if DEAL_II_SUNDIALS_VERSION_GTE(7, 9, 0)

  // ---------------------------------------------------------------------------
  // MRIStepperBase implementation
  // ---------------------------------------------------------------------------

  template <typename VectorType>
  MRIStepperBase<VectorType>::MRIStepperBase(const MRIStepSlowData &slow_data)
    : slow_data(slow_data)
  {
    const unsigned int n_tables = !slow_data.coupling_table.empty() +
                                  !slow_data.explicit_butcher_table.empty() +
                                  !slow_data.implicit_butcher_table.empty();
    AssertThrow(n_tables <= 1,
                ExcMessage("At most one of the coupling table, the explicit "
                           "Butcher table and the implicit Butcher table may "
                           "be specified."));
  }



  template <typename VectorType>
  void
  MRIStepperBase<VectorType>::setup_coupling_and_controller(
    void *arkode_mem) const
  {
    MRIStepCoupling coupling = nullptr;

    if (!slow_data.coupling_table.empty())
      {
        coupling =
          MRIStepCoupling_LoadTableByName(slow_data.coupling_table.c_str());
        AssertThrow(coupling != nullptr,
                    ExcMessage("MRIStepCoupling_LoadTableByName could not "
                               "load a table named '" +
                               slow_data.coupling_table + "'."));
      }
    else if (!slow_data.explicit_butcher_table.empty() ||
             !slow_data.implicit_butcher_table.empty())
      {
        const bool is_explicit  = !slow_data.explicit_butcher_table.empty();
        const std::string &name = is_explicit ?
                                    slow_data.explicit_butcher_table :
                                    slow_data.implicit_butcher_table;

        ARKodeButcherTable table =
          is_explicit ? ARKodeButcherTable_LoadERKByName(name.c_str()) :
                        ARKodeButcherTable_LoadDIRKByName(name.c_str());
        AssertThrow(table != nullptr,
                    ExcMessage("The Butcher table '" + name +
                               "' could not be loaded."));
        coupling = MRIStepCoupling_MIStoMRI(table, table->q, table->p);
        ARKodeButcherTable_Free(table);
        AssertThrow(coupling != nullptr,
                    ExcMessage("The Butcher table '" + name +
                               "' cannot be converted to an MRI coupling "
                               "table. Adaptive steps require a table with an "
                               "embedding."));
      }

    int status = ARK_SUCCESS;
    if (coupling != nullptr)
      {
        status = MRIStepSetCoupling(arkode_mem, coupling);
        MRIStepCoupling_Free(coupling);
        AssertARKode(status);
      }

    if (!slow_data.controller.empty())
      {
        status = ARKodeSetAdaptControllerByName(arkode_mem,
                                                slow_data.controller.c_str());
        AssertARKode(status);
      }
    (void)status;
  }



  template <typename VectorType>
  template <typename Context>
  void
  MRIStepperBase<VectorType>::setup_slow_solver(void             *arkode_mem,
                                                const VectorType &y)
  {
    internal::ImplicitSolverOptions options;
    options.is_linear = slow_data.implicit_function_is_linear;
    options.is_time_independent =
      slow_data.implicit_function_is_time_independent;
    options.max_nonlinear_iterations = slow_data.maximum_non_linear_iterations;
    options.anderson_subspace        = slow_data.anderson_acceleration_subspace;

    internal::setup_implicit_solver<VectorType, Context>(
      arkode_mem,
      *this,
      y,
      this->invocation_context(),
      options,
      implicit_solver);
  }


  // ---------------------------------------------------------------------------
  // MRIStepper implementation
  // ---------------------------------------------------------------------------

  template <typename VectorType>
  MRIStepper<VectorType>::MRIStepper(
    std::shared_ptr<ARKodeStepper<VectorType>> inner,
    const AdditionalData                      &data)
    : MRIStepperBase<VectorType>(data.slow)
    , inner(inner)
    , inner_stepper(nullptr,
                    [](MRIStepInnerStepper s) {
                      if (s)
                        MRIStepInnerStepper_Free(&s);
                    })
    , arkode_mem(nullptr, [](void *mem) {
      if (mem)
        ARKodeFree(&mem);
    })
  {
    AssertThrow(this->inner != nullptr,
                ExcMessage("MRIStepper requires an inner stepper."));
  }


  template <typename VectorType>
  void
  MRIStepper<VectorType>::attach(std::exception_ptr &pending_exception,
                                 const internal::SharedSUNContext &context)
  {
    ARKodeStepper<VectorType>::attach(pending_exception, context);
    inner->attach(pending_exception, context);
  }


  template <typename VectorType>
  void
  MRIStepper<VectorType>::reinit(double t0, const VectorType &y0)
  {
    const auto inv_ctx = this->invocation_context();

    // The objects that refer to the inner stepper have to be destroyed before
    // it is rebuilt.
    arkode_mem.reset();
    inner_stepper.reset();
    this->implicit_solver.reset();

    Assert(this->explicit_function || this->implicit_function,
           ExcFunctionNotProvided("explicit_function || implicit_function"));

    inner->reinit(t0, y0);

    MRIStepInnerStepper raw = nullptr;
    int                 status =
      ARKodeCreateMRIStepInnerStepper(inner->get_arkode_memory(), &raw);
    AssertThrow(status == ARK_SUCCESS,
                ExcMessage("The inner stepper cannot be used by MRIStepper. "
                           "It must support forcing, which is the case for "
                           "ARKStepper, ERKStepper, LSRKStepperSTS, "
                           "LSRKStepperSSP, MRIStepper and ExtSTSStepper."));
    inner_stepper.reset(raw);

    const auto initial_condition_nvector =
      internal::make_nvector_view(y0, inv_ctx.arkode_ctx);

    arkode_mem.reset(MRIStepCreate(
      this->explicit_function ?
        &internal::rhs_callback<VectorType,
                                CallbackContext,
                                &MRIStepper<VectorType>::explicit_function> :
        ARKRhsFn(nullptr),
      this->implicit_function ?
        &internal::rhs_callback<VectorType,
                                CallbackContext,
                                &MRIStepper<VectorType>::implicit_function> :
        ARKRhsFn(nullptr),
      t0,
      initial_condition_nvector,
      raw,
      inv_ctx.arkode_ctx));
    Assert(arkode_mem != nullptr, ExcInternalError());

    callback_ctx = {this, &inv_ctx.pending_exception};
    status       = ARKodeSetUserData(arkode_mem.get(), &callback_ctx);
    AssertARKode(status);

    this->setup_coupling_and_controller(arkode_mem.get());
    this->template setup_slow_solver<CallbackContext>(arkode_mem.get(), y0);

    if (this->custom_setup)
      this->custom_setup(arkode_mem.get());
  }


  template <typename VectorType>
  void
  MRIStepper<VectorType>::resize(double t0, const VectorType &y0, double hscale)
  {
    Assert(arkode_mem != nullptr, ExcInternalError());

    inner->resize(t0, y0, hscale);

    const auto y0_nvector =
      internal::make_nvector_view(y0, this->invocation_context().arkode_ctx);

    const int status =
      ARKodeResize(arkode_mem.get(), y0_nvector, hscale, t0, nullptr, nullptr);
    AssertARKode(status);
    (void)status;

    this->template setup_slow_solver<CallbackContext>(arkode_mem.get(), y0);
  }


  template <typename VectorType>
  void *
  MRIStepper<VectorType>::get_arkode_memory() const
  {
    return arkode_mem.get();
  }


  template <typename VectorType>
  std::shared_ptr<ARKodeStepper<VectorType>>
  MRIStepper<VectorType>::get_inner_stepper() const
  {
    return inner;
  }


  // ---------------------------------------------------------------------------
  // ExtSTSStepper implementation
  // ---------------------------------------------------------------------------

  template <typename VectorType>
  ExtSTSStepper<VectorType>::ExtSTSStepper(const AdditionalData &data)
    : MRIStepperBase<VectorType>(data.slow)
    , data(data)
    , arkode_mem(nullptr, [](void *mem) {
      if (mem)
        ARKodeFree(&mem);
    })
  {}


  template <typename VectorType>
  void
  ExtSTSStepper<VectorType>::reinit(double t0, const VectorType &y0)
  {
    const auto inv_ctx = this->invocation_context();

    arkode_mem.reset();
    sts_mem = nullptr;
    this->implicit_solver.reset();

    Assert(sts_function, ExcFunctionNotProvided("sts_function"));
    Assert(dominant_eigenvalue_function,
           ExcFunctionNotProvided("dominant_eigenvalue_function"));
    Assert(this->explicit_function || this->implicit_function,
           ExcFunctionNotProvided("explicit_function || implicit_function"));

    auto dom_eig_callback = [](SUNDIALS::realtype  tt,
                               N_Vector            yy,
                               N_Vector            fn,
                               SUNDIALS::realtype *lambdaR,
                               SUNDIALS::realtype *lambdaI,
                               void               *user_data,
                               N_Vector /*temp1*/,
                               N_Vector /*temp2*/,
                               N_Vector /*temp3*/) -> int {
      Assert(user_data != nullptr, ExcInternalError());
      auto &ctx    = *static_cast<CallbackContext *>(user_data);
      auto *src_yy = internal::unwrap_nvector_const<VectorType>(yy);
      auto *src_fn = internal::unwrap_nvector_const<VectorType>(fn);

      std::complex<double> lambda;

      const int ret = Utilities::call_and_possibly_capture_exception(
        [&]() {
          lambda =
            ctx.stepper->dominant_eigenvalue_function(tt, *src_yy, *src_fn);
        },
        *ctx.pending_exception);

      *lambdaR = static_cast<SUNDIALS::realtype>(lambda.real());
      *lambdaI = static_cast<SUNDIALS::realtype>(lambda.imag());
      return ret;
    };

    const auto initial_condition_nvector =
      internal::make_nvector_view(y0, inv_ctx.arkode_ctx);

    arkode_mem.reset(MRIStepCreateExtSTS(
      &internal::rhs_callback<VectorType,
                              CallbackContext,
                              &ExtSTSStepper<VectorType>::sts_function>,
      this->explicit_function ?
        &internal::rhs_callback<VectorType,
                                CallbackContext,
                                &ExtSTSStepper<VectorType>::explicit_function> :
        ARKRhsFn(nullptr),
      this->implicit_function ?
        &internal::rhs_callback<VectorType,
                                CallbackContext,
                                &ExtSTSStepper<VectorType>::implicit_function> :
        ARKRhsFn(nullptr),
      t0,
      initial_condition_nvector,
      inv_ctx.arkode_ctx));
    Assert(arkode_mem != nullptr, ExcInternalError());

    // ExtSTS forwards the user data to the inner LSRK integrator.
    callback_ctx = {this, &inv_ctx.pending_exception};
    int status   = ARKodeSetUserData(arkode_mem.get(), &callback_ctx);
    AssertARKode(status);

    status = MRIStepGetSTS(arkode_mem.get(), &sts_mem);
    AssertARKode(status);
    Assert(sts_mem != nullptr, ExcInternalError());

    status = LSRKStepSetDomEigFn(sts_mem, dom_eig_callback);
    AssertARKode(status);

    if (data.sts.dom_eig_frequency != numbers::invalid_unsigned_int)
      {
        status =
          LSRKStepSetDomEigFrequency(sts_mem, data.sts.dom_eig_frequency);
        AssertARKode(status);
      }

    if (data.sts.max_num_stages > 0)
      {
        status =
          LSRKStepSetMaxNumStages(sts_mem,
                                  static_cast<int>(data.sts.max_num_stages));
        AssertARKode(status);
      }

    if (!data.sts.method_name.empty())
      {
        status =
          LSRKStepSetSTSMethodByName(sts_mem, data.sts.method_name.c_str());
        AssertARKode(status);
      }

    this->setup_coupling_and_controller(arkode_mem.get());
    this->template setup_slow_solver<CallbackContext>(arkode_mem.get(), y0);

    if (this->custom_setup)
      this->custom_setup(arkode_mem.get());

    if (sts_custom_setup)
      sts_custom_setup(sts_mem);
  }


  template <typename VectorType>
  void
  ExtSTSStepper<VectorType>::resize(double            t0,
                                    const VectorType &y0,
                                    double            hscale)
  {
    Assert(arkode_mem != nullptr, ExcInternalError());

    const auto inv_ctx = this->invocation_context();

    const auto y0_nvector = internal::make_nvector_view(y0, inv_ctx.arkode_ctx);

    int status =
      ARKodeResize(arkode_mem.get(), y0_nvector, hscale, t0, nullptr, nullptr);
    AssertARKode(status);

    // ExtSTS sets the step size of the inner integrator in every stage.
    status = ARKodeResize(sts_mem, y0_nvector, 1.0, t0, nullptr, nullptr);
    AssertARKode(status);
    (void)status;

    this->template setup_slow_solver<CallbackContext>(arkode_mem.get(), y0);
  }


  template <typename VectorType>
  void *
  ExtSTSStepper<VectorType>::get_arkode_memory() const
  {
    return arkode_mem.get();
  }


  template <typename VectorType>
  void *
  ExtSTSStepper<VectorType>::get_sts_memory() const
  {
    return sts_mem;
  }

#  endif // DEAL_II_SUNDIALS_VERSION_GTE(7, 9, 0)

} // namespace SUNDIALS

#endif // DEAL_II_WITH_SUNDIALS

DEAL_II_NAMESPACE_CLOSE

#endif
