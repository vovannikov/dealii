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


#ifndef dealii_sundials_cvode_templates_h
#define dealii_sundials_cvode_templates_h

#include <deal.II/base/config.h>

#include <deal.II/sundials/cvode.h>

#ifdef DEAL_II_WITH_SUNDIALS

#  include <deal.II/base/discrete_time.h>
#  include <deal.II/base/exception_macros.h>

#  include <deal.II/sundials/n_vector.h>
#  include <deal.II/sundials/sunlinsol_wrapper.h>
#  include <deal.II/sundials/utilities.h>

#  include <cvode/cvode.h>
#  include <cvode/cvode_ls.h>
#  include <sunlinsol/sunlinsol_spgmr.h>
#  include <sunnonlinsol/sunnonlinsol_fixedpoint.h>

#endif

DEAL_II_NAMESPACE_OPEN

#ifdef DEAL_II_WITH_SUNDIALS
namespace SUNDIALS
{
  template <typename VectorType>
  CVode<VectorType>::CVode(const AdditionalData &data)
    : CVode(data, MPI_COMM_SELF)
  {}



  template <typename VectorType>
  CVode<VectorType>::CVode(const AdditionalData &data, const MPI_Comm mpi_comm)
    : data(data)
    , mpi_communicator(mpi_comm)
    , last_end_time(data.initial_time)
    , pending_exception(nullptr)
    , default_linear_solver(nullptr,
                            [](SUNLinearSolver solver) {
                              if (solver)
                                SUNLinSolFree(solver);
                            })
    , fixed_point_solver(nullptr,
                         [](SUNNonlinearSolver solver) {
                           if (solver)
                             SUNNonlinSolFree(solver);
                         })
    , cvode_mem(nullptr, [](void *mem) {
      if (mem)
        CVodeFree(&mem);
    })
  {
    set_functions_to_trigger_an_assert();

    // SUNDIALS will always duplicate communicators if we provide them. This
    // can cause problems if SUNDIALS is configured with MPI and we pass along
    // MPI_COMM_SELF in a serial application as MPI won't be
    // initialized. Hence, work around that by just not providing a
    // communicator in that case.
#  if DEAL_II_SUNDIALS_VERSION_GTE(7, 0, 0)
    SUNContext context;
    const int  status =
      SUNContext_Create(mpi_communicator == MPI_COMM_SELF ? SUN_COMM_NULL :
                                                            mpi_communicator,
                        &context);
    (void)status;
    AssertCVode(status);
    cvode_ctx = internal::SharedSUNContext(context);
#  elif DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
    SUNContext context;
    const int  status =
      SUNContext_Create(mpi_communicator == MPI_COMM_SELF ? nullptr :
                                                            &mpi_communicator,
                        &context);
    (void)status;
    AssertCVode(status);
    cvode_ctx = internal::SharedSUNContext(context);
#  endif
  }



  template <typename VectorType>
  CVode<VectorType>::~CVode()
  {
    free_memory();
    Assert(pending_exception == nullptr, ExcInternalError());
  }



  template <typename VectorType>
  void
  CVode<VectorType>::free_memory()
  {
    // The CVODE memory has to be freed before the solvers attached to it.
    cvode_mem.reset();
    fixed_point_solver.reset();
    default_linear_solver.reset();
    linear_solver.reset();
  }



  template <typename VectorType>
  unsigned int
  CVode<VectorType>::solve_ode(VectorType &solution)
  {
    DiscreteTime time(data.initial_time,
                      data.final_time,
                      data.initial_step_size);

    return do_evolve_time(solution, time, /* force_solver_restart = */ true);
  }



  template <typename VectorType>
  unsigned int
  CVode<VectorType>::solve_ode_incrementally(VectorType  &solution,
                                             const double intermediate_time,
                                             const bool   reset_solver)
  {
    AssertThrow(
      intermediate_time > last_end_time,
      dealii::ExcMessage(
        "The requested intermediate time is smaller than the last requested "
        "intermediate time."));

    const bool   do_reset = reset_solver || cvode_mem == nullptr;
    DiscreteTime time(last_end_time, intermediate_time, data.initial_step_size);
    return do_evolve_time(solution, time, do_reset);
  }



  template <typename VectorType>
  unsigned int
  CVode<VectorType>::do_evolve_time(VectorType   &solution,
                                    DiscreteTime &time,
                                    const bool    do_reset)
  {
    if (do_reset)
      {
        reset(time.get_current_time(), time.get_next_step_size(), solution);
        if (output_step)
          output_step(time.get_current_time(),
                      solution,
                      time.get_step_number());
      }

    // CVODE does not take steps past the stop time. Since the stop time set by
    // reset() is AdditionalData::final_time, which might be smaller than the
    // end time of an incremental solve, we have to set it to the actual end
    // time here and after each restart.
    const auto set_stop_time = [&]() {
      const int status = CVodeSetStopTime(cvode_mem.get(), time.get_end_time());
      (void)status;
      AssertCVode(status);
    };
    set_stop_time();

    auto solution_nvector = internal::make_nvector_view(solution
#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
                                                        ,
                                                        cvode_ctx
#  endif
    );

    // Accumulate the total number of steps taken by the solver
    unsigned int n_steps_total = 0;

    const auto get_last_num_steps = [&]() {
      long int  n_steps;
      const int status = CVodeGetNumSteps(cvode_mem.get(), &n_steps);
      (void)status;
      AssertCVode(status);
      return static_cast<unsigned int>(n_steps);
    };

    while (!time.is_at_end())
      {
        time.set_desired_next_step_size(data.output_period);

        // Having set up all of the ancillary things, finally call the main
        // CVODE function. Once we return, check what happened:
        // - If we have a pending recoverable exception, ignore it if SUNDIAL's
        //   return code was zero -- in that case, SUNDIALS managed to indeed
        //   recover and we no longer need the exception
        // - If we have any other exception, rethrow it
        // - If no exception, test that SUNDIALS really did successfully return
        //
        // Note that we have to use the global namespace qualifier to call the
        // CVODE function, as the name would otherwise refer to this class.
        Assert(pending_exception == nullptr, ExcInternalError());
        SUNDIALS::realtype actual_next_time;
        const int          status = ::CVode(cvode_mem.get(),
                                   time.get_next_time(),
                                   solution_nvector,
                                   &actual_next_time,
                                   CV_NORMAL);
        if (pending_exception)
          {
            try
              {
                std::rethrow_exception(pending_exception);
              }
            catch (const RecoverableUserCallbackError &)
              {
                pending_exception = nullptr;
                if (status == 0)
                  /* just eat the exception */;
                else
                  throw;
              }
            catch (...)
              {
                pending_exception = nullptr;
                throw;
              }
          }

        AssertCVode(status);

        // Then reflect this time advancement in our own DiscreteTime object
        time.set_next_step_size(actual_next_time - time.get_current_time());
        time.advance_time();

        while (solver_should_restart(time.get_current_time(), solution))
          {
            n_steps_total += get_last_num_steps();

            reset(time.get_current_time(),
                  time.get_previous_step_size(),
                  solution);
            set_stop_time();
          }

        if (output_step)
          output_step(time.get_current_time(),
                      solution,
                      time.get_step_number());
      }
    last_end_time = time.get_current_time();

    n_steps_total += get_last_num_steps();

    return n_steps_total;
  }



  template <typename VectorType>
  void
  CVode<VectorType>::reset(const double      current_time,
                           const double      current_time_step,
                           const VectorType &solution)
  {
    last_end_time = current_time;

    // All objects of the previous invocation have to be destroyed before new
    // ones are created with the same context.
    free_memory();

    Assert(rhs_function, ExcFunctionNotProvided("rhs_function"));

    const int lmm =
      data.linear_multistep_method == AdditionalData::adams ? CV_ADAMS : CV_BDF;

#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
    cvode_mem.reset(CVodeCreate(lmm, cvode_ctx));
#  else
    cvode_mem.reset(CVodeCreate(lmm));
#  endif
    Assert(cvode_mem != nullptr, ExcInternalError());

    auto rhs_callback = [](SUNDIALS::realtype t,
                           N_Vector           y,
                           N_Vector           ydot,
                           void              *user_data) -> int {
      Assert(user_data != nullptr, ExcInternalError());
      CVode<VectorType> &solver = *static_cast<CVode<VectorType> *>(user_data);

      auto *src_y    = internal::unwrap_nvector_const<VectorType>(y);
      auto *dst_ydot = internal::unwrap_nvector<VectorType>(ydot);

      return Utilities::call_and_possibly_capture_exception(
        solver.rhs_function, solver.pending_exception, t, *src_y, *dst_ydot);
    };

    // just a view on the memory in solution, all write operations on yy by
    // CVODE will automatically be mirrored to solution
    const auto initial_condition_nvector = internal::make_nvector_view(solution
#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
                                                                       ,
                                                                       cvode_ctx
#  endif
    );

    int status = CVodeInit(cvode_mem.get(),
                           rhs_callback,
                           current_time,
                           initial_condition_nvector);
    (void)status;
    AssertCVode(status);

    status = CVodeSetUserData(cvode_mem.get(), this);
    AssertCVode(status);

    set_tolerances();

    setup_system_solver(solution);

    if (data.maximum_order != 0)
      {
        status = CVodeSetMaxOrd(cvode_mem.get(), data.maximum_order);
        AssertCVode(status);
      }

    status = CVodeSetInitStep(cvode_mem.get(), current_time_step);
    AssertCVode(status);

    status = CVodeSetMinStep(cvode_mem.get(), data.minimum_step_size);
    AssertCVode(status);

    status = CVodeSetStopTime(cvode_mem.get(), data.final_time);
    AssertCVode(status);

    if (custom_setup)
      custom_setup(cvode_mem.get());
  }



  template <typename VectorType>
  void
  CVode<VectorType>::setup_system_solver(const VectorType &solution)
  {
    int status;
    (void)status;

    if (jacobian_times_vector)
      {
        // Newton iteration, which is the default nonlinear solver of CVODE,
        // with an iterative linear solver
        SUNLinearSolver sun_linear_solver;
        if (solve_linearized_system)
          {
            linear_solver =
              std::make_unique<internal::LinearSolverWrapper<VectorType>>(
                solve_linearized_system,
                pending_exception
#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
                ,
                cvode_ctx
#  endif
              );
            sun_linear_solver = *linear_solver;
          }
        else
          {
            // use default solver from SUNDIALS
            auto y_template = internal::make_nvector_view(solution
#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
                                                          ,
                                                          cvode_ctx
#  endif
            );
#  if DEAL_II_SUNDIALS_VERSION_LT(6, 0, 0)
            default_linear_solver.reset(SUNLinSol_SPGMR(
              y_template, PREC_NONE, 0 /*krylov subvectors, 0 uses default*/));
#  else
            default_linear_solver.reset(
              SUNLinSol_SPGMR(y_template,
                              SUN_PREC_NONE,
                              0 /*krylov subvectors, 0 uses default*/,
                              cvode_ctx));
#  endif
            sun_linear_solver = default_linear_solver.get();
          }
        status =
          CVodeSetLinearSolver(cvode_mem.get(), sun_linear_solver, nullptr);
        AssertCVode(status);

        auto jacobian_times_vector_callback = [](N_Vector           v,
                                                 N_Vector           Jv,
                                                 SUNDIALS::realtype t,
                                                 N_Vector           y,
                                                 N_Vector           fy,
                                                 void              *user_data,
                                                 N_Vector) -> int {
          Assert(user_data != nullptr, ExcInternalError());
          CVode<VectorType> &solver =
            *static_cast<CVode<VectorType> *>(user_data);

          auto *src_v  = internal::unwrap_nvector_const<VectorType>(v);
          auto *src_y  = internal::unwrap_nvector_const<VectorType>(y);
          auto *src_fy = internal::unwrap_nvector_const<VectorType>(fy);

          auto *dst_Jv = internal::unwrap_nvector<VectorType>(Jv);

          return Utilities::call_and_possibly_capture_exception(
            solver.jacobian_times_vector,
            solver.pending_exception,
            *src_v,
            *dst_Jv,
            t,
            *src_y,
            *src_fy);
        };

        auto jacobian_times_vector_setup_callback = [](SUNDIALS::realtype t,
                                                       N_Vector           y,
                                                       N_Vector           fy,
                                                       void *user_data) -> int {
          Assert(user_data != nullptr, ExcInternalError());
          CVode<VectorType> &solver =
            *static_cast<CVode<VectorType> *>(user_data);

          auto *src_y  = internal::unwrap_nvector_const<VectorType>(y);
          auto *src_fy = internal::unwrap_nvector_const<VectorType>(fy);

          return Utilities::call_and_possibly_capture_exception(
            solver.jacobian_times_vector_setup,
            solver.pending_exception,
            t,
            *src_y,
            *src_fy);
        };

        status = CVodeSetJacTimes(cvode_mem.get(),
                                  jacobian_times_vector_setup ?
                                    jacobian_times_vector_setup_callback :
                                    CVLsJacTimesSetupFn(nullptr),
                                  jacobian_times_vector_callback);
        AssertCVode(status);

        if (jacobian_preconditioner_solve)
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
              CVode<VectorType> &solver =
                *static_cast<CVode<VectorType> *>(user_data);

              auto *src_y  = internal::unwrap_nvector_const<VectorType>(y);
              auto *src_fy = internal::unwrap_nvector_const<VectorType>(fy);
              auto *src_r  = internal::unwrap_nvector_const<VectorType>(r);

              auto *dst_z = internal::unwrap_nvector<VectorType>(z);

              return Utilities::call_and_possibly_capture_exception(
                solver.jacobian_preconditioner_solve,
                solver.pending_exception,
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
              CVode<VectorType> &solver =
                *static_cast<CVode<VectorType> *>(user_data);

              auto *src_y  = internal::unwrap_nvector_const<VectorType>(y);
              auto *src_fy = internal::unwrap_nvector_const<VectorType>(fy);

              return Utilities::call_and_possibly_capture_exception(
                solver.jacobian_preconditioner_setup,
                solver.pending_exception,
                t,
                *src_y,
                *src_fy,
                jok,
                *jcurPtr,
                gamma);
            };

            status = CVodeSetPreconditioner(cvode_mem.get(),
                                            jacobian_preconditioner_setup ?
                                              jacobian_solver_setup_callback :
                                              CVLsPrecSetupFn(nullptr),
                                            solve_with_jacobian_callback);
            AssertCVode(status);
          }
      }
    else
      {
        // Anderson-accelerated fixed point iteration
        auto y_template = internal::make_nvector_view(solution
#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
                                                      ,
                                                      cvode_ctx
#  endif
        );

#  if DEAL_II_SUNDIALS_VERSION_LT(6, 0, 0)
        fixed_point_solver.reset(
          SUNNonlinSol_FixedPoint(y_template,
                                  data.anderson_acceleration_subspace));
#  else
        fixed_point_solver.reset(SUNNonlinSol_FixedPoint(
          y_template, data.anderson_acceleration_subspace, cvode_ctx));
#  endif

        status =
          CVodeSetNonlinearSolver(cvode_mem.get(), fixed_point_solver.get());
        AssertCVode(status);
      }

    status = CVodeSetMaxNonlinIters(cvode_mem.get(),
                                    data.maximum_non_linear_iterations);
    AssertCVode(status);
  }



  template <typename VectorType>
  void
  CVode<VectorType>::set_tolerances()
  {
    int status;
    (void)status;

    if (get_local_tolerances)
      {
        const auto abs_tols = internal::make_nvector_view(get_local_tolerances()
#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
                                                            ,
                                                          cvode_ctx
#  endif
        );
        status =
          CVodeSVtolerances(cvode_mem.get(), data.relative_tolerance, abs_tols);
        AssertCVode(status);
      }
    else
      {
        status = CVodeSStolerances(cvode_mem.get(),
                                   data.relative_tolerance,
                                   data.absolute_tolerance);
        AssertCVode(status);
      }
  }



  template <typename VectorType>
  void
  CVode<VectorType>::set_functions_to_trigger_an_assert()
  {
    solver_should_restart = [](const double, VectorType &) -> bool {
      return false;
    };
  }



  template <typename VectorType>
  void *
  CVode<VectorType>::get_cvode_memory() const
  {
    return cvode_mem.get();
  }

} // namespace SUNDIALS

#endif

DEAL_II_NAMESPACE_CLOSE
#endif
