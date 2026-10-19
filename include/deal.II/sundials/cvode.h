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


#ifndef dealii_sundials_cvode_h
#define dealii_sundials_cvode_h

#include <deal.II/base/config.h>


#ifdef DEAL_II_WITH_SUNDIALS

#  include <deal.II/base/discrete_time.h>
#  include <deal.II/base/exceptions.h>
#  include <deal.II/base/mpi_stub.h>
#  include <deal.II/base/parameter_handler.h>

#  ifdef DEAL_II_WITH_PETSC
#    include <deal.II/lac/petsc_block_vector.h>
#    include <deal.II/lac/petsc_vector.h>
#  endif
#  include <deal.II/lac/vector.h>

#  include <deal.II/sundials/invocation_context.h>
#  include <deal.II/sundials/n_vector.h>
#  include <deal.II/sundials/sundials_types.h>
#  include <deal.II/sundials/sunlinsol_wrapper.h>

#  include <cvode/cvode.h>
#  include <sundials/sundials_linearsolver.h>
#  include <sundials/sundials_nonlinearsolver.h>

#  include <exception>
#  include <functional>
#  include <memory>
#  include <type_traits>

#endif

DEAL_II_NAMESPACE_OPEN

#ifdef DEAL_II_WITH_SUNDIALS
namespace SUNDIALS
{
  /**
   * Interface to the SUNDIALS variable-order, variable-step linear multistep
   * solver CVODE.
   *
   * The class CVode is a wrapper to the SUNDIALS CVODE package, which solves
   * stiff and nonstiff ordinary differential equation (ODE) initial value
   * problems (IVPs) of the form
   * \f[
   *   \dot y = f(t, y), \qquad y(t_0) = y_0,
   * \f]
   * where $t$ is the independent variable (e.g. time), $y \in R^N$ are the
   * dependent variables and $\dot y$ denotes $dy/dt$. Contrary to ARKode,
   * CVODE is a monolithic integrator, i.e., there are no stepper classes and
   * all settings are made via this class.
   *
   * CVODE provides two families of linear multistep methods:
   * - variable-order (orders 1 to 12) Adams-Moulton formulas, which are
   *   recommended for nonstiff problems, and
   * - variable-order (orders 1 to 5) Backward Differentiation Formulas (BDF),
   *   which are recommended for stiff problems.
   *
   * The family is selected via AdditionalData::linear_multistep_method, the
   * maximum order via AdditionalData::maximum_order.
   *
   * Both families are implicit, i.e., at each step a nonlinear system
   * \f[
   *   G(y_n) \dealcoloneq y_n - h_n \beta_{n,0} f(t_n, y_n) - a_n = 0
   * \f]
   * has to be solved, where $a_n$ collects the contributions of the
   * previously computed solutions. For this purpose, CVODE allows a choice of
   * the solution strategy:
   *
   * - If the user supplies jacobian_times_vector(), a Newton iteration is
   *   used. Each Newton update requires the solution of the linear system
   *   \f[
   *     (I - \gamma J) \delta = -G(y_n), \qquad
   *     J \dealcoloneq \frac{\partial f}{\partial y}, \qquad
   *     \gamma \dealcoloneq h_n \beta_{n,0}.
   *   \f]
   *   By default, the SUNDIALS GMRES solver (SPGMR) is used to solve this
   *   system. A custom linear solver can be provided through
   *   solve_linearized_system(), and a preconditioner through
   *   jacobian_preconditioner_solve() and, optionally,
   *   jacobian_preconditioner_setup().
   * - Otherwise, an Anderson-accelerated fixed point iteration is used. It
   *   does not require the solution of linear systems and is generally the
   *   method of choice for nonstiff problems solved with Adams methods.
   *
   * @note Although SUNDIALS can provide a difference quotient approximation
   *   of the Jacobian, this is currently not supported through this wrapper.
   *
   * The user has to provide the implementation of the following
   * `std::function`:
   *  - rhs_function()
   *
   * Optionally, the following functions can be provided to tune the behavior
   * of CVode:
   *  - jacobian_times_vector() and, optionally, jacobian_times_vector_setup()
   *    to use a Newton iteration,
   *  - solve_linearized_system() to use a custom linear solver,
   *  - jacobian_preconditioner_solve() and, optionally,
   *    jacobian_preconditioner_setup() to use a custom preconditioner,
   *  - custom_setup() to set up additional CVODE settings,
   *  - solver_should_restart() to control whether the solver has to be
   *    reconstructed at the current time step,
   *  - get_local_tolerances() to set up individual tolerances for the vector
   *    components being integrated by CVODE,
   *  - output_step() to produce output at fixed steps.
   *
   * The integrator settings are primarily customized by setting up fields of
   * CVode::AdditionalData passed to the constructors. For most of the cases,
   * it is advised to set at least the end time up to which the time integrator
   * should run and the initial time step size.
   *
   * To provide a simple example, consider the harmonic oscillator problem:
   * \f[
   * \begin{split}
   *   u'' & = -k^2 u \\
   *   u (0) & = 0 \\
   *   u'(0) & = k
   * \end{split}
   * \f]
   *
   * We write it in terms of a first order ode:
   *\f[
   * \begin{matrix}
   *   y_0' & =  y_1 \\
   *   y_1' & = - k^2 y_0
   * \end{matrix}
   * \f]
   *
   * The exact solution is $y_0(t) = \sin(k t)$, $y_1(t) = y_0'(t) = k \cos(k
   * t)$. A minimal implementation, using the Adams methods with a fixed point
   * iteration, is given by the following code snippet:
   *
   * @code
   * using VectorType = Vector<double>;
   *
   * SUNDIALS::CVode<VectorType>::AdditionalData data;
   * data.linear_multistep_method =
   *   SUNDIALS::CVode<VectorType>::AdditionalData::adams;
   *
   * SUNDIALS::CVode<VectorType> ode(data);
   *
   * const double k = 1.0;
   *
   * ode.rhs_function = [k] (const double / * time * /,
   *                         const VectorType &y,
   *                         VectorType &ydot)
   * {
   *   ydot[0] = y[1];
   *   ydot[1] = -k*k*y[0];
   * };
   *
   * Vector<double> y(2);
   * y[1] = k;
   *
   * ode.solve_ode(y);
   * @endcode
   */
  template <typename VectorType = Vector<double>>
  class CVode
  {
  public:
    /**
     * Additional parameters that can be passed to the CVode class.
     */
    class AdditionalData
    {
    public:
      /**
       * Families of linear multistep methods provided by CVODE.
       */
      enum LinearMultistepMethod
      {
        /**
         * Adams-Moulton formulas, recommended for nonstiff problems.
         */
        adams,
        /**
         * Backward Differentiation Formulas, recommended for stiff problems.
         */
        bdf
      };

      /**
       * Initialization parameters for CVode.
       *
       * Global parameters:
       *
       * @param initial_time Initial time
       * @param final_time Final time
       * @param initial_step_size Initial step size. If set to zero, CVODE
       *   estimates the initial step size itself.
       * @param output_period Desired time interval between each output
       *
       * Running parameters:
       *
       * @param minimum_step_size Minimum step size. If set to zero, no lower
       *   bound is imposed on the step size.
       * @param linear_multistep_method Family of linear multistep methods
       * @param maximum_order Maximum order of the linear multistep method. If
       *   set to zero, the default maximum order of the chosen family is used,
       *   which is 12 for Adams and 5 for BDF methods. A nonzero value must
       *   not exceed this default.
       * @param maximum_non_linear_iterations Maximum number of nonlinear
       *   iterations
       * @param anderson_acceleration_subspace The number of vectors to use for
       *   Anderson acceleration within the packaged SUNDIALS fixed point
       *   solver.
       *
       * Error parameters:
       *
       * @param absolute_tolerance Absolute error tolerance
       * @param relative_tolerance Relative error tolerance
       */
      AdditionalData(
        // Initial parameters
        const double initial_time      = 0.0,
        const double final_time        = 1.0,
        const double initial_step_size = 1e-2,
        const double output_period     = 1e-1,
        // Running parameters
        const double                minimum_step_size              = 0.0,
        const LinearMultistepMethod linear_multistep_method        = bdf,
        const unsigned int          maximum_order                  = 0,
        const unsigned int          maximum_non_linear_iterations  = 10,
        const int                   anderson_acceleration_subspace = 3,
        // Error parameters
        const double absolute_tolerance = 1e-6,
        const double relative_tolerance = 1e-5);

      /**
       * Add all AdditionalData() parameters to the given ParameterHandler
       * object. When the parameters are parsed from a file, the internal
       * parameters are automatically updated.
       *
       * The options you pass at construction time are set as default values in
       * the ParameterHandler object `prm`. You can later modify them by parsing
       * a parameter file using `prm`. The values of the parameter will be
       * updated whenever the content of `prm` is updated.
       *
       * Make sure that this class lives longer than `prm`. Undefined behavior
       * will occur if you destroy this class, and then parse a parameter file
       * using `prm`.
       */
      void
      add_parameters(ParameterHandler &prm);

      /**
       * Initial time for the ODE.
       */
      double initial_time;

      /**
       * Final time.
       */
      double final_time;

      /**
       * Initial step size. If zero, CVODE estimates the initial step size.
       */
      double initial_step_size;

      /**
       * Desired time period between each output. The actual output time period
       * may be adjusted by CVode.
       */
      double output_period;

      /**
       * Minimum step size. If zero, no lower bound is imposed on the step
       * size.
       */
      double minimum_step_size;

      /**
       * Family of linear multistep methods.
       */
      LinearMultistepMethod linear_multistep_method;

      /**
       * Maximum order of the linear multistep method. If zero, the default
       * maximum order of the chosen family is used, i.e., 12 for Adams and 5
       * for BDF methods. A nonzero value must not exceed this default.
       */
      unsigned int maximum_order;

      /**
       * Maximum number of iterations for Newton or fixed point method during
       * time advancement.
       */
      unsigned int maximum_non_linear_iterations;

      /**
       * Number of subspace vectors to use for Anderson acceleration. Only
       * meaningful if the packaged SUNDIALS fixed point solver is used, i.e.,
       * if no jacobian_times_vector() is provided.
       */
      int anderson_acceleration_subspace;

      /**
       * Absolute error tolerance for adaptive time stepping.
       */
      double absolute_tolerance;

      /**
       * Relative error tolerance for adaptive time stepping.
       */
      double relative_tolerance;
    };

    /**
     * Constructor, with class parameters set by the AdditionalData object.
     *
     * @param data CVode configuration data
     *
     * @note With SUNDIALS 6 and later this constructor sets up logging
     * objects to only work on the present processor (i.e., results are only
     * communicated over MPI_COMM_SELF).
     */
    CVode(const AdditionalData &data = AdditionalData());

    /**
     * Constructor receiving the additional data and MPI communicator.
     *
     * @param data CVode configuration data
     * @param mpi_comm MPI Communicator over which logging operations are
     * computed. Only used in SUNDIALS 6 and newer.
     */
    CVode(const AdditionalData &data, const MPI_Comm mpi_comm);

    /**
     * Destructor.
     */
    ~CVode();

    /**
     * Integrate the initial value problem. This function returns the final
     * number of computed steps.
     *
     * @param solution On input, this vector contains the initial condition. On
     *   output, it contains the solution at the final time.
     */
    unsigned int
    solve_ode(VectorType &solution);

    /**
     * Integrate the initial value problem. Compared to the function above, this
     * function allows to specify an @p intermediate_time for the next solution.
     * Repeated calls of this function must use monotonously increasing values
     * for @p intermediate_time. The last solution state is saved internally
     * along with the @p intermediate_time and will be reused as initial
     * condition for the next call.
     *
     * Users may find this function useful when integrating CVode into an outer
     * time loop of their own, especially when output_step() is too restrictive.
     *
     * @note @p intermediate_time may be larger than AdditionalData::final_time,
     *   which is ignored by this function.
     *
     * @param solution The final solution. If the solver restarts, either
     *   because it is the first ever solve or the flag @p reset_solver is
     *   set, the vector is also used as initial condition.
     * @param intermediate_time The time for the incremental solution step. Must
     *   be greater than the last time that was used in a previous call to this
     *   function.
     * @param reset_solver Optional flag to recreate all internal objects which
     *   may be desirable for spatial adaptivity methods. If set to `true`,
     *   reset() is called before solving the ODE, which sets @p solution as
     *   initial condition. This will *not* reset the stored time from previous
     *   calls to this function.
     */
    unsigned int
    solve_ode_incrementally(VectorType  &solution,
                            const double intermediate_time,
                            const bool   reset_solver = false);

    /**
     * Clear internal memory and start with clean objects. This function is
     * called when the simulation starts and when the user returns true to a
     * call to solver_should_restart().
     *
     * By default solver_should_restart() returns false. If the user needs to
     * implement, for example, local adaptivity in space, he or she may assign
     * a different function to solver_should_restart() that performs all mesh
     * changes, transfers the solution to the new mesh, and returns true.
     *
     * @param t  The new starting time
     * @param h  The new starting time step
     * @param y  The new initial solution
     */
    void
    reset(const double t, const double h, const VectorType &y);

    /**
     * Provides user access to the internally used CVODE memory.
     *
     * This functionality is intended for users who wish to query additional
     * information directly from the CVODE integrator, refer to the CVODE
     * manual for the various `CVodeGet...` functions. The `CVodeSet...`
     * functions should not be called since this might lead to conflicts with
     * various settings that are performed by this CVode object.
     *
     * @note If custom settings of CVODE functionality (that are not achievable
     *   via the interface of this class) are required, the function
     *   custom_setup() should be used.
     *
     * @return pointer to the CVODE memory block that can be passed to SUNDIALS
     *   functions
     */
    void *
    get_cvode_memory() const;

    /**
     * A function object that users must supply and that is intended to compute
     * the right hand side of the IVP. Sets $ydot = f(t, y)$.
     *
     * @note This variable represents a
     * @ref GlossUserProvidedCallBack "user provided callback".
     * See there for a description of how to deal with errors and other
     * requirements and conventions. In particular, CVode can deal
     * with "recoverable" errors in some circumstances, so callbacks
     * can throw exceptions of type RecoverableUserCallbackError.
     */
    std::function<void(const double t, const VectorType &y, VectorType &ydot)>
      rhs_function;

    /**
     * A function object that users may supply and that is intended to compute
     * the product of the Jacobian matrix with a given vector `v`. The Jacobian
     * here refers to $J=\frac{\partial f}{\partial y}$, i.e., the Jacobian of
     * the user-specified rhs_function().
     *
     * A call to this function should store in `Jv` the result of $J$
     * applied to `v`. If this function is provided, a Newton iteration is used
     * to solve the nonlinear systems, otherwise a fixed point iteration is
     * used.
     *
     * Arguments to the function are
     *
     * @param[in] v  The vector to be multiplied by the Jacobian
     * @param[out] Jv The vector to be filled with the product J*v
     * @param[in] t  The current time
     * @param[in] y  The current $y$ vector for the current CVode internal
     *   step
     * @param[in] fy  The current value of the right-hand side at y,
     *   $f(t, y)$.
     *
     * @note This variable represents a
     * @ref GlossUserProvidedCallBack "user provided callback".
     * See there for a description of how to deal with errors and other
     * requirements and conventions. In particular, CVode can deal
     * with "recoverable" errors in some circumstances, so callbacks
     * can throw exceptions of type RecoverableUserCallbackError.
     */
    std::function<void(const VectorType &v,
                       VectorType       &Jv,
                       const double      t,
                       const VectorType &y,
                       const VectorType &fy)>
      jacobian_times_vector;

    /**
     * A function object that users may supply and that is intended to set up
     * all data necessary for the application of jacobian_times_vector(). This
     * function is called by CVode any time a Jacobian update is required.
     * The user should compute the Jacobian (or update all the variables that
     * allow the application of the Jacobian). This function is guaranteed to
     * be called by CVode at least once, before any call to
     * jacobian_times_vector().
     *
     * If the jacobian_times_vector_setup() function is not provided, then
     * jacobian_times_vector() should do all the work by itself.
     *
     * @param t  The current time
     * @param y  The current CVode internal solution vector $y$
     * @param fy  The right-hand side function evaluated at the current time
     *   $t$ and state $y$, i.e., $f(t, y)$
     *
     * @note This variable represents a
     * @ref GlossUserProvidedCallBack "user provided callback".
     * See there for a description of how to deal with errors and other
     * requirements and conventions. In particular, CVode can deal
     * with "recoverable" errors in some circumstances, so callbacks
     * can throw exceptions of type RecoverableUserCallbackError.
     */
    std::function<
      void(const double t, const VectorType &y, const VectorType &fy)>
      jacobian_times_vector_setup;

    /**
     * A LinearSolveFunction object that users may supply and that is intended
     * to solve the linearized system $Ax=b$, where $A = I-\gamma J$ is the
     * Jacobian of the nonlinear residual. The application of the operator $A$
     * is provided through the SundialsOperator argument @p op, which internally
     * calls jacobian_times_vector(). Only used if jacobian_times_vector() is
     * provided. If this function is not provided, the SUNDIALS GMRES solver
     * (SPGMR) is used.
     *
     * @note This variable represents a
     * @ref GlossUserProvidedCallBack "user provided callback".
     * See there for a description of how to deal with errors and other
     * requirements and conventions. In particular, CVode can deal
     * with "recoverable" errors in some circumstances, so callbacks
     * can throw exceptions of type RecoverableUserCallbackError.
     */
    LinearSolveFunction<VectorType> solve_linearized_system;

    /**
     * A function object that users may supply to either pass a preconditioner
     * to a SUNDIALS built-in solver or to apply a custom preconditioner within
     * the user's own linear solve specified in solve_linearized_system().
     *
     * This function should compute the solution to the preconditioner equation
     * $Pz=r$ and store it in @p z. In this equation $P$ should approximate
     * $I-\gamma J$.
     *
     * @param[in] t  The current time
     * @param[in] y  The current $y$ vector for the current CVode internal
     *   step
     * @param[in] fy  The current value of the right-hand side at y,
     *   $f(t, y)$.
     * @param[in] r  The right-hand side of the preconditioner equation
     * @param[out] z The solution of applying the preconditioner, i.e., solving
     *   $Pz=r$
     * @param[in] gamma The value $\gamma$ in the preconditioner equation
     * @param[in] tol The tolerance up to which the system should be solved
     * @param[in] lr An input flag indicating whether the preconditioner solve
     *   is to use the left preconditioner (lr = 1) or the right preconditioner
     *   (lr = 2). Only relevant if used with a SUNDIALS packaged solver. If
     *   used with a custom solve_linearized_system() function this will be set
     *   to zero.
     *
     * @note This variable represents a
     * @ref GlossUserProvidedCallBack "user provided callback".
     * See there for a description of how to deal with errors and other
     * requirements and conventions. In particular, CVode can deal
     * with "recoverable" errors in some circumstances, so callbacks
     * can throw exceptions of type RecoverableUserCallbackError.
     */
    std::function<void(const double      t,
                       const VectorType &y,
                       const VectorType &fy,
                       const VectorType &r,
                       VectorType       &z,
                       const double      gamma,
                       const double      tol,
                       const int         lr)>
      jacobian_preconditioner_solve;

    /**
     * A function object that users may supply to set up a preconditioner
     * specified in jacobian_preconditioner_solve().
     *
     * This function should prepare the solution of the preconditioner equation
     * $Pz=r$. In this equation $P$ should approximate $I-\gamma J$.
     *
     * If the jacobian_preconditioner_setup() function is not provided, then
     * jacobian_preconditioner_solve() should do all the work by itself.
     *
     * @param[in] t  The current time
     * @param[in] y  The current $y$ vector for the current CVode internal
     *   step
     * @param[in] fy  The current value of the right-hand side at y,
     *   $f(t, y)$.
     * @param[in] jok  An input flag indicating whether the Jacobian-related
     *   data needs to be updated. The jok argument provides for the reuse of
     *   Jacobian data in the preconditioner solve function. When jok =
     *   SUNFALSE, the Jacobian-related data should be recomputed from scratch.
     *   When jok = SUNTRUE the Jacobian data, if saved from the previous call
     *   to this function, can be reused (with the current value of gamma). A
     *   call with jok = SUNTRUE can only occur after a call with jok =
     *   SUNFALSE.
     * @param[out] jcur On output this should be set to SUNTRUE if Jacobian data
     *   was recomputed, or set to SUNFALSE if Jacobian data was not recomputed,
     *   but saved data was still reused.
     * @param[in] gamma The value $\gamma$ in $I-\gamma J$. The preconditioner
     *   should approximate the inverse of this matrix.
     *
     * @note This variable represents a
     * @ref GlossUserProvidedCallBack "user provided callback".
     * See there for a description of how to deal with errors and other
     * requirements and conventions. In particular, CVode can deal
     * with "recoverable" errors in some circumstances, so callbacks
     * can throw exceptions of type RecoverableUserCallbackError.
     */
    std::function<void(const double      t,
                       const VectorType &y,
                       const VectorType &fy,
                       const int         jok,
                       int              &jcur,
                       const double      gamma)>
      jacobian_preconditioner_setup;

    /**
     * A function object that users may supply and that is intended to
     * postprocess the solution. This function is called by CVode at fixed
     * time increments (every `output_period` time units), and it is passed a
     * polynomial interpolation of the solution, computed using the current
     * order and the (internally stored) previously computed solution steps.
     *
     * @note It is well possible that internally CVode computes a time
     *   step which is much larger than the `output_period` step, and therefore
     *   calls this function consecutively several times by simply performing
     *   all intermediate interpolations. There is no relationship between how
     *   many times this function is called and how many time steps have
     *   actually been computed.
     */
    std::function<void(const double       t,
                       const VectorType  &sol,
                       const unsigned int step_number)>
      output_step;

    /**
     * A function object that users may supply and that is intended to evaluate
     * whether the solver should be restarted (for example because the number of
     * degrees of freedom has changed).
     *
     * This function is supposed to perform all operations that are necessary
     * in `sol` to make sure that the resulting vectors are consistent, and of
     * the correct final size.
     *
     * For example, one may decide that a local refinement is necessary at time
     * t. This function should then return true, and change the dimension of
     * `sol` to reflect the new dimension. Since CVode does not know about the
     * new dimension, an internal reset is necessary.
     *
     * The default implementation simply returns `false`, i.e., no restart is
     * performed during the evolution.
     */
    std::function<bool(const double t, VectorType &sol)> solver_should_restart;

    /**
     * A function object that users may supply and that is intended to return a
     * vector whose components are the absolute tolerances used by CVode to
     * compute the vector norm. The implementation of this function is
     * optional, and it is used only if implemented.
     */
    std::function<VectorType &()> get_local_tolerances;

    /**
     * A function object that users may supply and which is intended to perform
     * custom settings on the supplied @p cvode_mem object. Refer to the
     * SUNDIALS documentation for valid options.
     *
     * For instance, the following code limits the number of steps CVODE may
     * take to reach the next output time and enables the BDF stability limit
     * detection:
     *
     * @code
     *      ode.custom_setup = [&](void *cvode_mem) {
     *        CVodeSetMaxNumSteps(cvode_mem, 1000);
     *        CVodeSetStabLimDet(cvode_mem, SUNTRUE);
     *      };
     * @endcode
     *
     * @note This function will be called at the end of all other set up right
     *   before the actual time evolution is started or continued with
     *   solve_ode(). This function is also called when the solver is restarted,
     *   see solver_should_restart(). Consult the SUNDIALS manual to see which
     *   options are still available at this point.
     *
     * @param cvode_mem pointer to the CVODE memory block which can be used
     *   for custom calls to `CVodeSet...` methods.
     */
    std::function<void(void *cvode_mem)> custom_setup;

  private:
    /**
     * Throw an exception when a function with the given name is not
     * implemented.
     */
    DeclException1(ExcFunctionNotProvided,
                   std::string,
                   << "Please provide an implementation for the function \""
                   << arg1 << "\"");

    /**
     * Internal routine to call CVODE repeatedly.
     */
    unsigned int
    do_evolve_time(VectorType           &solution,
                   dealii::DiscreteTime &time,
                   const bool            do_reset);

    /**
     * This function is executed at construction time to set the
     * std::function above to trigger an assert if they are not
     * implemented.
     */
    void
    set_functions_to_trigger_an_assert();

    /**
     * Apply the tolerances from AdditionalData or get_local_tolerances() to
     * the CVODE memory.
     */
    void
    set_tolerances();

    /**
     * Set up the (non)linear solver and preconditioner in the CVODE memory
     * based on the user-specified functions.
     *
     * @param solution The solution vector which is used as a template to create
     *   new vectors.
     */
    void
    setup_system_solver(const VectorType &solution);

    /**
     * Free the CVODE memory and all solvers attached to it.
     */
    void
    free_memory();

    /**
     * CVode configuration data.
     */
    AdditionalData data;

    /**
     * MPI communicator. Only used for SUNDIALS' logging routines - the actual
     * solve routines will use the communicator provided by the vector class.
     */
    MPI_Comm mpi_communicator;

    /**
     * The final time in the last call to solve_ode().
     */
    double last_end_time;

    /**
     * A pointer to any exception that may have been thrown in user-defined
     * call-backs and that we have to deal after the CVODE function we call
     * has returned.
     */
    mutable std::exception_ptr pending_exception;

#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
    /**
     * A context object associated with the CVode solver. Declared before the
     * SUNDIALS objects below so that it is destroyed after them.
     */
    internal::SharedSUNContext cvode_ctx;
#  endif

    /**
     * Linear solver for the Newton systems. This is used if the user provides
     * both jacobian_times_vector() and solve_linearized_system().
     */
    std::unique_ptr<internal::LinearSolverWrapper<VectorType>> linear_solver;

    /**
     * SUNDIALS' default linear solver for the Newton systems. This is used if
     * the user provides jacobian_times_vector() but not
     * solve_linearized_system().
     */
    std::unique_ptr<std::remove_pointer_t<SUNLinearSolver>,
                    void (*)(SUNLinearSolver)>
      default_linear_solver;

    /**
     * SUNDIALS' fixed point solver. This is used if the user does not provide
     * jacobian_times_vector().
     */
    std::unique_ptr<std::remove_pointer_t<SUNNonlinearSolver>,
                    void (*)(SUNNonlinearSolver)>
      fixed_point_solver;

    /**
     * CVODE memory object. Declared after the solvers above so that it is
     * destroyed first, since CVODE might access the solvers while being freed.
     */
    std::unique_ptr<void, void (*)(void *)> cvode_mem;

#  ifdef DEAL_II_WITH_PETSC
#    ifdef PETSC_USE_COMPLEX
    static_assert(!std::is_same_v<VectorType, PETScWrappers::MPI::Vector>,
                  "Sundials does not support complex scalar types, "
                  "but PETSc is configured to use a complex scalar type!");

    static_assert(!std::is_same_v<VectorType, PETScWrappers::MPI::BlockVector>,
                  "Sundials does not support complex scalar types, "
                  "but PETSc is configured to use a complex scalar type!");
#    endif // PETSC_USE_COMPLEX
#  endif   // DEAL_II_WITH_PETSC
  };



  /**
   * Handle CVODE exceptions.
   */
  DeclException1(ExcCVodeError,
                 int,
                 << "One of SUNDIALS CVODE's internal functions "
                 << "returned an error code: " << arg1
                 << ". Please consult SUNDIALS manual.");



  template <typename VectorType>
  CVode<VectorType>::AdditionalData::AdditionalData(
    // Initial parameters
    const double initial_time,
    const double final_time,
    const double initial_step_size,
    const double output_period,
    // Running parameters
    const double                minimum_step_size,
    const LinearMultistepMethod linear_multistep_method,
    const unsigned int          maximum_order,
    const unsigned int          maximum_non_linear_iterations,
    const int                   anderson_acceleration_subspace,
    // Error parameters
    const double absolute_tolerance,
    const double relative_tolerance)
    : initial_time(initial_time)
    , final_time(final_time)
    , initial_step_size(initial_step_size)
    , output_period(output_period)
    , minimum_step_size(minimum_step_size)
    , linear_multistep_method(linear_multistep_method)
    , maximum_order(maximum_order)
    , maximum_non_linear_iterations(maximum_non_linear_iterations)
    , anderson_acceleration_subspace(anderson_acceleration_subspace)
    , absolute_tolerance(absolute_tolerance)
    , relative_tolerance(relative_tolerance)
  {}



  template <typename VectorType>
  void
  CVode<VectorType>::AdditionalData::add_parameters(ParameterHandler &prm)
  {
    prm.add_parameter("Initial time", initial_time);
    prm.add_parameter("Final time", final_time);
    prm.add_parameter("Time interval between each output", output_period);
    prm.enter_subsection("Running parameters");
    prm.add_parameter("Initial step size", initial_step_size);
    prm.add_parameter("Minimum step size", minimum_step_size);
    prm.declare_entry("Linear multistep method",
                      linear_multistep_method == adams ? "adams" : "bdf",
                      Patterns::Selection("adams|bdf"),
                      "Family of linear multistep methods: Adams-Moulton "
                      "(adams) for nonstiff or BDF (bdf) for stiff problems.");
    prm.add_action("Linear multistep method", [&](const std::string &value) {
      linear_multistep_method = (value == "adams") ? adams : bdf;
    });
    prm.add_parameter("Maximum order", maximum_order);
    prm.add_parameter("Maximum number of nonlinear iterations",
                      maximum_non_linear_iterations);
    prm.add_parameter("Anderson-acceleration subspace",
                      anderson_acceleration_subspace);
    prm.leave_subsection();
    prm.enter_subsection("Error control");
    prm.add_parameter("Absolute error tolerance", absolute_tolerance);
    prm.add_parameter("Relative error tolerance", relative_tolerance);
    prm.leave_subsection();
  }

} // namespace SUNDIALS

#endif

DEAL_II_NAMESPACE_CLOSE


#endif
