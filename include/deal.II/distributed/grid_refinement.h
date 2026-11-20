// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2010 - 2023 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#ifndef dealii_distributed_grid_refinement_h
#define dealii_distributed_grid_refinement_h


#include <deal.II/base/config.h>

#include <deal.II/base/exceptions.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/numerics/vector_tools_common.h>

#include <limits>
#include <vector>

DEAL_II_NAMESPACE_OPEN

namespace internal
{
  namespace parallel
  {
    namespace distributed
    {
      namespace GridRefinement
      {
        /**
         * Compute the global max and min of the criteria vector. These are
         * returned only on the processor with rank zero, all others get a pair
         * of zeros.
         */
        template <typename number>
        std::pair<number, number>
        compute_global_min_and_max_at_root(
          const dealii::Vector<number> &criteria,
          const MPI_Comm                mpi_communicator);

        namespace RefineAndCoarsenFixedNumber
        {
          /**
           * Compute a threshold value so that exactly n_target_cells have a
           * value that is larger.
           */
          template <typename number>
          number
          compute_threshold(const dealii::Vector<number>    &criteria,
                            const std::pair<double, double> &global_min_and_max,
                            const types::global_cell_index   n_target_cells,
                            const MPI_Comm                   mpi_communicator);
        } // namespace RefineAndCoarsenFixedNumber

        namespace RefineAndCoarsenFixedFraction
        {
          /**
           * Compute a threshold value so that the error accumulated over all
           * criteria[i] so that
           * @code
           *     criteria[i] > threshold
           * @endcode
           * is larger than target_error.
           */
          template <typename number>
          number
          compute_threshold(const dealii::Vector<number>    &criteria,
                            const std::pair<double, double> &global_min_and_max,
                            const double                     target_error,
                            const MPI_Comm                   mpi_communicator);
        } // namespace RefineAndCoarsenFixedFraction

        namespace RefineAndCoarsenOptimize
        {
          /**
           * Compute the threshold of
           * dealii::GridRefinement::refine_and_coarsen_optimize() for the
           * indicators of all locally owned cells of all processes, by
           * gathering all indicators on every process and running the serial
           * scan. Cells with an indicator larger or equal to the returned
           * value are to be refined. Infinity is returned if all indicators
           * are zero. This is a collective call.
           */
          template <typename number>
          double
          compute_threshold_exact(
            const dealii::Vector<number>  &locally_owned_indicators,
            const types::global_cell_index n_global_active_cells,
            const unsigned int             dim,
            const unsigned int             order,
            const MPI_Comm                 mpi_communicator);

          /**
           * Like compute_threshold_exact(), but using only global sums over a
           * histogram of @p n_bins logarithmically spaced bins between the
           * smallest and largest positive indicator. The returned value is
           * the lower edge of a bin, so the threshold is exact up to the
           * bin width (the ratio of two adjacent edges is
           * (max/min)^(1/n_bins)).
           */
          template <typename number>
          double
          compute_threshold_histogram(
            const dealii::Vector<number>  &locally_owned_indicators,
            const types::global_cell_index n_global_active_cells,
            const unsigned int             dim,
            const unsigned int             order,
            const unsigned int             n_bins,
            const MPI_Comm                 mpi_communicator);
        } // namespace RefineAndCoarsenOptimize
      }   // namespace GridRefinement
    }     // namespace distributed
  }       // namespace parallel
} // namespace internal



namespace parallel
{
  namespace distributed
  {
    /**
     * This namespace provides a collection of functions that aid in refinement
     * and coarsening of triangulations. Despite the name of the namespace, the
     * functions do not actually <i>refine</i> the triangulation, but only
     * <i>mark cells for refinement or coarsening</i>. In other words, they
     * perform the "mark" part of the typical "solve-estimate-mark-refine"
     * cycle of the adaptive finite element loop.
     *
     * In contrast to the functions in namespace dealii::GridRefinement,
     * the functions in the current namespace are intended for parallel
     * computations, i.e., computations, e.g., on objects of type
     * parallel::distributed::Triangulation.
     *
     * @ingroup grid
     */
    namespace GridRefinement
    {
      /**
       * Like ::dealii::GridRefinement::refine_and_coarsen_fixed_number, but
       * designed for parallel computations, where each process has only
       * information about locally owned cells.
       *
       * The vector of criteria needs to be a vector of refinement criteria
       * for all cells active on the current triangulation, i.e.,
       * it needs to be of length <code>tria.n_active_cells()</code> (and not
       * <code>tria.n_locally_owned_active_cells()</code>). In other words,
       * the vector needs to include entries for ghost and artificial
       * cells. However, the current
       * function will only look at the indicators that correspond to those
       * cells that are actually locally owned, and ignore the indicators for
       * all other cells. The function will then coordinate among all
       * processors that store part of the triangulation so that at the end
       * a fraction @p top_fraction_of_cells of all Triangulation::n_global_active_cells()
       * active cells are refined, rather than a fraction of the
       * Triangulation::n_locally_active_cells on each processor individually.
       * In other words, it may be that on some processors, no cells are
       * refined at all.
       *
       * The same is true for the fraction of cells that is coarsened.
       *
       * @param[in,out] tria The triangulation whose cells this function is
       * supposed to mark for coarsening and refinement.
       *
       * @param[in] criteria The refinement criterion for each mesh cell active
       * on the current triangulation. Entries may not be negative.
       *
       * @param[in] top_fraction_of_cells The fraction of cells to be refined.
       * If this number is zero, no cells will be refined. If it equals one,
       * the result will be flagging for global refinement.
       *
       * @param[in] bottom_fraction_of_cells The fraction of cells to be
       * coarsened. If this number is zero, no cells will be coarsened.
       *
       * @param[in] max_n_cells This argument can be used to specify a maximal
       * number of cells. If this number is going to be exceeded upon
       * refinement, then refinement and coarsening fractions are going to be
       * adjusted in an attempt to reach the maximum number of cells. Be aware
       * though that through proliferation of refinement due to
       * Triangulation::MeshSmoothing, this number is only an indicator. The
       * default value of this argument is to impose no limit on the number of
       * cells.
       */
      template <int dim, typename Number, int spacedim>
      void
      refine_and_coarsen_fixed_number(
        dealii::Triangulation<dim, spacedim> &tria,
        const dealii::Vector<Number>         &criteria,
        const double                          top_fraction_of_cells,
        const double                          bottom_fraction_of_cells,
        const types::global_cell_index        max_n_cells =
          std::numeric_limits<types::global_cell_index>::max());

      /**
       * Like ::dealii::GridRefinement::refine_and_coarsen_fixed_fraction, but
       * designed for parallel computations, where each process only has
       * information about locally owned cells.
       *
       * The vector of criteria needs to be a vector of refinement criteria
       * for all cells active on the current triangulation, i.e.,
       * it needs to be of length <code>tria.n_active_cells()</code> (and not
       * <code>tria.n_locally_owned_active_cells()</code>). In other words,
       * the vector needs to include entries for ghost and artificial
       * cells. However, the current
       * function will only look at the indicators that correspond to those
       * cells that are actually locally owned, and ignore the indicators for
       * all other cells. The function will then coordinate among all
       * processors that store part of the triangulation so that at the end
       * the smallest fraction of Triangulation::n_global_active_cells (not
       * Triangulation::n_locally_owned_active_cells() on each processor
       * individually)
       * is refined that together make up a total of @p top_fraction_of_error
       * of the total error. In other words, it may be that on some
       * processors, no cells are refined at all.
       *
       * The same is true for the fraction of cells that is coarsened.
       *
       * @param[in,out] tria The triangulation whose cells this function is
       * supposed to mark for coarsening and refinement.
       *
       * @param[in] criteria The refinement criterion computed on each mesh cell
       * active on the current triangulation. Entries may not be negative.
       *
       * @param[in] top_fraction_of_error The fraction of the total estimate
       * which should be refined. If this number is zero, no cells will be
       * refined. If it equals one, the result will be flagging for global
       * refinement.
       *
       * @param[in] bottom_fraction_of_error The fraction of the estimate
       * coarsened. If this number is zero, no cells will be coarsened.
       *
       * @param[in] norm_type To determine thresholds, combined errors on
       * subsets of cells are calculated as norms of the criteria on these
       * cells. Different types of norms can be used for this purpose, from
       * which VectorTools::L1_norm and
       * VectorTools::L2_norm are currently supported.
       */
      template <int dim, typename Number, int spacedim>
      void
      refine_and_coarsen_fixed_fraction(
        dealii::Triangulation<dim, spacedim> &tria,
        const dealii::Vector<Number>         &criteria,
        const double                          top_fraction_of_error,
        const double                          bottom_fraction_of_error,
        const VectorTools::NormType           norm_type = VectorTools::L1_norm);

      /**
       * Like ::dealii::GridRefinement::refine_and_coarsen_optimize(), but
       * designed for parallel computations. The vector of criteria has one
       * entry per active cell of the current triangulation, but only the
       * entries of locally owned cells are used. The cost functional is
       * evaluated with the global number of active cells and the global
       * sums of the indicators, so the marking does not depend on how the
       * cells are distributed. No cells are marked for coarsening, and none
       * are marked for refinement if all indicators are zero.
       *
       * For meshes with up to 100000 active cells the result is identical to
       * the serial function applied to the same indicators. For larger meshes
       * the threshold is found from a histogram of 4096 logarithmically
       * spaced bins (see
       * internal::parallel::distributed::GridRefinement::RefineAndCoarsenOptimize::compute_threshold_histogram())
       * and is exact only up to the bin width.
       *
       * @param[in,out] tria The triangulation whose cells this function is
       * supposed to mark for refinement.
       *
       * @param[in] criteria The refinement criterion computed on each mesh cell
       * active on the current triangulation. Entries may not be negative.
       *
       * @param[in] order The order of the error decay, see
       * ::dealii::GridRefinement::refine_and_coarsen_optimize().
       */
      template <int dim, typename Number, int spacedim>
      void
      refine_and_coarsen_optimize(dealii::Triangulation<dim, spacedim> &tria,
                                  const dealii::Vector<Number> &criteria,
                                  const unsigned int            order = 2);
    } // namespace GridRefinement
  }   // namespace distributed
} // namespace parallel


DEAL_II_NAMESPACE_CLOSE

#endif // dealii_distributed_grid_refinement_h
