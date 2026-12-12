# Copyright 2023-2027 James Syme
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://apache.org
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Implement the SISEPUEDE Biomass Carbon Ledger for use in standalone analysis
    or alongside the AFOLU class in SISEPUEDE.
"""

import numpy as np
import pandas as pd
import scipy.optimize as sco
import sisepuede.utilities._npp_curves as npp
import sisepuede.utilities._toolbox as sf
from typing import *



##########################
#    GLOBAL VARIABLES    #
##########################

_MODULE_UUID = "75A3CD91-6944-4A08-A44A-6C3BC9DA855D"

# default logistic window for removals
_REMOVALS_LOGISTIC_WINDOW_DEFAULT = (-6, 6, )


class ShapeError(Exception):
    pass




####################################
#    BUILD PRIMARY LEDGER CLASS    #
####################################

class BiomassCarbonLedger:
    """The CarbonLedger is a simplified dynamic model of forest carbon 
        sequestration, removal, and decay. It is designed to be iteratively 
        updated within the AFOLU model of the SISEPUEDE framework, but it can be 
        used outside of this model as well.

    The BiomassCarbonLedger uses 

        

    KEY ASSUMPTIONS
    ---------------
    * Conversions from young forest are assumed to be taken from the oldest
        young forest first.
    * Protected areas do not experience removals
    * Primary forests are in emissions equilibrium; i.e., that annual 
        sequestration is offset by emissions from decomposition of biomass. 
        This is used to estimate a fraction of total above-ground biomass that
        decomposes every year, which is then applied to all forests (SRC).
    * Removals occur homogenously across forests; since there is currently no 
        geospatial aspect to SISEPUEDE, this assumption is needed to ensure that
        carbon stock responds. 
    * Sequestration is dynamic, responding to changes in carbon stock to 
        represent degredation
    * Removals are also restricted in a buffer zone (representing reduced
        availability, which slows withdrawals) and cannot bring forest stock
        levels below a certain level, which would force a shift in land use
        class. This uses a reservoir analogy.

        

    NOTES
    -----
    * The carbon ledger is UNITLESS--all mass and area units are assumed to be 
        the same for all metrics. Users must control the input units to ensure
        they are uniform. 
    
        

    ARGUMENTS
    ---------

    # Initialization Arguments
    
    n_tp : int
        Number of time periods to use
    arr_frac_biomass_buffer: Union[float, np.ndarray]
        Below this fractional level (of average carbon stock per area relative
        to initial carbon stock per area), removals are slowed due to scarcity
        and/or policies.
    arr_frac_biomass_dead_storage: Union[float, np.ndarray]
        Below this fractional level (of average carbon stock per area relative
        to initial carbon stock per area), there are no removals. Analogous to
        reservoir dead storage. Generally set at or near (above) the next 
        highest non-forest biomass stock threshold.
    vec_area_init : np.ndarray
        Vector (length 2) of initial areas for primary and secondary forest
    vec_biomass_c_ag_init_stst_storage : np.ndarray
        Vector (length 2) of initial steady state storage of above-ground 
        biomass in primary (index 0) and secondary (index 1) forest in terms of 
        mass per unit area.
    vec_biomass_c_bg_to_ag_ratio : np.ndarray
        Vector (length 2) giving the ratio of below-ground biomass to 
        above-ground biomass for primary and secondary forest
    vec_biomass_c_removals_young_priority_frac : np.ndarray
        Vector (length T) giving the fraction of young forest biomass stock 
        available that is drawn from BEFORE drawing from mature forests.
    vec_frac_biomass_adjustment_threshold : Union[float, np.ndarray]
        Vector (length T) or float giving adjustment threshold for 
        sequestration. If the average carbon stock level per area falls below 
        this threshold (as a percentage of original), then sequestration will
        start to decline.
    vec_frac_biomass_from_conversion_available_for_use: Union[float, int, np.ndarray]
        Land use conversion removes biomass between land use types; in clear-
        cutting, this is assumed to be lost to burning. Increasing this fraction
        makes this biomass available for use in HWP or fuelwood.
    vec_frac_dom_dead_wood : Union[float, int, np.ndarray]
        Fraction of dead organic matter (DOM) that is dead wood. The rest is 
        assumed to be litter. DOM generation is governed by the decomposition 
        fraction.
    vec_frac_dw_removed : Union[float, int, np.ndarray]
        Fraction of deadwood removed from DOM. Removals are assumed to meet
        demands for wood.
    vec_sf_nominal_initial: np.ndarray
        Vector storing, by forest type, the initial sequestration factors 
        (annual) for each forest type.
    vec_total_removals_demanded: np.ndarray
        Vector (n_time_periods) of exogenous demands for removals (from fuelwood
        and harvested wood products). If None, sets to 0.
    young_sf_curve_specification: Union[np.ndarray, npp.NPPCurve]
        Vector storing sequestration rates (mass C/area/time_period) for new
        growth. Different behaviors can be expected depending on the 
        specifiction:
            * np.ndarray (K x 1 vector):
                If specified as a vector, it must be specified far enough out to 
                be considered in equilibrium (K periods); the estimated fraction 
                of biomass that is lost to decomposition annually will depend on 
                it UNLESS the decomposition fractions are specified exogenously. 
            * np.ndarray (T x T array):
                If specified as 2D array, decomposition fractions must be 
                specified exogenously, and thus only values out to time period
                T must be specified. This array stores the curve to use for 
                forests planted at time i in row i.
            * npp.NPPCurve:
                If specified as an NPPCurve, then the curve *must* be fit an 
                include parameters. If parameters are not fit, then an error 
                will be thrown.

        
    # Keyword Arguments

    n_tps_no_withdrawals_new_growth : int
        Number of time periods without removals while new growth occurs. 
    removals_logistic_window : Tuple[int, int]
        Tuple giving the window for shaping the logistic curve used to slow
        removals. Smaller windows will lead to more gradual shifts in removals
        reduction.
    vec_frac_decomposition : Union[np.ndarray, float, None]
        Optional specification of the vector of decomposition fraction. 
            * np.ndarray:   (T x 1) Vector of decomposition fractions, where
                            element i stores the decomposition fraction to use
                            for forests planted at time i (i = 0 is used for
                            original forests).
                            NOTE:   Required if young_sf_curve_specification is 
                                    a T x T array
            * float:        Single, uniform value to use for all time periods.
                            NOTE:   Not recommended if curves change over time.
            * None:         The fraction will be estimated. Only valid if 
                            young_sf_curve_specification is a vector.
    vec_removals_behavioral_response_factor: Union[np.array, float, int]
        Optional endogenous response factor. Defaults to 0. If 0, demands are 
        not reduced in response to changing supply availabilit. If 1, demands in 
        period t + 1 are scaled by s(t)/d(t) (supply provided out of demand at 
        time 1).
    **kwargs: 
        Passed to initialize arrays. Can be used to pass arguments to 
        estimate_decomposition_fraction()

        

    VARIABLE INFORMATION AND DESCRIPTIONS
    -------------------------------------

    To facilitate clarity, variables here can be traced to both documentation 
        and the Excel conceptual model contained in the SISEPUEDE reference
        directory.
        
        In variable dimensions below:
            * E = number of time steps to equilibrium for a sequestration curve
            * N = number of categories
            * T = number of time periods
            * UL = Unitless

            
        ##  INPUT VARIABLES

        * `arr_area` (T x N)
            Area of tracked categories.

        * `arr_area_conversion_away_total` (T x N)
            Area of land converted away; entry t gives the land converted 
            away in time period t.

        * `arr_area_conversion_into` (T x N)
            Area of conversion into each land use type. Long by time period,
            wide by category.

        * `arr_area_protected_total` (T x N)
            Area of each type protected in total (orig + young).

        * `arr_biomass_c_average_ag_stock_in_conversion_targets` (T x N)
            Average above-ground stock per ha in conversion target land use 
            classes out of each forest type. Used to restrict removals from 
            converted land use classes.

        * `arr_biomass_c_average_bg_stock_in_conversion_targets` (T x N)
            Average below-ground stock per ha in conversion target land use 
            classes out of each forest type. Used to estimate loss of stock
            from conversion.
        
        * `arr_frac_biomass_buffer` (T x 1) 
            Vector storing the biomass removal buffer zone by time period. If 
            the average carbon stock per area relative to the steady state 
            (initial) stock per area drops below this threshold, fewer removals 
            can be satisfied due to scarcity. Removals satisfiable will scale
            linearly downward until it reaches 0 at the dead storage threshold.

        * `arr_frac_biomass_dead_storage` (T x N)
            Array giving the fraction of the steady-state (initial) assumed 
            carbon stock that is considered dead storage, i.e., minimum fraction 
            of original stock that must remain on the land to allow it to remain 
            that land use type. At or below this level, sequestration does not 
            occur (due to total degredation). This is required to prevent
            conversions that are separate from the land use model.
        
        * `arr_young_sf_curve` (T x T)
            Array of sequestration factors, over time, for newly planted
            forests; entries in column t are the sequestration factors t time 
            periods after planting for those planted in time period i (row). If 
            entered as a single number, uses one value for every time period.
            
            Defined via `young_sf_curve_specification`.

        * `vec_biomass_c_ag_init_stst_storage` (N x 1)
            Array giving initial biomass C stock, i.e., mass of biomass c per 
            area for each category.

        * `vec_biomass_c_bg_to_ag_ratio` (N x 1)
            Array giving the ratio of below ground biomass to above ground
            biomass. This is used to produced crude estimates of below-ground
            biomass stock.

        * `vec_biomass_c_removals_young_priority_frac` (T x 1)
            Fraction of young forest biomass stock available that is drawn from
            BEFORE drawing from mature forests.
            
        * `vec_frac_biomass_adjustment_threshold` (T x 1) 
            Vector storing the biomass sequestration adjustment threshold by 
            time period. If the average carbon stock per area relative to the 
            steady state (initial) stock per area drops below this threshold,
            sequestration will start to decline linearly until the dead storage
            threshold is reach, where sequestration stops.
            (SOURCE FOR 33%). 

        * `vec_frac_biomass_from_conversion_available_for_use` (T x 1)
            Fraction of above-ground biomass that is available for use in 
            fuelwood, roundwood, and harvested wood products after land use 
            conversion. Any wood made available here reduces demand for removals
            from live forest.

        * `vec_removals_behavioral_response_factor` (T x 1)
            Optional endogenous response factor. Defaults to 0. If 0, demands
            are not reduced in response to changing supply availabilit. If 1,
            demands in period t + 1 are scaled by s(t)/d(t) (supply provided out
            of demand at time 1).

        * `vec_removals_fraction_satisfiable_from_dw` (T x 1)
            Vector storing fraction demand removals that can be satisfied from 
            the deadwood pool. For example, harvested wood products may not be 
            satisiable from the deadwood pool, where fuelwoods may be.
        
        * `vec_sf_nominal_initial` (N x 1)
            Nominal initial sequestration factors for original forests.

        * `vec_total_removals_demanded` (T x 1)
            Vector of total removals demanded, including HWP and fuelwood
            removals.
        
    


        ##  INTERNAL CALCULATION VARIABLES

        * `arr_area_conversion_away_mature_forest` (T x N)
            Area of conversion away from mature forests; removes young forest
            conversions.

        * `arr_area_protected_original` (T x N)
            Area of each type (original) protected. Excludes young categories.

        * `arr_area_remaining_from_orig` (T x N)
            Area of tracked land use categories remaining from original,
            steady state assumption.

        * `arr_area_remaining_from_orig_after_conversion_away` (T x N)
            Area at end of time period for the land use class. I.e.,
            arr_area_remaining_from_orig_after_conversion_away[t] = arr_area_remaining_from_orig[t + 1]
        
        * `arr_biomass_c_removals_from_converted_land_allocation` (T x N)
            Allocation of C removals from converted land 

        * `arr_orig_allocation_removals` (T x N)
            Fraction of total pool used to allocated withdrawls by forest type.
            Columns sum to 1.
        
        * `arr_orig_biomass_c_ag_average_per_area_no_ds` (T x N)
            Average biomass stock per area in original forest j at time i 
            excluding dead storage.

        * `arr_orig_biomass_c_ag_converted_away` (T x N)
            Total stock of above-ground biomass C that is converted to a 
            different land use category BEFORE removals and minimum needed to
            stay for target land use class.

        * `arr_orig_biomass_c_ag_if_untouched` (T x N)
            Similar to `arr_orig_biomass_c_ag_if_untouched`, tracks biomass
            C stock that would be associated with areas of forest if no removals
            were made. This is the primary comparison made to determine 
            degredation and adjust sequestration factors accordingle. 

        * `arr_orig_biomass_c_ag_preserved_in_conversion` (T x N)
            Above ground biomass C that must be conserved--not allowed for 
            removals--in converted lands to maintain carbon stock for land use 
            conversion target classes.
        
        * `arr_orig_biomass_c_allocation_adjusted` (T x N)
            Adjusted stock available based on fraction of removals satisfiable.
    
        * `arr_orig_biomass_c_allocation_excluding_conversion` (T x N)
            Allocation of biomass extractions between forest types; used in
            estimates of above-ground C emissions or loss from conversion.

        * `arr_orig_frac_removables_satisfiable` (T x N)
            Fraction of removables satisfiable based on average carbon storage 
            level per unit area.

        * `arr_orig_frac_stock_available` (T x N)
            Average per area forest stock available excluding dead storage.

        * `arr_orig_sf_adjustment_factor` (T x N)
            Factors used to scale `arr_orig_biomass_c_ag_if_untouched` based on 
            the status of average carbon stock per ha in original forests (those
            present at the start of the simulation) in the previous time period. 
            If the average stock falls below the adjustment threshold (see
            `vec_frac_biomass_adjustment_threshold`), then sequestration factors
            are scaled linearly based on the distance between the adjustment 
            threshold and dead storage (see `arr_frac_biomass_dead_storage`).

        * `arr_total_biomass_c_ag_available_from_conversion` (T x N)
            Above-ground biomass C from conversion made available for removals.

        * `arr_young_area_by_tp_planted` (T x T)
            Area of young forest by time period planted.

        * `arr_young_area_by_tp_planted_cumvals` (T x T)
            Support array for dynamic updating of arr_young_area_by_tp_planted; 
            stores cumulative areas to identify when conversions away from young 
            forest (if they occur) take from older forests.

        * `arr_young_area_by_tp_planted_drops` (T x T)
            Support array for dynamic updating of arr_young_area_by_tp_planted; 
            stores area of conversion away from each area of young forest by 
            time period.

        * `arr_young_biomass_c_ag_converted_by_tp_planted` (T x T)
            Above-ground C stock that is converted by time period.

        * `arr_young_biomass_c_ag_preserved_in_conversion_by_tp_planted` (T x T)
            Young biomass that is converted that must remain to align with
            target land use class to prevent removal and replanting. Defined for
            each new forest class by time period planted. 

        * `arr_young_biomass_c_ag_stock` (T x T)
            Array storing the total estimated above-ground biomass C stock at 
            *the end* of time period i for forests planted at time j. EXCLUDES 
            CONVERSIONS FROM TIME PERIOD i.

        * `arr_young_biomass_c_ag_stock_if_untouched` (T x T)
            Total C stock in young forests if untouched for an area of forest
            planted in time period t (column).

        * `arr_young_biomass_c_available_for_removals_mask` (T x T)
            Biomass available for removal from each area in time i (row) of new 
            forest planted in time j (column).

        * `arr_young_biomass_c_bg_converted_by_tp_planted` (T x T)
            Below-ground C stock that is converted by time period.

        * `arr_young_biomass_c_bg_stock` (T x T)
            Array storing the total estimated below-ground biomass C stock at 
            *the end* of time period i for forests planted at time j. EXCLUDES 
            CONVERSIONS FROM TIME PERIOD i.

        * `arr_young_biomass_c_loss_to_dom` (T x T)
            Array storing loss of C estimated to decompose at time i (from dead 
            biomass or litter) and emit C at time j. This is estimated using the
            fraction of biomass that is estimated to die as a condition for 
            equilibrium based on primary forest factors.

        * `arr_young_biomass_c_stock_removal_allocation` (T x T)
            Array that stores how much biomass *is* removed in time i (row) of 
            new forest planted in time j (column). Allocates total removal
            under the assumption that older new forests are taken from first.

        * `arr_young_biomass_c_stock_removal_allocation_aux` (T x T)
            Auxiliary array to support calculations in 
            `arr_young_biomass_c_stock_removal_allocation`.

        * `arr_young_sf_adjusted_by_tp_planted` (T x T)
            Sequestration factors at time i for forests planted at time j. These
            scale the base adjustment factors stored in 
            `arr_young_sf_base_by_tp_planted` by factors stored in 
            `arr_young_sf_adjustment_factor`. The factors are responsive to
            changes in average stock per area from the previous time period.

        * `arr_young_sf_adjustment_factor` (T x T)
            Factors used to scale `arr_young_sf_base_by_tp_planted` based on the 
            status of average carbon stock per ha in the previous time period. 
            If the average stock falls below the adjustment threshold (see
            `vec_frac_biomass_adjustment_threshold`), then sequestration factors
            are scaled linearly based on the distance between the adjustment 
            threshold and dead storage (see `arr_frac_biomass_dead_storage`).

        * `arr_young_sf_base_by_tp_planted` (T x T)
            Array storing base sequestration factors by time period, which are
            generally based on NPP curves.
        
        * `vec_area_conversion_away_young_forest` (T x 1)
            Vector of total conversion away from young forest.

        * `vec_area_conversion_away_young_forest_no_protection` (T x 1)
            Vector of total conversion away from young forest EXCLUDING any 
            protected land. Used in intermediate calculations for carbon stock.

        * `vec_area_protected_young` (T x 1)
            Vector storing the area of protected young forest under the
            assumption that it is protected AFTER original forest.

        * `vec_biomass_c_ag_init_healthy_available` (N x 1)
            Vector storing the initial amount of health stock available by 
            category.

        * `vec_biomass_c_ag_min_reqd_per_area` (T x N)
            Array that stores the minimum required biomass per area as the
            outer product of `vec_biomass_c_ag_init_stst_storage` and 
            `arr_frac_biomass_dead_storage`.
        
        * `vec_frac_biomass_ag_to_dom` (N x 1)
            Estimated fraction of biomass that decomposes every year. This
            fraction is estimated using the equilibrium assumption for primary 
            forests, where total sequestration == total emission.
        
        * `vec_young_biomass_c_ag_converted` (T x 1)
            Total above-ground C converted from T x T; sum over columns.

        * `vec_young_biomass_c_ag_preserved_in_conversion` (T x 1)
            Total young biomass from conversion that must remain to align with
            target land use class to prevent removal and replanting.

        * `vec_young_biomass_c_available_for_removals_total` (T x 1)

            Total biomass available for removal from each area in time i; sum
            over columns of arr_young_biomass_c_available_for_removals_mask`.

        * `vec_young_biomass_c_bg_converted` (T x 1)
            Total below-ground C converted from T x T; sum over columns.
        
        * `vec_young_biomass_c_loss_to_dom` (T x 1)
            Vector storing loss of C estimated to decompose at time i (from dead 
            biomass or litter). This is estimated as the sum of all losses from 
            `arr_young_biomass_c_loss_to_dom`
            
        * `vec_biomass_c_removals_demanded_excluding_conversion` (T x 1)
            Total demand for removals from all forested land after accounting 
            for automatic removals from available converted biomass.
        
        * `vec_biomass_c_removals_demanded_from_forest` (T x 1)
            Total demand for removals from all forested land after accounting 
            for automatic removals from available converted biomass and
            deadwood.

        * `vec_biomass_c_removed_from_dw` (T x 1)
            Vector storing biomass removed from deadwood.

        * `vec_biomass_c_removed_from_original_demanded` (T x 1)
            Demand for removals from original forested land after accounting for
            automatic removals from available converted biomass.

        * `vec_biomass_c_removed_from_original_unmet` (T x N)
            Demand for removals unmet by original forests.

        * `vec_biomass_c_removed_from_young_post_orig` (T x 1)
            Vector storing the mass of biomass removed from young forests at
            time t AFTER removals from original

        * `vec_biomass_c_removed_from_young_pre_orig` (T x 1)
            Vector storing the mass of biomass removed from young forests at
            time t BEFORE removals from original
        
        * `vec_orig_biomass_c_accessible_pool` (T x 1)
            Vector storing the total mass of biomass accessible. Used to
            constrain removals.
        
        * `vec_total_removals_demanded_adjustment_factor` (T x 1)
            Vector storing adjustment to demands in response to behaviorial 
            change. Depends on $\beta(t)$. 
        
        * `vec_total_removals_demanded_adjustments` (T x 1)
            Vector storing adjustment to demands made from inputs to the 
            _update() method. Allows the user to track adjustments implemented.


        ##  OUTPUT VARIABLES

        * `arr_biomass_c_ag_lost_conversion` (T x N)
            Total above-ground C lost ue to conversion

        * `arr_biomass_c_bg_lost_conversion` (T x N)
            Total below-ground C lost due to conversion
        
        * `arr_biomass_c_removed_from_forests_excluding_conversion` (T x 1)
            Total biomass removed from each forest type excluding conversions at
            time i.
        
        * `arr_biomass_c_total_growth` (T x N)
            Total growth of biomass over time (above- and below-ground). Used to
            represent sequestration in forests. 
            
        * `arr_orig_biomass_c_ag_average_per_area` (T x N)
            Average biomass Cin original forest per unit area are the start of
            the time period (before conversion)
        
        * `arr_biomass_c_ag_lost_dom` (T x N)
            Above-ground biomass C lost to decomposition in each forest type at 
            time i

        * `arr_orig_biomass_c_ag_starting` (T x N)
            Above-ground biomass C in original forest at the start of the time
            period.
        
        * `arr_biomass_c_bg_lost_dom` (T x N)
            Below-ground biomass C lost to decomposition in each forest type at 
            time i
        
        * `arr_biomass_c_bg_lost_removals` (T x N)
            Below-ground biomass C lost due to removals in each forest type at 
            time i
        
        * `arr_orig_biomass_c_removed_from_forests` (T x N)
            Total biomass removed from each forest type j at time i

        * `arr_orig_sf_adjusted` (T x N)
            Adjusted seuqestration factor, which the base sequestration factor
            (for each forest type) multiplied by the adjustment factor in 
            `arr_orig_sf_adjustment_factor`

        * `arr_total_biomass_c_ag_starting` (T x N)
            Total above-ground biomass in each forest type at the start of time 
            period t.
        
        * `arr_total_biomass_c_bg_starting` (T x N)
            Total below-ground biomass in each forest type at the start of time 
            period t.

        * `vec_biomass_c_removed_from_converted` (T x 1)
            Vector of actual removals from converted biomass available

        * `vec_total_removals_demanded_adjusted`: (T x 1)
            Vector (n_time_periods) of exogenous demands for removals (from fuelwood
            and harvested wood products) adjusted in response to Behavioral Change 
            Factor. If None, sets to 0.
            
        * `vec_total_removals_met` (T x 1)
            Total removals actually met

        * `vec_young_biomass_c_ag_available_from_conversion` (T x 1)
            Vector storing the total above-ground biomass in young forests 
            that are converted at time t that is available for use for HWP
            and/or fuelwood.

        * `vec_young_biomass_c_ag_starting` (T x 1)
            Vector storing the total above-ground biomass in young forests 
            at time t. Column sums of `arr_young_biomass_c_ag_stock`
s
        * `vec_young_biomass_c_bg_starting` (T x 1)
            Vector storing the total below-ground biomass in young forests 
            at time t; for reporting. `vec_young_biomass_c_ag_starting` 
            multiplied by `vec_biomass_c_bg_to_ag_ratio[1]` (secondary forest
            ratio)

    """




    def __init__(self,
        n_tp: int,
        arr_frac_biomass_buffer: Union[float, np.ndarray],
        arr_frac_biomass_dead_storage: Union[float, np.ndarray],
        vec_area_init: np.ndarray,
        vec_biomass_c_ag_init_stst_storage: np.ndarray,
        vec_biomass_c_bg_to_ag_ratio: np.ndarray,
        vec_biomass_c_removals_young_priority_frac: np.ndarray,
        vec_frac_biomass_adjustment_threshold: Union[float, np.ndarray],
        vec_frac_biomass_from_conversion_available_for_use: Union[float, int, np.ndarray],
        vec_frac_dom_dead_wood: np.ndarray,
        vec_frac_dw_removed: np.ndarray,
        vec_sf_nominal_initial: np.ndarray,
        vec_total_removals_demanded: np.ndarray,
        young_sf_curve_specification: Union[np.ndarray, 'NPPCurve'],
        n_tps_no_withdrawals_new_growth: int = 20,
        removals_logistic_window: tuple = _REMOVALS_LOGISTIC_WINDOW_DEFAULT,
        vec_frac_decomposition: Union[np.ndarray, float, None] = None,
        vec_removals_behavioral_response_factor: Union[float, int, np.ndarray] = 0.0,
        **kwargs,
    ) -> None:
        

        self._initialize_attributes(
            n_tp,
            n_tps_no_withdrawals_new_growth = n_tps_no_withdrawals_new_growth,
            removals_logistic_window = removals_logistic_window,
        )


        self._initialize_arrays(
            arr_frac_biomass_buffer,
            arr_frac_biomass_dead_storage,
            vec_area_init,
            vec_biomass_c_ag_init_stst_storage,
            vec_biomass_c_bg_to_ag_ratio,
            vec_biomass_c_removals_young_priority_frac,
            vec_frac_biomass_adjustment_threshold,
            vec_frac_biomass_from_conversion_available_for_use,
            vec_frac_dom_dead_wood,
            vec_frac_dw_removed,
            vec_removals_behavioral_response_factor,
            vec_sf_nominal_initial,
            vec_total_removals_demanded,
            young_sf_curve_specification,
            vec_frac_decomposition = vec_frac_decomposition,
            **kwargs,
        )


        return None
    



    ##################################
    #    INITIALIZATION FUNCTIONS    #
    ##################################

    def _build_arr_young_sf_base_by_tp_planted(self,
        arr_young_sf_curve: np.ndarray,
    ) -> np.ndarray:
        """Build the arr_young_biomass_c_ag_converted_by_tp_planted array
        """

        arr_young_sf_base_by_tp_planted = np.zeros((self.n_tp, self.n_tp, ))

        for i in range(self.n_tp):
            n_end = self.n_tp - i
            arr_young_sf_base_by_tp_planted[i:self.n_tp, i] = arr_young_sf_curve[i, 0:n_end]

        return arr_young_sf_base_by_tp_planted
    


    def _check_initialization_arrays(self,
        arr_frac_biomass_buffer: Union[float, np.ndarray],
        arr_frac_biomass_dead_storage: Union[float, np.ndarray],
        vec_area_init: np.ndarray,
        vec_biomass_c_ag_init_stst_storage: np.ndarray,
        vec_biomass_c_bg_to_ag_ratio: np.ndarray,
        vec_biomass_c_removals_young_priority_frac: np.ndarray,
        vec_frac_biomass_adjustment_threshold: Union[float, np.ndarray],
        vec_frac_biomass_from_conversion_available_for_use: Union[float, int, np.ndarray],
        vec_frac_dom_dead_wood: np.ndarray,
        vec_frac_dw_removed: np.ndarray,
        vec_removals_behavioral_response_factor: Union[float, int, np.ndarray],
        vec_sf_nominal_initial: np.ndarray,
        vec_total_removals_demanded: np.ndarray,
    ) -> Tuple:
        """Check arrays used to initialize the ledger
        """

        ##  VERIFY AND CONVERT

        # biomass buffer
        arr_frac_biomass_buffer = self._verify_convert_array_input_to_array(
            arr_frac_biomass_buffer,
            (self.n_tp, self.n_cats, ),
            "arr_frac_biomass_buffer",
        )

        # initial dead storage fraction
        arr_frac_biomass_dead_storage = self._verify_convert_array_input_to_array(
            arr_frac_biomass_dead_storage,
            (self.n_tp, self.n_cats, ),
            "arr_frac_biomass_dead_storage",
        )

        # initial area
        vec_area_init = self._verify_convert_array_input_to_array(
            vec_area_init,
            self.n_cats,
            "vec_area_init",
        )

        # initial steady-state storage
        vec_biomass_c_ag_init_stst_storage = self._verify_convert_array_input_to_array(
            vec_biomass_c_ag_init_stst_storage,
            self.n_cats,
            "vec_biomass_c_ag_init_stst_storage",
        )

        # initial below ground biomass to above ground biomass ratio
        vec_biomass_c_bg_to_ag_ratio = self._verify_convert_array_input_to_array(
            vec_biomass_c_bg_to_ag_ratio,
            self.n_cats,
            "vec_biomass_c_bg_to_ag_ratio",
        )

        # priority removal fraction from young forest available stock
        vec_biomass_c_removals_young_priority_frac = self._verify_convert_array_input_to_array(
            vec_biomass_c_removals_young_priority_frac,
            self.n_tp,
            "vec_biomass_c_removals_young_priority_frac",
        )

        # removals adjustment threshold
        vec_frac_biomass_adjustment_threshold = self._verify_convert_array_input_to_array(
            vec_frac_biomass_adjustment_threshold,
            self.n_tp,
            "vec_frac_biomass_adjustment_threshold",
        )

        # how much converted biomass (ag) is available for use
        vec_frac_biomass_from_conversion_available_for_use  = self._verify_convert_array_input_to_array(
            vec_frac_biomass_from_conversion_available_for_use,
            self.n_tp,
            "vec_frac_biomass_from_conversion_available_for_use",
        )

        # fraction of DOM that is assumed to be deadwood
        vec_frac_dom_dead_wood = self._verify_convert_array_input_to_array(
            vec_frac_dom_dead_wood,
            self.n_tp,
            "vec_frac_dom_dead_wood",
        )

        # fraction of deadwood removed
        vec_frac_dw_removed = self._verify_convert_array_input_to_array(
            vec_frac_dw_removed,
            self.n_tp,
            "vec_frac_dw_removed",
        )

        # removals behavioral response factor
        vec_removals_behavioral_response_factor = self._verify_convert_array_input_to_array(
            vec_removals_behavioral_response_factor,
            self.n_tp,
            "vec_removals_behavioral_response_factor",
        )
        vec_removals_behavioral_response_factor = np.clip(
            vec_removals_behavioral_response_factor,
            0.0,
            1.0,
        )


        # initial annualized sequestration factors
        vec_sf_nominal_initial = self._verify_convert_array_input_to_array(
            vec_sf_nominal_initial,
            self.n_cats,
            "vec_sf_nominal_initial",
        )

        # vector of total C removals
        vec_total_removals_demanded = self._verify_convert_array_input_to_array(
            vec_total_removals_demanded,
            self.n_tp,
            "vec_total_removals_demanded",
        )


        ##  INITIALIZE SOME OTHER DEPENDENTS

        # some derivative inputs
        vec_biomass_c_ag_min_reqd_per_area = vec_biomass_c_ag_init_stst_storage*arr_frac_biomass_dead_storage[0]
        vec_biomass_c_ag_init_healthy_available = vec_biomass_c_ag_init_stst_storage - vec_biomass_c_ag_min_reqd_per_area

        # clip fractions
        vec_biomass_c_removals_young_priority_frac = np.clip(
            vec_biomass_c_removals_young_priority_frac,
            0.0,
            1.0,
        )


        ##  RETURN

        out = (
            arr_frac_biomass_buffer,
            arr_frac_biomass_dead_storage,
            vec_area_init,
            vec_biomass_c_ag_init_healthy_available,
            vec_biomass_c_ag_init_stst_storage,
            vec_biomass_c_ag_min_reqd_per_area,
            vec_biomass_c_bg_to_ag_ratio,
            vec_biomass_c_removals_young_priority_frac,
            vec_frac_biomass_adjustment_threshold,
            vec_frac_biomass_from_conversion_available_for_use,
            vec_frac_dom_dead_wood,
            vec_frac_dw_removed,
            vec_removals_behavioral_response_factor,
            vec_sf_nominal_initial,
            vec_total_removals_demanded,
        )

        return out
    


    def _check_logistic_window(self,
        removals_logistic_window: tuple,
    ) -> tuple:
        """Verify that the removals logistic window is a tuple of length two
            with numeric elements such that w1 > 0 and w0 < 0
        """

        # check window
        if not isinstance(removals_logistic_window, tuple):
            return _REMOVALS_LOGISTIC_WINDOW_DEFAULT

        if len(removals_logistic_window) != 2:
            return _REMOVALS_LOGISTIC_WINDOW_DEFAULT
        
        if (
            (not sf.isnumber(removals_logistic_window[0])) 
            | (not sf.isnumber(removals_logistic_window[1]))
        ):
            return _REMOVALS_LOGISTIC_WINDOW_DEFAULT

        if (
            (removals_logistic_window[0] > 0)
            | (removals_logistic_window[1] < 0)
        ):
            return _REMOVALS_LOGISTIC_WINDOW_DEFAULT

        return removals_logistic_window



    def _get_forest_c_total_growth(self,
        i: int,
    ) -> np.ndarray:
        """In support of _update_forest_c_losses_growth_and_stock_outputs(), get the 
            total biomass growth for time period i - 1 -> i.
        """

        if i == 0:
            return None
    
        # indices
        ind_tp = i if i < self.n_tp - 1 else i - 1
        ind_fs = self.ind_frst_secondary

        # get some vectors
        vec_area_remaining_orig = self.arr_area_remaining_from_orig_after_conversion_away[i - 1]
        vec_area_young = self.arr_young_area_by_tp_planted[ind_tp]
        vec_ratio_bg_to_ag = self.vec_biomass_c_bg_to_ag_ratio
        vec_sf_adj_young = self.arr_young_sf_adjusted_by_tp_planted[ind_tp]
        vec_seq = self.arr_orig_sf_adjusted[ind_tp]

        # initialize, then add in young forest growth
        vec_total_growth = vec_area_remaining_orig*vec_seq
        vec_total_growth[ind_fs] += np.dot(vec_area_young, vec_sf_adj_young)
        vec_total_growth *= (1 + vec_ratio_bg_to_ag)

        return vec_total_growth
    


    def _get_sf_adjustment_factor(self,
        i: int,
        arr_stock: np.ndarray,
        arr_stock_untouched: np.ndarray,
        ind_forest: Union[int, None] = None,
    ) -> np.ndarray:
        """Support for young and original forests. Set vec strock (for tp i - 1)
            and vec_stock untouched (for i - 1), and calculate the adjustment
            factor accordingly.
        """

        if i == 0:
            out = np.ones(self.n_cats, )
            return out
        
        
        ##  START WITH THE ADJUSTMENT FACTOR arr_orig_sf_adjustment_factor

        # shortcuts
        frac_dead_storage = self.arr_frac_biomass_dead_storage[i - 1]
        if isinstance(ind_forest, int):
            frac_dead_storage = frac_dead_storage[ind_forest]

        thresh_adjustment = self.vec_frac_biomass_adjustment_threshold[i - 1]
        vec_stock = arr_stock[i - 1]
        vec_stock_untouched = arr_stock_untouched[i - 1]

        # the numerator and denominator compare stock available outside of dead storage
        vec_num = np.nan_to_num(
            vec_stock/vec_stock_untouched - frac_dead_storage,
            nan = 0.0,
            posinf = 0.0,
        )
        vec_denom = thresh_adjustment - frac_dead_storage

        # adjustment only occurs between adjustment thresh and dead storage
        vec_adj = np.clip(
            np.nan_to_num(
                vec_num/vec_denom,
                nan = 0.0,
                posinf = 0.0,
            ),
            0,
            1,
        )

        for j in range(vec_adj.shape[0]):
            if vec_stock[j] == 0:
                vec_adj[j] = 1

        return vec_adj
    


    def _get_young_sf_curves(self,
        young_sf_curve_specification: np.ndarray,
        vec_frac_decomposition: Union[np.ndarray, None],
        **kwargs,
    ) -> None:
        """Get the young sf curves and the decomposition fractions; must pass
            young_sf_curve_specification as a vector to equilibrium (time
            period).

            out = (
                arr_young_sf_curve,             # (T x T) array of curves
                vec_frac_biomass_ag_to_dom,     # vector of decomp fractions
            )
        """

        if not isinstance(young_sf_curve_specification, np.ndarray):
            tp = str(type(young_sf_curve_specification))
            raise TypeError(f"Invalid type {tp} for young_sf_curve_specification: must be a NumPy array.")


        ##  CHECK BASED ON SHAPE

        dim = len(young_sf_curve_specification.shape)
        if dim == 1:

            est_frac = not isinstance(vec_frac_decomposition, np.ndarray)
            est_frac = sf.isnumber(vec_frac_decomposition)

            if est_frac:
                vec_frac_biomass_ag_to_dom = estimate_decomposition_fraction(
                    young_sf_curve_specification, 
                    return_frac = True,
                    **kwargs,
                )
            else:
                # otherwise, take either the number itself or the first element of the array (must be constant)
                vec_frac_biomass_ag_to_dom = (
                    est_frac
                    if sf.isnumber(vec_frac_decomposition)
                    else vec_frac_decomposition[0]
                )

            # build array
            arr_young_sf_curve = (
                np.ones((self.n_tp, self.n_tp))
                *young_sf_curve_specification[0:self.n_tp]
            )


        elif dim == 2:

            ##  CHECK ALL RELEVANT SHAPES

            dim_req = (self.n_tp, self.n_tp)

            if min(young_sf_curve_specification.shape) < self.n_tp:
                raise ShapeError(f"Invalid shape {young_sf_curve_specification.shape} specified for young_sf_curve_specification. Must be reducable to {dim_req}.")

            if not isinstance(vec_frac_decomposition, np.ndarray):
                msg = f"""If young_sf_curve_specification has shape (T x T), vec_frac_decomposition must 
                be specified exogenously as a NumPy array of length T. Check the input.
                """
                raise TypeError(msg)

            if vec_frac_decomposition.shape != (self.n_tp, ):
                raise ShapeError(f"Invalid shape {vec_frac_decomposition.shape} specified; must be a vector of length {self.n_tp}.")

            vec_frac_biomass_ag_to_dom = np.clip(
                vec_frac_decomposition, 0.0, 1.0,
            )

            arr_young_sf_curve = young_sf_curve_specification[0:self.n_tp, 0:self.n_tp]

        
        ##  GET DECOMPOSITION FRACTION 

        # convert to an array
        vec_frac_biomass_ag_to_dom = self._verify_convert_array_input_to_array(
            vec_frac_biomass_ag_to_dom,
            self.n_tp,
            "vec_frac_biomass_ag_to_dom",
        )

        out = (
            arr_young_sf_curve, 
            vec_frac_biomass_ag_to_dom,
        )

        return out
    


    def _initialize_attributes(self,
        n_tp: int,
        n_tps_no_withdrawals_new_growth: int = 20,
        removals_logistic_window: tuple = _REMOVALS_LOGISTIC_WINDOW_DEFAULT,
    ) -> None:
        """Initialize key attributes used to manage land use classes
        """

        if not sf.isnumber(n_tp, integer = True, ):
            raise TypeError(f"Invalid type for n_tp. Must be an integer.")

        
        ##  CHECK NUMBER OF TIME PERIODS WITH NO WITHDRAWALS FOR NEWLY PLANTED FORESTS

        n_tps_no_withdrawals_new_growth = (
            20 
            if not sf.isnumber(n_tps_no_withdrawals_new_growth, integer = True)
            else max(n_tps_no_withdrawals_new_growth, 1)
        )

        removals_logistic_window = self._check_logistic_window(
            removals_logistic_window, 
        )


        ##  SET PROPERTIES

        self.ind_frst_primary = 0
        self.ind_frst_secondary = 1
        self.n_cats = 2
        self.n_tp = n_tp
        self.n_tps_no_withdrawals_new_growth = n_tps_no_withdrawals_new_growth
        self.removals_logistic_window = removals_logistic_window

        return None
    


    def _initialize_arrays(self,
        arr_frac_biomass_buffer: Union[float, np.ndarray],
        arr_frac_biomass_dead_storage: Union[float, np.ndarray],
        vec_area_init: np.ndarray,
        vec_biomass_c_ag_init_stst_storage: np.ndarray,
        vec_biomass_c_bg_to_ag_ratio: np.ndarray,
        vec_biomass_c_removals_young_priority_frac: np.ndarray,
        vec_frac_biomass_adjustment_threshold: Union[float, np.ndarray],
        vec_frac_biomass_from_conversion_available_for_use: Union[float, int, np.ndarray],
        vec_frac_dom_dead_wood: np.ndarray,
        vec_frac_dw_removed: np.ndarray,
        vec_removals_behavioral_response_factor: Union[float, int, np.ndarray],
        vec_sf_nominal_initial: np.ndarray,
        vec_total_removals_demanded: np.ndarray,
        young_sf_curve_specification: np.ndarray,
        vec_frac_decomposition: Union[np.ndarray, None] = None,
        **kwargs,
    ) -> None:
        """Initialize the arrays needed for tracking Carbon stock. Stores the
            following arrays:

        note this is temporary and will be moved up to the class docstring


        """

        n_cats = self.n_cats
        n_tp = self.n_tp

        shape_by_cat = (n_tp, n_cats)
    
        ##  INITIALIZE ARRAYS

        # shape T x N
        arr_area = np.zeros(shape_by_cat, )
        arr_area_conversion_away_mature_forest = np.zeros(shape_by_cat, )
        arr_area_protected_original = np.zeros(shape_by_cat, )
        arr_area_protected_total = np.zeros(shape_by_cat, )
        arr_area_remaining_from_orig = np.zeros(shape_by_cat, )
        arr_area_conversion_away_total = np.zeros(shape_by_cat, )
        arr_area_conversion_into = np.zeros(shape_by_cat, )
        arr_area_remaining_from_orig_after_conversion_away = np.zeros(shape_by_cat, )

        arr_biomass_c_ag_available_from_conversion = np.zeros(shape_by_cat, )
        arr_biomass_c_average_ag_stock_in_conversion_targets = np.zeros(shape_by_cat, )
        arr_biomass_c_average_bg_stock_in_conversion_targets = np.zeros(shape_by_cat, )
        arr_biomass_c_ag_lost_conversion = np.zeros(shape_by_cat, )
        arr_biomass_c_ag_lost_dom = np.zeros(shape_by_cat, )
        arr_biomass_c_bg_lost_conversion = np.zeros(shape_by_cat, )
        arr_biomass_c_bg_lost_dom = np.zeros(shape_by_cat, )
        arr_biomass_c_bg_lost_removals = np.zeros(shape_by_cat, )
        arr_biomass_c_removals_from_converted_land_allocation = np.zeros(shape_by_cat, )
        arr_biomass_c_removed_from_forests_excluding_conversion = np.zeros(shape_by_cat, )
        arr_biomass_c_total_growth = np.zeros(shape_by_cat, )

        arr_orig_allocation_removals = np.zeros(shape_by_cat, )
        arr_orig_biomass_c_ag_average_per_area = np.zeros(shape_by_cat, )
        arr_orig_biomass_c_ag_average_per_area_no_ds = np.zeros(shape_by_cat, )
        arr_orig_biomass_c_ag_converted_away = np.zeros(shape_by_cat, )
        arr_orig_biomass_c_ag_if_untouched = np.zeros(shape_by_cat, )
        arr_orig_biomass_c_ag_preserved_in_conversion = np.zeros(shape_by_cat, )
        arr_orig_biomass_c_ag_starting = np.zeros(shape_by_cat, )
        arr_orig_biomass_c_allocation_adjusted = np.zeros(shape_by_cat, )
        arr_orig_biomass_c_allocation_excluding_conversion = np.zeros(shape_by_cat, )
        arr_orig_biomass_c_removed_from_forests = np.zeros(shape_by_cat, )
        arr_orig_frac_stock_available = np.zeros(shape_by_cat, )
        arr_orig_frac_removables_satisfiable = np.zeros(shape_by_cat, )
        arr_orig_sf_adjusted = np.zeros(shape_by_cat, )
        arr_orig_sf_adjustment_factor = np.zeros(shape_by_cat, )

        arr_total_biomass_c_ag_available_from_conversion = np.zeros(shape_by_cat, )
        arr_total_biomass_c_ag_starting = np.zeros(shape_by_cat, )
        arr_total_biomass_c_bg_starting = np.zeros(shape_by_cat, )


        ##  INITIALIZE VECTORS

        # by time period
        vec_area_conversion_away_young_forest = np.zeros(n_tp, )
        vec_area_conversion_away_young_forest_no_protection = np.zeros(n_tp, )
        vec_area_protected_young = np.zeros(n_tp, )
        vec_biomass_c_removals_demanded_excluding_conversion = np.zeros(n_tp, )
        vec_biomass_c_removals_demanded_from_forest = np.zeros(n_tp, )
        vec_biomass_c_removed_from_converted = np.zeros(n_tp, )
        vec_biomass_c_removed_from_dw = np.zeros(n_tp, )
        vec_biomass_c_removed_from_original_demanded = np.zeros(n_tp, )
        vec_biomass_c_removed_from_original_unmet = np.zeros(n_tp, )
        vec_biomass_c_removed_from_young_post_orig = np.zeros(n_tp, )
        vec_biomass_c_removed_from_young_pre_orig = np.zeros(n_tp, )
        vec_orig_biomass_c_accessible_pool = np.zeros(n_tp, )
        vec_removals_fraction_satisfiable_from_dw = np.zeros(n_tp, )
        vec_total_removals_demanded_adjusted = np.zeros(n_tp, )
        vec_total_removals_demanded_adjustment_factor = np.zeros(n_tp, )
        vec_total_removals_demanded_adjustments = np.zeros(n_tp, )
        vec_total_removals_met = np.zeros(n_tp, )
        vec_young_biomass_c_ag_available_from_conversion = np.zeros(n_tp, )
        vec_young_biomass_c_ag_starting = np.zeros(n_tp, )
        vec_young_biomass_c_bg_starting = np.zeros(n_tp, )



        ##  GET AND VERIFY INITIALIZATION ARRAYS

        #   note: this call will check input types and convert to numpys
        #         entered as a number. Also verifies shape.

        (
            arr_frac_biomass_buffer,
            arr_frac_biomass_dead_storage,
            vec_area_init,
            vec_biomass_c_ag_init_healthy_available,
            vec_biomass_c_ag_init_stst_storage,
            vec_biomass_c_ag_min_reqd_per_area,
            vec_biomass_c_bg_to_ag_ratio,
            vec_biomass_c_removals_young_priority_frac,
            vec_frac_biomass_adjustment_threshold,
            vec_frac_biomass_from_conversion_available_for_use,
            vec_frac_dom_dead_wood,
            vec_frac_dw_removed,
            vec_removals_behavioral_response_factor,
            vec_sf_nominal_initial,
            vec_total_removals_demanded,
        ) = self._check_initialization_arrays(
            arr_frac_biomass_buffer,
            arr_frac_biomass_dead_storage,
            vec_area_init,
            vec_biomass_c_ag_init_stst_storage,
            vec_biomass_c_bg_to_ag_ratio,
            vec_biomass_c_removals_young_priority_frac,
            vec_frac_biomass_adjustment_threshold,
            vec_frac_biomass_from_conversion_available_for_use,
            vec_frac_dom_dead_wood,
            vec_frac_dw_removed,
            vec_removals_behavioral_response_factor,
            vec_sf_nominal_initial,
            vec_total_removals_demanded,
        )


        ##  GET YOUNG SEQUESTRTION CURVE AND DECOMPOSITION FRACTION

        (
            arr_young_sf_curve,
            vec_frac_biomass_ag_to_dom,
        ) = self._get_young_sf_curves(
            young_sf_curve_specification,
            vec_frac_decomposition,
            **kwargs,
        )

        self._initialize_young_forest_internal_arrays(arr_young_sf_curve, )


        ##  DO ANY UPDATES TO INITIAL ARRAYS

        arr_area[0] = vec_area_init
        arr_area_remaining_from_orig[0] = vec_area_init


        ##  SET PROPERTIES

        self.arr_area = arr_area
        self.arr_area_conversion_away_mature_forest = arr_area_conversion_away_mature_forest
        self.arr_area_protected_original = arr_area_protected_original
        self.arr_area_protected_total = arr_area_protected_total
        self.arr_area_remaining_from_orig = arr_area_remaining_from_orig
        self.arr_area_remaining_from_orig_after_conversion_away = arr_area_remaining_from_orig_after_conversion_away
        self.arr_area_conversion_away_total = arr_area_conversion_away_total
        self.arr_area_conversion_into = arr_area_conversion_into
        self.arr_biomass_c_ag_available_from_conversion = arr_biomass_c_ag_available_from_conversion
        self.arr_biomass_c_average_ag_stock_in_conversion_targets = arr_biomass_c_average_ag_stock_in_conversion_targets
        self.arr_biomass_c_average_bg_stock_in_conversion_targets = arr_biomass_c_average_bg_stock_in_conversion_targets
        self.arr_biomass_c_ag_lost_conversion = arr_biomass_c_ag_lost_conversion
        self.arr_biomass_c_ag_lost_dom = arr_biomass_c_ag_lost_dom
        self.arr_biomass_c_bg_lost_conversion = arr_biomass_c_bg_lost_conversion
        self.arr_biomass_c_bg_lost_dom = arr_biomass_c_bg_lost_dom
        self.arr_biomass_c_bg_lost_removals = arr_biomass_c_bg_lost_removals
        self.arr_biomass_c_removals_from_converted_land_allocation = arr_biomass_c_removals_from_converted_land_allocation
        self.arr_biomass_c_removed_from_forests_excluding_conversion = arr_biomass_c_removed_from_forests_excluding_conversion
        self.arr_biomass_c_total_growth = arr_biomass_c_total_growth
        self.arr_frac_biomass_buffer = arr_frac_biomass_buffer
        self.arr_frac_biomass_dead_storage = arr_frac_biomass_dead_storage
        self.arr_orig_allocation_removals = arr_orig_allocation_removals
        self.arr_orig_biomass_c_ag_average_per_area = arr_orig_biomass_c_ag_average_per_area
        self.arr_orig_biomass_c_ag_average_per_area_no_ds = arr_orig_biomass_c_ag_average_per_area_no_ds
        self.arr_orig_biomass_c_ag_converted_away = arr_orig_biomass_c_ag_converted_away
        self.arr_orig_biomass_c_ag_if_untouched = arr_orig_biomass_c_ag_if_untouched
        self.arr_orig_biomass_c_ag_preserved_in_conversion = arr_orig_biomass_c_ag_preserved_in_conversion
        self.arr_orig_biomass_c_ag_starting = arr_orig_biomass_c_ag_starting
        self.arr_orig_biomass_c_allocation_adjusted = arr_orig_biomass_c_allocation_adjusted
        self.arr_orig_biomass_c_allocation_excluding_conversion = arr_orig_biomass_c_allocation_excluding_conversion
        self.arr_orig_biomass_c_removed_from_forests = arr_orig_biomass_c_removed_from_forests
        self.arr_orig_frac_stock_available = arr_orig_frac_stock_available
        self.arr_orig_frac_removables_satisfiable = arr_orig_frac_removables_satisfiable
        self.arr_orig_sf_adjusted = arr_orig_sf_adjusted
        self.arr_orig_sf_adjustment_factor = arr_orig_sf_adjustment_factor
        self.arr_total_biomass_c_ag_available_from_conversion = arr_total_biomass_c_ag_available_from_conversion
        self.arr_total_biomass_c_ag_starting = arr_total_biomass_c_ag_starting
        self.arr_total_biomass_c_bg_starting = arr_total_biomass_c_bg_starting
        self.arr_young_sf_curve = arr_young_sf_curve
        self.vec_area_conversion_away_young_forest = vec_area_conversion_away_young_forest
        self.vec_area_conversion_away_young_forest_no_protection = vec_area_conversion_away_young_forest_no_protection
        self.vec_area_init = vec_area_init
        self.vec_area_protected_young = vec_area_protected_young
        self.vec_biomass_c_ag_init_healthy_available = vec_biomass_c_ag_init_healthy_available
        self.vec_biomass_c_ag_init_stst_storage = vec_biomass_c_ag_init_stst_storage
        self.vec_biomass_c_ag_min_reqd_per_area = vec_biomass_c_ag_min_reqd_per_area
        self.vec_biomass_c_bg_to_ag_ratio = vec_biomass_c_bg_to_ag_ratio
        self.vec_biomass_c_removals_demanded_excluding_conversion = vec_biomass_c_removals_demanded_excluding_conversion
        self.vec_biomass_c_removals_demanded_from_forest = vec_biomass_c_removals_demanded_from_forest
        self.vec_biomass_c_removals_young_priority_frac = vec_biomass_c_removals_young_priority_frac
        self.vec_biomass_c_removed_from_converted = vec_biomass_c_removed_from_converted
        self.vec_biomass_c_removed_from_dw = vec_biomass_c_removed_from_dw
        self.vec_biomass_c_removed_from_original_demanded = vec_biomass_c_removed_from_original_demanded
        self.vec_biomass_c_removed_from_original_unmet = vec_biomass_c_removed_from_original_unmet
        self.vec_biomass_c_removed_from_young_post_orig = vec_biomass_c_removed_from_young_post_orig
        self.vec_biomass_c_removed_from_young_pre_orig = vec_biomass_c_removed_from_young_pre_orig
        self.vec_frac_biomass_adjustment_threshold = vec_frac_biomass_adjustment_threshold
        self.vec_frac_biomass_ag_to_dom = vec_frac_biomass_ag_to_dom
        self.vec_frac_biomass_from_conversion_available_for_use = vec_frac_biomass_from_conversion_available_for_use
        self.vec_frac_dom_dead_wood = vec_frac_dom_dead_wood
        self.vec_frac_dw_removed = vec_frac_dw_removed
        self.vec_orig_biomass_c_accessible_pool = vec_orig_biomass_c_accessible_pool
        self.vec_removals_behavioral_response_factor = vec_removals_behavioral_response_factor
        self.vec_removals_fraction_satisfiable_from_dw = vec_removals_fraction_satisfiable_from_dw
        self.vec_sf_nominal_initial = vec_sf_nominal_initial
        self.vec_total_removals_demanded = vec_total_removals_demanded
        self.vec_total_removals_demanded_adjusted = vec_total_removals_demanded_adjusted
        self.vec_total_removals_demanded_adjustment_factor = vec_total_removals_demanded_adjustment_factor
        self.vec_total_removals_demanded_adjustments = vec_total_removals_demanded_adjustments
        self.vec_total_removals_met = vec_total_removals_met
        self.vec_young_biomass_c_ag_available_from_conversion = vec_young_biomass_c_ag_available_from_conversion
        self.vec_young_biomass_c_ag_starting = vec_young_biomass_c_ag_starting
        self.vec_young_biomass_c_bg_starting = vec_young_biomass_c_bg_starting

        return None
    


    def _initialize_uuid(self,
    ) -> None:
        """
        Initialize the UUID
        """

        self.is_biomass_carbon_ledger = True
        self._uuid = _MODULE_UUID

        return None



    def _initialize_young_forest_internal_arrays(self,
        arr_young_sf_curve: np.ndarray,
        **kwargs,
    ) -> None:
        """Init

        """
        shape_by_tp = (self.n_tp, self.n_tp, )

        # shape T x T
        arr_young_area_by_tp_planted = np.zeros(shape_by_tp, )
        arr_young_area_by_tp_planted_cumvals = np.zeros(shape_by_tp, )
        arr_young_area_by_tp_planted_drops = np.zeros(shape_by_tp, )
        arr_young_biomass_c_ag_converted_by_tp_planted = np.zeros(shape_by_tp, )
        arr_young_biomass_c_ag_preserved_in_conversion_by_tp_planted = np.zeros(shape_by_tp, )
        arr_young_biomass_c_ag_stock = np.zeros(shape_by_tp, )
        arr_young_biomass_c_ag_stock_if_untouched = np.zeros(shape_by_tp, )
        arr_young_biomass_c_available_for_removals_mask = np.zeros(shape_by_tp, )
        arr_young_biomass_c_bg_converted_by_tp_planted = np.zeros(shape_by_tp, )
        arr_young_biomass_c_bg_stock = np.zeros(shape_by_tp, )
        arr_young_biomass_c_loss_to_dom = np.zeros(shape_by_tp, )
        arr_young_biomass_c_stock_removal_allocation = np.zeros(shape_by_tp, )
        arr_young_biomass_c_stock_removal_allocation_aux = np.zeros(shape_by_tp, )
        arr_young_sf_adjusted_by_tp_planted = np.zeros(shape_by_tp, )
        arr_young_sf_adjustment_factor = np.zeros(shape_by_tp, )

        # vectors long by time period
        vec_young_biomass_c_ag_converted = np.zeros(self.n_tp, )
        vec_young_biomass_c_ag_preserved_in_conversion = np.zeros(self.n_tp, )
        vec_young_biomass_c_available_for_removals_total = np.zeros(self.n_tp, )
        vec_young_biomass_c_bg_converted = np.zeros(self.n_tp, )
        vec_young_biomass_c_loss_to_dom = np.zeros(self.n_tp, )

        # build base sequestration factors by time period
        arr_young_sf_base_by_tp_planted = self._build_arr_young_sf_base_by_tp_planted(
            arr_young_sf_curve, 
        )


        ##  SET PROPERTIES

        self.arr_young_area_by_tp_planted = arr_young_area_by_tp_planted
        self.arr_young_area_by_tp_planted_cumvals = arr_young_area_by_tp_planted_cumvals
        self.arr_young_area_by_tp_planted_drops = arr_young_area_by_tp_planted_drops
        self.arr_young_sf_base_by_tp_planted = arr_young_sf_base_by_tp_planted
        self.arr_young_biomass_c_ag_converted_by_tp_planted = arr_young_biomass_c_ag_converted_by_tp_planted
        self.arr_young_biomass_c_ag_stock = arr_young_biomass_c_ag_stock
        self.arr_young_biomass_c_ag_stock_if_untouched = arr_young_biomass_c_ag_stock_if_untouched
        self.arr_young_biomass_c_available_for_removals_mask = arr_young_biomass_c_available_for_removals_mask
        self.arr_young_biomass_c_bg_converted_by_tp_planted = arr_young_biomass_c_bg_converted_by_tp_planted
        self.arr_young_biomass_c_bg_stock = arr_young_biomass_c_bg_stock
        self.arr_young_biomass_c_loss_to_dom = arr_young_biomass_c_loss_to_dom
        self.arr_young_biomass_c_ag_preserved_in_conversion_by_tp_planted = arr_young_biomass_c_ag_preserved_in_conversion_by_tp_planted
        self.arr_young_biomass_c_stock_removal_allocation = arr_young_biomass_c_stock_removal_allocation
        self.arr_young_biomass_c_stock_removal_allocation_aux = arr_young_biomass_c_stock_removal_allocation_aux
        self.arr_young_sf_adjusted_by_tp_planted = arr_young_sf_adjusted_by_tp_planted
        self.arr_young_sf_adjustment_factor = arr_young_sf_adjustment_factor
        self.vec_young_biomass_c_ag_converted = vec_young_biomass_c_ag_converted
        self.vec_young_biomass_c_ag_preserved_in_conversion = vec_young_biomass_c_ag_preserved_in_conversion
        self.vec_young_biomass_c_available_for_removals_total = vec_young_biomass_c_available_for_removals_total
        self.vec_young_biomass_c_bg_converted = vec_young_biomass_c_bg_converted
        self.vec_young_biomass_c_loss_to_dom = vec_young_biomass_c_loss_to_dom

        return None
    


    def _verify_convert_array_input_to_array(self,
        arr: Union[float, np.ndarray],
        dims: Union[int, Tuple],
        varname: str,
    ) -> np.ndarray:
        """Verify input types for an array and convert to an NumPy array. Allows
            for initialization using a single number, which is then assumed to
            be repeated for the length of the specified dimensions. Ensures
            that arrays have the correct shape.  
        """
        
        # first, check type
        ok = sf.isnumber(arr) | isinstance(arr, (np.ndarray, list))
        if not ok:
            tp = type(arr)
            raise TypeError(f"Invalid type '{tp}' found for {varname}. Must be a number of an array")

        # verify dimensions
        dims = (dims, ) if sf.isnumber(dims, integer = True, ) else dims
        if not isinstance(dims, tuple):
            tp = type(dims)
            raise TypeError(f"Invalid type '{tp}' found for dims. Must be an integer or a tuple")
        
        # convert vector
        arr = (
            arr*np.ones(dims, )
            if sf.isnumber(arr)
            else np.array(arr)
        )

        # finally, verify shape
        if arr.shape != dims:
            raise ShapeError(f"Invalid shape {arr.shape} specified for {varname}. Must be {dims}")
        

        return arr
    




    ###################################
    ###                             ###
    ###    PRIMARY FUNCTIONALITY    ###
    ###                             ###
    ###################################

    def _get_removals_from_deadwood(self,
        i: int,
    ) -> float:
        """Get removals from deadwood at time i. Shortcut function.
        """

        # get total fraction of deadwood removed from pool
        demand_no_conv = self.vec_biomass_c_removals_demanded_excluding_conversion[i]
        frac_dw_removed = self.vec_frac_dom_dead_wood[i]*self.vec_frac_dw_removed[i]
        frac_removals_satsifiable_from_dw = self.vec_removals_fraction_satisfiable_from_dw[i]

        # in first time period, assume removals are based on generation of DOM in that time period
        if i == 0:
            frac_decomp = self.vec_frac_biomass_ag_to_dom[i]
            phi = frac_dw_removed*frac_decomp

            mass_avail = max(
                self.arr_orig_biomass_c_ag_starting[i].sum()
                - self.arr_orig_biomass_c_ag_converted_away[i].sum()
                - demand_no_conv,
                0,
            )

            plausible_rem = demand_no_conv*frac_removals_satsifiable_from_dw

            out = (
                min(mass_avail*phi/(1 - phi), plausible_rem, )
                if phi < 1
                else plausible_rem
            )

            return out

        # otherwise, pull from available deadwood from previous time period
        out = min(
            frac_dw_removed*self.arr_biomass_c_ag_lost_dom[i - 1].sum(),
            demand_no_conv*frac_removals_satsifiable_from_dw,
        )

        return out



    def _update(self,
        i: int,
        area_new_forest: float,
        fraction_removals_satisfiable_from_dw: Union[list, np.ndarray],
        vec_area_converted_away: Union[list, np.ndarray],
        vec_area_protected: Union[list, np.ndarray],
        vec_biomass_c_average_ag_stock_in_conversion_targets: Union[list, np.ndarray],
        vec_biomass_c_average_bg_stock_in_conversion_targets: Union[list, np.ndarray],
        biomass_c_removals_adjustment: Union[float, None] = None,
        unsafe: bool = False,
    ) -> None:
        """Update the ledger with land use lose

        Function Arguments
        ------------------
        i : int
            Time period to update (row index)
        area_new_forest : float
            Area of new (planted or regenerated) forest entering the young 
            secondary pipeline
        fraction_removals_satisfiable_from_dw: Union[list, np.ndarray]
            Fraction of demands that are satisfiable from deadwood.
        vec_area_converted_away : Union[list, np.ndarray]
            Ordered vector of total land use area converted away from tracked 
            land use types
        vec_area_protected : Union[list, np.ndarray]
            Ordered vector of of protected land use area
        vec_biomass_c_average_ag_stock_in_conversion_targets : Union[list, np.ndarray]
            Ordered vector of per unit area average above-ground carbon stock in 
            target land use classes--i.e., classes to which each forest type is
            transitioning into in time period i. This is used to restrict
            available removals from conversion and preserve logical consistency.
        vec_biomass_c_average_bg_stock_in_conversion_targets : Union[list, np.ndarray]
            Ordered vector of per unit area average carbon stock in target 
            land use classes--i.e., classes to which each forest type is
            transitioning into in time period i. This is used to estiamte losses
            in below-ground biomass carbon stock due to conversion.

        Keyword Arguments
        -----------------
        biomass_c_removals_adjustment : Union[float, None]
            Optional modification to base demand performed at beginning of time
            step i
        unsafe : bool
            Set to True to remove checks on vector shapes
        """

        ##  PERFORM CHECKS

        # verify input types and convert to numpy arrays if necessary
        (
            biomass_c_removals_adjustment,
            fraction_removals_satisfiable_from_dw,
            vec_area_converted_away,
            vec_area_protected,
            vec_biomass_c_average_ag_stock_in_conversion_targets,
        ) = self._validate_update_types(
            i,
            area_new_forest, 
            biomass_c_removals_adjustment,
            fraction_removals_satisfiable_from_dw,
            vec_area_converted_away,
            vec_area_protected,
            vec_biomass_c_average_ag_stock_in_conversion_targets,
        )

        # skip if invalid
        if (i < 0) | (i >= self.n_tp):
            return None
        


        ##  PERFORM UPDATES IN ORDER
        
        # update removals first since everything downstream depends on them
        self._update_biomass_removals(
            i, 
            biomass_c_removals_adjustment, 
            fraction_removals_satisfiable_from_dw,
        )

        # update other inputs, including average stock in target classes
        self._update_other_inputs(
            i,
            vec_biomass_c_average_ag_stock_in_conversion_targets,
            vec_biomass_c_average_bg_stock_in_conversion_targets,
            unsafe = unsafe,
        )
        
        # update area inputs
        self._update_areas(
            i,
            area_new_forest,
            vec_area_converted_away,
            vec_area_protected,
            unsafe = unsafe,
        )
        
        # update young biomass
        self._update_forest_biomass_young_pre_removals(i, )

        # update original
        self._update_forest_biomass_original(i, ) 

        # update removals
        self._update_forest_c_removals(i, )

        # update young biomass post removals
        self._update_forest_biomass_young_post_removals(i, )

        # finally, add key losses of interest for emissions (incl conversion)
        self._update_forest_c_losses_growth_and_stock_outputs(i, )
        
        return None
    


    def _update_biomass_removals(self,
        i: int,
        biomass_c_removals_adjustment: float,
        fraction_removals_satisfiable_from_dw: float,
    ) -> None:
        """Add new demands to the specified removals demands at time i. Can be
            used to adjust up or down. Updates the following information:

            * vec_removals_fraction_satisfiable_from_dw
        """
        # update unadjusted removals demanded
        demand_cur = self.vec_total_removals_demanded[i]
        new_removals_demanded_unadj = max(demand_cur + biomass_c_removals_adjustment, 0.0, )

        # get adjustment level and initialize adjustment factor
        factor_behavioral_response = self.vec_removals_behavioral_response_factor[i]
        factor_demand_adjustment = 1
        factor_demand_adjustment_applied = 1

        # adjustment factor is dependent on previous time step if i > 0
        demand_adjusted_prev = np.inf
        if i > 0:
            demand_adjusted_prev = self.vec_total_removals_demanded_adjusted[i - 1]
            factor_adj_prev = self.vec_total_removals_demanded_adjustment_factor[i - 1]
            removals_met_prev = self.vec_total_removals_met[i - 1]

            # strictly monotonically decreasing
            factor_demand_adjustment = (
                min(
                    factor_adj_prev,
                    removals_met_prev/demand_adjusted_prev,
                )
                if demand_adjusted_prev > 0
                else factor_adj_prev
            )

            factor_demand_adjustment_applied = (
                (1 - factor_behavioral_response) 
                + factor_behavioral_response*factor_demand_adjustment
            )

        # get adjusted demand; if new demand is less than the previous*the adjustment factor, reset
        demand_adjusted = factor_demand_adjustment_applied*new_removals_demanded_unadj
        if new_removals_demanded_unadj < demand_adjusted_prev*factor_demand_adjustment:
            demand_adjusted = new_removals_demanded_unadj
            factor_demand_adjustment = 1


        ##  UPDATE VECTORS

        self.vec_removals_fraction_satisfiable_from_dw[i] = fraction_removals_satisfiable_from_dw
        self.vec_total_removals_demanded[i] = new_removals_demanded_unadj
        self.vec_total_removals_demanded_adjusted[i] = demand_adjusted
        self.vec_total_removals_demanded_adjustment_factor[i] = factor_demand_adjustment
        self.vec_total_removals_demanded_adjustments[i] = biomass_c_removals_adjustment

        return None



    def _update_areas(self,
        i: int,
        area_new_forest: float,
        vec_area_converted_away: Union[list, np.ndarray],
        vec_area_protected: np.ndarray,
        unsafe: bool = False,
    ) -> None:
        """Update area arrays in support of _update(). Updates the following
            arrays:

            * arr_area
            * arr_area_conversion_away_mature_forest
            * arr_area_conversion_away_total
            * arr_area_conversion_into
            * arr_area_protected_original
            * arr_area_protected_total
            * arr_area_protected_young
            * arr_area_remaining_from_orig
            * arr_area_remaining_from_orig_after_conversion_away
            * vec_area_conversion_away_young_forest
            * vec_area_conversion_away_young_forest_no_protection

        """

        ##  INITIALIZATION

        # check types
        if sf.islistlike(vec_area_converted_away):
            vec_area_converted_away = np.array(vec_area_converted_away)

        if sf.islistlike(vec_area_protected):
            vec_area_protected = np.array(vec_area_protected)

        # shortcuts
        ind_fs = self.ind_frst_secondary

        # check shapes?
        if not unsafe:
            if not sf.isnumber(area_new_forest):
                raise TypeError(f"area_new_forest must be a number type.")

            self._verify_convert_array_input_to_array(
                vec_area_converted_away,
                self.n_cats,
                "vec_area_converted_away"
            )

            self._verify_convert_array_input_to_array(
                vec_area_protected,
                self.n_cats,
                "vec_area_protected"
            )




        ##  UPDATE AREA ARRAYS (IN ORDER)
        
        # basic area arrays
        vec_area_converted_away_prev = (
            self.arr_area_conversion_away_total[i - 1]
            if i > 0
            else 0
        )
        self.arr_area_conversion_away_total[i] = vec_area_converted_away
        self.arr_area_conversion_into[i, ind_fs] = area_new_forest

        # updates for key areas that are initialized on object creation but need to be updated
        if i > 0:

            # update area remaining from original forest
            self.arr_area_remaining_from_orig[i] = self.arr_area_remaining_from_orig_after_conversion_away[i - 1]

            # update area total
            self.arr_area[i] = np.clip(
                self.arr_area[i - 1] - vec_area_converted_away_prev,
                0,
                np.inf,
            )
            self.arr_area[i] += self.arr_area_conversion_into[i - 1]


        # area of original after converting away
        self.arr_area_remaining_from_orig_after_conversion_away[i] = np.clip(
            self.arr_area_remaining_from_orig[i] - vec_area_converted_away,
            0,
            np.inf,
        )

        # protected area
        self.arr_area_protected_total[i] = vec_area_protected
        
        
        ##  UPDATE PROTECTED AREAS

        area_protected_young = max(
            vec_area_protected[ind_fs] - self.arr_area_remaining_from_orig_after_conversion_away[i, ind_fs],
            0, 
        )
        vec_protected_original = np.min(
            [
                self.arr_area[i],
                vec_area_protected
            ],
            axis = 0,
        )

        # assign
        self.arr_area_protected_original[i] = vec_protected_original
        self.vec_area_protected_young[i] = area_protected_young


        ##  UPDATE OTHER AREAS DEPENDENT ON PROTECTED

        # update the hypothetical area converted away from young forest (EXCLUDING protection)
        area_conversion_away_young_forest_no_protection = -1*min(
            self.arr_area_remaining_from_orig[i, ind_fs] - vec_area_converted_away[ind_fs],
            0
        )
        self.vec_area_conversion_away_young_forest_no_protection[i] = area_conversion_away_young_forest_no_protection

        # assign the area of forest that is converted away
        area_conversion_away_young_forest = max(
            self.vec_area_conversion_away_young_forest_no_protection[i] - self.vec_area_protected_young[i],
            0
        )
        self.vec_area_conversion_away_young_forest[i] = area_conversion_away_young_forest

        # update mature forest conversions
        vec_area_converted_away_mature = vec_area_converted_away.copy()
        vec_area_converted_away_mature[ind_fs] -= area_conversion_away_young_forest
        self.arr_area_conversion_away_mature_forest[i] = vec_area_converted_away_mature

        return None



    def _update_forest_biomass_original(self,
        i: int,
    ) -> None:
        """Update the young biomass matrices.
        """

        # sequestration factors that are adjusted by previous time period carbon stock in yf
        self._update_of_dynamic_sequestration(i, )
        
        # update starting C stock
        self._update_of_c_stock(i, )

        # conversion and removal allocations
        self._update_of_conversion_and_removals_allocations(i, )

        # availability of c in pool
        self._update_of_c_availability(i, )

        return None
    


    def _update_forest_biomass_young_post_removals(self,
        i: int,
    ) -> None:
        """Update the young biomass matrices.
        """
        # allocation of removals from young forests
        self._update_yf_biomass_removals_allocations(i, )
        
        # sequestration factors that are adjusted by previous time period carbon stock in yf
        self._update_yf_dynamic_sequestration(i, )

        # loss from decomposition
        self._update_yf_biomass_loss_from_decomposition(i, )

        # finally, update stock in young forests
        self._update_yf_c_stock(i, )

        return None



    def _update_forest_biomass_young_pre_removals(self,
        i: int,
    ) -> None:
        """Update the young biomass matrices.
        """

        # start with area, including conversions
        self._update_yf_area(i, )

        # move to untouched C stock counterfactual, which is only dependent on area
        self._update_yf_c_stock_untouched(i, )

        # conversions of biomass, including amount that remains, for AG/BG
        self._update_yf_biomass_conversions(i, )

        # availability of removals from young forests
        self._update_yf_biomass_removals_availability(i, )

        return None
    

    
    def _update_forest_c_losses_growth_and_stock_outputs(self,
        i: int,
    ) -> None:
        """Update additional system losses and growth that need to be tracked 
            for emission inventories. Updates:

            * arr_biomass_c_ag_lost_conversion
            * arr_biomass_c_ag_lost_dom
            * arr_biomass_c_bg_lost_conversion
            * arr_biomass_c_bg_lost_dom
            * arr_biomass_c_bg_lost_removals
            * arr_biomass_c_total_growth
            * arr_total_biomass_c_ag_starting
            * arr_total_biomass_c_bg_starting
            * vec_total_removals_met
            * vec_young_biomass_c_bg_starting
            
        """

        ##  SHORTCUT VARIABLES

        bmass_avail_conv_young = self.vec_young_biomass_c_ag_available_from_conversion[i]
        bmass_decomp_young = self.vec_young_biomass_c_loss_to_dom[i]
        
        # removed quantities
        bmass_removed_conv = self.vec_biomass_c_removed_from_converted[i]
        bmass_removed_dw = self.vec_biomass_c_removed_from_dw[i]
        bmass_removed_young = (
            self.vec_biomass_c_removed_from_young_post_orig[i]
            + self.vec_biomass_c_removed_from_young_pre_orig[i]
        )
        
        frac_decomp_orig = self.vec_frac_biomass_ag_to_dom[0]
        ind_fs = self.ind_frst_secondary

        # sabove ground biomass vecs
        vec_agb_conv = self.arr_orig_biomass_c_ag_converted_away[i]
        vec_agb_conv_pres = self.arr_orig_biomass_c_ag_preserved_in_conversion[i]
        vec_agb_removed = self.arr_orig_biomass_c_removed_from_forests[i]
        vec_agb_starting = self.arr_orig_biomass_c_ag_starting[i]

        # other vecs
        vec_area_in_targs = self.arr_area_conversion_away_total[i]
        vec_frac_c_rmv_alloc = self.arr_biomass_c_removals_from_converted_land_allocation[i]
        vec_bgb_avg_in_targs = self.arr_biomass_c_average_bg_stock_in_conversion_targets[i]

        
        ##  UPDATES

        # 1. above-ground biomass lost to conversion: arr_biomass_c_ag_lost_conversion
        # Note that the removals from forests *includes* removals from young forests in 
        # secondary; we have to add total converted C from young back in 
        vec_agb_lost_conv = (
            vec_agb_conv 
            - vec_agb_conv_pres 
            - bmass_removed_conv*vec_frac_c_rmv_alloc
        )
        vec_agb_lost_conv[ind_fs] += bmass_avail_conv_young

        self.arr_biomass_c_ag_lost_conversion[i] = vec_agb_lost_conv


        # 2. above-ground biomass lost to decomposition: arr_biomass_c_ag_lost_dom
        
        # have to add in young decomp
        vec_agb_lost_decomp = frac_decomp_orig*(vec_agb_starting - vec_agb_conv - vec_agb_removed)
        vec_agb_lost_decomp[ind_fs] += bmass_decomp_young
        self.arr_biomass_c_ag_lost_dom[i] = vec_agb_lost_decomp


        # 3. below-ground biomass lost to deomposition: arr_biomass_c_bg_lost_dom

        vec_c_bg_lost_decomp = vec_agb_lost_decomp*self.vec_biomass_c_bg_to_ag_ratio
        self.arr_biomass_c_bg_lost_dom[i] = vec_c_bg_lost_decomp


        # 4. below-ground biomass lost from conversion: arr_biomass_c_bg_lost_conversion

        vec_c_bg_conv = vec_agb_conv.copy() - vec_agb_conv_pres
        vec_c_bg_conv[ind_fs] += bmass_avail_conv_young 
        vec_c_bg_conv *= self.vec_biomass_c_bg_to_ag_ratio

        # eliminate conversions associatied with the target 
        vec_c_bg_conv = np.clip(
            vec_c_bg_conv - vec_area_in_targs*vec_bgb_avg_in_targs,
            0,
            np.inf,
        )

        self.arr_biomass_c_bg_lost_conversion[i] = vec_c_bg_conv
        

        # 5. below-ground biomass lost due to removals: arr_biomass_c_bg_lost_removals

        vec_c_bg_rmv = vec_agb_removed.copy()
        vec_c_bg_rmv[ind_fs] += bmass_removed_young
        vec_c_bg_rmv *= self.vec_biomass_c_bg_to_ag_ratio

        self.arr_biomass_c_bg_lost_removals[i] = vec_c_bg_rmv

 
        # 6. update total above-ground biomass by type: arr_total_biomass_c_ag_starting

        vec_c_ag_total_update = self.arr_orig_biomass_c_ag_starting[i].copy()
        vec_c_ag_total_update[ind_fs] += self.vec_young_biomass_c_ag_starting[i]
        vec_c_ag_total_update = np.clip(vec_c_ag_total_update, 0, np.inf, )

        self.arr_total_biomass_c_ag_starting[i] = vec_c_ag_total_update


        # 7. update below-ground biomass in young secondary forests for reporting

        self.vec_young_biomass_c_bg_starting[i] = (
            self.vec_young_biomass_c_ag_starting[i]
            *self.vec_biomass_c_bg_to_ag_ratio[self.ind_frst_secondary]
        )


        # 8. update total below-ground biomass by type: arr_total_biomass_c_bg_starting

        self.arr_total_biomass_c_bg_starting[i] = vec_c_ag_total_update*self.vec_biomass_c_bg_to_ag_ratio


        # 9. total removals met
        
        self.vec_total_removals_met[i] = (
            bmass_removed_conv 
            + bmass_removed_dw
            + bmass_removed_young 
            + vec_agb_removed.sum()
        )


        # 10. finally, add in total new biomass growth
        if i > 0:

            # shortcuts
            """Note: stock growth in the final time period for young forests may
                be unreliable since conversion allocations from the previous
                time period (t - 1) are calculate in time period t. 
            """
            
            # assign total growth
            vec_total_growth = self._get_forest_c_total_growth(i, )
            self.arr_biomass_c_total_growth[i - 1] = vec_total_growth

            # in final time step, repeat values
            if i == self.n_tp - 1:
                vec_total_growth = self._get_forest_c_total_growth(self.n_tp, )
                self.arr_biomass_c_total_growth[i] = vec_total_growth

        
        return None
    
    

    def _update_forest_c_removals(self,
        i: int, 
    ) -> None:
        """Update removal calculations from original forest. Updates:

            * arr_biomass_c_removed_from_forests_excluding_conversion
            * arr_orig_biomass_c_removed_from_forests
            * vec_biomass_c_removals_demanded_excluding_conversion
            * vec_biomass_c_removed_from_original_demanded
            * vec_biomass_c_removed_from_original_unmet
            * vec_biomass_c_removed_from_young_post_orig
            
        """

        ##  INITIALIZATION

        ind_fs = self.ind_frst_secondary

        # some shortcuts
        c_available_orig = self.vec_orig_biomass_c_accessible_pool[i]
        c_available_young = self.vec_young_biomass_c_available_for_removals_total[i]
        c_demanded = self.vec_total_removals_demanded_adjusted[i]
        c_rmv_from_conv = self.vec_biomass_c_removed_from_converted[i]
        c_rmv_priority_frac_yf = self.vec_biomass_c_removals_young_priority_frac[i]
        vec_orig_frac_removals_alloc = self.arr_orig_allocation_removals[i]

            
        ##  UPDATES

        # 1. update demand for removals from forests: vec_biomass_c_removals_demanded_excluding_conversion
        c_demanded_from_forest_no_conv = max(c_demanded - c_rmv_from_conv, 0)
        self.vec_biomass_c_removals_demanded_excluding_conversion[i] = c_demanded_from_forest_no_conv


        # 2. get biomass removed from deadwood
        self.vec_biomass_c_removed_from_dw[i] = self._get_removals_from_deadwood(i, )


        # 3. get biomass removed from forests after deadwood
        c_demanded_from_forest = (
            self.vec_biomass_c_removals_demanded_excluding_conversion[i]
            - self.vec_biomass_c_removed_from_dw[i]
        )
        self.vec_biomass_c_removals_demanded_from_forest[i] = c_demanded_from_forest


        # 4. get first-priority removals from young forests 
        c_removed_from_young_pre_orig = min(
            c_demanded_from_forest, 
            c_available_young*c_rmv_priority_frac_yf
        )
        self.vec_biomass_c_removed_from_young_pre_orig[i] = c_removed_from_young_pre_orig


        # 5. get actual removals from original forests
        c_removed_from_orig = min(
            max(c_demanded_from_forest - c_removed_from_young_pre_orig, 0), 
            c_available_orig,
        )
        self.vec_biomass_c_removed_from_original_demanded[i] = c_removed_from_orig
        

        # 6. unmet demand: vec_biomass_c_removed_from_original_unmet
        c_demand_unmet = max(c_demanded_from_forest - c_removed_from_orig - c_removed_from_young_pre_orig, 0)
        self.vec_biomass_c_removed_from_original_unmet[i] = c_demand_unmet


        # 7. biomass removed from young forests POST original: vec_biomass_c_removed_from_young_post_orig
        c_removed_from_young_post_orig = min(c_demand_unmet, c_available_young - c_removed_from_young_pre_orig, )
        self.vec_biomass_c_removed_from_young_post_orig[i] = c_removed_from_young_post_orig


        # 8. get total biomass taken from each original forest type: arr_orig_biomass_c_removed_from_forests
        vec_orig_removals = vec_orig_frac_removals_alloc*c_removed_from_orig
        self.arr_orig_biomass_c_removed_from_forests[i] = vec_orig_removals


        # 9. get total biomass taken from each forest type (incl. young): arr_biomass_c_removed_from_forests_excluding_conversion
        vec_total_removals = vec_orig_removals.copy()
        vec_total_removals[ind_fs] += c_removed_from_young_pre_orig + c_removed_from_young_post_orig 
        self.arr_biomass_c_removed_from_forests_excluding_conversion[i] = vec_total_removals

        return None
    


    def _update_of_c_availability(self,
        i: int,
    ) -> None:
        """Update availability of C in forests for extraction. Updates:

            * arr_orig_allocation_removals
            * arr_orig_biomass_c_allocation_adjusted
            * arr_orig_frac_removables_satisfiable
            * arr_orig_frac_stock_available
            * vec_orig_biomass_c_accessible_pool
            
        """

        # shortcuts
        frac_buffer = self.arr_frac_biomass_buffer[i]
        frac_dead_storage = self.arr_frac_biomass_dead_storage[i]
        vec_removals_alloc = self.arr_orig_biomass_c_allocation_excluding_conversion[i]


        ##  UPDATE

        # 1. set arr_orig_frac_stock_available
        vec_frac_available = np.nan_to_num(
            self.arr_orig_biomass_c_ag_average_per_area_no_ds[i]
            /self.vec_biomass_c_ag_init_healthy_available,
            nan = 0.0,
            posinf = 0.0,
        )
        self.arr_orig_frac_stock_available[i] = vec_frac_available


        # 2. get fraction of removals that are satisfiable
        vec_frac_satisfiable = sf.bounded_logistic_on_uniform_arr(
            vec_frac_available, 
            frac_buffer,
            frac_dead_storage,
            window_logistic = self.removals_logistic_window,
        )
        #vec_frac_satisfiable = np.clip(
        #    (vec_frac_available - frac_dead_storage)/frac_buffer,
        #    0,
        #    1,
        #)
        self.arr_orig_frac_removables_satisfiable[i] = vec_frac_satisfiable

        
        # 3. get adjusted removals satisfiable and allocated + total accessible pool + allocation frac:
        #    - arr_orig_allocation_removals
        #    - arr_orig_biomass_c_allocation_excluding_conversion
        #    - vec_orig_biomass_c_accessible_pool
        vec_alloc_adjusted = vec_removals_alloc*vec_frac_satisfiable
        alloc_total = vec_alloc_adjusted.sum()
        vec_allocation_removals = np.nan_to_num(
            vec_alloc_adjusted/alloc_total,
            nan = 0.0,
            posinf = 0.0,
        )
        
        self.arr_orig_biomass_c_allocation_adjusted[i] = vec_alloc_adjusted
        self.vec_orig_biomass_c_accessible_pool[i] = alloc_total
        self.arr_orig_allocation_removals[i] = vec_allocation_removals


        return None
    

    
    def _update_of_c_stock(self,
        i: int, 
    ) -> None:
        """Update C stock in original forests. Updates:

            
            * arr_orig_biomass_c_ag_average_per_area
            * arr_orig_biomass_c_ag_average_per_area_no_ds
            * arr_orig_biomass_c_ag_starting

        """

        vec_area_remaining_orig = self.arr_area_remaining_from_orig[i]

        # if initializing, calculation is simple
        if i == 0:
            self.arr_orig_biomass_c_ag_starting[i] = (
                vec_area_remaining_orig
                * self.vec_biomass_c_ag_init_stst_storage
            )

            self.arr_orig_biomass_c_ag_average_per_area[i] = self.vec_biomass_c_ag_init_stst_storage

            self.arr_orig_biomass_c_ag_average_per_area_no_ds[i] = np.clip(
                self.vec_biomass_c_ag_init_stst_storage - self.vec_biomass_c_ag_min_reqd_per_area,
                0,
                np.inf,
            )

            return None


        ##  GET ABOVE-GROUND STOCK arr_orig_biomass_c_ag_starting
        
        # shortcuts
        vec_conv_prev = self.arr_orig_biomass_c_ag_converted_away[i - 1]
        vec_decomp_prev = self.arr_biomass_c_ag_lost_dom[i - 1]
        vec_decomp_prev_young = self.vec_young_biomass_c_loss_to_dom[i - 1]
        vec_removals_prev = self.arr_orig_biomass_c_removed_from_forests[i - 1]
        vec_seq = self.arr_orig_sf_adjusted[i]
        vec_stock_prev = self.arr_orig_biomass_c_ag_starting[i - 1]

        vec_stock = np.clip(
            vec_stock_prev
            - vec_conv_prev
            - (vec_decomp_prev - vec_decomp_prev_young) # remove young decomposition from stock loss
            - vec_removals_prev
            + vec_seq*vec_area_remaining_orig,
            0,
            np.inf,
        )

        # update array
        self.arr_orig_biomass_c_ag_starting[i] = vec_stock


        ##  UPDATE AVERAGE arr_orig_biomass_c_ag_average_per_area and arr_orig_biomass_c_ag_average_per_area_no_ds

        vec_avg = np.nan_to_num(
            vec_stock/vec_area_remaining_orig,
            nan = 0.0,
            posinf = 0.0,
        )

        vec_avg = np.clip(vec_avg, 0, np.inf, )

        self.arr_orig_biomass_c_ag_average_per_area[i] = vec_avg
        self.arr_orig_biomass_c_ag_average_per_area_no_ds[i] = np.clip(
            vec_avg - self.vec_biomass_c_ag_min_reqd_per_area,
            0,
            np.inf,
        )

        return None
    


    def _update_of_conversion_and_removals_allocations(self,
        i: int, 
    ) -> None:
        """Update C stock allocations for conversion and removals. Updates:

            * arr_biomass_c_removals_from_converted_land_allocation
            * arr_orig_biomass_c_ag_converted_away
            * arr_orig_biomass_c_ag_preserved_in_conversion
            * arr_orig_biomass_c_allocation_excluding_conversion
            * arr_total_biomass_c_ag_available_from_conversion
            * arr_total_biomass_c_ag_starting
            * arr_total_biomass_c_bg_starting
            * vec_biomass_c_removed_from_converted
        """

        ##  INITIALIZATION

        ind_fs = self.ind_frst_secondary

        # some shortcuts
        c_demanded = self.vec_total_removals_demanded_adjusted[i]
        frac_c_converted_avail = self.vec_frac_biomass_from_conversion_available_for_use[i]
        vec_area_conv = self.arr_area_conversion_away_mature_forest[i]
        vec_area_protected = self.arr_area_protected_original[i]
        vec_area_remaining = self.arr_area_remaining_from_orig_after_conversion_away[i]
        vec_c_avg_per_area = self.arr_orig_biomass_c_ag_average_per_area[i]
        vec_c_avg_per_area_no_ds = self.arr_orig_biomass_c_ag_average_per_area_no_ds[i]
        vec_c_avg_preserved = self.arr_biomass_c_average_ag_stock_in_conversion_targets[i]

        
        ##  UPDATES
        
        # 1. array of biomass converted away (total including removals): arr_orig_biomass_c_ag_converted_away
        vec_c_converted = vec_c_avg_per_area*vec_area_conv
        self.arr_orig_biomass_c_ag_converted_away[i] = vec_c_converted


        # 2. original biomass that must be preserved due to average target: arr_orig_biomass_c_ag_preserved_in_conversion
        vec_c_preserved = np.clip(
            vec_c_avg_preserved*vec_area_conv,
            0,
            vec_c_converted,
        )
        self.arr_orig_biomass_c_ag_preserved_in_conversion[i] = vec_c_preserved


        # 3. biomass in original forest conversion actually available for use to satistfy removals: arr_total_biomass_c_ag_available_from_conversion
        vec_c_converted_available = (vec_c_converted - vec_c_preserved)*frac_c_converted_avail
        vec_c_converted_available[ind_fs] += self.vec_young_biomass_c_ag_available_from_conversion[i]
        self.arr_total_biomass_c_ag_available_from_conversion[i] = vec_c_converted_available
        

        # 4. total removals from converted biomass
        c_converted_available = vec_c_converted_available.sum()
        self.vec_biomass_c_removed_from_converted[i] = min(
            c_converted_available,
            c_demanded,
        )


        # 5. allocation fractions for removed from original conversions: arr_biomass_c_removals_from_converted_land_allocation
        vec_c_converted_available_alloc = np.nan_to_num(
            vec_c_converted_available/c_converted_available,
            nan = 1/vec_c_converted_available.shape[0],
            posinf = 1/vec_c_converted_available.shape[0],
        )
        self.arr_biomass_c_removals_from_converted_land_allocation[i] = vec_c_converted_available_alloc


        # 6. C that is allocated to forest types but excluding conversions: arr_orig_biomass_c_allocation_excluding_conversion
        vec_allocate_biomass_for_removal = np.clip(
            vec_area_remaining - vec_area_protected, 
            0,
            np.inf,
        )
        vec_allocate_biomass_for_removal *= vec_c_avg_per_area_no_ds
        self.arr_orig_biomass_c_allocation_excluding_conversion[i] = vec_allocate_biomass_for_removal

        return None



    def _update_of_dynamic_sequestration(self,
        i: int,
    ) -> None:
        """Update dynamic sequestration in original forests and associated
            arrays. Updates:

            * arr_orig_biomass_c_ag_if_untouched
            * arr_orig_sf_adjusted
            * arr_orig_sf_adjustment_factor
        """
        
        ##  INITIALIZATION

        # get untouched biomass arr_orig_biomass_c_ag_if_untouched
        self.arr_orig_biomass_c_ag_if_untouched[i] = (
            self.arr_area_remaining_from_orig[i]
            *self.vec_biomass_c_ag_init_stst_storage
        )


        # update adjustment factor arr_orig_sf_adjustment_factors
        vec_adj = self._get_sf_adjustment_factor(
            i,
            self.arr_orig_biomass_c_ag_starting,
            self.arr_orig_biomass_c_ag_if_untouched,
        )

        self.arr_orig_sf_adjustment_factor[i] = vec_adj


        # update adjusted sequestration arr_orig_sf_adjusted
        self.arr_orig_sf_adjusted[i] = self.vec_sf_nominal_initial*vec_adj

        return None


    def _update_other_inputs(self,
        i: int,
        vec_biomass_c_average_ag_stock_in_conversion_targets: np.ndarray,
        vec_biomass_c_average_bg_stock_in_conversion_targets: np.ndarray,
        unsafe: bool = False,
    ) -> None:
        """Update other necessary arrays in support of _update(). Updates the 
            following arrays:

            * 

        """
        
        # verify shape?
        if not unsafe:
            self._verify_convert_array_input_to_array(
                vec_biomass_c_average_ag_stock_in_conversion_targets,
                self.n_cats,
                "vec_biomass_c_average_ag_stock_in_conversion_targets",
            )

            self._verify_convert_array_input_to_array(
                vec_biomass_c_average_bg_stock_in_conversion_targets,
                self.n_cats,
                "vec_biomass_c_average_bg_stock_in_conversion_targets",
            )


        self.arr_biomass_c_average_ag_stock_in_conversion_targets[i] = vec_biomass_c_average_ag_stock_in_conversion_targets
        self.arr_biomass_c_average_bg_stock_in_conversion_targets[i] = vec_biomass_c_average_bg_stock_in_conversion_targets

        return None
    


    def _update_yf_area(self,
        i: int,
    ) -> None:
        """Update the area of young biomass arrays. Updates:

            * arr_young_area_by_tp_planted
            * arr_young_area_by_tp_planted_cumvals
            * arr_young_area_by_tp_planted_drops

        """

        ind_fs = self.ind_frst_secondary


        ##  INITIALIZE NEW AREA PLANTED

        self.arr_young_area_by_tp_planted[i, i] = self.arr_area_conversion_into[i, ind_fs]

        # no more action needs to be taken if on the first iteration
        if i == 0:
            return None


        ##  UPDATE CUMULATIVE VALUES: arr_young_area_by_tp_planted_cumvals
        #
        #   needed for conversions out
        
        arr_cv = self.arr_young_area_by_tp_planted_cumvals
        arr_cv[i] = np.cumsum(self.arr_young_area_by_tp_planted[i - 1])
        self.arr_young_area_by_tp_planted_cumvals = arr_cv



        ##  UPDATE CONVERSIONS OUT: arr_young_area_by_tp_planted_drops

        arr = self.arr_young_area_by_tp_planted_drops
        area_conv_away = self.vec_area_conversion_away_young_forest[i]
        
        for j in range(i):

            # if the cumulative area to this point is less than the total 
            # converted away, that means ALL of the new forest planted in this
            # time period will be converted
            if arr_cv[i, j] < area_conv_away:
                arr[i, j] = self.arr_young_area_by_tp_planted[i - 1, j]
                continue
            
            # otherwise, only some portion of this area will be converted away
            # (or NONE, if the previous step has already been met)
            base = arr_cv[i, j - 1] if j > 1 else 0
            arr[i, j] = (
                area_conv_away - base
                if base < area_conv_away
                else 0 
            )

        self.arr_young_area_by_tp_planted_drops = arr



        ##  UPDATE AREA: arr_young_area_by_tp_planted
        
        # set as previous area less conversions out
        arr1 = self.arr_young_area_by_tp_planted
        arr2 = self.arr_young_area_by_tp_planted_drops

        arr1[i, 0:i] = arr1[i - 1, 0:i] - arr2[i, 0:i]

        self.arr_young_area_by_tp_planted = arr1

        return None    
        


    def _update_yf_biomass_conversions(self,
        i: int,
    ) -> None:
        """Update the area of young biomass arrays. Updates:

            * arr_young_biomass_c_ag_converted_by_tp_planted
            * arr_young_biomass_c_ag_preserved_in_conversion_by_tp_planted 
            * arr_young_biomass_c_bg_converted_by_tp_planted
            * vec_young_biomass_c_ag_converted
            * vec_young_biomass_c_ag_preserved_in_conversion
            * vec_young_biomass_c_bg_converted
        """

        ind_fs = self.ind_frst_secondary


        ##  UPDATE arr_young_biomass_c_ag_converted_by_tp_planted

        if i > 0:
            new_row = np.nan_to_num(
                self.arr_young_biomass_c_ag_stock[i - 1]
                *(
                    self.arr_young_area_by_tp_planted_drops[i]
                    /self.arr_young_area_by_tp_planted[i - 1]
                ),
                nan = 0.0,
                posinf = 0.0,
            )

            self.arr_young_biomass_c_ag_converted_by_tp_planted[i] = new_row
            self.vec_young_biomass_c_ag_converted[i] = new_row.sum()

        
        ##  UPDATE arr_young_biomass_c_ag_preserved_in_conversion_by_tp_planted
        #          as welll as amount available for use, vec_young_biomass_c_ag_available_from_conversion

        vec_min = self.arr_young_biomass_c_ag_converted_by_tp_planted[i]
        vec_conv = self.arr_young_area_by_tp_planted_drops[i]
        avg_c_target_luc = self.arr_biomass_c_average_ag_stock_in_conversion_targets[i, ind_fs]

        vec_preserved = np.clip(
            vec_conv*avg_c_target_luc,
            0,
            vec_min
        )

        # needed for available + preserved vectors
        c_converted_total = self.vec_young_biomass_c_ag_converted[i]
        c_preserved_total = vec_preserved.sum()

        self.arr_young_biomass_c_ag_preserved_in_conversion_by_tp_planted[i] = vec_preserved
        self.vec_young_biomass_c_ag_preserved_in_conversion[i] = c_preserved_total
        self.vec_young_biomass_c_ag_available_from_conversion[i] = c_converted_total - c_preserved_total


        ##  UPDATE arr_young_biomass_c_bg_converted_by_tp_planted

        self.arr_young_biomass_c_bg_converted_by_tp_planted[i] = (
            self.arr_young_biomass_c_ag_converted_by_tp_planted[i]
            * self.vec_biomass_c_bg_to_ag_ratio[ind_fs]
        )

        self.vec_young_biomass_c_bg_converted[i] = self.arr_young_biomass_c_bg_converted_by_tp_planted[i].sum()


        return None
    


    def _update_yf_biomass_loss_from_decomposition(self,
        i: int,
    ) -> None:
        """Update the counterfactual "untouched" c stock array. Updates:

            * arr_young_biomass_c_loss_to_dom
        """

        # nothing to do at first time step
        if i == 0:
            return None

        # shortcutss
        rate_decomp = self.vec_frac_biomass_ag_to_dom
        vec_conv = self.arr_young_biomass_c_ag_converted_by_tp_planted[i]
        vec_removals_cur = self.arr_young_biomass_c_stock_removal_allocation[i]
        vec_stock_prev = self.arr_young_biomass_c_ag_stock[i - 1]
        
        # calculation and assignment
        vec_loss = (vec_stock_prev - vec_removals_cur - vec_conv)*rate_decomp

        self.arr_young_biomass_c_loss_to_dom[i] = vec_loss
        self.vec_young_biomass_c_loss_to_dom[i] = vec_loss.sum()

        return None



    def _update_yf_biomass_removals_allocations(self,
        i: int,
    ) -> None:
        """Update the allocations of removals from young forests (which plots).
            Updates:

            * arr_young_biomass_c_stock_removal_allocation
            * arr_young_biomass_c_stock_removal_allocation_aux
        """
        
        # no action is taken if withdrawals aren't available
        if i <= self.n_tps_no_withdrawals_new_growth:
            return None
        

        ##  UPDATE ALLOCATIONS

        # first, use arr_young_biomass_c_stock_removal_allocation_aux for cumulative biomass
        vec_mask_cur = self.arr_young_biomass_c_available_for_removals_mask[i]
        vec_aux = np.cumsum(vec_mask_cur, )
        self.arr_young_biomass_c_stock_removal_allocation_aux[i] = vec_aux
        
        
        # shortcuts
        arr_alloc = self.arr_young_biomass_c_stock_removal_allocation
        c_removals_demanded_from_young = (
            self.vec_biomass_c_removed_from_young_post_orig[i]
            + self.vec_biomass_c_removed_from_young_pre_orig[i]
        )
        
        # iterate to add 
        for j in range(i):
            
            # if the cumulative area to this point is less than the total 
            # demanded, that means ALL of the available removals will have to be
            # sent for satisfaction
            if vec_aux[j] < c_removals_demanded_from_young:
                arr_alloc[i, j] = vec_mask_cur[j]
                continue
            
            # otherwise, only some portion of availble removals will actually
            # be removed--or NONE, if the previous step has already been met
            base = vec_aux[j - 1] if j > 0 else 0
            arr_alloc[i, j] = max(c_removals_demanded_from_young - base, 0)

        # reassign 
        self.arr_young_biomass_c_stock_removal_allocation = arr_alloc

        return None



    def _update_yf_biomass_removals_availability(self,
        i: int,
    ) -> None:
        """Update availability of young forest biomass stock, needed for 
            estimating removals.

            * arr_young_biomass_c_available_for_removals_mask
            * vec_young_biomass_c_available_for_removals_total
        """
        
        # no action is taken if withdrawals aren't available
        if i <= self.n_tps_no_withdrawals_new_growth:
            return None

        ##  UPDATE arr_young_biomass_c_available_for_removals_mask
        #      and vec_young_biomass_c_available_for_removals_total
        arr_mask = self.arr_young_biomass_c_available_for_removals_mask

        # calculation for each time period for which biomass are available
        ind_fs = self.ind_frst_secondary
        inds_col = list(
            range(
                0,
                i - self.n_tps_no_withdrawals_new_growth,
            )
        )
    
        # shortcuts
        biomass_ag_min_per_area = self.vec_biomass_c_ag_min_reqd_per_area[ind_fs]
        vec_areas_planted = self.arr_young_area_by_tp_planted[i - 1, inds_col]
        vec_biomass_converted = self.arr_young_biomass_c_ag_converted_by_tp_planted[i, inds_col]
        vec_biomass_stock_prev = self.arr_young_biomass_c_ag_stock[i - 1, inds_col]

        # update mask
        mask_new = vec_biomass_stock_prev - vec_areas_planted*biomass_ag_min_per_area
        mask_new -= vec_biomass_converted
        arr_mask[i, inds_col] = np.clip(mask_new, 0, np.inf)


        ##  SET PROPERTIES

        self.arr_young_biomass_c_available_for_removals_mask = arr_mask
        self.vec_young_biomass_c_available_for_removals_total[i] = arr_mask[i].sum()


        return None
    


    def _update_yf_c_stock(self,
        i: int, 
    ) -> None:
        """Update C stock for above- and below-ground biomass. Updates:

            * arr_young_biomass_c_ag_stock
            * arr_young_biomass_c_bg_stock
            * vec_young_biomass_c_ag_starting
        """
        # there's no stock in first time period
        if i == 0:
            return None
        
        # secondary forest index
        ind_fs = self.ind_frst_secondary


        ##  UPDATE ABOVE-GROUND: arr_young_biomass_c_ag_stock

        vec_area = self.arr_young_area_by_tp_planted[i]
        vec_conv = self.arr_young_biomass_c_ag_converted_by_tp_planted[i]
        vec_decomp = self.arr_young_biomass_c_loss_to_dom[i]
        vec_removals = self.arr_young_biomass_c_stock_removal_allocation[i]
        vec_sf_adj = self.arr_young_sf_adjusted_by_tp_planted[i]
        vec_stock_prev = self.arr_young_biomass_c_ag_stock[i - 1]
        
        # current stock is previous stock removals and decomposition + and plus new sequestration
        # note that new sequestration 
        vec_stock_ag = (
            vec_stock_prev 
            - vec_conv
            - vec_decomp
            - vec_removals
            + vec_area*vec_sf_adj
        )

        self.arr_young_biomass_c_ag_stock[i] = vec_stock_ag
        self.vec_young_biomass_c_ag_starting[i] = vec_stock_ag.sum()


        ##  UPDATE BELOW-GROUND: arr_young_biomass_c_bg_stock

        vec_stock_bg = vec_stock_ag*self.vec_biomass_c_bg_to_ag_ratio[ind_fs]
        
        self.arr_young_biomass_c_bg_stock[i] = vec_stock_bg

        return None



    def _update_yf_c_stock_untouched(self,
        i: int,
    ) -> None:
        """Update the counterfactual "untouched" c stock array. Updates:

            * arr_young_biomass_c_ag_stock_if_untouched
        """

        arr_area = self.arr_young_area_by_tp_planted
        vec_sf = self.arr_young_sf_curve[i]

        # case for init
        if i == 0:
            self.arr_young_biomass_c_ag_stock_if_untouched[i, i] = vec_sf[i]*arr_area[i, i]
            return None
        
        
        # add as previous stock*(1 - decomp rate ) plus sequestration
        # frac_decomp = self.vec_frac_biomass_ag_to_dom[i - 1]
        vec_ratio_areas = np.nan_to_num(
            arr_area[i]/arr_area[i - 1],
            nan = 0.0,
            posinf = 0.0,
        )

        self.arr_young_biomass_c_ag_stock_if_untouched[i] = (
            self.arr_young_biomass_c_ag_stock_if_untouched[i - 1] 
            * (1 - self.vec_frac_biomass_ag_to_dom) 
            * vec_ratio_areas
            + arr_area[i] * self.arr_young_sf_base_by_tp_planted[i]
        )
        
        return None
    


    def _update_yf_dynamic_sequestration(self,
        i: int,
    ) -> None:
        """Update dynamic sequestration in young biomass arrays. Updates:

            * arr_young_sf_adjusted_by_tp_planted
            * arr_young_sf_adjustment_factor
        """
        
        ##  INITIALIZATION

        # no action taken at time 0;
        if i == 0:
            self.arr_young_sf_adjustment_factor[i] = 1
            self.arr_young_sf_adjusted_by_tp_planted[i] = self.arr_young_biomass_c_ag_stock_if_untouched[i]
            return None
        

        ##  START WITH THE ADJUSTMENT FACTOR arr_young_sf_adjustment_factor

        # shortcuts
        vec_adj = self._get_sf_adjustment_factor(
            i,
            self.arr_young_biomass_c_ag_stock,
            self.arr_young_biomass_c_ag_stock_if_untouched,
            ind_forest = self.ind_frst_secondary,
        )

        self.arr_young_sf_adjustment_factor[i] = vec_adj


        ##  NEXT, UPDATE ACTUAL ADJUSTED SEQUESTRATION FACTOR arr_young_sf_adjusted_by_tp_planted

        vec_sf = self.arr_young_sf_base_by_tp_planted[i].copy()
        vec_sf[0:i] *= vec_adj[0:i]

        self.arr_young_sf_adjusted_by_tp_planted[i] = vec_sf


        return None

    

    def _validate_update_types(self,
        i: int,
        area_new_forest: float,
        biomass_c_removals_adjustment: Union[float, None],
        fraction_removals_satisfiable_from_dw: float,
        vec_area_converted_away: Union[list, np.ndarray],
        vec_area_protected: Union[list, np.ndarray],
        vec_biomass_c_average_ag_stock_in_conversion_targets: Union[list, np.ndarray],
    ) -> None:
        """Check input types for self._update(). Returns vectors as np array in 
            the following form:

            (
                vec_area_converted_away,
                vec_area_protected,
                vec_biomass_c_average_ag_stock_in_conversion_targets,
            )

        Function Arguments
        ------------------
        i : int
            Time period to update (row index)
        area_new_forest : float
            Area of new (planted or regenerated) forest entering the young 
            secondary pipeline
        biomass_c_removals_adjustment : Union[float, None]
            Optional modification to base demand performed at beginning of time
            step i
        fraction_removals_satisfiable_from_dw : float
            Fraction of demands satisfiable from deadwood. If number is not
            entered, returns 1.0.
        vec_area_converted_away : Union[list, np.ndarray]
            Ordered vector of total land use area converted away from tracked 
            land use types
        vec_area_protected : Union[list, np.ndarray]
            Ordered vector of of protected land use area
        vec_biomass_c_average_ag_stock_in_conversion_targets : Union[list, np.ndarray]
            Ordered vector of per unit area average carbon stock in target 
            land use classes--i.e., classes to which each forest type is
            transitioning into in time period i. This is used to restrict
            available removals from conversion and preserve logical consistency.
        """

        # check indexer
        if not sf.isnumber(i, integer = True, ):
            tp = type(i)
            raise TypeError(f"invalid type found for index 'i': {tp}. Must be an integer.")
        
        # check area
        if not sf.isnumber(area_new_forest, ):
            tp = type(area_new_forest)
            raise TypeError(f"invalid type found for area_new_forest: {tp}. Must be a number.")

        # check biomass removals demand addition
        biomass_c_removals_adjustment = (
            0.0 
            if not sf.isnumber(biomass_c_removals_adjustment, ) 
            else biomass_c_removals_adjustment
        )

        # check specification
        fraction_removals_satisfiable_from_dw = (
            1.0
            if not sf.isnumber(fraction_removals_satisfiable_from_dw, ) 
            else max(min(fraction_removals_satisfiable_from_dw, 1.0, ), 0.0, )
        )

        # verify conversion vector and convert to numpy array if checks are passed
        sf.check_type(
            vec_area_converted_away,
            Union[list, np.ndarray],
            "vec_area_converted_away"
        )
        vec_area_converted_away = np.array(vec_area_converted_away, )

        # verify the area protected vector and convert to numpy array if checks are passed
        sf.check_type(
            vec_area_protected,
            Union[list, np.ndarray],
            "vec_area_protected"
        )
        vec_area_protected = np.array(vec_area_protected, )

        # verify conversion target average ag stock vector and convert to numpy array if checks are passed
        sf.check_type(
            vec_biomass_c_average_ag_stock_in_conversion_targets,
            Union[list, np.ndarray],
            "vec_biomass_c_average_ag_stock_in_conversion_targets"
        )
        vec_biomass_c_average_ag_stock_in_conversion_targets = np.array(vec_biomass_c_average_ag_stock_in_conversion_targets, )


        # setup return
        out = (
            biomass_c_removals_adjustment,
            fraction_removals_satisfiable_from_dw,
            vec_area_converted_away,
            vec_area_protected,
            vec_biomass_c_average_ag_stock_in_conversion_targets,
        )

        return out




def calculate_cumulative_mass(
    vec_sf: np.ndarray,
    frac_decomp: float,
) -> np.ndarray:
    """Calculate the cumulative mass from a sequestration vector
        (function of time) and a stationary decomposition fraction
    """
    n = vec_sf.shape[0]
    vec_cumulative = np.zeros(n, )

    for i in range(n - 1):
        vec_cumulative[i + 1] = vec_cumulative[i]*(1 - frac_decomp) + vec_sf[i + 1]

    return vec_cumulative



def estimate_decomposition_fraction(
    vec_sf: np.ndarray,
    method: str = "SLSQP",
    return_frac: bool = False,
    **kwargs,
) -> Union[float, sco._optimize.OptimizeResult]:
    """Using a sequestration curve (fit) and a target mass, estiamte
        the decomposition fraction. The fraction f will satisfy the following
        condition in equilibrium for biomass stock x_i and sequestration rate
        s_i at time i:

        x_{i + 1} = x_{i}f + s_i

        Additionally the fraction must be set to that the cumulative mass is
        monotonically increasing.
    """

    out = sco.minimize(
        get_fraction_error,
        0.0,   # starting from 0 should guarantee convergence 
        args = (vec_sf, ),
        method = method,
        **kwargs,
    )
    # 
    
    if return_frac:
        out = out.x[0]

    return out



def get_fraction_error(
    frac_decomp: np.ndarray,
    vec_sf: np.ndarray,
) -> float:
    """Get the long term equilibrium error associated with a fraction 
        frac_decomp. Note that sco.minimize now passes x0 as a numpy array, so
        frac_decomp is a vector of length 1.
    """

    frac_in = frac_decomp[0] if sf.islistlike(frac_decomp) else frac_decomp
    vec_cm = calculate_cumulative_mass(vec_sf, frac_in, )
    out = summarize_cumulative_change(vec_cm, )

    return out



def is_biomass_carbon_ledger(
    obj: Any,
) -> bool:
    """
    check if obj is a SISEPUEDE CircularEconomy model
    """
    out = hasattr(obj, "is_biomass_carbon_ledger")
    uuid = getattr(obj, "_uuid", None)
    
    out &= (
        uuid == _MODULE_UUID
        if uuid is not None
        else False
    )

    return out



def summarize_cumulative_change(
    vec_cumulative: np.ndarray,
    tol: float = 10**(-6),
) -> Union[int, float]:
    """Check if the cumulative mass has entered a practical steady state 
        AND if the function is monotonically increasing.

        Returns a tuple of the form

        (
            flag_monotonic_increase,
            max_err_after_first_instance,
        )
        
        where:
            flag_monotonic_increase
                gives a 1 if the mass is monotonically increasing and 0
                otherwise, and
            max_err_after_first_instance
                gives the maximum error observed after the error falls 
                below tol. If it never falls below tol, the minimum error
                is returned instead.
    """

    # fails if cumulative mass 
    if vec_cumulative[1:].min() <= 0:
        return tol*1000

    # check monotonicity
    dev_dt = vec_cumulative[1:] - vec_cumulative[0:-1]
    flag_monotonic_increase = (dev_dt.min() >= 0)
    monotonic_factor = (
        1
        if flag_monotonic_increase
        else 1/tol
    )

    # reaching zero is a problem
    vec_err = np.abs(
        1 - vec_cumulative[0:-1]/vec_cumulative[1:]
    )

    # 
    w = np.where(vec_err <= tol)[0]
    out = (
        vec_err.min()
        if len(w) == 0
        else vec_err[w].min()
    )
    out += (
        tol/10
        if not flag_monotonic_increase
        else 0
    )
    out *= monotonic_factor

    return out




