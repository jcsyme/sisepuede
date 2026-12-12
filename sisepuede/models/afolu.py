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

import itertools
import logging
import numpy as np
import pandas as pd
import time
from matplotlib.pyplot import subplots
from typing import *


from sisepuede.core.attribute_table import AttributeTable
from sisepuede.core.model_attributes import *
from sisepuede.core.model_variable import is_model_variable
#from sisepuede.models.energy_consumption import EnergyConsumption
from sisepuede.models.socioeconomic import Socioeconomic
from sisepuede.utilities._plotting import is_valid_figtuple
import sisepuede.models.biomass_carbon_ledger as bcl
import sisepuede.models.energy_consumption as mec
import sisepuede.models.ippu as mip
import sisepuede.utilities._classes as suc
import sisepuede.utilities._npp_curves as npp
import sisepuede.utilities._optimization as suo
import sisepuede.utilities._toolbox as sf

import sisepuede.models._arrays as coll_arrays


##########################
#    GLOBAL VARIABLES    #
##########################

# some defaults
_DEFAULT_DECIMALS_ROUND_Q = 12
_DEFAULT_LDE_SOLVER = "highs"
_DEFAULT_FORCE_LURF_FOR_SETTLEMENTS = False
_DEFAULT_PROHIBIT_FOREST_TRANSITIONS = True
_DEFAULT_REMOVALS_LOGISTIC_WINDOW = (-3, 3)

# some dummy fields--used for ordering sequestration numbers 
_FIELD_NPP_ORD_1 = "young"
_FIELD_NPP_ORD_2 = "secondary"
_FIELD_NPP_ORD_3 = "primary"

# module uuid
_MODULE_UUID = "53E0A234-5674-47C8-B950-5A419EEAAF00"  

# integration information
_NPP_INTEGRATION_WINDOWS = [20, 180, 300]#[20, 480, 1000]

# prefixes--can't import from other modules
_PREFIX_ATTRIBUTE_ENTC_ELEC_GEN = "electricity_generation"

# error classes
class InfeasibleError(Exception):
    pass


class InvalidBufferThreshold(Exception):
    pass


class IterationLimitError(Exception):
    pass



######################################################
#    ARRAY CLASSES TO ORGANIZE CALCULATION ARRAYS    #
######################################################
    


    
##########################
###                    ###
###     AFOLU MODEL    ###
###                    ###
##########################


class AFOLU:
    """Use AFOLU to calculate emissions from Agriculture, Forestry, and Land Use 
        in SISEPUEDE. Includes emissions from the following subsectors:

        * Agriculture (AGRC)
        * Forestry (FRST)
        * Land Use (LNDU)
        * Livestock (LVST)
        * Livestock Manure Management (LSMM)
        * Soil Management (SOIL)

    For additional information, see the SISEPUEDE readthedocs at:

        https://sisepuede.readthedocs.io/en/latest/afolu.html


    Intialization Arguments
    -----------------------
    model_attributes : ModelAttributes
        ModelAttributes object used in SISEPUEDE to manage variables and 
        categories

    Optional Arguments
    ------------------
    force_lurf_for_settlements : bool
        Force the Land Use Reallocation Factor to apply to settlements? May be
        useful to set to False if evaluating urban areas that represent a large
        fraction of a region, or if wanting to evaluate fixed land use
        projections.

        * True:     Settlements will be subject to land use reallocation; i.e.,
                    if ß is the land use reallocation factor, X is the exogenous
                    area of settlements, and D is the area demanded for urban
                    built up areas (given urban population and density change
                    scalar), then the target area will be 

                        T_settlements = X*(1 - ß) + D*ß
        * False:    Settlements are always adjusted so that T_settlements = D.

    logger : Union[logging.Logger, None]
        optional logger object to use for event logging
    min_diag_qadj : float
        Optional specification of minimum diagonal constraint to adhere to when
        adjusting transition matrices. If None, defaults to config (IN 
        PROCESSS). Note that this threshold will not modify unadjusted diagonal
        transitions that begin below this constraint.
    n_tps_no_withdrawals_new_growth : int
        In Biomass Carbon Ledger, number of time periods where withdrawals from
        new forests are prevented to allow for new growth.
    npp_curve : Union[str, npp.NPPCurve, None] 
        Optional specification of an NPP curve to use for dynamic forest 
        sequestration. In dynamic forest sequestration, forest sequestration 
        factors are used to fit NPP (net primary productivity) curves, which 
        vary over time. In general, young secondary forests sequester much more 
        than older secondary forests, with much of the annual growth 
        concentrated in the first 5-50 years. 

        Valid options are:
            * "gamma":  Use the gamma function (Tang et al. 2014), which takes
                        the form

                        `gamma(t; k0, k1, k2,) = k0*(t^k1)*exp(k2*t)`

                        for shape parameters k0, k1, and k2.

            * "sem":    Use the SEM function   (Chen et al. 2003), which takes
                        the form

                        `sem(t; a, b, c, d) = a*[(b*((t/c)^d) - 1)/exp(t/c) + 1]`

        See Li et al. (https://bg.copernicus.org/articles/21/625/2024/) for a 
            comparison of different sequestration curves. In general, the SEM 
            and Gamma curves show the best performance. 

        
    npp_include_primary_forest : bool
        * True:     Include primary forest sequestration factor in integration 
                    target for Net Primary Productivity (NPP) curve.
        * False:    Uses secondary forest (non-young) sequestration factor as 
                    long term integration target. Only applies if `npp_curve` is 
                    specified as a valid curve.
    npp_integration_windows : arraylike
        Used for NPP curve fitting--to fit, integration is performed (or 
        estimated) in the windows specified here, and the average value by time
        period is compared to average annual sequestration factors that are 
        read from data. Only applies if `npp_curve` is specified as a valid 
        curve.
    prohibit_forest_transitions : Union[bool, None]
        Prohibit transitions between forests? If so, disallows:
        - Mangroves to Secondary
        - Mangroves to Primary
        - Primary to Mangroves
        - Primary to Secondary
        - Secondary to Mangroves
        - Secondary to Primary
        These transitions are generally reasonable to avoid. If False, allows
        specification of transitions between those forest classes to hold.
    removals_logistic_window : Union[Tuple[int], None]
        Logistic window to use for BCL removal adjustments in buffer zone. 
        Defaults to (-3, 3). Wider windows (e.g., (6, 6)) lead to steeper 
        declines in satisfiability in the buffer zone, while narrower ones are
        more gradual. Windows do not have to be symmetric, but the first value
        must be less than 0 and the second must be greater than zero.
    """

    def __init__(self,
        attributes: ModelAttributes,
        force_lurf_for_settlements: bool = _DEFAULT_FORCE_LURF_FOR_SETTLEMENTS,
        logger: Union[logging.Logger, None] = None,
        min_diag_qadj: float = 0.98,
        n_tps_no_withdrawals_new_growth: int = 20,
        npp_curve: Union[str, npp.NPPCurve, None] = "sem",
        npp_include_primary_forest: bool = True,
        npp_integration_windows: Union[list, tuple, np.ndarray] = _NPP_INTEGRATION_WINDOWS,
        prohibit_forest_transitions: bool = _DEFAULT_PROHIBIT_FOREST_TRANSITIONS,
        removals_logistic_window: Union[Tuple[int], None] = _DEFAULT_REMOVALS_LOGISTIC_WINDOW,
        **kwargs,
    ) -> None:

        self.logger = logger
        self.model_attributes = attributes

        self._initialize_subsector_names()
        self._initialize_input_output_components()
        self._initialize_other_properties(
            force_lurf_for_settlements = force_lurf_for_settlements,
            prohibit_forest_transitions = prohibit_forest_transitions,
            removals_logistic_window = removals_logistic_window,
        )

        self._initialize_attribute_tables()


        ##  SET MODEL FIELDS

        self._initialize_subsector_vars_agrc()
        self._initialize_subsector_vars_frst()
        self._initialize_subsector_vars_lndu()
        self._initialize_subsector_vars_lsmm()
        self._initialize_subsector_vars_lvst()
        self._initialize_subsector_vars_soil()

        self._initialize_models(
            min_diag_qadj = min_diag_qadj,
        )

        # NPP and ledger
        self._initialize_ledger_properties(
            n_tps_no_withdrawals_new_growth = n_tps_no_withdrawals_new_growth,
            npp_curve = npp_curve,
            npp_include_primary_forest = npp_include_primary_forest,
            npp_integration_windows = npp_integration_windows,
        )

        self._initialize_integrated_variables()
        self._initialize_array_classes(None, )

        # other init
        self._initialize_uuid()

        return None
    


    def __call__(self,
        *args,
        **kwargs
    ) -> pd.DataFrame:

        return self.project(*args, **kwargs)





    ##############################################
    #    SUPPORT AND INITIALIZATION FUNCTIONS    #
    ##############################################

    def _log(self,
        msg: str,
        type_log: str = "log",
        **kwargs
    ) -> None:
        """
        Clean implementation of sf._optional_log in-line using default logger. See
            ?sf._optional_log for more information.

        Function Arguments
        ------------------
        - msg: message to log

        Keyword Arguments
        -----------------
        - type_log: type of log to use
        - **kwargs: passed as logging.Logger.METHOD(msg, **kwargs)
        """
        sf._optional_log(self.logger, msg, type_log = type_log, **kwargs)

        return None



    def _assign_cats_lndu(self
    ) -> None:
        """
        Assign shortcut properties for land use categories, including crosswalks
            mapping forests to their land use category
        """

        attr_lndu = self.attr_lndu
        pycat_frst = self.model_attributes.get_subsector_attribute(
            self.subsec_name_frst, 
            "pycategory_primary_element"
        )
        

        ##  SET LAND USE CATEGORY SHORTCUTS: CATEGORIES AND INDICES

        # non-forest
        dict_attr_field_prepend_to_attr_shortcut = {
            "crops": "crop",
            "flooded_lands": "flod",
            "grasslands": "grss",
            "other": "othr",
            "pastures": "pstr",
            "settlements": "stlm",
            "shrublands": "shrb",
            "wetlands": "wetl"
        }

        for k, v in dict_attr_field_prepend_to_attr_shortcut.items():
            cat = self.model_attributes.filter_keys_by_attribute(
                self.subsec_name_lndu, 
                {f"{k}_category": 1}
            )[0]

            ind = attr_lndu.get_key_value_index(cat)
            
            # set the category and index
            setattr(self, f"cat_lndu_{v}", cat)
            setattr(self, f"ind_lndu_{v}", ind)


        # forest
        dict_attr_field_prepend_to_attr_shortcut_frst = {
            self.cat_frst_mang: "fstm",
            self.cat_frst_prim: "fstp",
            self.cat_frst_scnd: "fsts",
        }

        for k, v in dict_attr_field_prepend_to_attr_shortcut_frst.items():
            cat = self.model_attributes.filter_keys_by_attribute(
                self.subsec_name_lndu,
                {pycat_frst: f"``{k}``"}
            )[0]

            ind = attr_lndu.get_key_value_index(cat)

            # set the category and index
            setattr(self, f"cat_lndu_{v}", cat)
            setattr(self, f"ind_lndu_{v}", ind)


        # list of categories to use to "max out" transition probabilities when scaling land use prevelance
        self.cats_lndu_max_out_transition_probs = self.model_attributes.filter_keys_by_attribute(
            self.model_attributes.subsec_name_lndu,
            {
                "reallocation_transition_probability_exhaustion_category": 1
            }
        )

        # land use classes that are assumed stable under reallocation
        self.cats_lndu_stable_under_reallocation = self.model_attributes.filter_keys_by_attribute(
            self.model_attributes.subsec_name_lndu,
            {
                "reallocation_stable_prevalence_category": 1
            }
        )

        return None



    def _assign_lndu_frst_dicts(self,
    ) -> None:
        """
        Generate dictionaries mapping land use categories to forest categories.
            Sets the following properties:

            * self.dict_cats_lndu_to_cats_frst
            * self.dict_cats_frst_to_cats_lndu
        """
        pycat_frst = self.model_attributes.get_subsector_attribute(
            self.model_attributes.subsec_name_frst,
            "pycategory_primary_element"
        )

        dict_lndu_to_frst = self.model_attributes.get_ordered_category_attribute(
            self.model_attributes.subsec_name_lndu,
            pycat_frst,
            clean_attribute_schema_q = True,
            return_type = dict,
            skip_none_q = True,
        )
        dict_frst_to_lndu = sf.reverse_dict(dict_lndu_to_frst)
        

        ##  SET PROPERTIES
        
        self.dict_cats_frst_to_cats_lndu = dict_frst_to_lndu
        self.dict_cats_lndu_to_cats_frst = dict_lndu_to_frst

        return None



    def check_df_fields(self, 
        df_afolu_trajectories: pd.DataFrame, 
        check_fields: Union[List[str], None] = None
    ) -> None:
        check_fields = self.required_variables if (check_fields is None) else check_fields
        # check for required variables
        if not set(check_fields).issubset(df_afolu_trajectories.columns):
            set_missing = list(set(check_fields) - set(df_afolu_trajectories.columns))
            set_missing = sf.format_print_list(set_missing)
            raise KeyError(f"AFOLU projection cannot proceed: The fields {set_missing} are missing.")

        return None



    def _initialize_array_classes(self,
        df_afolu_trajectories: Union[pd.DataFrame, None],
    ) -> None:
        """Initialize array classes that are stored 
        """

        ##  SET PROPERTIES

        self.arrays_agrc = coll_arrays.ArraysAGRC(
            df_afolu_trajectories, 
            self.model_attributes, 
        )
        
        self.arrays_frst = coll_arrays.ArraysFRST(
            df_afolu_trajectories, 
            self.model_attributes, 
        )
        
        self.arrays_lndu = coll_arrays.ArraysLNDU(
            df_afolu_trajectories, 
            self.model_attributes, 
        )

        self.arrays_lvst = coll_arrays.ArraysLVST(
            df_afolu_trajectories, 
            self.model_attributes, 
        )

        self.arrays_soil = coll_arrays.ArraysSOIL(
            df_afolu_trajectories, 
            self.model_attributes, 
        )

        return None
    


    def _initialize_arrays_from_df(self,
        df_afolu_trajectories: Union[pd.DataFrame, None],
    ) -> None:
        """Initialize arrays contained in array classes
        """

        # call initialization functions
        self.arrays_agrc._initialize_arrays(df_afolu_trajectories, )
        self.arrays_frst._initialize_arrays(df_afolu_trajectories, )
        self.arrays_lndu._initialize_arrays(df_afolu_trajectories, )
        self.arrays_lvst._initialize_arrays(df_afolu_trajectories, )

        return None
    


    def _initialize_attribute_tables(self,
    ) -> None:
        """Initialize some commonly used attribute tables
        """

        # get relevant attribute tables
        attr_agrc = self.model_attributes.get_attribute_table(self.subsec_name_agrc, )
        attr_enfu = self.model_attributes.get_attribute_table(self.subsec_name_enfu, )
        attr_entc = self.model_attributes.get_attribute_table(self.subsec_name_entc, )
        attr_frst = self.model_attributes.get_attribute_table(self.subsec_name_frst, )
        attr_gnrl = self.model_attributes.get_attribute_table(self.subsec_name_gnrl, )
        attr_ippu = self.model_attributes.get_attribute_table(self.subsec_name_ippu, )
        attr_lndu = self.model_attributes.get_attribute_table(self.subsec_name_lndu, )
        attr_lsmm = self.model_attributes.get_attribute_table(self.subsec_name_lsmm, )
        attr_lvst = self.model_attributes.get_attribute_table(self.subsec_name_lvst, )
        attr_soil = self.model_attributes.get_attribute_table(self.subsec_name_soil, )
        
        # relevant pycats
        pycat_lndu = self.model_attributes.get_subsector_attribute(
            self.subsec_name_lndu, 
            "pycategory_primary_element"
        )
        pycat_lsmm = self.model_attributes.get_subsector_attribute(
            self.subsec_name_lsmm, 
            "pycategory_primary_element"
        )
        pycat_soil = self.model_attributes.get_subsector_attribute(
            self.subsec_name_soil, 
            "pycategory_primary_element"
        )

        
        ##  SET PROPERTIES

        self.attr_agrc = attr_agrc
        self.attr_enfu = attr_enfu
        self.attr_entc = attr_entc
        self.attr_frst = attr_frst
        self.attr_gnrl = attr_gnrl
        self.attr_ippu = attr_ippu
        self.attr_lndu = attr_lndu
        self.attr_lsmm = attr_lsmm
        self.attr_lvst = attr_lvst
        self.attr_soil = attr_soil
        self.pycat_lndu = pycat_lndu
        self.pycat_lsmm = pycat_lsmm
        self.pycat_soil = pycat_soil

        return None

        



    def _initialize_input_output_components(self,
    ) -> None:
        """Set a range of input components, including required dimensions, 
            subsectors, input and output fields, and integration variables.
            Sets the following properties:

            * self.output_variables
            * self.required_dimensions
            * self.required_subsectors
            * self.required_base_subsectors
            * self.required_variables
            
        """
        # initialzie dynamic variables
        
        # required dimensions of analysis
        required_doa = [self.model_attributes.dim_time_period]

        # required subsectors
        subsectors = self.model_attributes.get_sector_subsectors("AFOLU")
        subsectors_base = subsectors.copy()
        subsectors += [self.subsec_name_econ, self.subsec_name_gnrl]
        
        # input/output
        required_vars, output_vars = self.model_attributes.get_input_output_fields(subsectors)
        required_vars += required_doa

        # set output properties
        self.required_dimensions = required_doa
        self.required_subsectors = subsectors
        self.required_base_subsectors = subsectors_base
        self.required_variables = required_vars
        self.output_variables = output_vars

        return None



    def _initialize_integrated_variables(self
    ) -> None:
        """Initialize variables required for integration. Sets the following 
            properties:

            * self.dict_integration_variables_by_subsector
            * self.integration_variables
        """

        # set variables from ENTC
        self.model_attributes.assign_subsector_variable_names_from_varcodes(
            self,
            self.model_attributes.subsec_name_entc,
            stop_on_error = True, 
        )


        ##  SET INTEGRATION VARS

        dict_vars_required_for_integration = {
            # enfu variables that are required
            self.subsec_name_enfu: [
                self.model_enercons.modvar_enfu_energy_density_gravimetric
            ],

            # entc variables required for estimating biomass demand from ENTC
            # and passing biomass availability back
            # --includes requirements for charcoal production from input_activity_ratio
            self.subsec_name_entc: [
                self.modvar_entc_efficiency_factor_technology,
                self.modvar_entc_fuel_constraint_crop_residues,
                self.modvar_entc_fuel_constraint_fuelwood,
                self.modvar_entc_fuelprod_input_activity_ratio_biomass,
                self.modvar_entc_nemomod_min_share_production,
                self.modvar_entc_nemomod_residual_capacity
            ],

            # ippu variables required for estimating HWP
            self.subsec_name_ippu: [
                self.model_ippu.modvar_ippu_average_lifespan_housing,
                self.model_ippu.modvar_ippu_change_net_imports,
                self.model_ippu.modvar_ippu_demand_for_harvested_wood,
                self.model_ippu.modvar_ippu_elast_ind_prod_to_gdp,
                self.model_ippu.modvar_ippu_max_recycled_material_ratio,
                self.model_ippu.model_socioeconomic.modvar_gnrl_num_hh,
                self.model_ippu.modvar_ippu_prod_qty_init,
                self.model_ippu.modvar_ippu_qty_recycled_used_in_production,
                self.model_ippu.modvar_ippu_qty_total_production,
                self.model_ippu.modvar_ippu_ratio_of_production_to_harvested_wood,
                self.model_ippu.modvar_waso_waste_total_recycled
            ],

            # SCOE variables required for projecting changes to wood energy demand
            self.subsec_name_scoe: [
                self.model_enercons.modvar_scoe_consumpinit_energy_per_hh_elecappl,
                self.model_enercons.modvar_scoe_consumpinit_energy_per_hh_heat,
                self.model_enercons.modvar_scoe_consumpinit_energy_per_mmmgdp_elecappl,
                self.model_enercons.modvar_scoe_consumpinit_energy_per_mmmgdp_heat,
                self.model_enercons.modvar_scoe_efficiency_fact_heat_en_biomass,
                self.model_enercons.modvar_scoe_efficiency_fact_heat_en_charcoal,
                self.model_enercons.modvar_scoe_efficiency_fact_heat_en_coal,
                self.model_enercons.modvar_scoe_efficiency_fact_heat_en_diesel,
                self.model_enercons.modvar_scoe_efficiency_fact_heat_en_electricity,
                self.model_enercons.modvar_scoe_efficiency_fact_heat_en_gasoline,
                self.model_enercons.modvar_scoe_efficiency_fact_heat_en_hgl,
                self.model_enercons.modvar_scoe_efficiency_fact_heat_en_hydrogen,
                self.model_enercons.modvar_scoe_efficiency_fact_heat_en_kerosene,
                self.model_enercons.modvar_scoe_efficiency_fact_heat_en_natural_gas,
                self.model_enercons.modvar_scoe_elasticity_hh_energy_demand_elecappl_to_gdppc,
                self.model_enercons.modvar_scoe_elasticity_hh_energy_demand_heat_to_gdppc,
                self.model_enercons.modvar_scoe_elasticity_mmmgdp_energy_demand_elecappl_to_gdppc,
                self.model_enercons.modvar_scoe_elasticity_mmmgdp_energy_demand_heat_to_gdppc,
                self.model_enercons.modvar_scoe_frac_heat_en_biomass,
                self.model_enercons.modvar_scoe_frac_heat_en_charcoal,
                self.model_enercons.modvar_scoe_frac_heat_en_coal,
                self.model_enercons.modvar_scoe_frac_heat_en_diesel,
                self.model_enercons.modvar_scoe_frac_heat_en_electricity,
                self.model_enercons.modvar_scoe_frac_heat_en_gasoline,
                self.model_enercons.modvar_scoe_frac_heat_en_hgl,
                self.model_enercons.modvar_scoe_frac_heat_en_hydrogen,
                self.model_enercons.modvar_scoe_frac_heat_en_kerosene,
                self.model_enercons.modvar_scoe_frac_heat_en_natural_gas
            ]
        }

        # set complete output list of integration variables
        list_vars_required_for_integration = []
        for k in dict_vars_required_for_integration.keys():
            list_vars_required_for_integration += dict_vars_required_for_integration[k]


        ##  SET PROPERTIES

        self.dict_integration_variables_by_subsector = dict_vars_required_for_integration
        self.integration_variables = list_vars_required_for_integration

        return None



    def _initialize_ledger_properties(self,
        n_tps_no_withdrawals_new_growth: int = 20,
        npp_curve: Union[str, npp.NPPCurve, None] = None,
        npp_include_primary_forest: bool = False,
        npp_integration_windows: Union[list, tuple, np.ndarray] = _NPP_INTEGRATION_WINDOWS,
    ) -> None:
        """Initialize properties related to the BiomassCarbonLedger (BCL) and 
            Net Primary Productivity (NPP) estimator. Sets the following 
            properties:

            * self.curves_npp
            * self.ledger
                Default of None so that the property is available (modified in 
                project_land_use_integrated)
            * self.modvar_ledger_target_units_area
                ModelVariable storing target area units for the ledger
            * self.modvar_ledger_target_units_mass
                ModelVariable storing target mass units for the ledger
            * self.n_tps_no_withdrawals_new_growth
                Default number of time periods to prevent removals from newly
                planted forests to allow growth
            * self.npp_include_primary_forest
                Include primary forest in the NPP integration? If True, will 
                integrate so that the tail averages the primary forest
                sequestration value. 
            * self.npp_integration_windows
                Time period windows for integration matching. Each element 
                is the time span (sequentially) of young secondary,  secondary, 
                and primary forests.
        """

        # used to fit NPP curves numerically
        curves_npp = npp.NPPCurves([])
        npp_curve = (
            npp_curve 
            if npp_curve in curves_npp.curves
            else None
        )

        # check if an error needs to be thrown
        error_q = not sf.islistlike(npp_integration_windows) 
        error_q &= not isinstance(npp_integration_windows, tuple)
        error_q &= npp_curve is not None
        
        if error_q:
            tp = str(type(npp_integration_windows))
            raise RuntimeError(f"Unable to initialize npp_curve {npp_curve}: invalid integration window of type {tp} specified. Must be array-like.")

        # verify that n_tps_no_withdrawals_new_growth is valid
        n_tp_ng_error = not sf.isnumber(n_tps_no_withdrawals_new_growth, integer = True, )
        n_tp_ng_error |= (n_tps_no_withdrawals_new_growth <= 0) if not n_tp_ng_error else n_tp_ng_error
        if n_tp_ng_error:
            raise TypeError(f"n_tps_no_withdrawals_new_growth must be a positive integer ")
        
        # initialize the Livestock Dietary Estimator
        lde = self.get_lde()


        ##  SET PROPERTIES

        self.curves_npp = curves_npp
        self.lde = lde
        self.ledger = None
        self.modvar_ledger_target_units_area = self.modvar_lndu_biomass_stock_factor_ag
        self.modvar_ledger_target_units_mass = self.modvar_lndu_biomass_stock_factor_ag
        self.n_tps_no_withdrawals_new_growth = n_tps_no_withdrawals_new_growth
        self.npp_curve = npp_curve
        self.npp_include_primary_forest = npp_include_primary_forest
        self.npp_integration_windows = npp_integration_windows

        return None
    


    def _initialize_models(self,
        min_diag_qadj: float = 0.98,
        model_attributes: Union[ModelAttributes, None] = None,
    ) -> None:
        """
        Initialize SISEPUEDE model classes for fetching variables and accessing 
            methods. Initializes:

            * SISEPUEDE Models

                * self.model_enercons
                * self.model_ippu
                * self.model_socioeconomic

            * Associated categories and indices of interest

                * self.cat_enfu_biomass
                * self.cat_ippu_paper
                * self.cat_ippu_wood
                * self.ind_enfu_biomass

            * The Land Use transition corrector optimization model

                * self.q_adjuster


        Keyword Arguments
        -----------------
        - npp_curve: specification of dynamic NPP curve. Set to None
            to use default secondary forest factor. 
        - model_attributes: ModelAttributes object used to instantiate
            models. If None, defaults to self.model_attributes.
        """

        model_attributes = (
            self.model_attributes 
            if (model_attributes is None) 
            else model_attributes
        )

        # add other model classes--required for integration variables
        model_enercons = mec.EnergyConsumption(model_attributes, )
        model_ippu = mip.IPPU(model_attributes, )
        model_socioeconomic = Socioeconomic(model_attributes, )


        ##  KEY SOME KEY CATEGORIES FROM OTHER MODELS

        # key categories--IPPU
        cat_ippu_paper = model_attributes.filter_keys_by_attribute(
            self.subsec_name_ippu, 
            {"virgin_paper_category": 1}
        )[0]

        cat_ippu_wood = model_attributes.filter_keys_by_attribute(
            self.subsec_name_ippu, 
            {"virgin_wood_category": 1}
        )[0]

        # key categories--ENFU
        cat_enfu_biomass = model_enercons.cat_enfu_biomass
        cat_enfu_charcoal = model_enercons.cat_enfu_charcoal
        ind_enfu_biomass = self.attr_enfu.get_key_value_index(cat_enfu_biomass, )
        ind_enfu_charcoal = self.attr_enfu.get_key_value_index(cat_enfu_charcoal, )
        
        # key categories--ENTC
        cat_entc_charcoal = self.model_attributes.filter_keys_by_attribute(
            self.subsec_name_entc, 
            {
                self.model_attributes.field_entc_charcoal_production_category: 1
            }
        )[0]


        ##  SET CLASSES USED TO SOLVE SOME INTERNAL PROBLEMS

        # used to adjust transition matrices using Quadratic Programming
        q_adjuster = suo.QAdjuster(
            flag_ignore = float(self.flag_ignore_constraint),
            min_solveable_diagonal = min_diag_qadj,
        )


        ##  SET PROPERTIES

        self.cat_enfu_biomass = cat_enfu_biomass
        self.cat_enfu_charcoal = cat_enfu_charcoal
        self.cat_entc_charcoal = cat_entc_charcoal
        self.cat_ippu_paper = cat_ippu_paper
        self.cat_ippu_wood = cat_ippu_wood
        self.ind_enfu_biomass = ind_enfu_biomass
        self.ind_enfu_charcoal = ind_enfu_charcoal
        self.model_enercons = model_enercons
        self.model_ippu = model_ippu
        self.model_socioeconomic = model_socioeconomic
        self.q_adjuster = q_adjuster

        return None



    def _initialize_other_properties(self,
        force_lurf_for_settlements: bool = _DEFAULT_FORCE_LURF_FOR_SETTLEMENTS,
        prohibit_forest_transitions: bool = _DEFAULT_PROHIBIT_FOREST_TRANSITIONS,
        removals_logistic_window: Union[Tuple[int], None] = None,
    ) -> None:
        """
        Initialize other properties that don't fit elsewhere. Sets the 
            following properties:

            * self.factor_c_to_co2
            * self.factor_n2on_to_n2o
            * self.flag_ignore_constraint
            * self.is_sisepuede_model_afolu
            * self.n_time_periods
            * self.time_dependence_stock_change
            * self.time_periods
        """
        
        # from IPCC docs
        factor_c_to_co2 = float(11/3)
        factor_n2on_to_n2o = float(11/7)

        # see IPCC 2006/2019R GNGHGI V4 CH2 FOR D = 20
        time_dependence_stock_change = 20

        # time variables
        time_periods, n_time_periods = self.model_attributes.get_time_periods()

        # transitions between forests?
        prohibit_forest_transitions = (
            True 
            if not isinstance(prohibit_forest_transitions, bool)
            else prohibit_forest_transitions
        )

        # check removals window
        removals_logistic_window = (
            removals_logistic_window
            if self.check_removals_logistic_window(removals_logistic_window)
            else _DEFAULT_REMOVALS_LOGISTIC_WINDOW
        )


        ##  SET PROPERTIES

        self.factor_c_to_co2 = factor_c_to_co2
        self.factor_n2on_to_n2o = factor_n2on_to_n2o
        self.flag_ignore_constraint = -999
        self.force_lurf_for_settlements = force_lurf_for_settlements
        self.is_sisepuede_model_afolu = True
        self.time_periods = time_periods
        self.n_time_periods = n_time_periods
        self.prohibit_forest_transitions = prohibit_forest_transitions
        self.removals_logistic_window = removals_logistic_window
        self.time_dependence_stock_change = time_dependence_stock_change

        return None



    def _initialize_subsector_names(self,
    ) -> None:
        """
        Initialize all subsector names (self.subsec_name_****)
        """

        attr_subsec = self.model_attributes.get_subsector_attribute_table()
        for subsec in attr_subsec.key_values:
            subsec_name = attr_subsec.get_attribute(subsec, "subsector")
            attr_name = f"subsec_name_{subsec}"
            setattr(self, attr_name, subsec_name, )

        return None



    def _initialize_subsector_vars_agrc(self,
    ) -> None:
        """
        Initialize model variables, categories, and indices associated with
            AGRC (Agriculture). Sets the following properties:

            * self.cat_agrc_****
            * self.ind_agrc_****
            * self.modvar_agrc_****
            * self.modvar_dict_agrc_****
            * self.modvar_list_agrc_****
        """

        # assign from attribute variable codes
        self.model_attributes.assign_subsector_variable_names_from_varcodes(
            self,
            self.model_attributes.subsec_name_agrc,
            stop_on_error = True, 
        )
        
        # additional lists
        self.modvar_list_agrc_frac_drywet = [
            self.modvar_agrc_frac_dry,
            self.modvar_agrc_frac_wet
        ]
        self.modvar_list_agrc_frac_temptrop = [
            self.modvar_agrc_frac_temperate,
            self.modvar_agrc_frac_tropical
        ]
        self.modvar_list_agrc_frac_residues_removed_burned = [
            self.modvar_agrc_frac_residues_burned,
            self.modvar_agrc_frac_residues_removed_for_energy,
            self.modvar_agrc_frac_residues_removed_for_feed
        ]


        ##  SOME KEY CATEGORIES

        self.cat_agrc_cereals = self.model_attributes.filter_keys_by_attribute(
            self.subsec_name_agrc, 
            {"cereals_category": 1}
        )[0]

        self.cat_agrc_rice = self.model_attributes.filter_keys_by_attribute(
            self.subsec_name_agrc, 
            {"rice_category": 1}
        )[0]


        self.ind_agrc_cereals = self.attr_agrc.get_key_value_index(self.cat_agrc_cereals, )
        self.ind_agrc_rice = self.attr_agrc.get_key_value_index(self.cat_agrc_rice, )
        self.inds_agrc_non_cereal = [
            x for x in range(self.attr_agrc.n_key_values) 
            if x != self.ind_agrc_cereals
        ]

        return None



    def _initialize_subsector_vars_frst(self,
    ) -> None:
        """Initialize model variables, categories, and indices associated with
            FRST (Forest). Sets the following properties:

            * self.cat_frst_****
            * self.ind_frst_****
            * self.modvar_frst_****
            * self.modvar_dict_frst_****
            * self.modvar_list_frst_****
        """

        # assign from attribute variable codes
        self.model_attributes.assign_subsector_variable_names_from_varcodes(
            self,
            self.model_attributes.subsec_name_frst,
            stop_on_error = True, 
        )
        

        #additional lists
        self.modvar_list_frst_frac_temptrop = [
            self.modvar_frst_frac_temperate_nutrient_poor,
            self.modvar_frst_frac_temperate_nutrient_rich,
            self.modvar_frst_frac_tropical
        ]

        # assign some key categories
        self.cat_frst_mang = self.model_attributes.filter_keys_by_attribute(
            self.subsec_name_frst, 
            {"mangroves_forest_category": 1}
        )[0]
        self.cat_frst_prim = self.model_attributes.filter_keys_by_attribute(
            self.subsec_name_frst, 
            {"primary_forest_category": 1}
        )[0]
        self.cat_frst_scnd = self.model_attributes.filter_keys_by_attribute(
            self.subsec_name_frst, 
            {"secondary_forest_category": 1}
        )[0]

        # assign indicies
        self.ind_frst_mang = self.attr_frst.get_key_value_index(self.cat_frst_mang, )
        self.ind_frst_prim = self.attr_frst.get_key_value_index(self.cat_frst_prim, )
        self.ind_frst_scnd = self.attr_frst.get_key_value_index(self.cat_frst_scnd, )

        return None



    def _initialize_subsector_vars_lndu(self,
    ) -> None:
        """
        Initialize model variables, categories, and indices associated with
            LNDU (Land Use). Sets the following properties:

            * self.cat_lndu_****
            * self.ind_lndu_****
            * self.modvar_lndu_****
            * self.modvar_dict_lndu_****
            * self.modvar_list_lndu_****
        """
        # assign names
        self.model_attributes.assign_subsector_variable_names_from_varcodes(
            self,
            self.model_attributes.subsec_name_lndu,
            stop_on_error = True, 
        )

        # additional lists
        self.modvar_list_lndu_frac_drywet = [
            self.modvar_lndu_frac_dry,
            self.modvar_lndu_frac_wet
        ]
        self.modvar_list_lndu_frac_temptrop = [
            self.modvar_lndu_frac_temperate,
            self.modvar_lndu_frac_tropical
        ]
        
        # some key categories
        self._assign_cats_lndu()
        self._assign_lndu_frst_dicts()

        return None



    def _initialize_subsector_vars_lsmm(self,
    ) -> None:
        """
        Initialize model variables, categories, and indices associated with
            LSMM (Livestock Manure Management). Sets the following 
            properties:

            * self.cat_lsmm_****
            * self.ind_lsmm_****
            * self.modvar_lsmm_****
            * self.modvar_dict_lsmm_****
        """

        # assign names
        self.model_attributes.assign_subsector_variable_names_from_varcodes(
            self,
            self.model_attributes.subsec_name_lsmm,
            stop_on_error = True, 
        )
        """
        # manure management variables
        self.modvar_lsmm_dung_incinerated = "Dung Incinerated"
        self.modvar_lsmm_ef_direct_n2o = ":math:\\text{N}_2\\text{O} Manure Management Emission Factor"
        self.modvar_lsmm_emissions_ch4 = ":math:\\text{CH}_4 Emissions from Manure Management"
        self.modvar_lsmm_emissions_direct_n2o = ":math:\\text{N}_2\\text{O} Direct Emissions from Manure Management"
        self.modvar_lsmm_emissions_indirect_n2o = ":math:\\text{N}_2\\text{O} Indirect Emissions from Manure Management"
        self.modvar_lsmm_frac_loss_leaching = "Fraction of Nitrogen Lost to Leaching"
        self.modvar_lsmm_frac_loss_volatilisation = "Fraction of Nitrogen Lost to Volatilisation"
        self.modvar_lsmm_frac_n_available_used = "Fraction of Nitrogen Used in Fertilizer"
        self.modvar_lsmm_mcf_by_pathway = "Manure Management Methane Correction Factor"
        self.modvar_lsmm_n_from_bedding = "Nitrogen from Bedding per Animal"
        self.modvar_lsmm_n_from_codigestates = "Nitrogen from Co-Digestates Factor"
        self.modvar_lsmm_n_to_pastures = "Total Nitrogen to Pastures"
        self.modvar_lsmm_n_to_fertilizer = "Nitrogen Available for Fertilizer"
        self.modvar_lsmm_n_to_fertilizer_agg_dung = "Total Nitrogen Available for Fertilizer from Dung"
        self.modvar_lsmm_n_to_fertilizer_agg_urine = "Total Nitrogen Available for Fertilizer from Urine"
        self.modvar_lsmm_n_to_other_use = "Total Nitrogen Available for Construction/Feed/Other"
        self.modvar_lsmm_ratio_n2_to_n2o = "Ratio of :math:\\text{N}_2 to :math:\\text{N}_2\\text{O}"
        self.modvar_lsmm_recovered_biogas = "LSMM Biogas Recovered from Anaerobic Digesters"
        self.modvar_lsmm_rf_biogas = "Biogas Recovery Factor at LSMM Anaerobic Facilities"
        """
        
        # some categories
        self.cat_lsmm_incineration = self.model_attributes.filter_keys_by_attribute(
            self.subsec_name_lsmm, 
            {"incineration_category": 1}
        )[0]
        self.cat_lsmm_pasture = self.model_attributes.filter_keys_by_attribute(
            self.subsec_name_lsmm, 
            {"pasture_category": 1}
        )[0]

        return None



    def _initialize_subsector_vars_lvst(self,
    ) -> None:
        """
        Initialize model variables, categories, and indices associated with
            LVST (Livestock). Sets the following properties:

            * self.cat_lvst_****
            * self.ind_lvst_****
            * self.modvar_lvst_****
            * self.modvar_dict_lvst_****
        """
        # assign names
        self.model_attributes.assign_subsector_variable_names_from_varcodes(
            self,
            self.model_attributes.subsec_name_lvst,
            stop_on_error = True, 
        )

        # dictionaries and list variables
        tup = self.get_lvst_dict_lsmm_categories_to_lvst_fraction_variables()
        modvar_list_lvst_mm_fractions = [v.get("mm_fraction") for v in tup[0].values()]
        modvar_list_lvst_mm_fractions = [x for x in modvar_list_lvst_mm_fractions if (x is not None)]

        self.dict_lsmm_categories_to_lvst_fraction_variables = tup[0]
        self.dict_lsmm_categories_to_unassigned_variables = tup[1]

        # set some lists
        self.modvar_list_lvst_mm_fractions = modvar_list_lvst_mm_fractions
        self.modvar_list_lvst_dietary_bounds_ordered = [
            self.modvar_lvst_frac_diet_max_from_crop_residues,
            self.modvar_lvst_frac_diet_max_from_crops_cereals,
            self.modvar_lvst_frac_diet_max_from_crops_non_cereals,
            self.modvar_lvst_frac_diet_max_from_pastures,
            self.modvar_lvst_frac_diet_min_from_crop_residues,
            self.modvar_lvst_frac_diet_min_from_crops_cereals,
            self.modvar_lvst_frac_diet_min_from_crops_non_cereals,
            self.modvar_lvst_frac_diet_min_from_pastures
        ]

        """
        self.modvar_list_lvst_mm_fractions = [
            self.modvar_lvst_frac_mm_anaerobic_digester,
            self.modvar_lvst_frac_mm_anaerobic_lagoon,
            self.modvar_lvst_frac_mm_composting,
            self.modvar_lvst_frac_mm_daily_spread,
            self.modvar_lvst_frac_mm_deep_bedding,
            self.modvar_lvst_frac_mm_dry_lot,
            self.modvar_lvst_frac_mm_incineration,
            self.modvar_lvst_frac_mm_liquid_slurry,
            self.modvar_lvst_frac_mm_poultry_manure,
            self.modvar_lvst_frac_mm_ppr,
            self.modvar_lvst_frac_mm_solid_storage
        ]
        """;
        return None



    def _initialize_subsector_vars_soil(self,
    ) -> None:
        """
        Initialize model variables, categories, and indices associated with
            SOIL (Soil Management). Sets the following properties:

            * self.cat_soil_****
            * self.ind_soil_****
            * self.modvar_soil_****
            * self.modvar_dict_soil_****
        """

        self.model_attributes.assign_subsector_variable_names_from_varcodes(
            self,
            self.model_attributes.subsec_name_soil,
            stop_on_error = True, 
        )

        """
        # soil management variables
        self.modvar_soil_demscalar_fertilizer = "Fertilizer N Demand Scalar"
        self.modvar_soil_demscalar_liming = "Liming Demand Scalar"
        self.modvar_soil_ef1_n_managed_soils_rice = ":math:\\text{EF}_{1FR} - \\text{N}_2\\text{O} Rice Fields"
        self.modvar_soil_ef1_n_managed_soils_org_fert = ":math:\\text{EF}_1 - \\text{N}_2\\text{O} Organic Amendments and Fertilizer"
        self.modvar_soil_ef1_n_managed_soils_syn_fert = ":math:\\text{EF}_1 - \\text{N}_2\\text{O} Synthetic Fertilizer"
        self.modvar_soil_ef2_n_organic_soils = ":math:\\text{EF}_2 - \\text{N}_2\\text{O} Emissions from Drained and Managed Organic Soils"
        self.modvar_soil_ef3_n_prp = "EF3 N Pasture Range and Paddock"
        self.modvar_soil_ef4_n_volatilisation = "EF4 N Volatilisation and Re-Deposition Emission Factor"
        self.modvar_soil_ef5_n_leaching = "EF5 N Leaching and Runoff Emission Factor"
        self.modvar_soil_ef_c_liming_dolomite = "C Liming Emission Factor Dolomite"
        self.modvar_soil_ef_c_liming_limestone = "C Liming Emission Factor Limestone"
        self.modvar_soil_ef_c_organic_soils_croplands = "C Annual Croplands Drained Organic Soils Emission Factor"
        self.modvar_soil_ef_c_organic_soils_managed_grasslands = "C Annual Managed Grasslands Drained Organic Soils Emission Factor"
        self.modvar_soil_ef_c_urea = "C Urea Emission Factor"
        self.modvar_soil_emissions_co2_lime = ":math:\\text{CO}_2 Emissions from Lime"
        self.modvar_soil_emissions_co2_soil_carbon_mineral = ":math:\\text{CO}_2 Emissions from Soil Carbon in Mineral Soils"
        self.modvar_soil_emissions_co2_urea = ":math:\\text{CO}_2 Emissions from Urea"
        self.modvar_soil_emissions_n2o_fertilizer = ":math:\\text{N}_2\\text{O} Emissions from Fertilizer Use"
        self.modvar_soil_emissions_n2o_mineral_soils = ":math:\\text{N}_2\\text{O} Emissions from Mineral Soils"
        self.modvar_soil_emissions_n2o_organic_soils = ":math:\\text{N}_2\\text{O} Emissions from Organic Soils"
        self.modvar_soil_emissions_n2o_ppr = ":math:\\text{N}_2\\text{O} Emissions from Paddock Pasture and Range"
        self.modvar_soil_frac_n_lost_leaching = "Leaching Fraction of N Lost"
        self.modvar_soil_frac_n_lost_volatilisation_on = "Volatilisation Fraction from Organic Amendments and Fertilizers"
        self.modvar_soil_frac_n_lost_volatilisation_sn_non_urea = "Volatilisation Fraction from Non-Urea Synthetic Fertilizers"
        self.modvar_soil_frac_n_lost_volatilisation_sn_urea = "Volatilisation Fraction from Urea Synthetic Fertilizers"
        self.modvar_soil_frac_synethic_fertilizer_urea = "Fraction Synthetic Fertilizer Use Urea"
        self.modvar_soil_fertuse_final_organic = "Organic Fertilizer N Use"
        self.modvar_soil_fertuse_final_synthetic = "Synthetic Fertilizer N Use"
        self.modvar_soil_fertuse_final_total = "Total Fertilizer N Use"
        self.modvar_soil_fertuse_init_synthetic = "Initial Synthetic Fertilizer Use"
        self.modvar_soil_limeuse_total = "Total Lime Use"
        self.modvar_soil_organic_c_stocks = "Soil Organic C Stocks"
        self.modvar_soil_qtyinit_liming_dolomite = "Initial Liming Dolomite Applied to Soils"
        self.modvar_soil_qtyinit_liming_limestone = "Initial Liming Limestone Applied to Soils"
        self.modvar_soil_ratio_c_to_n_soil_organic_matter = "C to N Ratio of Soil Organic Matter"
        self.modvar_soil_ureause_total = "Total Urea Use"
        """

        (
            self.dict_lndu_categories_to_soil_variables, 
            self.dict_lndu_categories_to_unassigned_soil_variables,
        ) = self.get_soil_dict_lndu_categories_to_soil_c_dos_variables()


        return None



    def _initialize_uuid(self,
    ) -> None:
        """
        Initialize the UUID
        """

        self._uuid = _MODULE_UUID

        return None




    ###########################
    #    SUPPORT FUNCTIONS    #
    ###########################

    def adjust_transition_matrix(self,
        mat: np.ndarray,
        dict_tuples_scale: dict,
        ignore_diag_on_col_scale: bool = False,
        mat_bounds: tuple = (0, 1),
        response_columns = None
    ) -> np.ndarray:
        """Rescale elements of a row-stochastic transition matrix Q (n x n) to 
            account for scalars applied to columns or entries defined in 
            dict_tuples_scale. The columns that are adjusted in response to 
            these exogenous scalars are said to be to subject to automated 
            rescaling.

        NOTE: THIS FUNCTION IS DEPRECATED. 


        dict_tuples_scale is the mechanism for passing scalars to apply to a 
            transition matrix It accepts two types of tuples for keys

            - to scale an entire column, enter a single tuple (j, )
            - to scale a point, use (j, k)
            
        For example,

            dict_tuples_scale = {(i, ): scalar_1, (j, k): scalar_2}

        will scale:
            * all transition probabilities in column i using scalar_1
            * the transition probabilty at (j, k) using scalar_2
            * all other probabilities in a given row uniformly to ensure 
                summation to 1

        Function Arguments
        ------------------
        - mat: row-stochastic transition matrix to apply scalars to
        - dict_tuples_scale: dictionary of tuples defining columnar or 
            point-based probabilities to scale

        Keyword Arguments
        -----------------
        - ignore_diag_on_col_scale: if True, diagonals on the transition matrix 
            are not scaled in response to other changing probabilties.
        - mat_bounds: bounds for elements in the matrix (weak inequalities).
        - response_columns: the columns in the matrix that are subject to 
            automated rescaling in response to to exogenous scalars. If None, 
            then, for each row, columns that are not affected by exogenous 
            scalars are subject to automated rescaling.



        Example and Notes
        -----------------
        * The final transition matrix may not reflect the scalars that are 
            passed. For example, considr the matrix

            array([
                [0.5, 0, 0.5],
                [0.2, 0.7, 0.1],
                [0.0, 0.1, 0.9]
            ])

        if dict_tuples_scale = {(0, ): 2, (0, 2): 1.4}, then, before rescaling 
            probabilities that are not specified in dict_tuples_scale, the 
            matrix becomes

            array([
                [1.0, 0, 0.7],
                [0.4, 0.7, 0.1],
                [0.0, 0.1, 0.9]
            ])

        Since all of the non-zero elements in the first row are subject to 
            scaling, the normalization to sum to 1 reduces the effect of the 
            specified scalar. The final matrix becomes (approximately)

            array([
                [0.5883, 0, 0.4117],
                [0.4, 0.525, 0.075],
                [0.0, 0.1, 0.9]
            ])

        * NOTE: Applying large scalars will lead to dominance, and eventually 
            singular values.

        """

        # assume that the matrix is square - get the scalar, then get the mask to use adjust transition probabilities not specified as a scalar
        mat_scale = np.ones(mat.shape)
        mat_pos_scale = np.zeros(mat.shape)
        mat_mask = np.ones(mat.shape)
        
        # assign columns that will be adjusted in response to changes - default to all that aren't scaled
        if (response_columns == None):
            mat_mask_response_nodes = np.ones(mat.shape)
        else:
            mat_mask_response_nodes = np.zeros(mat.shape)
            for col in [x for x in response_columns if x < mat.shape[0]]:
                mat_mask_response_nodes[:, col] = 1

        m = mat_scale.shape[0]

        ##  PERFORM SCALING

        # adjust columns first
        for ind in [x for x in dict_tuples_scale.keys() if len(x) == 1]:
            # overwrite the column
            mat_scale[:, ind[0]] = np.ones(m)*dict_tuples_scale[ind]
            mat_pos_scale[:, ind[0]] = np.ones(m)
            mat_mask[:, ind[0]] = np.zeros(m)

        # it may be of interest to ignore the diagonals when scaling columns
        if ignore_diag_on_col_scale:
            mat_diag = np.diag(tuple(np.ones(m)))
            # reset ones on the diagonal
            mat_scale = (np.ones(mat.shape) - mat_diag)*mat_scale + mat_diag
            mat_pos_scale = sf.vec_bounds(mat_pos_scale - mat_diag, (0, 1))
            mat_mask =  sf.vec_bounds(mat_mask + mat_diag, (0, 1))
        
        # next, adjust points - operate on the transpose of the matrix
        for ind in [x for x in dict_tuples_scale.keys() if len(x) == 2]:
            i, j = ind
            mat_scale[i, j] = dict_tuples_scale.get(ind)
            mat_pos_scale[i, j] = 1
            mat_mask[i, j] = 0


        """
        Get the total that needs to be removed from masked elements (those that 
            are not scaled)

        NOTE: bound scalars at the low end by 0 (if 
            mask_shift_total_i > sums_row_mask_i, then the scalar is negative.
            This occurs if the row total of the adjusted values exceeds 1.Set 
            `mask_scalar` using a minimum value of 0 and implement row 
            normalization—if there's no way to rebalance response columns, 
            everything gets renormalized. We correct for this below by 
            implementing row normalization to mat_out.
        """
        # get new mat and restrict values to 0, 1
        mat_new_scaled = sf.vec_bounds(mat*mat_scale, mat_bounds)
        sums_row = sum(mat_new_scaled.transpose())
        sums_row_mask = sum((mat_mask_response_nodes*mat_mask*mat).transpose())
        
        # get shift and positive scalar to apply to valid masked elements
        mask_shift_total = sums_row - 1
        mask_scalar = np.nan_to_num(
            sf.vec_bounds(
                (sums_row_mask - mask_shift_total)/sums_row_mask, 
                (0, np.inf)
            ), 
            nan = 1.0, 
            posinf = 1.0,
        )

        # get the masked nodes, multiply by the response scalar (at applicable columns, denoted by mat_mask_response_nodes), then add to
        mat_out = ((mat_mask_response_nodes*mat_mask*mat).transpose() * mask_scalar).transpose()
        mat_out += sf.vec_bounds(mat_mask*(1 - mat_mask_response_nodes), (0, 1))*mat
        mat_out += mat_pos_scale*mat_new_scaled
        mat_out = (mat_out.transpose()/sum(mat_out.transpose())).transpose()

        mat_out = sf.vec_bounds(mat_out, mat_bounds)

        return mat_out



    def back_project_hwp_c_k(self,
        n_tps_lookback: int,
        vec_frst_c_paper: np.ndarray,
        vec_frst_c_wood: np.ndarray,
        vec_frst_k_hwp_paper: np.ndarray,
        vec_frst_k_hwp_wood: np.ndarray,
        n_tps_mean: int = 5,
    ) -> Union[Tuple[np.ndarray], None]:
        """Back project carbon stored in wood and paper products (c) and the 
            exponential decay parameter k.

        Returns a tuple with the following elements:

            (
                vec_frst_c_paper,
                vec_frst_c_wood,
                vec_frst_k_hwp_paper,
                vec_frst_k_hwp_wood,
            )
            

        Function Arguments
        ------------------
        n_tps_lookback : int
            Number of time periods to look back
        vec_frst_c_paper : np.ndarray
            Vector of c stored in paper products
        vec_frst_c_wood : np.ndarray
            Vector of c stored in wood products
        vec_frst_k_hwp_paper : np.ndarray
            Vector of decay variable k for paper
        vec_frst_k_hwp_wood : np.ndarray
            Vector of decay variable k for wood

        Keyword Arguments
        -----------------
        - n_tps_mean : int
            Number of years to use to generate the mean rate of growth in HWP. 
            Will not, in practice, exceed the number of observed years
        """
        # return None if the lookback is invalid
        if n_tps_lookback <= 0:
            return None

        # initialize time periods
        n_tps_mean = max(n_tps_mean, 1)
        n_tps_mean = min(n_tps_mean, len(vec_frst_c_paper) - 1) # -1 because we apply the mean to rates


        ##  CARBON CONTENT BACK PROJECTIONS

        vec_exp = (np.arange(n_tps_lookback) - n_tps_lookback)

        # paper products
        r_paper = np.mean(vec_frst_c_paper[1:(1 + n_tps_mean)]/vec_frst_c_paper[0:n_tps_mean])
        vec_frst_c_paper = np.concatenate([
            vec_frst_c_paper[0]*(r_paper**vec_exp), 
            vec_frst_c_paper
        ])
         
        # wood products
        r_wood = np.mean(vec_frst_c_wood[1:(1 + n_tps_mean)]/vec_frst_c_wood[0:n_tps_mean])
        vec_frst_c_wood = np.concatenate([
            vec_frst_c_wood[0]*(r_wood**vec_exp), 
            vec_frst_c_wood
        ])


        ##  DECAY FACTOR (ASSUME CONSTANT IN BACK PROJECTION)

        vec_frst_k_hwp_paper = np.concatenate([
            np.repeat(vec_frst_k_hwp_paper[0], n_tps_lookback),
            vec_frst_k_hwp_paper
        ])
        vec_frst_k_hwp_wood = np.concatenate([
            np.repeat(vec_frst_k_hwp_wood[0], n_tps_lookback),
            vec_frst_k_hwp_wood
        ])


        tup_out = (
            vec_frst_c_paper,
            vec_frst_c_wood,
            vec_frst_k_hwp_paper,
            vec_frst_k_hwp_wood,
        )

        return tup_out
    


    def build_c_conversion_matrices(self,
        df_afolu_trajectories: pd.DataFrame,
        attr_lndu: Union['AttributeTable', None] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build conversion matrices for carbon stock loss from land use 
            conversion between types. Does not account for sequestration from 
            conversion *to* a type; only loss from conversion away. 
            Sequestration from conversion to a type is estimated over time using
            NPP.

        Returns a tuple of the form:

            (
                arrs_c_agb,     # conversion arrays for above-ground biomass
                arrs_c_bgb,     # conversion arrays for below-ground biomass
                arr_bmass_ag,   # array of initial above-ground biomass
            )

        Estimates for conversion between land use types i and j are 

            max(c_i - c_j, 0)

            where c_i is the average carbon stock in type i.

        Function Arguments
        ------------------
        df_afolu_trajectories : DataFrame
            Input DataFrame containing columnar variables with initial carbon
            stocks. Note that these carbon stocks are dynamic, and only the 
            first time step is not adjusted over time.
        """
        
        ##  INITIALIZATION

        if not is_attribute_table(attr_lndu):
            attr_lndu = self.attr_lndu
        
        # get variables
        arr_bmass_ag = self.arrays_lndu.arr_lndu_biomass_stock_factor_ag
        arr_bmass_bgr = self.arrays_lndu.arr_lndu_biomass_stock_ratio_bg_to_ag
        arr_bmass_bg = arr_bmass_bgr*arr_bmass_ag


        ##  INITIALIZE ARRAYS OUT
        
        n_tp = df_afolu_trajectories.shape[0]
        shp = (n_tp, attr_lndu.n_key_values, attr_lndu.n_key_values)
        arrs_out_ag = np.zeros(shp)
        arrs_out_bg = np.zeros(shp)

        # iterate over each year (now a row)
        for k in range(n_tp):
            arrs_out_ag[k] = sf.bounded_outer_diff(arr_bmass_ag[k, :], vec_2 = arr_bmass_ag[k, :], )
            arrs_out_bg[k] = sf.bounded_outer_diff(arr_bmass_bg[k, :], vec_2 = arr_bmass_bg[k, :], )

        # setup output tuple and return
        out = (
            arrs_out_ag, 
            arrs_out_bg, 
            arr_bmass_ag,    
        )

        return out



    def build_varsout_agrc_demand_balance_from_ilu(self,
        arr_agrc_change_to_net_imports_lost: np.ndarray,
        arr_agrc_exports_unadj: np.ndarray,
        arr_agrc_imports_nonfeed_unadj: np.ndarray,
        arr_agrc_net_import_increase: np.ndarray,
        arr_agrc_yield: np.ndarray,
        vec_lde_imports_cereals: np.ndarray,
        vec_lde_imports_non_cereals: np.ndarray,
    ) -> List[pd.DataFrame]:
        """Get the AGRC DataFrames for:

            - demand (satisfied)
            - exports (adjusted)
            - imports (adjusted)
            - yields 

            NOTE: MASS UNITS MUST BE IN UNITS OF modvar_ilu_mass() (output of 
            project_integrated_land_use())
        """

        modvar_ilu_area, modvar_ilu_mass = self.get_modvars_for_unit_targets_ilu()


        ##  GET ADJUSTED EXPORTS/IMPORTS FOR AG

        arr_agrc_exports_adj = sf.vec_bounds(
            arr_agrc_exports_unadj - sf.vec_bounds(arr_agrc_net_import_increase, (-np.inf, 0)),
            (np.zeros(arr_agrc_yield.shape), arr_agrc_yield)
        )
        
        arr_agrc_imports_unadj = self.get_agrc_imports_for_lvst(
            arr_agrc_exports_adj,
            arr_agrc_yield,
            vec_lde_imports_cereals,
            vec_lde_imports_non_cereals,
        )
        arr_agrc_imports_unadj += arr_agrc_imports_nonfeed_unadj

        arr_agrc_imports_adj = sf.vec_bounds(
            arr_agrc_imports_unadj + sf.vec_bounds(arr_agrc_net_import_increase, (0, np.inf)),
            (0, np.inf)
        )


        ##  DO SOME UNITS CONVERSION

        # convert yield out units
        arr_agrc_yield_out = arr_agrc_yield*self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ilu_mass,
            self.modvar_agrc_yield,
            "mass"
        )
        # convert exports/imports
        arr_agrc_exports_adj *= self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ilu_mass,
            self.modvar_agrc_adjusted_equivalent_exports,
            "mass"
        )
        arr_agrc_imports_adj *= self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ilu_mass,
            self.modvar_agrc_adjusted_equivalent_imports,
            "mass"
        )

        # convert change to net imports to yield units
        arr_agrc_change_to_net_imports_lost *= self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ilu_mass,
            self.modvar_agrc_changes_to_net_imports_lost,
            "mass"
        )

        
        ##  ESTIMATE TOTAL DEMAND SATISFIED

        arr_agrc_demand_out = arr_agrc_yield_out*self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_agrc_yield,
            self.modvar_agrc_demand_crops,
            "mass",
        )
        arr_agrc_demand_out += arr_agrc_imports_adj*self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_agrc_adjusted_equivalent_imports,
            self.modvar_agrc_demand_crops,
            "mass",
        )
        arr_agrc_demand_out -= arr_agrc_exports_adj*self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_agrc_adjusted_equivalent_exports,
            self.modvar_agrc_demand_crops,
            "mass",
        )

        # add to output data frame
        df_out = [
            self.model_attributes.array_to_df(
                arr_agrc_change_to_net_imports_lost, 
                self.modvar_agrc_changes_to_net_imports_lost
            ),
            self.model_attributes.array_to_df(
                arr_agrc_demand_out, 
                self.modvar_agrc_demand_crops
            ),
            self.model_attributes.array_to_df(
                arr_agrc_exports_adj, 
                self.modvar_agrc_adjusted_equivalent_exports
            ),
            self.model_attributes.array_to_df(
                arr_agrc_imports_adj, 
                self.modvar_agrc_adjusted_equivalent_imports
            ),
            self.model_attributes.array_to_df(
                arr_agrc_yield_out, 
                self.modvar_agrc_yield
            )
        ]

        return df_out
    


    def build_varsout_agrc_food_wasted(self,
        df_afolu_trajectories: pd.DataFrame,
        arr_agrc_production_nonfeed_unadj: np.ndarray,
        vec_agrc_frac_production_wasted: np.ndarray,
    ) -> Tuple[List[pd.DataFrame], pd.DataFrame]:
        """Get land use outputs that come from the integrated land use
            routine. Returns:

            (
                dfs_out,                # output dfs for land use conversion and 
                                        #   area in terms of variable output 
                                        #   units
                df_agrc_frac_cropland,  # fraction of cropland by crop
                df_land_use_ilu,        # land  use in terms of ILU area units
            )
        """
        
        ##  INITIALIZATION

        _, modvar_ilu_mass = self.get_modvars_for_unit_targets_ilu()

        # get total production wasted FLAG!!HEREHERE - check if arr_agrc_production_nonfeed_unadj is correct

        vec_agrc_food_produced_wasted_before_consumption = np.sum(
            arr_agrc_production_nonfeed_unadj.transpose()*vec_agrc_frac_production_wasted, 
            axis = 0,
        )

        vec_agrc_food_produced_wasted_before_consumption *= (
            self
            .model_attributes
            .get_variable_unit_conversion_factor(
                modvar_ilu_mass,
                self.modvar_agrc_total_food_lost_in_ag,
                "mass",
            )
        )
        
        # get total production that is wasted or lost that ends up in landfills
        vec_agrc_frac_production_loss_to_landfills = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_agrc_frac_production_loss_to_msw, 
            return_type = "array_base", 
            var_bounds = (0, 1),
        )

        vec_agrc_food_wasted_to_landfills = vec_agrc_food_produced_wasted_before_consumption*vec_agrc_frac_production_loss_to_landfills
        vec_agrc_food_wasted_to_landfills *= self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_agrc_total_food_lost_in_ag,
            self.modvar_agrc_total_food_lost_in_ag_to_msw,
            "mass",
        )


        ##  SET OUTPUT

        # add to output data frame
        df_out = [
            self.model_attributes.array_to_df(
                vec_agrc_food_produced_wasted_before_consumption, 
                self.modvar_agrc_total_food_lost_in_ag
            ),
            self.model_attributes.array_to_df(
                vec_agrc_food_wasted_to_landfills, 
                self.modvar_agrc_total_food_lost_in_ag_to_msw
            )
        ]

        return df_out
    


    def build_varsout_lndu_from_ilu(self,
        arr_agrc_frac_cropland: np.ndarray,
        arr_land_use: np.ndarray,
        arrs_lndu_land_conv: np.ndarray,
    ) -> Tuple[List[pd.DataFrame], pd.DataFrame]:
        """Get land use outputs that come from the integrated land use
            routine. Returns:

            (
                dfs_out,                # output dfs for land use conversion and 
                                        #   area in terms of variable output 
                                        #   units
                df_agrc_frac_cropland,  # fraction of cropland by crop
                df_land_use_ilu,        # land use in terms of ILU area units
            )
        """
        
        ##  INITIALIZATION

        # some variable conversion
        modvar_ilu_area, _ = self.get_modvars_for_unit_targets_ilu()
        scalar_area_ilu_to_config_area = self.model_attributes.get_scalar(
            modvar_ilu_area, 
            "area"
        )


        ##  SOME OTHER DFS THAT ARE RETURNED

        df_agrc_frac_cropland = self.model_attributes.array_to_df(
            arr_agrc_frac_cropland, 
            self.modvar_agrc_area_prop_calc
        )

        # note that no scalar is applied
        df_land_use_ilu = self.model_attributes.array_to_df(
            arr_land_use, 
            self.modvar_lndu_area_by_cat,
        )


        ##  CONVERSION VARIABLES

        arrs_lndu_conv_to = self.get_lndu_area_converted_into_from_convmats(
            arrs_lndu_land_conv, 
        )
        arrs_lndu_conv_from = self.get_lndu_area_converted_away_from_convmats(
            arrs_lndu_land_conv, 
        )

        # convert land use conversion areas totals to config area
        df_lndu_area_conv_matrices = self.format_transition_matrix_as_input_dataframe(
            arrs_lndu_land_conv*scalar_area_ilu_to_config_area,
            exclude_time_period = True,
            modvar = self.modvar_lndu_area_converted,
        )

        ##  BUILD OUTPUT DATAFRAME

        df_out = [
            df_agrc_frac_cropland,    
            self.model_attributes.array_to_df(
                arr_land_use*scalar_area_ilu_to_config_area, 
                self.modvar_lndu_area_by_cat
            ),
            self.model_attributes.array_to_df(
                arrs_lndu_conv_from*scalar_area_ilu_to_config_area, 
                self.modvar_lndu_area_converted_from_type
            ),
            self.model_attributes.array_to_df(
                arrs_lndu_conv_to*scalar_area_ilu_to_config_area, 
                self.modvar_lndu_area_converted_to_type
            ),
            df_lndu_area_conv_matrices,
        ]

        out = (
            df_out, 
            df_agrc_frac_cropland, 
            df_land_use_ilu, 
        )

        return out
    

    
    def build_varsout_lvst_demand_balance_from_ilu(self,
        arr_lvst_change_to_net_imports_lost: np.ndarray,
        arr_lvst_exports_unadj: np.ndarray,
        arr_lvst_imports_unadj: np.ndarray,
        arr_lvst_net_import_increase: np.ndarray,
        arr_lvst_pop: np.ndarray,
        vec_lvst_aggregate_animal_mass: np.ndarray,
    ) -> List[pd.DataFrame]:
        """Get the LVST DataFrames for:

            - demand (satisfied)
            - exports (adjusted)
            - imports (adjusted)
            - yields 

            NOTE: MASS UNITS MUST BE IN UNITS OF modvar_ilu_mass() (output of 
            project_integrated_land_use())
        """

        _, modvar_ilu_mass = self.get_modvars_for_unit_targets_ilu()

        # update demand from population
        arr_lvst_exports_adj = sf.vec_bounds(
            arr_lvst_exports_unadj - sf.vec_bounds(arr_lvst_net_import_increase, (-np.inf, 0)),
            (np.zeros(arr_lvst_pop.shape), arr_lvst_pop)
        )
        arr_lvst_imports_adj = sf.vec_bounds(
            arr_lvst_imports_unadj + sf.vec_bounds(arr_lvst_net_import_increase, (0, np.inf)),
            (0, np.inf)
        )
        arr_lvst_demand = arr_lvst_pop + arr_lvst_imports_adj - arr_lvst_exports_adj

        # convert animal mass to correct unit--recall that, for use in the integrated model, it was converted to YF units
        vec_lvst_aggregate_animal_mass *= self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ilu_mass,
            self.modvar_lvst_total_animal_mass,
            "mass",
        )


        ##  BUILD OUTPUT DATAFRAME 
        #
        # done as list

        df_out = [
            self.model_attributes.array_to_df(
                arr_lvst_change_to_net_imports_lost, 
                self.modvar_lvst_changes_to_net_imports_lost,
            ),
            self.model_attributes.array_to_df(
                arr_lvst_demand, 
                self.modvar_lvst_demand_livestock,
            ),
            self.model_attributes.array_to_df(
                arr_lvst_exports_adj, 
                self.modvar_lvst_adjusted_equivalent_exports,
            ),
            self.model_attributes.array_to_df(
                arr_lvst_imports_adj, 
                self.modvar_lvst_adjusted_equivalent_imports,
            ),
            self.model_attributes.array_to_df(
                arr_lvst_pop, 
                self.modvar_lvst_pop,
            ),
            self.model_attributes.array_to_df(
                vec_lvst_aggregate_animal_mass, 
                self.modvar_lvst_total_animal_mass
            )
        ]

        return df_out
    


    def calculate_ipcc_soc_deltas(self,
        vec_soc: np.ndarray,
        approach: int = 1
    ) -> np.ndarray:
        """Calculate the annual change in soil carbon using Approach 1 (even 
            though we have a transition matrix). 

        Function Arguments
        ------------------
        vec_soc : np.ndarray
            Vector of soil carbon

        Keyword Arguments
        -----------------
        approach : int
            * 1: use IPCC approach 1
            * 2: use change in soil carbon year over year implied by vec_soc

        """
        if approach not in [1, 2]:
            self._log(
                f"Warning in 'calculate_ipcc_soc_deltas': approach '{approach}' not found--please enter 1 or 2. Default will be set to 1.",
                type_log = "warning"
            )
            approach = 1

        if approach == 1:
            vec_soc_delta = np.concatenate([np.ones(self.time_dependence_stock_change)*vec_soc[0], vec_soc])
            vec_soc_delta = (vec_soc_delta[self.time_dependence_stock_change:] - vec_soc_delta[0:(len(vec_soc_delta) - self.time_dependence_stock_change)])/self.time_dependence_stock_change
        elif approach == 2:
            vec_soc_delta = vec_soc[1:] - vec_soc[0:-1]
            vec_soc_delta = np.insert(vec_soc_delta, 0, vec_soc_delta[0])

        return vec_soc_delta



    def calculate_soc_stock_change_with_time_dependence(self,
        arrs_lndu_land_conv: np.ndarray,
        arrs_lndu_soc_conversion_factors: np.ndarray,
        time_dependence_stock_change: int,
        shape_param: Union[float, int, None] = None,
    ) -> np.ndarray:
        """Calculate the SOC stock change with time dependence (includes some 
            qualitative non-linearities)

        Function Arguments
        ------------------
        arrs_lndu_land_conv : np.ndarray
            Arrays with land use conversion totals
        arrs_lndu_soc_conversion_factors : np.ndarray
            Arrays with SOC conversion factors between types
        time_dependence_stock_change : int
            Time-dependent stock change factor to use

        Keyword Arguments
        -----------------
        shape_param :  Union[float, int, None]
            Parameter that expands the sigmoid. If None, defaults to 
            time_dependence_stock_change/10.

        Notes
        -----
        See Volume 4, Chapter 2 of the IPCC 2006 Guidance for National 
            Greenhouse Gas Inventories, page 2.38 for the following description 
            of changes to soil carbon:

            "Changes in C stocks normally occur in a non-linear fashion, and it
            is possible to further develop the time dependence of stock change
            factors to reflect this pattern. For changes in land use or
            management that cause a decrease in soil C content, the rate of
            change is highest during the first few years, and progressively
            declines with time. In contrast, when soil C is increasing due to
            land-use or management change, the rate of accumulation tends to
            follow a sigmoidal curve, with rates of change being slow at the
            beginning, then increasing and finally decreasing with time. If
            historical changes in land-use or management practices are
            explicitly tracked by re- surveying the same locations (i.e.,
            Approach 2 or 3 activity data, see Chapter 3), it may be possible
            to implement a Tier 2 method that incorporates the non-linearity
            of changes in soil C stock."

        We use this guidance to assign different shapes to SOC for releases and
            sequestration. 

        """

        # get length
        n = min(len(arrs_lndu_land_conv), len(arrs_lndu_soc_conversion_factors))
        D = int(np.round(time_dependence_stock_change))
        shape_param = D/10 if (shape_param is None) else shape_param

        # get functions that characterize SOC stock change from conversion 
        #    - sequestration (sigmoid) 
        #    - emissions (complementary sigmoid with double phase)
        def emission_curve(x: float) -> float:
            d = D/2
            x_pr = x/(2*shape_param) + d*(shape_param - 1)/shape_param
            sig = 1/(1 + np.e**(d - x_pr))

            return 2*(1 - sig) - 1


        def sequestration_curve(x: float) -> float:
            d = D/2
            #f_fan(x/shape_param + d*(shape_param - 1)/shape_param, D, 1, 0, np.e, d)
            x_pr = x/shape_param + d*(shape_param - 1)/shape_param
            sig = 1/(1 + np.e**(d - x_pr))

            return sig

        # get emission/sequestration proportions
        vec_proportional_emission = np.array([emission_curve(x) for x in range(D)])
        vec_proportional_emission /= np.sum(vec_proportional_emission)
        vec_proportional_sequestration = np.array([sequestration_curve(x) for x in range(D)])
        vec_proportional_sequestration /= np.sum(vec_proportional_sequestration)
        
        #vec_proportional_emission = np.ones(D)/D#np.array(range(D, 0, -1))/(D*(D + 1)/2)
        #vec_proportional_sequestration = np.ones(D)/D#np.array(range(1, D + 1))/(D*(D + 1)/2)
        # get arrays in terms of sequestration and emission
        arrs = arrs_lndu_land_conv*arrs_lndu_soc_conversion_factors
        arrs_sequestration = sf.vec_bounds(arrs, (0, np.inf))
        arrs_emission = sf.vec_bounds(arrs, (-np.inf, 0))

        v_out = np.zeros(n)
        
        for i in range(n):
            v_cur_emission = vec_proportional_emission*(arrs_emission[i].sum())
            v_cur_sequestration = vec_proportional_sequestration*(arrs_sequestration[i].sum())
            v_cur = v_cur_emission + v_cur_sequestration
            v_out[i:min(n, i + D)] += v_cur[0:min(D, n - i)]

        return v_out
    


    def check_cropland_fractions(self,
        df_in: pd.DataFrame,
        frac_type: str = "initial",
        thresh_for_correction: float = 0.01,
    ) -> np.ndarray:
        """Check cropland fractions and extract from data frame. Returns 
            np.ndarray ordered by AGRC attribute keys
        """
        if frac_type not in ["initial", "calculated"]:
            raise ValueError(f"Error in frac_type '{frac_type}': valid values are 'initial' and 'calculated'.")

        varname = (
            self.modvar_agrc_area_prop_init 
            if frac_type == "initial"
            else self.modvar_agrc_area_prop_calc
        )

        arr = self.model_attributes.extract_model_variable(#
            df_in, 
            varname, 
            all_cats_missing_val = 0.0,
            expand_to_all_cats = True,
            override_vector_for_single_mv_q = True, 
            return_type = "array_base",
        )

        # check total and verify that it's within the bounds acceptable for correction
        totals = sum(arr.transpose())
        m = max(np.abs(totals - 1))

        if m > thresh_for_correction:
            msg = f"""Invalid crop areas found in check_cropland_fractions. The maximum fraction 
                total was {m}; the maximum allowed deviation from 1 is {thresh_for_correction}.
            """
            raise ValueError(msg)

        arr = (arr.transpose()/totals).transpose()

        return arr



    def check_markov_shapes(self, 
        arrs: np.ndarray, 
        function_var_name:str,
    ) -> None:
        """
        Check the shape of transition/emission factor matrices sent to 
            project_land_use
        """
        # get land use info
        attr_lndu = self.attr_lndu

        if len(arrs.shape) < 3:
            msg = f"""
            f"Invalid shape for array {function_var_name}; the array must be a 
            list of square matrices."
            """
            raise ValueError(msg)

        elif arrs.shape[1:3] != (attr_lndu.n_key_values, attr_lndu.n_key_values):
            msg = f"""
            f"Invalid shape of matrices in {function_var_name}. They must have 
            shape ({attr_lndu.n_key_values}, {attr_lndu.n_key_values})."
            """
            raise ValueError(msg)

        return None



    def check_removals_logistic_window(self,
        removals_logistic_window: Union[Tuple[int], None] = None,
    ) -> Tuple[int]:
        """Get the removals logistic window
        """ 
        valid = isinstance(removals_logistic_window, Tuple)
        valid &= (len(removals_logistic_window) == 2) if valid else valid
        valid &= sf.isnumber(removals_logistic_window[0]) if valid else valid
        valid &= sf.isnumber(removals_logistic_window[1]) if valid else valid
        valid &= (removals_logistic_window[0] < 0) if valid else valid
        valid &= (removals_logistic_window[1] > 0) if valid else valid
        
        return valid
    


    def check_tss_arrays(self,
        arr: np.ndarray,
        dict_vec_scalars: Dict[int, np.ndarray],
        copy: bool = True,
        shift_factor: float = 0.001,
    ) -> np.ndarray:
        """Deal with any TSS rows that have all mass at one. If so, it 
            needs to be shifted out.
        """

        arr_out = arr.copy() if copy else arr

        w_row, w_col = np.where(arr_out == 1)
        if len(w_row) == 0:
            return arr

        # only matters if they're being shifted out of

        inds_red = np.where([x in dict_vec_scalars.keys() for x in w_col])[0]
        if len(inds_red) == 0:
            return arr

        for i, row in enumerate(w_row):
            if i not in inds_red: continue

            row_min = [
                (
                    np.abs(x - row) 
                    if x not in w_row
                    else np.inf
                ) for x in np.arange(arr_out.shape[0]) 
            ]
            
            row_min = np.argmin(row_min)

            # inds of columns to distribute small shift to 
            cols_dist = [
                x for x in np.where(arr_out[row_min] > 0)[0] if x != w_col[i]
            ]
            arr[row, w_col[i]] -= shift_factor
            arr[row, cols_dist] = shift_factor/len(cols_dist)

        return arr



    def convert_fuelwood_to_biomass_c_equivalent(self,
        df_afolu_trajectories: pd.DataFrame,
        vec_energy_demand_fuelwood: Union[float, np.ndarray],
        convert_to_c: bool = False,
        units_energy: Union['ModelVariable', str, None] = None,
        units_mass: Union['ModelVariable', str, None] = None,
    ) -> Union[float, np.ndarray]:
        """Convert energy demand for wood into aboveground carbon removal 
            equivalent. 

        Function Arguments
        ------------------
        df_afolu_trajectories : pd.DataFrame
            DataFrame containing trajectories used to get key variables
        vec_energy_demand_fuelwood : Union[float, np.ndarray]
            Vector or float denoting energy demand for biomass (fuelwood). 

        Keyword Arguments
        -----------------
        convert_to_c : bool
            Convert to C total? If True, multiplies by C fraction per biomass
        modvar_frac_c : Union['ModelVariable', None]
            Optional model variable to use to specify fraction of C that makes
            up mass. If None, defaults to `self.modvar_frst_frac_c_per_dm`
        units_energy : Union['ModelVariable', str, None]
            Optional specification of energy units for INPUT vector. If None, 
            defaults to configuration values. 
        units_mass : Union['ModelVariable', str, None]
            Optional specification of mass units for C equivalent OUTPUT. If 
            None, defaults to configuration values. 
        """
        
        ##  INITIALIZATION 

        ind_biomass = self.ind_enfu_biomass

        # get model variables--start with gravimetric energy demand
        modvar_ged = self.model_attributes.get_variable(
            self.model_enercons.modvar_enfu_energy_density_gravimetric,
        )

        
        ##  EXTRACT VARIABLES

        # extract gravimetric energy demand
        arr_enfu_ged = self.model_attributes.extract_model_variable(
            df_afolu_trajectories,
            modvar_ged,
            expand_to_all_cats = True,
            return_type = "array_base",
        )

        
        ##  CONVERT
        
        um_energy = self.model_attributes.get_unit("energy")
        um_mass = self.model_attributes.get_unit("mass")
        units_energy = self.get_units_from_specification(units_energy, "energy", )
        units_mass = self.get_units_from_specification(units_mass, "mass", )

        # convert to energy units and mass units
        arr_enfu_ged *= um_energy.convert(
            modvar_ged.attribute("unit_energy"),
            units_energy,
        )
        #   
        arr_enfu_ged /= um_mass.convert(
            modvar_ged.attribute("unit_mass"),
            units_mass,
        )

        # get biomass from energy demand
        vec_ged_biomass = arr_enfu_ged[:, ind_biomass]
        vec_mass_biomass = vec_energy_demand_fuelwood/vec_ged_biomass
        if not convert_to_c:
            return vec_mass_biomass

        # get mass of C; biomass*C frac
        vec_mass_c = (
            vec_mass_biomass
            *self.arrays_frst.arr_frst_frac_c_per_dm    # is a vector
        )

        return vec_mass_c



    def estimate_biomass_demand_entc(self,
        df_energy_trajectories: pd.DataFrame,
        vec_fuel_demand_electricity: np.ndarray,
        kludge_inflation_factor: float = 0.0,
        thresh_sum: float = 1e-7,
        **kwargs,
    ) -> np.ndarray:
        """Estimate the demand for biomass coming from ENTC. Returns vector of
            estimated biomass demand in configuration units.

        Function Arguments
        ------------------
        df_energy_trajectories : pd.DataFrame
            DataFrame containing trajectories used to estimate demand for 
            biomass in ENTC
        vec_fuel_demand_electricity : np.ndarray
            Vector (with same length as df_energy_trajectories.shape[0])
            containing total electricity demand from consumption sectors in
            configuration units
        attr_enfu : AttributeTable
            AttributeTable for Energy Fuels
        ind_biomass: int
            Index in Energy Fuels categories storing fuel_biomass
        ind_electricity : int
            Index in Energy Fuels categories storing fuel_electricity

        Keyword Arguments
        -----------------
        kludge_inflation_factor : float
            Inflate the estimate by 1 + kludge_inflation_factor; accounts for
            endogenous electricity demand.

            NOTE: This could be too low in regions with high amounts of fuel
            production; however, those regions rarely use large amounts of 
            biomass for fuel (especially in electricity production), and this is 
            expected to be a rare problem.
        """

        ##  INITIALIZATION OF MODEL ATTRIBUTES INFO

        # attribute table
        (
            cat_entc_biomass,
            ind_entc_biomass,
        ) = self.get_ind_entc_pp_biomass()

        """
        attr_entc = self.model_attributes.get_attribute_table(
            self.model_attributes.subsec_name_entc,
        )

        # get the powerplant category associated with biomass
        cat_entc_biomass = self.model_attributes.filter_keys_by_attribute(
            self.model_attributes.subsec_name_entc,
            {
                "electricity_generation_cat_fuel": unclean_category(self.model_enercons.cat_enfu_biomass)
            }
        )[0]

        ind_entc_biomass = attr_entc.get_key_value_index(cat_entc_biomass, )
        """

        # get model variables
        modvar_entc_efficiency = self.model_attributes.get_variable(
            self.modvar_entc_efficiency_factor_technology,
        )
        modvar_entc_msp = self.model_attributes.get_variable(
            self.modvar_entc_nemomod_min_share_production,
        )
        modvar_entc_rc = self.model_attributes.get_variable(
            self.modvar_entc_nemomod_residual_capacity,
        )

        # get some units managers
        um_power = self.model_attributes.get_unit("power")
        

        ##########################
        #    START ESTIMATION    #
        ##########################

        """ESTIMATION APPROACH:

            1.  Get residual capacity and estimate how much would be produced at 
                max (e_cap)
            2.  Using electricity required from consumption subsectors, 
                calculate residual MSP (e_res = 1 - total_msp_accounted)
            3.  Estimate e_msp as E_total*MSP_biomass (total electricity)
            4.  Set the estimate elementwise as:
                    min(max(e_cap, e_msp), e_msp + e_res)
        """

        ##  GET EFFICIENCY OF BIOMASS PLANT

        arr_efficiency_factors = self.model_attributes.extract_model_variable(
            df_energy_trajectories,
            modvar_entc_efficiency,
            all_cats_missing_val = 0.0,
            expand_to_all_cats = True,
            return_type = "array_base",
            var_bounds = (0, np.inf), 
        )

        vec_efficiciency_biomass = arr_efficiency_factors[:, ind_entc_biomass]
        

        ##  GET RESIDUAL CAPACITY OF BIOMASS
        #   - use this if MSP is 0 and the residual MSP (1 - total accounted)
        arr_residual_capacity = self.model_attributes.extract_model_variable(
            df_energy_trajectories,
            modvar_entc_rc,
            all_cats_missing_val = 0.0,
            expand_to_all_cats = True,
            return_type = "array_base",
        )

        # convert to GW to ensure can be converted to GWY
        units_power_intermediate = "gw"
        units_energy = self.model_attributes.get_energy_power_swap(
            units_power_intermediate, 
        )

        # get the scalars we'll use to convert
        scalar_energy = self.model_attributes.get_energy_equivalent(
            units_energy,
        )
        scalar_power = um_power.convert(
            modvar_entc_rc.attribute("unit_power"),
            units_power_intermediate,
        ) 

        # convert to the intermediate power units,
        #  which are then translated to annual equivalents, 
        #  and finally config units
        arr_residual_capacity *= scalar_power
        arr_residual_capacity *= scalar_energy

        # get the estimated capacity number
        vec_biomass_cap = arr_residual_capacity[:, ind_entc_biomass]

        
        ##  ESTIMATE MSP

        arr_msp = self.model_attributes.extract_model_variable(
            df_energy_trajectories,
            modvar_entc_msp,
            all_cats_missing_val = 0.0,
            expand_to_all_cats = True,
            return_type = "array_base",
            var_bounds = (0, 1),
        )

        # get indices to verify sum over (power plants)
        dict_cat_pp_to_cat_enfu, _ = self.get_dicts_tech_to_fuel()
        inds_check_pp = [
            self.attr_entc.get_key_value_index(x) 
            for x in dict_cat_pp_to_cat_enfu.keys()
        ]

        vec_sums = arr_msp[:, inds_check_pp].sum(axis = 1, )
        if (vec_sums.max() > 1 + thresh_sum) or (vec_sums.min() < 0):
            raise RuntimeError(f"Invalid {modvar_entc_msp.name} values found: sum must not exceed 1 or be below 0.")
        
        # get biomass residual potential and specified share of production
        vec_biomass_residual_potential = (1 - vec_sums)*vec_fuel_demand_electricity
        vec_biomass_msp = arr_msp[:, ind_entc_biomass]*vec_fuel_demand_electricity
        
        # build the estimate
        vec_estimate = np.max(
            np.array(
                [
                    vec_biomass_cap,
                    vec_biomass_msp
                ]
            ),
            axis = 0,
        )

        vec_estimate = np.min(
            np.array(
                [
                    vec_estimate,
                    vec_biomass_msp + vec_biomass_residual_potential
                ]
            ),
            axis = 0,
        )
        
        # inflate by inverse efficiency factor to get input fuel demand
        vec_estimate = np.nan_to_num(
            vec_estimate/vec_efficiciency_biomass,
            nan = 0.0,
            posinf = 0.0,
        )

        # inflate with kludge?
        if sf.isnumber(kludge_inflation_factor):
            vec_estimate *= (1 + kludge_inflation_factor)

        return vec_estimate
    


    def estimate_biomass_demand_fuelwood_noag(self,
        df_afolu_trajectories: pd.DataFrame,
        df_ippu_production: pd.DataFrame,
        convert_to_c: bool = False,
        unit_spec_mass: Union[str, 'ModelVariable', None] = None,
        **kwargs,
    ) -> Tuple[np.ndarray]:
        """Estimate the specified demand for mass of c removals in term of a 
            target model variable. Later gets adjusted if stock is not 
            available.
        
        Combines biomass energy demands from SCOE, INEN, and ENTC (as estimated) 
            and combines those. Returns a tuple of the form

            (
                vec_c_demand,                       # SCOE, INEN, and ENTC
                vec_c_demand_entc,                  # ENTC alone
                dict_subsec_to_fuel_demand_biomass, # estimate of biomass demand 
                                                    # by subsector in 
                                                    # configuration units
            )

        NOTE:
            - emissions from AG/LVST industrial use are estimated using GDP. 

        Function Arguments
        ------------------
        df_afolu_trajectories : pd.DataFrame
            DataFrame containing trajectories used to estimate removals
        df_ippu_production : np.ndarray
            DataFrame containing IPPU production estimates (from internal model
            run; will adjust later)
        attr_enfu : AttributeTable
            AttributeTable for Energy Fuels
        ind_biomass: int
            Index in Energy Fuels categories storing fuel_biomass
        ind_electricity : int
            Index in Energy Fuels categories storing fuel_electricity

        Keyword Arguments
        -----------------
        convert_to_c : bool
            Set to True to convert output to C. If True, can pass units via 
            kwargs to convert_fuelwood_to_biomass_c_equivalent()
        unit_spec_mass : Union[str, 'ModelVariable', None]
            Optional ModelVariable (MUST be a ModelVariable, not a string) or
            unit (str) to use for target mass units. If None, defaults to 
            configuration defaults
        kwargs :
            Passed to convert_fuelwood_to_biomass_c_equivalent()
        """
        ##  INITIALIZATION

        # get some model attribute related information
        modvar_ag = self.model_attributes.get_variable(self.modvar_agrc_yield, )
        modvar_lvst = self.model_attributes.get_variable(self.modvar_lvst_total_animal_mass, )

        # get some indices
        ind_enfu_biomass = self.ind_enfu_biomass
        ind_enfu_charcoal = self.ind_enfu_charcoal
        ind_enfu_electricity = self.attr_enfu.get_key_value_index(self.model_enercons.cat_enfu_electricity)


        ##  GET FUEL PRODUCTION BIOMASS USE
        
        # get the average iar for biomass to charcoal
        modvar_iar = self.model_attributes.get_variable(
            self.modvar_entc_fuelprod_input_activity_ratio_biomass
        )

        # extract the IAR, which is used to inflate the demand for charcoal into biomass removal demand
        field = modvar_iar.build_fields(
            category_restrictions = self.cat_entc_charcoal,
        )
        vec_iar = (
            np.zeros(df_afolu_trajectories.shape[0], )
            if field is None
            else df_afolu_trajectories[field].to_numpy()
        )

        
        ##  GET IMPORT/EXPORTS

        # CHECK ON USING 
        # project_enfu_production_and_demands()

        # needed to 
        arr_enfu_import_frac = self.model_attributes.extract_model_variable(
            df_afolu_trajectories,
            self.model_enercons.modvar_enfu_frac_fuel_demand_imported,
            expand_to_all_cats = True,
            return_type = "array_base",
            var_bounds = (0, 1),
        )

        arr_enfu_exports = self.model_attributes.extract_model_variable(
            df_afolu_trajectories,
            self.model_enercons.modvar_enfu_exports_fuel,
            expand_to_all_cats = True,
            return_type = "array_base",
            var_bounds = (0, np.inf),
        )


        ##  BUILD INPUT FOR EnergyConsumption

        # generate yield/lvst pop + production
        df_for_enercons = sf._concat_df(
            [
                df_afolu_trajectories.copy(),
                df_ippu_production,
            ], 
            axis = 1,
        )

        # set ag/lvst to 0 for now; will add later in project_integrated_land_use()
        df_for_enercons = modvar_ag.spawn_default_dataframe(
            df_base = df_for_enercons,
            fill_value = 0.0,
        )

        df_for_enercons = modvar_lvst.spawn_default_dataframe(
            df_base = df_for_enercons,
            fill_value = 0.0,
        )     


        # try to run the energy consumption model 
        try:
            df_energy_cons_out = self.model_enercons(df_for_enercons, )

        except Exception as e:
            raise RuntimeError(f"Running of EnergyConsumption model for biomass estimates failed with error: {e}")

        
        ##  GET ENERGY DEMANDS--WILL REQUIRE ESTIMATING ELECTRICITY DEMANDS FROM BIOMASS

        dict_subsec_to_modvar = dict(
            (k, v.get("energy_demand"))
            for k, v in (
                self
                .model_enercons
                .get_enfu_dict_subsectors_to_energy_variables()[0]
                .items()
            )
        )

        # initialize fuel demands
        dict_demand_out = {}
        vec_fuel_demand_biomass = 0
        vec_fuel_demand_charcoal = 0 #HERE12345
        vec_fuel_demand_electricity = 0

        for subsec_abv, modvar in dict_subsec_to_modvar.items():
            
            # check subsec; skip ENTC (estimated separately)
            subsec = self.model_attributes.get_subsector_attribute(
                subsec_abv, 
                "subsector", 
            )
            if (subsec == self.model_attributes.subsec_name_entc): continue

            # get energy demand for fuels
            arr_fuel_demand = self.model_attributes.extract_model_variable(#
                df_energy_cons_out,
                modvar,
                all_cats_missing_val = 0.0,
                extraction_logic = "all",
                expand_to_all_cats = True,
                return_type = "array_base",
            )

            # convert to config units for now
            arr_fuel_demand *= self.model_attributes.get_scalar(
                modvar, 
                return_type = "energy",
            )
            
            # add biomass and charcoal demands
            vec_fuel_demand_biomass += (
                arr_fuel_demand[:, ind_enfu_biomass]
                *(1 - arr_enfu_import_frac[:, ind_enfu_biomass])
            )
            vec_fuel_demand_biomass += (
                arr_fuel_demand[:, ind_enfu_charcoal]
                *vec_iar
                *(1 - arr_enfu_import_frac[:, ind_enfu_charcoal])
            )
            vec_fuel_demand_electricity += (
                arr_fuel_demand[:, ind_enfu_electricity]
                *(1 - arr_enfu_import_frac[:, ind_enfu_electricity])
            )

            # add to output dictionary
            dict_demand_out.update({subsec: vec_fuel_demand_biomass, })
    

        

        ##  ADD EXPORTS

        arr_enfu_exports *= self.model_attributes.get_scalar(
            self.model_enercons.modvar_enfu_exports_fuel,
            "energy",
        )

        # add to vars
        vec_fuel_demand_biomass += (
            arr_enfu_exports[:, ind_enfu_biomass]
            + arr_enfu_exports[:, ind_enfu_charcoal]*vec_iar
        )
        vec_fuel_demand_electricity += arr_enfu_exports[:, ind_enfu_electricity]


        ##  NEXT, GET ENTC AND DO CONVERSIONS

        # estimate ENTC and add to output dictionary
        vec_fuel_demand_biomass_entc = self.estimate_biomass_demand_entc(
            df_for_enercons,
            vec_fuel_demand_electricity,
            **kwargs,
        )
        dict_demand_out.update({
            self.model_attributes.subsec_name_entc: vec_fuel_demand_biomass_entc, 
        })

        # get biomass demand and return if not converting to C
        vec_fuel_demand_biomass_out = vec_fuel_demand_biomass + vec_fuel_demand_biomass_entc
        
        # convert to C and return
        vec_biomass_demand = self.convert_fuelwood_to_biomass_c_equivalent(
            df_afolu_trajectories,
            vec_fuel_demand_biomass_out,
            convert_to_c = convert_to_c,
            units_mass = unit_spec_mass,
            **kwargs,
        )

        # convert to C and return
        vec_biomass_demand_entc = self.convert_fuelwood_to_biomass_c_equivalent(
            df_afolu_trajectories,
            vec_fuel_demand_biomass_entc,
            convert_to_c = convert_to_c,
            units_mass = unit_spec_mass,
            **kwargs,
        )

        # ensure there is a dictionary is in same units as vec_c_demand and 
        # vec_c_demand_entc
        vec_scalars = np.nan_to_num(
            vec_biomass_demand/vec_fuel_demand_biomass_out,
            nan = 0.0,
            posinf = 0.0,
        )

        dict_biomass_demand_out = dict(
            (k, v*vec_scalars) for k, v in dict_demand_out.items()
        )


        ##  RETURN

        out = (
            vec_biomass_demand,
            vec_biomass_demand_entc,
            dict_demand_out,
            dict_biomass_demand_out,
        )

        return out
    
    

    def estimate_biomass_demand_for_hwp_and_fuelwood_removals(self,
        df_afolu_trajectories: pd.DataFrame,
        vec_rates_gdp: np.ndarray,
        convert_to_c: bool = False,
        units_mass_out: Union['ModelVariable', str, None] = None,
        **kwargs,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Estimate the demand for C from Harvested Wood Production (HWP) and 
            fuel wood removal. Estimates total C requirement in terms of 
            configuration Emissions Mass units (or other unit specified using
            `units_mass_out` kwarg).

        Returns a Tuple of the form
        
            (
                vec_frst_biomass_fuel,                    # includes INEN, ENTC, and 
                                                    #  SCOE
                vec_frst_biomass_fuel_entc,               # ENTC only
                vec_frst_biomass_paper,
                vec_frst_biomass_wood,
                dict_subsec_to_frst_c_demand_biomass,
                                                    # energy demand in terms of 
                                                    #  FRST C removals (bcl mass
                                                    #  units)
                dict_subsec_to_fuel_demand_biomass, # estimate of energy demand 
                                                    #  for biomass in 
                                                    #  configuration units by 
                                                    #  energy consumption 
                                                    #  subsector
            )

        Function Arguments
        ------------------
        df_afolu_trajectories : pd.DataFrame
            DataFrame containing trajectories used to estimate wood removals
        vec_rates_gdp : np.ndarray
            Vector giving rates of GDP growth in same order as 
            df_afolu_trajectories [length = n_rows(df_afolu_trajectories) - 1]
        dict_check_integrated_variables : Dict[str, List[str]]


        Keyword Arguments
        -----------------
        convert_to_c : bool
            Optional conversion to C equivalent
        units_mass_out : Union['ModelVariable', str, None]
            Units of mass for vec_frst_biomass_paper and vec_frst_biomass_wood. If None, it
            is assumed that the units are configuration units.
        **kwargs :
            Passed to estimate_biomass_demand_fuelwood_noag()
        """
        ## 

        # initialize some small checks and shorthands 
        # check_ippu = dict_check_integrated_variables.get(self.subsec_name_ippu)
        # check_scoe = dict_check_integrated_variables.get(self.subsec_name_scoe)
        modvar_demand_hwp = self.model_attributes.get_variable(
            self.model_ippu.modvar_ippu_demand_for_harvested_wood,
        )


        ##  ESTIMATE C DEMAND FROM HWP

        # IPPU components--initialize hwp vectors
        arr_frst_harvested_wood_industrial = 0.0
        vec_frst_biomass_paper = 0.0
        vec_frst_biomass_wood = 0.0
    

        # get projections of industrial wood and paper product demand
        ind_paper, ind_wood = self.get_ippu_inds_hwp()

        # production data
        _, dfs_ippu_harvested_wood = self.model_ippu.get_production_with_recycling_adjustment(
            df_afolu_trajectories, 
            vec_rates_gdp,
        )

        # get industrial production demand for HWP
        arr_frst_harvested_wood_industrial = self.model_attributes.extract_model_variable(#
            dfs_ippu_harvested_wood[1], 
            modvar_demand_hwp, 
            expand_to_all_cats = True,
            return_type = "array_base", 
        )

        vec_frst_biomass_paper = arr_frst_harvested_wood_industrial[:, ind_paper]
        vec_frst_biomass_wood = arr_frst_harvested_wood_industrial[:, ind_wood]


        # get C fraction of HWP
        if convert_to_c:
            vec_frst_dwp_frac_c = self.model_attributes.extract_model_variable(#
                df_afolu_trajectories,
                self.modvar_frst_frac_c_per_hwp,
                return_type = "array_base",
                var_bounds = (0, np.inf),
            )
            vec_frst_biomass_paper = vec_frst_biomass_paper*vec_frst_dwp_frac_c
            vec_frst_biomass_wood = vec_frst_biomass_wood*vec_frst_dwp_frac_c


        ##  DO UNIT CONVERSION

        # get target unit, and convert from IPPU production mass to unit mass
        um_mass = self.model_attributes.get_unit("mass")
        units_mass_out = self.get_units_from_specification(units_mass_out, "mass", )
        scalar = um_mass.convert(
            modvar_demand_hwp.attribute("unit_mass"),
            units_mass_out,
        )

        # update vecs out
        vec_frst_biomass_paper *= scalar
        vec_frst_biomass_wood *= scalar


        ##  GET REMOVALS OF FUELWOOD

        (
            vec_frst_biomass_fuel,
            vec_frst_biomass_fuel_entc,
            dict_subsec_to_fuel_demand_biomass,
            dict_subsec_to_frst_c_demand_biomass,
        ) = self.estimate_biomass_demand_fuelwood_noag(
            df_afolu_trajectories,
            dfs_ippu_harvested_wood[2],
            convert_to_c = convert_to_c,
            unit_spec_mass = units_mass_out,
            **kwargs,
        )


        out = (
            vec_frst_biomass_fuel,
            vec_frst_biomass_fuel_entc,
            vec_frst_biomass_paper,
            vec_frst_biomass_wood,
            dict_subsec_to_frst_c_demand_biomass,
            dict_subsec_to_fuel_demand_biomass,
        )   

        return out
    
    

    def estimate_lde_carrying_capacity_lvst(self,
        i: int,
        factor_lndu_yf_pasture_avg: float,
        vec_agrc_area: np.ndarray,
        vec_agrc_regression_b: np.ndarray,
        vec_agrc_regression_m: np.ndarray,
        vec_agrc_yield_factors: np.ndarray,
        vec_lndu_area: np.ndarray,
        vec_lvst_annual_feed_per_capita: np.ndarray,
        vec_lvst_dem: np.ndarray,
        iter_step: int = 100,
        mass_balance_adjustment: float = 1.0,
        method: str = _DEFAULT_LDE_SOLVER,
        vec_agrc_frac_imports_for_lvst: Union[np.ndarray, None] = None,
        verbose: bool = False,
        **kwargs,
    ) -> np.ndarray:
        """Get a vector of the estimated carrying capacity of livestock
            by maximizing the population of each livestock class (uniformly 
            scaling each population) while remaining feasible. See 
            self.run_lde() for a description of function and keyword arguments
        """
        ##  CHECK INPUT
        
        try:
            (
                sol, 
                _, 
                _,
            ) = self.run_lde(
                i,
                factor_lndu_yf_pasture_avg,
                vec_agrc_area,
                vec_agrc_regression_b,
                vec_agrc_regression_m,
                vec_agrc_yield_factors,
                vec_lndu_area,
                vec_lvst_annual_feed_per_capita,
                vec_lvst_dem,
                allow_new = False,
                iter_step = iter_step,
                for_carrying_capacity = True, 
                mass_balance_adjustment = mass_balance_adjustment,
                method = method,
                vec_agrc_frac_imports_for_lvst = vec_agrc_frac_imports_for_lvst,
                verbose = verbose,
            )

        except Exception as e:
            raise InfeasibleError(f"Unable to find solution for carrying capacity: {e}")


        ##  GET SCALING FACTOR FOR BASE POP

        scale_factor = sol.x[-1]
        vec_pop_cc = vec_lvst_dem*scale_factor

        mat = self.lde.display_as_matrix(sol.x, )
        vec_supply_cc = mat.sum(axis = 0, )

        out = (
            vec_pop_cc,
            vec_supply_cc,
        )

        return out
    


    def estimate_lde_carrying_capacity_lvst_deprecated(self,
        sol: Union['sco.OptimizeResult', np.ndarray],
        vec_lde_supply: np.ndarray,
        vec_lvst_pop_base: np.ndarray,
        bound_scalar_at_one: bool = True,
    ) -> np.ndarray:
        """Get a vector of the estimated carrying capacity of livestock
            given a dietary solution from the LDE. NOTE: DEPRECATED, REPLACED
            BY LP SOLUTION TO MAX POP.


        Function Arguments
        ------------------
        sol : Union[sco.OptimizeResult, np.ndarray]
            Solution from LDE. Can be specified as an OptimizeResult or 
            a matrix (lde.m x lde.n)
        vec_lde_supply : np.ndarray
            Vector of LDE supply feed bounds (mass)
        vec_lvst_pop_base : np.ndarray
            Vector of population demands use to solve LDE

        Keyword Arguments
        -----------------
        bound_scalar_at_one : bool
            Bound the scalar at one if carrying capacity is greater than 
            what is sourced? Prevents populations greater than what is 
            specified in original problem. If False, can allow for 
            carrying capacities to be greater than the problem 
            specification
        """
        ##  CHECK INPUT

        lde = self.lde
        mat_sol = self.get_lde_mat_from_sol(sol, )
        
        
        # get supply requested in the model
        vec_supply_requested = (
            lde
            .collapse_into_categories(mat_sol, )
            .sum(axis = 0, )
        )
        
        # get the supply available--ensure "new" are set to 0
        inds_imp = list(lde.dict_ind_to_imp_ind.values())
        inds_new = list(lde.dict_ind_to_new_ind.values())

        vec_lde_supply_avail = vec_lde_supply.copy()
        vec_lde_supply_avail[inds_new] = 0
        vec_lde_supply_avail = lde.collapse_into_categories(vec_lde_supply_avail, )

        # 
        vec_ratio_requested_to_avail = np.nan_to_num(
            vec_supply_requested/vec_lde_supply_avail,
            nan = 1.0,
        )
        
        # get population scalar
        scalar_pop = vec_ratio_requested_to_avail.max()
        scalar_pop = (
            max(scalar_pop, 1, )
            if bound_scalar_at_one
            else scalar_pop
        )
        
        # get estimates of population and supply used
        scalar_pop = 1/scalar_pop
        vec_out_pop = vec_lvst_pop_base*scalar_pop

        # get the supply used for carrying capacity scaling
        vec_out_cc_supply = vec_lde_supply.copy()
        vec_out_cc_supply[inds_imp] = 0
        vec_out_cc_supply[inds_new] = 0
        vec_out_cc_supply = vec_out_cc_supply*scalar_pop

        out = (
            vec_out_pop,
            vec_out_cc_supply,
        )

        return out



    def estimate_energy_demand_agrc_lvst(self,
        df_afolu_trajectories: pd.DataFrame, 
        arr_agrc_yield: np.ndarray,
        vec_lvst_aggregate_animal_mass: np.ndarray,
    ) -> np.ndarray:
        """Use INEN estimation functions for AGRC/LVST demands to estimate how 
            energy demands will change
        """
        
        ##  INITIALIZATION

        # get some model variables
        modvar_inen_prod = self.model_ippu.modvar_ippu_qty_total_production
        modvar_inen_prod = self.model_attributes.get_variable(modvar_inen_prod, )

        modvar_inen_prod_intensity = self.model_enercons.modvar_inen_en_prod_intensity_factor
        modvar_inen_prod_intensity = self.model_attributes.get_variable(modvar_inen_prod_intensity, )

        _, modvar_source_mass = self.get_modvars_for_unit_targets_ilu()
        _, modvar_target_mass = self.get_modvars_for_unit_targets_bcl()
        
        # extract arrays of fuel fractions
        dict_arrs_inen_frac_energy = self.model_attributes.get_multivariables_with_bounded_sum_by_category(
            df_afolu_trajectories,
            self.model_enercons.modvars_inen_list_fuel_fraction,
            1,
            force_sum_equality = True,
            msg_append = "Energy fractions by category do not sum to 1. See definition of dict_arrs_inen_frac_energy.",
        )


        ##  SET UP EMPTY PRODUCTION ARRAYS; WILL ADD IN BIOMASS DEMAND

        # necessary dictionary
        dict_inen_fuel_frac_to_eff_cat = self.model_enercons.build_dict_inen_fuel_frac_to_eff_cat()
        dict_inen_eff_cat_to_fuel_frac = sf.reverse_dict(dict_inen_fuel_frac_to_eff_cat, )

        # get empty arrays
        arr_inen_prod = self.model_attributes.extract_model_variable(
            modvar_inen_prod.spawn_default_dataframe(
                fill_value = 0.0,
                length = df_afolu_trajectories.shape[0],
            ),
            modvar_inen_prod, 
            expand_to_all_cats = True,
            return_type = "array_base", 
        )

        arr_inen_energy_consumption_intensity_prod = self.model_attributes.extract_model_variable(
            modvar_inen_prod_intensity.spawn_default_dataframe(
                fill_value = 0,
                length = df_afolu_trajectories.shape[0],
            ),
            modvar_inen_prod_intensity, 
            expand_to_all_cats = True,
            return_type = "array_base", 
        )

        self.vec_lvst_aggregate_animal_mass = vec_lvst_aggregate_animal_mass
        
        # get agricultural and livestock production + intensities 
        # (in terms of self.model_ippu.modvar_ippu_qty_total_production (mass) 
        # and self.modvar_inen_en_prod_intensity_factor (energy), respectively)
        (
            index_inen_agrc, 
            vec_inen_energy_intensity_agrc_lvst, 
            vec_inen_prod_agrc_lvst,
        ) = self.model_enercons.get_agrc_lvst_prod_and_intensity(
            df_afolu_trajectories, 
            arr_inen_agrc_prod = arr_agrc_yield,
            arr_inen_lvst_prod = vec_lvst_aggregate_animal_mass[..., None],
            modvar_mass_units_agrc = modvar_source_mass,
            modvar_mass_units_lvst = modvar_source_mass,
        )
        arr_inen_prod[:, index_inen_agrc] = vec_inen_prod_agrc_lvst
        

        # 1. energy consumption at time 0 due to production in terms of units modvar_ippu_qty_total_production
        # 2. then, add vec_inen_energy_intensity_agrc_lvst here because its mass is 
        #    already in terms of self.model_ippu.modvar_ippu_qty_total_production
        arr_inen_energy_consumption_intensity_prod *= self.model_attributes.get_variable_unit_conversion_factor(
            self.model_ippu.modvar_ippu_qty_total_production,
            modvar_inen_prod_intensity,
            "mass"
        )
        arr_inen_energy_consumption_intensity_prod[:, index_inen_agrc] += vec_inen_energy_intensity_agrc_lvst

        # project future consumption
        (
            _, 
            dict_inen_energy_consumption_prod,
        ) = self.model_enercons.project_energy_consumption_by_fuel_from_fuel_cats(
            df_afolu_trajectories,
            arr_inen_energy_consumption_intensity_prod[0],
            arr_inen_prod,
            self.model_enercons.modvar_inen_demscalar,
            self.model_enercons.modvar_enfu_efficiency_factor_industrial_energy,
            dict_arrs_inen_frac_energy,
            dict_inen_fuel_frac_to_eff_cat,
        )

        
        ##  TOTAL BIOMASS CONSUMPTION IS THEN AVAILABLE FROM dict_inen_energy_consumption_prod

        vec_consumption_biomass = dict_inen_energy_consumption_prod.get(
            dict_inen_eff_cat_to_fuel_frac.get(self.model_enercons.cat_enfu_biomass, )
        ) 

        vec_consumption_biomass = (
            np.zeros(df_afolu_trajectories.shape[0], )
            if vec_consumption_biomass is None
            else vec_consumption_biomass.sum(axis = 1, )
        )

        # convert from energy units to mass units
        vec_consumption_biomass = self.convert_fuelwood_to_biomass_c_equivalent(
            df_afolu_trajectories,
            vec_consumption_biomass,
            convert_to_c = False,
            units_energy = modvar_inen_prod_intensity,
            units_mass = modvar_target_mass,
        )


        return vec_consumption_biomass
    


    def evl_support_get_c_stock_mass_var_info(self,
        ledger: bcl.BiomassCarbonLedger,
        modvar: Union[str, 'ModelVariable'],
        #vec_frst_frac_dm: np.ndarray, HERE123 -- this can be removed
    ) -> Tuple:
        """In support of self.extract_variables_from_ledger(), get the 
            ModelVariable, spawned array, and scalar (mass only) that maps
            ledger units to output variable units. Returns a tuple of

            (
                array,      # array of C in terms of BCL mass
                modvar,     #
                scalar      # scalar used to convert to target mass 
            )

            Returns 
        """

        matt = self.model_attributes
        _, modvar_bcl_mass = self.get_modvars_for_unit_targets_bcl()

        # get variable and scalar
        modvar = matt.get_variable(modvar, )
        scalar = (
            matt.get_variable_unit_conversion_factor(
                modvar_bcl_mass,
                modvar,
                "mass",
            )
            if modvar.attribute("unit_mass") is not None
            else matt.get_scalar(modvar_bcl_mass, "mass")
        )

        # spawn a df, then fill from ledger variable
        arr_out = matt.extract_model_variable(
            modvar.spawn_default_dataframe(
                length = ledger.n_tp, 
            ),
            modvar,
            expand_to_all_cats = True, 
            return_type = "array_base",
        )

        """
        # multiply by fraction of dry matter that is C
        arr_out = (
            sf.do_array_mult(arr_out, vec_frst_frac_dm)
            if len(arr_out.shape) == 2
            else arr_out*vec_frst_frac_dm
        )
        """

        out = (
            arr_out,
            modvar,
            scalar,
        )

        return out
    


    def extract_lvars_c_stock_ag_by_type(self,
        ind_m: int,
        inds_ps: np.ndarray,
        ledger: bcl.BiomassCarbonLedger,
        ledger_mangroves: bcl.BiomassCarbonLedger,
        vec_frst_frac_dm: np.ndarray,
    ) -> pd.DataFrame:
        """Extract total above ground C stock by type from each ledger
        """
        # get 
        (
            arr_frst_c_stock_ag,
            modvar_frst_c_stock_ag,
            scalar_frst_c_stock_ag,
        ) = self.evl_support_get_c_stock_mass_var_info(
            ledger, 
            self.modvar_frst_c_stock_ag, 
            # vec_frst_frac_dm
        )

        # assign to applicable rows and convert to C
        arr_frst_c_stock_ag[:, inds_ps] = ledger.arr_total_biomass_c_ag_starting.copy()
        arr_frst_c_stock_ag[:, ind_m] = ledger_mangroves.arr_total_biomass_c_ag_starting[:, 1].copy()

        arr_frst_c_stock_ag = sf.do_array_mult(
            arr_frst_c_stock_ag,
            vec_frst_frac_dm,
        )

        # add to output data frame (scale here so array can be used for total)
        df_out = self.model_attributes.array_to_df(
            arr_frst_c_stock_ag*scalar_frst_c_stock_ag, 
            modvar_frst_c_stock_ag,
            reduce_from_all_cats_to_specified_cats = True,
        )

        out = (df_out,  arr_frst_c_stock_ag, )

        return out



    def extract_lvars_c_stock_ag_young(self,
        ind_m: int,
        ind_s: np.ndarray,
        ledger: bcl.BiomassCarbonLedger,
        ledger_mangroves: bcl.BiomassCarbonLedger,
        vec_frst_frac_dm: np.ndarray,
    ) -> pd.DataFrame:
        """Extract total above ground C stock by type in young forests from 
            each ledger
        """
        # get 
        (
            arr_frst_c_stock_young_ag,
            modvar_frst_c_stock_young_ag,
            scalar_frst_c_stock_young_ag,
        ) = self.evl_support_get_c_stock_mass_var_info(
            ledger, 
            self.modvar_frst_c_stock_young_ag, 
        )

        # assign to applicable rows and convert to C
        arr_frst_c_stock_young_ag[:, ind_s] = ledger.vec_young_biomass_c_ag_starting.copy()
        arr_frst_c_stock_young_ag[:, ind_m] = ledger_mangroves.vec_young_biomass_c_ag_starting.copy()

        arr_frst_c_stock_young_ag = sf.do_array_mult(
            arr_frst_c_stock_young_ag,
            vec_frst_frac_dm,
        )

        # add to output data frame (scale here so array can be used for total)
        df_out = self.model_attributes.array_to_df(
            arr_frst_c_stock_young_ag*scalar_frst_c_stock_young_ag, 
            modvar_frst_c_stock_young_ag,
            reduce_from_all_cats_to_specified_cats = True,
        )

        out = (df_out,  arr_frst_c_stock_young_ag, )

        return out



    def extract_lvars_c_stock_bg_by_type(self,
        ind_m: int,
        inds_ps: np.ndarray,
        ledger: bcl.BiomassCarbonLedger,
        ledger_mangroves: bcl.BiomassCarbonLedger,
        vec_frst_frac_dm: np.ndarray,
    ) -> pd.DataFrame:
        """Extract total below-ground C stock by type from each ledger
        """
        (
            arr_frst_c_stock_bg,
            modvar_frst_c_stock_bg,
            scalar_frst_c_stock_bg,
        ) = self.evl_support_get_c_stock_mass_var_info(
            ledger, 
            self.modvar_frst_c_stock_bg, 
            #vec_frst_frac_dm,
        )

        # get from ledger and convert to C
        arr_frst_c_stock_bg[:, inds_ps] = ledger.arr_total_biomass_c_bg_starting.copy()
        arr_frst_c_stock_bg[:, ind_m] = ledger_mangroves.arr_total_biomass_c_bg_starting[:, 1].copy()

        arr_frst_c_stock_bg = sf.do_array_mult(
            arr_frst_c_stock_bg,
            vec_frst_frac_dm,
        )

        # add to output data frame (scale here so array can be used for total)
        df_out = self.model_attributes.array_to_df(
            arr_frst_c_stock_bg*scalar_frst_c_stock_bg, 
            modvar_frst_c_stock_bg,
            reduce_from_all_cats_to_specified_cats = True,
        )

        out = (df_out,  arr_frst_c_stock_bg, )

        return out



    def extract_lvars_c_stock_bg_young(self,
        ind_m: int,
        ind_s: np.ndarray,
        ledger: bcl.BiomassCarbonLedger,
        ledger_mangroves: bcl.BiomassCarbonLedger,
        vec_frst_frac_dm: np.ndarray,
    ) -> pd.DataFrame:
        """Extract total below-ground C stock by type in young forests from 
            each ledger
        """
        (
            arr_frst_c_stock_young_bg,
            modvar_frst_c_stock_young_bg,
            scalar_frst_c_stock_young_bg,
        ) = self.evl_support_get_c_stock_mass_var_info(
            ledger, 
            self.modvar_frst_c_stock_young_bg, 
            #vec_frst_frac_dm,
        )

        # get from ledger and convert to C
        arr_frst_c_stock_young_bg[:, ind_s] = ledger.vec_young_biomass_c_bg_starting.copy()
        arr_frst_c_stock_young_bg[:, ind_m] = ledger_mangroves.vec_young_biomass_c_bg_starting.copy()

        arr_frst_c_stock_young_bg = sf.do_array_mult(
            arr_frst_c_stock_young_bg,
            vec_frst_frac_dm,
        )

        # add to output data frame (scale here so array can be used for total)
        df_out = self.model_attributes.array_to_df(
            arr_frst_c_stock_young_bg*scalar_frst_c_stock_young_bg, 
            modvar_frst_c_stock_young_bg,
            reduce_from_all_cats_to_specified_cats = True,
        )

        out = (df_out,  arr_frst_c_stock_young_bg, )

        return out
    


    def extract_lvars_c_stock_decomposition(self,
        ind_m: int,
        inds_ps: np.ndarray,
        ledger: bcl.BiomassCarbonLedger,
        ledger_mangroves: bcl.BiomassCarbonLedger,
        vec_frst_frac_dm: np.ndarray,
    ) -> pd.DataFrame:
        """Extract total above ground C stock by type from each ledger
        """
        (
            _,
            modvar_frst_c_stock_decomposition,
            scalar_frst_c_stock_decomposition,
        ) = self.evl_support_get_c_stock_mass_var_info(
            ledger, 
            self.modvar_frst_c_stock_decomposition,
            #vec_frst_frac_dm,
        )
        
        # build vector
        vec_frst_c_stock_decomposition = ledger.arr_biomass_c_ag_lost_dom.sum(axis = 1, )
        vec_frst_c_stock_decomposition += ledger.arr_biomass_c_bg_lost_dom.sum(axis = 1, )
        vec_frst_c_stock_decomposition += ledger_mangroves.arr_biomass_c_ag_lost_dom[:, 1]
        vec_frst_c_stock_decomposition += ledger_mangroves.arr_biomass_c_bg_lost_dom[:, 1]
        vec_frst_c_stock_decomposition *= vec_frst_frac_dm

        # add to output data frame
        df_out = self.model_attributes.array_to_df(
            vec_frst_c_stock_decomposition*scalar_frst_c_stock_decomposition, 
            modvar_frst_c_stock_decomposition,
        )
        
        return df_out
    


    def extract_lvars_c_stock_removals(self,
        ind_m: int,
        inds_ps: np.ndarray,
        ledger: bcl.BiomassCarbonLedger,
        ledger_mangroves: bcl.BiomassCarbonLedger,
        vec_frst_frac_dm: np.ndarray,
    ) -> pd.DataFrame:
        """Extract total above ground C stock by type from each ledger
        """
        (
            _,
            modvar_frst_c_stock_removals,
            scalar_frst_c_stock_removals,
        ) = self.evl_support_get_c_stock_mass_var_info(
            ledger, 
            self.modvar_frst_c_stock_removals,
            #vec_frst_frac_dm,
        )

        # get from ledgers
        vec_frst_c_stock_removals = ledger.vec_total_removals_met.copy()
        vec_frst_c_stock_removals += ledger_mangroves.vec_total_removals_met.copy()

        # add to output data frame
        df_out = self.model_attributes.array_to_df(
            vec_frst_frac_dm*vec_frst_c_stock_removals*scalar_frst_c_stock_removals,
            modvar_frst_c_stock_removals,
        )

        return df_out
    


    def extract_lvars_c_stock_total(self,
        arr_frst_c_stock_ag: np.ndarray,
        arr_frst_c_stock_bg: np.ndarray,
        ledger: bcl.BiomassCarbonLedger,
        vec_frst_frac_dm: np.ndarray,
    ) -> pd.DataFrame:
        """Extract total above ground C stock by type from each ledger
        """
        (
            _,
            modvar_frst_c_stock_total,
            scalar_frst_c_stock_total,
        ) = self.evl_support_get_c_stock_mass_var_info(
            ledger, 
            self.modvar_frst_c_stock_total,
            # vec_frst_frac_dm,
        )

        # add C stock here--no need to convert to DM since ag and bg are already in terms of c
        vec_total_c_stock = arr_frst_c_stock_ag.sum(axis = 1, ) + arr_frst_c_stock_bg.sum(axis = 1, )

        # add to output data frame
        df_out = self.model_attributes.array_to_df(
            vec_total_c_stock*scalar_frst_c_stock_total, 
            modvar_frst_c_stock_total,
        )

        return df_out
    



    def extract_lvars_emission_co2_conversion(self,
        arrs_conversion: np.ndarray,
        modvar_target: Union[str, 'ModelVariable'],
        vec_frst_frac_dm: np.ndarray,
    ) -> pd.DataFrame:
        """Extract total above ground C stock by type from each ledger
        """
        scalar = self.extract_lvars_support_get_scalar(modvar_target, )
        
        # multiply each array by dry matter fraction C, the C -> CO2 factor, and the units scalar
        arrs_out = arrs_conversion.copy()*self.factor_c_to_co2*scalar
        for i in range(arrs_out.shape[0]):
            arrs_out[i] *= vec_frst_frac_dm[i]
       
        df_out = self.format_transition_matrix_as_input_dataframe(
            arrs_out,
            exclude_time_period = True,
            modvar = modvar_target,
        )
        
        return df_out
    


    def extract_lvars_emission_co2_conversion_away(self,
        arr_conversion_away: np.ndarray,
        modvar_target: Union[str, 'ModelVariable'],
        vec_frst_frac_dm: np.ndarray,
    ) -> pd.DataFrame:
        """Extract total above ground C stock by type from each ledger
        """
        scalar = self.extract_lvars_support_get_scalar(modvar_target, )
        
        # multiply the array by dry matter fraction C, the C -> CO2 factor, and the units scalar
        arrs_out = self.factor_c_to_co2*scalar*sf.do_array_mult(
            arr_conversion_away,
            vec_frst_frac_dm,
        )

        df_out = self.model_attributes.array_to_df(
            arrs_out,
            modvar_target,
            reduce_from_all_cats_to_specified_cats = True,
        )
        
        return df_out
    


    def extract_lvars_emission_co2_decomposition(self,
        ind_m: int,
        inds_ps: np.ndarray,
        ledger: bcl.BiomassCarbonLedger,
        ledger_mangroves: bcl.BiomassCarbonLedger,
        vec_frst_frac_dm: np.ndarray,
    ) -> pd.DataFrame:
        """Extract total above ground C stock by type from each ledger
        """
        (
            arr_frst_emissions_co2_decomposition,
            modvar_frst_emissions_co2_decomposition,
            scalar_frst_emissions_co2_decomposition,
        ) = self.evl_support_get_c_stock_mass_var_info(
            ledger, 
            self.modvar_frst_emissions_co2_decomposition,
            #vec_frst_frac_dm,
        )

        # get primary/secondary forest above- and below-ground from ledgers
        arr_frst_emissions_co2_decomposition[:, inds_ps] = ledger.arr_biomass_c_ag_lost_dom.copy()
        arr_frst_emissions_co2_decomposition[:, inds_ps] += ledger.arr_biomass_c_bg_lost_dom.copy()
        arr_frst_emissions_co2_decomposition[:, ind_m] = ledger_mangroves.arr_biomass_c_ag_lost_dom[:, 1].copy()
        arr_frst_emissions_co2_decomposition[:, ind_m] += ledger_mangroves.arr_biomass_c_bg_lost_dom[:, 1].copy()

        # multiply by C fraction dry matter and then convert C to CO2
        arr_frst_emissions_co2_decomposition = sf.do_array_mult(
            arr_frst_emissions_co2_decomposition,
            vec_frst_frac_dm,
        )
        scalar_apply = scalar_frst_emissions_co2_decomposition*self.factor_c_to_co2

        # add to output data frame
        df_out = self.model_attributes.array_to_df(
            arr_frst_emissions_co2_decomposition*scalar_apply, 
            modvar_frst_emissions_co2_decomposition,
            reduce_from_all_cats_to_specified_cats = True,
        )
        
        
        return df_out
    


    def extract_lvars_emission_co2_removals_fuelwood(self,
        ind_m: int,
        inds_ps: np.ndarray,
        ledger: bcl.BiomassCarbonLedger,
        ledger_mangroves: bcl.BiomassCarbonLedger,
        vec_frst_frac_dm: np.ndarray,
        vec_biomass_removals_fuelwood: np.ndarray,
    ) -> pd.DataFrame:
        """Extract total above ground C stock by type from each ledger
        """
        (
            _,
            modvar_frst_co2_removals_fuelwood,
            scalar_frst_co2_removals_fuelwood,
        ) = self.evl_support_get_c_stock_mass_var_info(
            ledger, 
            self.modvar_frst_emissions_co2_fuelwood_removals,
        )

        # get C removals
        vec_removals_c = vec_biomass_removals_fuelwood*vec_frst_frac_dm
        vec_emissions_co2 = vec_removals_c*self.factor_c_to_co2
        
        # add to output data frame
        df_out = self.model_attributes.array_to_df(
            vec_emissions_co2*scalar_frst_co2_removals_fuelwood,
            modvar_frst_co2_removals_fuelwood,
        )

        return df_out
    


    def extract_lvars_emission_co2_sequestration(self,
        ind_m: int,
        inds_ps: np.ndarray,
        ledger: bcl.BiomassCarbonLedger,
        ledger_mangroves: bcl.BiomassCarbonLedger,
        vec_frst_frac_dm: np.ndarray,
    ) -> pd.DataFrame:
        """Extract total above ground C stock by type from each ledger
        """
        (
            arr_frst_emissions_co2_sequestration,
            modvar_frst_emissions_co2_sequestration,
            scalar_frst_emissions_co2_sequestration,
        ) = self.evl_support_get_c_stock_mass_var_info(
            ledger, 
            self.modvar_frst_emissions_co2_sequestration,
            #vec_frst_frac_dm,
        )
        
        # get from ledger
        arr_frst_emissions_co2_sequestration[:, inds_ps] = ledger.arr_biomass_c_total_growth.copy()
        arr_frst_emissions_co2_sequestration[:, ind_m] = ledger_mangroves.arr_biomass_c_total_growth[:, 1].copy()

        # multiply by C fraction dry matter and then convert C to CO2
        arr_frst_emissions_co2_sequestration = sf.do_array_mult(
            arr_frst_emissions_co2_sequestration,
            vec_frst_frac_dm,
        )
        scalar_apply = scalar_frst_emissions_co2_sequestration*self.factor_c_to_co2

        # add to output data frame; multiply negative one to represent CO2 squestration/removal
        df_out = self.model_attributes.array_to_df(
            -1*arr_frst_emissions_co2_sequestration*scalar_apply, 
            modvar_frst_emissions_co2_sequestration,
            reduce_from_all_cats_to_specified_cats = True,
        )

        
        return df_out
    


    def extract_lvars_support_get_scalar(self,
        modvar_target: Union[str, 'ModelVariable'],
    ) -> float:
        """Get units scalar for extract_lvars_emission_co2_conversion() and
            extract_lvars_emission_co2_conversion_away() functions.
        """
        # get model variables and units of mass for target
        _, modvar_units_source = self.get_modvars_for_unit_targets_ilu()
        modvar_target = self.model_attributes.get_variable(modvar_target, )
        units_mass = modvar_target.attribute("unit_mass")

        if units_mass is None:
            scalar = self.model_attributes.get_scalar(
                modvar_units_source,
                "mass",
            )

            return scalar
        
        scalar = self.model_attributes.get_variable_unit_conversion_factor(
            modvar_units_source,
            modvar_target,
            "mass",
        )

        return scalar
    


    def extract_variables_from_ledger(self,
        df_afolu_trajectories: pd.DataFrame,
        arrs_lndu_land_conv_agb: np.ndarray,
        arrs_lndu_land_conv_bgb: np.ndarray,
        arrs_lndu_emissions_conv_agb_matrices: np.ndarray,
        arrs_lndu_emissions_conv_bgb_matrices: np.ndarray,
        vec_agrc_rfu_passed_to_energy_bcl_fwe_terms: np.ndarray,
        vec_biomass_demands_total: np.ndarray,
        vec_biomass_hwp_paper: np.ndarray,
        vec_biomass_hwp_wood: np.ndarray,
        ledger: bcl.BiomassCarbonLedger,
        ledger_mangroves: bcl.BiomassCarbonLedger,
    ) -> pd.DataFrame:
        """Retrieve key variables from the ledger, including:

            * self.modvar_frst_c_stock_ag
            * self.modvar_frst_c_stock_bg
            * self.modvar_frst_c_stock_decomposition
            * self.modvar_frst_c_stock_removals
            * self.modvar_frst_c_stock_total
            * self.modvar_frst_emissions_co2_decomposition
            * self.modvar_frst_emissions_co2_sequestration

        Function Arguments
        ------------------
        df_afolu_trajectories : pd.DataFrame
            Input fields for AFOLU model
            Pass fields for mangroves here (not dealt with in Ledger)
        arrs_lndu_land_conv_agb: np.ndarray
            Arrays of above-ground biomass conversion totals (T x N), where each 
            column are total biomass loss from converting away from that type
        arrs_lndu_land_conv_bgb: np.ndarray
            Arrays of below-ground biomass conversion totals (T x N), where each 
            column are total biomass loss from converting away from that type
        arrs_lndu_emissions_conv_agb_matrice: np.ndarrays
            Arrays of biomass conversion totals (T x N x N), where each entry is
            a matrix and the value at i, j is the total above-ground biomass 
            loss from converting from i to j
        arrs_lndu_emissions_conv_bgb_matrices: np.ndarray
            Arrays of biomass conversion totals (T x N x N), where each entry is
            a matrix and the value at i, j is the total below-ground biomass 
            loss from converting from i to j
        vec_biomass_demands_total : np.ndarray
            Vector of total removal demands for biomass from forests in terms of
            BCL mass; everything not from HWP is assumed to be fuelwood
        vec_biomass_hwp_paper : np.ndarray
            Vector of paper demand (HWP) for biomass in terms of BCL mass
        vec_biomass_hwp_wood : np.ndarray
            Vector of wood demand (HWP) for biomass in terms of BCL mass
        ledger : BiomassCarbonLedger
            ledger_mangroves storing data for primary and secondary forest
        ledger : BiomassCarbonLedger
            BiomassCarbonLedger storing data for mangrove forests
        """
        
        ##  INITIALIZATION

        df_return = []
        ind_m = self.ind_frst_mang
        ind_s = self.ind_frst_scnd
        inds_ps = [self.ind_frst_prim, self.ind_frst_scnd]
        
        # get BCL mass modvar
        _, modvar_bcl_mass = self.get_modvars_for_unit_targets_bcl()

        # get the carbon fraction dry matter (copy since it's used extensively)
        # and scalar for biomass demands
        vec_frst_frac_dm = self.arrays_frst.arr_frst_frac_c_per_dm.copy()
        (
            vec_biomass_scalar_fw_for_adjustment,
            vec_biomass_scalar_hwp_for_adjustment,
            _,
            _,
            vec_removals_fw,
            vec_removals_hwp,
        ) = self.get_bcl_biomass_scalar_vec(
            ledger, 
            vec_agrc_rfu_passed_to_energy_bcl_fwe_terms,
        )

        # some default args to pass to most functions
        args_default = (
            ind_m,
            inds_ps,
            ledger,
            ledger_mangroves,
            vec_frst_frac_dm,
        )
        args_default_young_stock = (
            ind_m,
            ind_s,
            ledger,
            ledger_mangroves,
            vec_frst_frac_dm,
        )


        ##  BUILD IN ORDER

        # 1. above ground C stock by type
        df_ag_c, arr_frst_c_stock_ag = self.extract_lvars_c_stock_ag_by_type(*args_default, )
        df_return.append(df_ag_c, )


        # 2. above ground C stock in young forests
        df_young_ag_c, _ = self.extract_lvars_c_stock_ag_young(*args_default_young_stock, )
        df_return.append(df_young_ag_c, )


        # 3. below-ground C stock by type
        df_bg_c, arr_frst_c_stock_bg = self.extract_lvars_c_stock_bg_by_type(*args_default, )
        df_return.append(df_bg_c, )


        # 4. below ground C stock in young forests
        df_young_bg_c, _ = self.extract_lvars_c_stock_bg_young(*args_default_young_stock, )
        df_return.append(df_young_bg_c, )


        # 5. total C stock at start of each period (young forests are already included in these vars)
        df_c_total = self.extract_lvars_c_stock_total(
            arr_frst_c_stock_ag,
            arr_frst_c_stock_bg,
            ledger,
            vec_frst_frac_dm,
        )
        df_return.append(df_c_total, )


        # 6. total C stock loss from decomposition
        df_c_decomp = self.extract_lvars_c_stock_decomposition(*args_default, )
        df_return.append(df_c_decomp, )


        # 7. total CO2 emissions from decomposition
        df_co2_decomp = self.extract_lvars_emission_co2_decomposition(*args_default, )
        df_return.append(df_co2_decomp, )
    

        # 8. total C stock removals met
        df_c_removals = self.extract_lvars_c_stock_removals(*args_default, )
        df_return.append(df_c_removals, )

        
        # 9. get CO2 sequestration in new biomass
        df_co2_seq = self.extract_lvars_emission_co2_sequestration(*args_default, )
        df_return.append(df_co2_seq, )


        # 10. get CO2 conversion emissions in above-ground biomass
        df_co2_conv_agb = self.extract_lvars_emission_co2_conversion(
            arrs_lndu_emissions_conv_agb_matrices,
            self.modvar_lndu_emissions_co2_conv_ag,   
            vec_frst_frac_dm,
        )
        df_return.append(df_co2_conv_agb, )


        # 11. get CO2 conversion emissions in above-ground biomass
        df_co2_conv_bgb = self.extract_lvars_emission_co2_conversion(
            arrs_lndu_emissions_conv_bgb_matrices,
            self.modvar_lndu_emissions_co2_conv_bg,
            vec_frst_frac_dm,
        )
        df_return.append(df_co2_conv_bgb, )


        # 12. get CO2 conversion away emissions in above-ground biomass
        df_co2_conv_away_agb = self.extract_lvars_emission_co2_conversion_away(
            arrs_lndu_land_conv_agb,
            self.modvar_lndu_emissions_co2_conv_ag_away,
            vec_frst_frac_dm,
        )
        df_return.append(df_co2_conv_away_agb, )


        # 13. get CO2 conversion away emissions in above-ground biomass
        df_co2_conv_away_bgb = self.extract_lvars_emission_co2_conversion_away(
            arrs_lndu_land_conv_bgb,
            self.modvar_lndu_emissions_co2_conv_bg_away,
            vec_frst_frac_dm,
        )
        df_return.append(df_co2_conv_away_bgb, )
        

        # 14. get CO2 emissions from fuelwood removals
        df_co2_removals_fuelwood = self.extract_lvars_emission_co2_removals_fuelwood(
            *args_default,
            vec_removals_fw,
        )
        df_return.append(df_co2_removals_fuelwood, )

        # 15. CO2 Emissions from HWP
        # ACCOUNTING NOTE: These should not be part of the emission total yet; 
        #                       have to ensure they they are not being double
        #                       counted against removals
        vec_denom = vec_biomass_hwp_paper + vec_biomass_hwp_wood
        df_return.extend(
            self.get_emissions_co2_from_hwp(
                df_afolu_trajectories, 
                vec_biomass_hwp_paper*vec_biomass_scalar_hwp_for_adjustment,
                vec_biomass_hwp_wood*vec_biomass_scalar_hwp_for_adjustment,
                units_mass = modvar_bcl_mass,
            )
        )

        return df_return
    
    

    def get_agrc_cropland_area(self,
        df_land_use: Union[np.ndarray, pd.DataFrame],
        df_agrc_frac_cropland: Union[np.ndarray, pd.DataFrame],
    ) -> np.ndarray:
        """Get np.ndarray of agricultural cropland areas
        """

        field_crop_array = self.model_attributes.build_variable_fields(
            self.modvar_lndu_area_by_cat, 
            restrict_to_category_values = self.cat_lndu_crop,
        )
    
        # get total area of cropland
        vec_cropland_area = (
            df_land_use[field_crop_array].to_numpy()
            if isinstance(df_land_use, pd.DataFrame)
            else df_land_use[:, self.ind_lndu_crop]
        )

        # fraction of cropland and area
        arr_agrc_frac_cropland_area = (
            self.check_cropland_fractions(
                df_agrc_frac_cropland, 
                "calculated", 
            )
            if isinstance(df_agrc_frac_cropland, pd.DataFrame)
            else df_agrc_frac_cropland
        )

        # get crop area
        arr_agrc_crop_area = sf.do_array_mult(
            arr_agrc_frac_cropland_area,
            vec_cropland_area,
        )

        return arr_agrc_crop_area



    def get_agrc_variables_additional(self,
        df_agrc_frac_cropland: pd.DataFrame,
        df_land_use: pd.DataFrame,
    ) -> List[pd.DataFrame]:
        """Get emissions in AGRC from:
            
            * Emissions:
                - Pos/Neg CO2 emissions from residues
                - Biomass increase/loss (woody biomass)
                - CH4 from decomposition 
                - CH4/N2O from residue burning 
            * Other variables:
                - Quantity of residues by pathway and crop type
        """

        ##  INITIALIZATION

        # ilu area units (df_land_use)
        modvar_ilu_area, _ = self.get_modvars_for_unit_targets_ilu()
        
        # scalar to convert areas
        scalar_lndu_ilu_area_to_output_area = self.model_attributes.get_scalar(
            modvar_ilu_area, 
            "area",
        )

        
        ##  CALCULATIONS

        # get the area of crop types
        arr_agrc_crop_area = self.get_agrc_cropland_area(
            df_land_use,
            df_agrc_frac_cropland,
        )
       
        # unit-corrected emission factors - ch4
        arr_agrc_ef_ch4 = (
            self.arrays_agrc.arr_agrc_ef_ch4_crop_decomposition
            *self.model_attributes.get_variable_unit_conversion_factor(
                modvar_ilu_area,
                self.modvar_agrc_ef_ch4_crop_decomposition,
                "area",
            )
        )

        # biomass
        arr_agrc_ef_co2_biomass = (
            self.arrays_agrc.arr_agrc_ef_co2_biomass
            * self.model_attributes.get_variable_unit_conversion_factor(
                modvar_ilu_area,
                self.modvar_agrc_ef_co2_biomass,
                "area",
            )
        )

        
        ##  BUILD OUTPUT DATAFRAME

        # initialize with emissins from co2 residues (used for tracking)
        df_out = self.get_agrc_emissions_co2_residues_posneg()

        df_out += [
            self.model_attributes.array_to_df(
                arr_agrc_crop_area*scalar_lndu_ilu_area_to_output_area, 
                self.modvar_agrc_area_crop
            ),
            self.model_attributes.array_to_df(
                arr_agrc_ef_ch4*arr_agrc_crop_area, 
                self.modvar_agrc_emissions_ch4_rice, 
                reduce_from_all_cats_to_specified_cats = True
            ),
            self.model_attributes.array_to_df(
                arr_agrc_ef_co2_biomass*arr_agrc_crop_area, 
                self.modvar_agrc_emissions_co2_woody_biomass, 
                reduce_from_all_cats_to_specified_cats = True
            )
        ]

        # add in biomass burning
        df_out += self.get_agrc_emissions_residue_burning()

        # add in 
        df_out += self.get_agrc_residue_output_pathways()

        return df_out
    


    def get_agrc_emissions_co2_residues_posneg(self,
    ) -> List[pd.DataFrame]:
        """Get emissions associated with total residues. Excludes emissions 
            associated with residue use in energy, since that is handled in 
            Energy.

            Positive--losses from burning, feed, and field.
            Negative--sequestration from growth (all residues)

            Negative = (
                -Positive - Residues for Energy
            )
        """

        ##  INITIALIZATION

        # unit model variables to use for converting residues
        _, modvar_ilu_mass = self.get_modvars_for_unit_targets_ilu()

        # get model variables for extraction
        modvar_agrc_emit = self.modvar_agrc_emissions_co2_residues_annual
        modvar_agrc_seq = self.modvar_agrc_emissions_co2_residues_annual_sequestration


        ##  GET DM FRAC C AND SCALARS 

        # get scalars
        scalar = self.model_attributes.get_scalar(modvar_ilu_mass, "mass", )
        vec_frac_dm = self.arrays_frst.arr_frst_frac_c_per_dm
        vec_scalar = scalar*vec_frac_dm*self.factor_c_to_co2

        
        ##  EMISSIONS AND SEQUESTRATION

        # emissions--don't account for combustion in energy
        vec_co2_residues_emit = sf.do_array_mult(
            (
                self.arrays_agrc.arr_agrc_residue_final_use_burned
                + self.arrays_agrc.arr_agrc_residue_final_use_feed
                + self.arrays_agrc.arr_agrc_residue_final_use_field
            ),
            vec_scalar,
        )

        # sequestration includes the amount that are eventually sent to energy
        vec_co2_residues_seq = -1*sf.do_array_mult(
            (
                self.arrays_agrc.arr_agrc_residue_final_use_burned
                + self.arrays_agrc.arr_agrc_residue_final_use_feed
                + self.arrays_agrc.arr_agrc_residue_final_use_field
                + self.arrays_agrc.arr_agrc_residue_final_use_energy
            ),
            vec_scalar,
        )


        ##  ADD TO OUTPUT

        df_out = [
            self.model_attributes.array_to_df(
                vec_co2_residues_emit,
                modvar_agrc_emit,
                reduce_from_all_cats_to_specified_cats = True,
            ),
            self.model_attributes.array_to_df(
                vec_co2_residues_seq,
                modvar_agrc_seq,
                reduce_from_all_cats_to_specified_cats = True,
            )
        ]

        return df_out
    


    def get_agrc_emissions_residue_burning(self,
    ) -> List[pd.DataFrame]:
        """Retrieve CH4 and N2O emissions from residue burning. 

        NOTE: relies on arrays stored in self.arrays_agrc; cannot be run without
            first populating:

            self.arrays_agrc.arr_agrc_residue_final_use_burned 

        Equations
        ---------
        BIOMASS BURNING (FROM EQUATION 2.27 & V4 SECTION 5.3.4.1)
        """
        
        ##  INITIALIZE VARS

        _, modvar_ilu_mass = self.get_modvars_for_unit_targets_ilu()

        # total residues burned; CHECK
        #   - total sent to "burn" pathway
        #   - combustion factor
        #   - below-ground residues lost
        vec_agrc_crop_residue_burned = np.sum(
            self.arrays_agrc.arr_agrc_residue_final_use_burned
            * (1 + self.arrays_agrc.arr_agrc_ratio_below_ground_biomass_to_above_ground_biomass)
            * self.arrays_agrc.arr_agrc_combustion_factor, 
            axis = 1,
        )
        
        # get estimate of emissions of ch4
        vec_agrc_emissions_ch4_residue_and_biomass_burning = (
            vec_agrc_crop_residue_burned
            * self.arrays_agrc.arr_agrc_ef_ch4_burning
            * self.model_attributes.get_scalar(
                modvar_ilu_mass,
                "mass",
            )
        )

        vec_agrc_emissions_n2o_residue_and_biomass_burning = (
            vec_agrc_crop_residue_burned
            * self.arrays_agrc.arr_agrc_ef_n2o_burning
            * self.model_attributes.get_scalar(
                modvar_ilu_mass,
                "mass",
            )
        )

        
        # add to output
        df_out = [
            # CH4 FROM BIOMASS BURNING
            self.model_attributes.array_to_df(
                vec_agrc_emissions_ch4_residue_and_biomass_burning, 
                self.modvar_agrc_emissions_ch4_residue_and_biomass_burning
            ),

            # N2O EMISSIONS FROM BIOMASS BURNING
            self.model_attributes.array_to_df(
                vec_agrc_emissions_n2o_residue_and_biomass_burning, 
                self.modvar_agrc_emissions_n2o_residue_and_biomass_burning
            )
        ]

        return df_out



    def get_agrc_frac_residues_on_field(self,
    ) -> np.ndarray:
        """Crop residues left on the field are based on final allocations from 
            the ILU model and distribution pathways.
        """

        # get fraction of crop areas left on field (assumed to be under conservation ag)
        arr_agrc_total = self.get_agrc_total_residues_from_final_pathway_arrays()

        arr_agrc_frac_residue_inputs = np.nan_to_num(
            self.arrays_agrc.arr_agrc_residue_final_use_field
            /arr_agrc_total,
            nan = 0.0,
            posinf = 0.0,
        )

        return arr_agrc_frac_residue_inputs
    


    def get_agrc_imports_for_lvst(self,
        arr_agrc_exports: np.ndarray,
        arr_agrc_yield: np.ndarray,          
        vec_lde_imports_cereals: np.ndarray,
        vec_lde_imports_non_cereals: np.ndarray,         
    ) -> np.ndarray:
        """Get imports of crops by crop type from solution.
        """
        ##  INITIALIZATION

        # shortcuts
        lde = self.lde
        arr_agrc_frac_animal_feed = self.arrays_agrc.arr_agrc_frac_animal_feed
        n_non_cereal = len(self.inds_agrc_non_cereal)

        # get weights
        arr_agrc_yield_avail = np.clip(arr_agrc_yield - arr_agrc_exports, 0.0, np.inf)
        arr_agrc_yield_for_feed = arr_agrc_yield_avail*arr_agrc_frac_animal_feed
        
        arr_w_non_cereals = arr_agrc_yield_for_feed[:, self.inds_agrc_non_cereal]
        arr_w_non_cereals = sf.check_row_sums(
            arr_w_non_cereals,
            thresh_correction = None,
        )

        # case where any rows are 0
        w = np.where(np.isnan(arr_w_non_cereals[:, 0]))[0]
        if len(w) > 0:
            inds_col = self.inds_agrc_non_cereal
            arr_ow = np.nan_to_num(
                sf.check_row_sums(
                    arr_agrc_yield[np.ix_(w, inds_col)]*arr_agrc_frac_animal_feed[np.ix_(w, inds_col)],
                    thresh_correction = None,
                ),
                nan = 1/n_non_cereal,
                posinf = 1/n_non_cereal,
            )

            for row in w:
                arr_w_non_cereals[row, :] = arr_ow[row, :]


        ##  ASSIGN TO IMPORTS OUT

        arr_agrc_imports_feed = np.zeros(arr_agrc_frac_animal_feed.shape, )
        arr_agrc_imports_feed[:, self.inds_agrc_non_cereal] = sf.do_array_mult(
            arr_w_non_cereals,
            vec_lde_imports_non_cereals,
        )

        arr_agrc_imports_feed[:, self.ind_agrc_cereals] = vec_lde_imports_cereals

        return arr_agrc_imports_feed



    def get_agrc_residue_output_pathways(self,
    ) -> List[pd.DataFrame]:
        """Get emissions associated with total residues. Excludes emissions 
            associated with residue use in energy, since that is handled in 
            Energy.

            Positive--losses from burning, feed, and field.
            Negative--sequestration from growth (all residues)

            Negative = (
                -Positive - Residues for Energy
            )
        """

        ##  INITIALIZATION

        # unit model variables to use for converting residues
        _, modvar_ilu_mass = self.get_modvars_for_unit_targets_ilu()


        ##  BUILD ARRAYS FOR EACH OF THE RESIDUE PATHWAYS

        # burned
        arr_final_use_burned = (
            self.arrays_agrc.arr_agrc_residue_final_use_burned
            * self.model_attributes.get_variable_unit_conversion_factor(
                modvar_ilu_mass,
                self.modvar_agrc_residue_final_use_burned,
                "mass",
            )
        )

        # energy
        arr_final_use_energy = (
            self.arrays_agrc.arr_agrc_residue_final_use_energy
            * self.model_attributes.get_variable_unit_conversion_factor(
                modvar_ilu_mass,
                self.modvar_agrc_residue_final_use_energy,
                "mass",
            )
        )

        # feed
        arr_final_use_feed = (
            self.arrays_agrc.arr_agrc_residue_final_use_feed
            * self.model_attributes.get_variable_unit_conversion_factor(
                modvar_ilu_mass,
                self.modvar_agrc_residue_final_use_feed,
                "mass",
            )
        )

        # field
        arr_final_use_field = (
            self.arrays_agrc.arr_agrc_residue_final_use_field
            * self.model_attributes.get_variable_unit_conversion_factor(
                modvar_ilu_mass,
                self.modvar_agrc_residue_final_use_field,
                "mass",
            )
        )


        ##  BUILD OUTPUT DATAFRAMES

        df_out = [
            # burned
            self.model_attributes.array_to_df(
                arr_final_use_burned,
                self.modvar_agrc_residue_final_use_burned,
                reduce_from_all_cats_to_specified_cats = True,
            ),
            # energy
            self.model_attributes.array_to_df(
                arr_final_use_energy,
                self.modvar_agrc_residue_final_use_energy,
                reduce_from_all_cats_to_specified_cats = True,
            ),
            # feed
            self.model_attributes.array_to_df(
                arr_final_use_feed,
                self.modvar_agrc_residue_final_use_feed,
                reduce_from_all_cats_to_specified_cats = True,
            ),
            # field
            self.model_attributes.array_to_df(
                arr_final_use_field,
                self.modvar_agrc_residue_final_use_field,
                reduce_from_all_cats_to_specified_cats = True,
            )
        ]

        return df_out



    def get_agrc_residue_vars(self,
        modvar_target_area: Union['ModelVariable', None] = None,
        modvar_target_mass: Union['ModelVariable', None] = None,
    ) -> Tuple[np.ndarray]:
        """Get arrays used to estimate crop residues. Returns a tuple of the 
            form:

            (
                arr_agrc_regression_b,
                arr_agrc_regression_m,
                dict_agrc_frac_residues_removed_burned,
                scalar_area_to_m,
                scalar_yield_to_m,
                vec_agrc_bagasse_yf,
            )

        """
        ##  INITIALIZATION OF TARGET UNIT MODEL VARIABLES

        modvar_ilu_area, modvar_ilu_mass = self.get_modvars_for_unit_targets_ilu()

        # try target area
        modvar_target_area = self.model_attributes.get_variable(modvar_target_area)
        modvar_target_area = (
            modvar_ilu_area
            if modvar_target_area is None
            else modvar_target_area
        )

        # try target mass
        modvar_target_mass = self.model_attributes.get_variable(modvar_target_mass)
        modvar_target_mass = (
            modvar_ilu_mass
            if modvar_target_mass is None
            else modvar_target_mass
        )

        # get BCL variables
        _, modvar_bcl_target_mass = self.get_modvars_for_unit_targets_bcl()


        ##  GET ARRAYS, VECS, AND DICTS

        # get the regression information
        arr_agrc_regression_b = self.arrays_agrc.arr_agrc_regression_b_above_ground_residue
        arr_agrc_regression_m = self.arrays_agrc.arr_agrc_regression_m_above_ground_residue

        # get residue pathways
        dict_agrc_frac_residues_removed_burned = self.arrays_agrc.dict_residue_pathways

        
        ##  GET SOME SCALARS

        scalar_agrc_regression_b = self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_agrc_regression_b_above_ground_residue,
            modvar_target_mass,
            "mass",
        )

        scalar_agrc_regression_b /= self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_agrc_regression_b_above_ground_residue,
            modvar_target_area,
            "area",
        )

        scalar_agrc_mass_b_to_bcl = self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_agrc_regression_b_above_ground_residue,
            modvar_bcl_target_mass,
            "mass",
        )

        arr_agrc_regression_b = arr_agrc_regression_b*scalar_agrc_regression_b

        
        ##  SET OUTPUT

        out = (
            arr_agrc_regression_b,
            arr_agrc_regression_m,
            dict_agrc_frac_residues_removed_burned,
            scalar_agrc_mass_b_to_bcl,
            scalar_agrc_regression_b,
        )

        return out
    


    def get_agrc_total_residues_from_final_pathway_arrays(self,
    ) -> np.ndarray:
        """Get total residues from the final pathways
        """
        arr_out = (
            self.arrays_agrc.arr_agrc_residue_final_use_burned
            + self.arrays_agrc.arr_agrc_residue_final_use_energy
            + self.arrays_agrc.arr_agrc_residue_final_use_feed
            + self.arrays_agrc.arr_agrc_residue_final_use_field
        )

        return arr_out
        


    def get_bcl(self,
        df_afolu_trajectories: pd.DataFrame,
        mangroves: bool = False,
        removals_logistic_window: Union[Tuple[int], None] = None,
        vec_rates_gdp: Union[np.ndarray, None] = None,
        **kwargs,
    ) -> None:
        """Get the biomass carbon ledger. Set mangroves = True to build the 
            ledger for mangroves. Returns:

            (
                ledger,
                dict_subsec_to_frst_c_demand_biomass,   # demand for MASS C in
                                                        #   BCL units for 
                                                        #   biomass, by energy 
                                                        #   subsector
                dict_subsec_to_fuel_demand_biomass,     # demand for ENERGY in
                                                        #   configuration units
                                                        #   for biomass, by 
                                                        #   energy subsector
                vec_biomass_fuel_entc,
                vec_biomass_hwp_paper,
                vec_biomass_hwp_wood,
                vec_biomass_total,
            )

        NOTE: The Biomass Carbon Ledger tracks 
        """
        
        # demands IN TERMS OF BIOMASS, not BIOMASS C (requires DM adjustment)
        (
            vec_biomass_fuel_entc,
            vec_biomass_hwp_paper,
            vec_biomass_hwp_wood,
            vec_biomass_total,
            dict_subsec_to_frst_c_demand_biomass,
            dict_subsec_to_fuel_demand_biomass,     # demand for ENERGY in configuration units in biomass
        ) = self.get_bcl_demand_removals(
            df_afolu_trajectories,
            mangroves = mangroves,
            vec_gdp_growth = vec_rates_gdp,
        )

        # initial area
        vec_area_init = self.get_bcl_area_forests_initial(
            df_afolu_trajectories,
            mangroves = mangroves,
        ) 
        

        # get growth rate and stocks
        (
            vec_biomass_ag_init_stst_storage,
            vec_sf_nominal_initial,
            arr_young_sf_curve_specification, ## HEREHEREHERE
            vec_frac_decomposition,
        ) = self.get_bcl_growth_rates_and_stocks(
            df_afolu_trajectories, 
            mangroves = mangroves,
        )
        
        # other parameters
        (
            vec_biomass_bg_to_ag_ratio,
            vec_frac_biomass_from_conversion_available_for_use,
            vec_frac_dom_dead_wood,
            vec_frac_dw_removed,
            vec_frac_rmv_priority_yf,
            vec_removals_behavioral_response_factor,
        ) = self.get_bcl_other_parameters(
            mangroves = mangroves,
        )

        # removal thresholds
        (
            arr_frac_biomass_buffer,
            arr_frac_biomass_dead_storage,
            vec_frac_biomass_adjustment_threshold,
        ) = self.get_bcl_removal_thresholds(
            df_afolu_trajectories, 
            **kwargs,
        )
        
        # get demands (0 if mangroves)
        n = df_afolu_trajectories.shape[0]
        vec_demands = (
            np.zeros(n, )
            if mangroves
            else vec_biomass_total
        )

        # verify the removals_logistic_window
        removals_logistic_window = self.get_removals_logistic_window(
            removals_logistic_window,
        )

        # build the ledger
        ledger = bcl.BiomassCarbonLedger(
            n,
            arr_frac_biomass_buffer,
            arr_frac_biomass_dead_storage,
            vec_area_init,
            vec_biomass_ag_init_stst_storage,
            vec_biomass_bg_to_ag_ratio,
            vec_frac_rmv_priority_yf,
            vec_frac_biomass_adjustment_threshold,
            vec_frac_biomass_from_conversion_available_for_use,
            vec_frac_dom_dead_wood,
            vec_frac_dw_removed,
            vec_sf_nominal_initial,
            vec_demands,
            arr_young_sf_curve_specification,
            n_tps_no_withdrawals_new_growth = self.n_tps_no_withdrawals_new_growth,
            removals_logistic_window = removals_logistic_window,
            vec_frac_decomposition = vec_frac_decomposition,
            vec_removals_behavioral_response_factor = vec_removals_behavioral_response_factor,
        )
        
        # return the ledger and the demands
        out = (
            ledger,
            dict_subsec_to_frst_c_demand_biomass,
            dict_subsec_to_fuel_demand_biomass,
            vec_biomass_fuel_entc,
            vec_biomass_hwp_paper,
            vec_biomass_hwp_wood,
            vec_biomass_total,
        )
        
        return out



    def get_bcl_adjusted_energy_and_ippu_inputs(self,
        df_afolu_trajectories: pd.DataFrame,
        ledger: 'BiomassCarbonLedger',
        arr_agrc_rfu_energy: np.ndarray,
        vec_agrc_rfu_passed_to_energy_bcl_fwe_terms: np.ndarray,    # used to ensure total energy demand is accurately calculated
        vec_biomass_demands_fuel_entc: np.ndarray,
        vec_enfu_ged_biomass: np.ndarray,
    ) -> pd.DataFrame:
        """Using available biomass, adjust ratios in all relevant energy
            subsectors, including CCSQ, ENTC, INEN, SCOE, and TRNS.

        Function Arguments
        ------------------
        vec_agrc_rfu_passed_to_energy_bcl_fwe_terms : np.ndarray
            Vector storing mass of residues, in terms of BCL FWE mass, passed to
            reduce demands. Can be combined with total adjustments (by adding)
            to estimate FW demands for biomass in ag and livestock.
        """
        ##  INITIALIZATION

        # output DataFrame
        df_out = []

        ##  GET ADJUSTMENTS TO EnergyConsumption SUBSECTORS

        # total demand met
        (
            vec_biomass_scalar_bmass_fuel_adjustment,
            vec_biomass_scalar_hwp_for_adjustment,
            _,
            vec_biomass_scalar_orig,
            _,
            _,
        ) = self.get_bcl_biomass_scalar_vec(
            ledger, 
            vec_agrc_rfu_passed_to_energy_bcl_fwe_terms,
        )
        
        
        ##  BUILD ADJUSTMENT DATAFRAMES HERE

        # (1) adjusted fuel fractions in energy consumption subsectors
        df_out.append(
            self.get_ilu_fuel_shifts_from_biomass(
                df_afolu_trajectories,
                vec_biomass_scalar_bmass_fuel_adjustment,
            )
        )

        # (2) biomass fuel availability constraints to pass to EnergyProduction and average combustion factors
        df_out += self.get_bcl_biomass_energy_availability_variables(
            df_afolu_trajectories, 
            arr_agrc_rfu_energy,
            vec_biomass_scalar_bmass_fuel_adjustment,    
            vec_biomass_demands_fuel_entc,
            vec_enfu_ged_biomass,
        )

        # (3) get scalars for HWP demand
        df_out += self.get_bcl_adjusted_hwp_inputs(
            df_afolu_trajectories, 
            vec_biomass_scalar_hwp_for_adjustment,    
        )


        # (4) add scalar to output
        df_out += [
            self.model_attributes.array_to_df(
                vec_biomass_scalar_orig,
                self.modvar_frst_biomass_demand_scalar,
            )
        ]

        return df_out


        
    def get_bcl_adjusted_hwp_inputs(self,
        df_afolu_trajectories: pd.DataFrame,
        vec_biomass_scalar_from_bcl: np.ndarray,   
        stop_on_error: bool = False,
    ) -> List[pd.DataFrame]:
        """Get adjustments to HWP in IPPU. Adjusts scalars for production in
            Paper and Wood, and can adjust initial production if the initial 
            scalar is too high. 
        """

        ##  INITIALIZATION

        cats_ordered = [self.cat_ippu_paper, self.cat_ippu_wood]
        modvar_prod_init = self.model_ippu.modvar_ippu_prod_qty_init
        modvar_scalar = self.model_ippu.modvar_ippu_scalar_production

        # get appropritate scalars
        array_ippu_production_scalar = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            modvar_scalar,
            expand_to_all_cats = True, 
            return_type = "array_base", 
            var_bounds = (0, np.inf),
        )

        # get initial production
        array_ippu_production_init = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            modvar_prod_init,
            expand_to_all_cats = True, 
            return_type = "array_base", 
            var_bounds = (0, np.inf),
        )
        
        # get scalars to apply to production
        vec_scalars_prod = vec_biomass_scalar_from_bcl.copy()
        changed_prod_init = vec_biomass_scalar_from_bcl[0] < 1

        if changed_prod_init:
            if (vec_scalars_prod[0] == 0) and stop_on_error:
                raise InfeasibleError(f"Unable to produce wood at time 0; no forest available to support production.")

            array_ippu_production_init = array_ippu_production_init*vec_scalars_prod[0]
            vec_scalars_prod = vec_scalars_prod/vec_scalars_prod[0]

        # multiply through
        array_ippu_production_scalar = sf.do_array_mult(
            array_ippu_production_scalar,
            vec_scalars_prod,
        )


        ##  GET OUTPUT DFs

        df_out = []

        # build and reduce *only* to HWP fields
        df_scale = self.model_attributes.array_to_df(
            array_ippu_production_scalar,
            modvar_scalar,
            reduce_from_all_cats_to_specified_cats = True,
        )
        fields_scale = modvar_scalar.build_fields(
            category_restrictions = cats_ordered,
        )

        df_out.append(df_scale[fields_scale])

        # add change to initial production if needed
        if changed_prod_init:
            df_prod_init = self.model_attributes.array_to_df(
                array_ippu_production_scalar,
                modvar_prod_init,
                reduce_from_all_cats_to_specified_cats = True,
            )

            fields_prod_init = modvar_prod_init.build_fields(
                category_restrictions = cats_ordered,
            )

            df_out.append(df_prod_init[fields_prod_init])

        
        return df_out
        


    def get_bcl_adjusted_thresholds(self,
        df_afolu_trajectories: pd.DataFrame,
        vec_frac_biomass_adjustment_threshold: np.ndarray,
        vec_frac_biomass_buffer: np.ndarray,
        vec_frac_biomass_dead_storage: np.ndarray,
        min_span_frac: float = 0.1,
    ) -> Tuple[np.ndarray]:
        """Adjust thresholds for entry into 
        """

        ##  INITIALIZATION
        
        # get attribute for land use
        matt = self.model_attributes
        attr_lndu = self.attr_lndu
        
        # indices of forest classes in LNDU
        ind_lndu_fstp, ind_lndu_fsts = self.get_lndu_indices_fstp_fsts()
        cat_lndu_fstm = self.dict_cats_frst_to_cats_lndu.get(self.cat_frst_mang, )
        ind_lndu_fstm = attr_lndu.get_key_value_index(cat_lndu_fstm, )
        
        
        ##  GET LAND USE STOCK TO GET BASE FRACTION
        
        array_lndu_stock_init = matt.extract_model_variable(
            df_afolu_trajectories,
            self.modvar_lndu_biomass_stock_factor_ag,
            expand_to_all_cats = True,
            return_type = "array_base",
        )

        # get maximum level for non-forests
        inds_non_forest = [
            x for x in range(attr_lndu.n_key_values) 
            if x not in [ind_lndu_fstm, ind_lndu_fstp, ind_lndu_fsts]
        ]

        # get the maximum non-biomass
        vec_max_stock_not_forest = array_lndu_stock_init[:, inds_non_forest].max(axis = 1, )

        # get the fraction of forest biomass that corresponds with the next-larget non-forest land use category
        arr_frac_max_stock_not_forest = sf.do_array_mult(
            1/array_lndu_stock_init[:, [ind_lndu_fstp, ind_lndu_fsts]],
            vec_max_stock_not_forest,
        )
        arr_frac_max_stock_not_forest = np.nan_to_num(
            arr_frac_max_stock_not_forest,
            nan = 0.0,
            posinf = 0.0,
        )


        ##  DEAD STORAGE AND BUFFER ZONE ARE BASED OVER TRANSITION THRESH
        
        # dead storage that is passed is fraction OVER biomass stock level associated with 
        arr_weight = 1 - arr_frac_max_stock_not_forest

        #
        arr_frac_biomass_dead_storage = sf.do_array_mult(arr_weight, vec_frac_biomass_dead_storage, )
        arr_frac_biomass_dead_storage = np.clip(
            arr_frac_max_stock_not_forest + arr_frac_biomass_dead_storage,
            0.0,
            1.0,
        )

        # get bounds    
        v_min = arr_frac_biomass_dead_storage + min_span_frac
        v_max = (
            vec_frac_biomass_adjustment_threshold
            *np.ones((arr_frac_biomass_dead_storage.shape[1], arr_frac_biomass_dead_storage.shape[0]))
        ).transpose()

        # verify
        for i in range(v_min.shape[0]):
            if (v_max[i] - v_min[i]).min() < 0:
                msg = f"""Unable to set buffer, dead storage, and adjustment threshold;
                The following relationship must hold:
                    
                    adjustment_threshold > buffer > dead_storage
                
                """
                raise InvalidBufferThreshold(msg)


        # set bounds
        arr_frac_biomass_buffer = sf.do_array_mult(arr_weight, vec_frac_biomass_buffer, )
        arr_frac_biomass_buffer = np.clip(
            arr_frac_max_stock_not_forest + arr_frac_biomass_buffer,
            v_min,
            v_max,
        )

        # set the output
        out = (
            arr_frac_biomass_buffer,
            arr_frac_biomass_dead_storage,
            vec_frac_biomass_adjustment_threshold,
        )

        return out
    


    def get_bcl_area_forests_initial(self,
        df_afolu_trajectories: pd.DataFrame,
        mangroves: bool = False,
    ) -> pd.DataFrame:
        """Retrieve initial areas of land from existing output by combining surface 
            area with initial land use fractions. Returns a data frame named using
            the 

                self.modvar_lndu_area_by_cat   # (Land Use Area)

            variable.
        
        Function Arguments
        ------------------
        df_afolu_trajectories : pd.DataFrame
            Input DataFrame

        Keyword Arguments
        -----------------
        mangroves : bool
            Build for mangroves?
        """
        # initialization
        
        (
            ind_lndu_fstm,
            ind_lndu_fstp, 
            ind_lndu_fsts,
        ) = self.get_lndu_indices_fstp_fsts(
            include_mangroves = True,
        )

        modvar_area_source = self.model_socioeconomic.modvar_gnrl_area
        modvar_area_target, _ = self.get_modvars_for_unit_targets_bcl()
        
        # get the area
        vec_area = self.model_attributes.extract_model_variable(
            df_afolu_trajectories,
            self.model_socioeconomic.modvar_gnrl_area,
            return_type = "array_base",
        )
        arr_props = self.model_attributes.extract_model_variable(
            df_afolu_trajectories,
            self.modvar_lndu_initial_frac,
            return_type = "array_base",
        )
        
        # convert to correct output units 
        arr_out = sf.do_array_mult(arr_props, vec_area)
        scalar = self.model_attributes.get_variable_unit_conversion_factor(
            modvar_area_source,
            modvar_area_target,
            "area"
        )

        # allow for mangroves to be specified; if so, set the primary initial area to 0
        arr_out *= scalar
        vec_out = (
            arr_out[0, [ind_lndu_fstp, ind_lndu_fsts]]
            if not mangroves
            else np.array([0, arr_out[0, ind_lndu_fstm]])
        )
    
        return vec_out
    

    
    def get_bcl_biomass_energy_availability_variables(self,
        df_afolu_trajectories: pd.DataFrame,
        arr_agrc_rfu_energy: np.ndarray,
        vec_biomass_scalar_from_bcl: np.ndarray,              
        vec_biomass_demands_fuel_entc: np.ndarray,
        vec_enfu_ged_biomass: np.ndarray,
    ) -> pd.DataFrame:
        """Get variables related to biomass use, including:

            * total estimated energy consumption of biomass in ENTC (used to
                set total technology upper and lower limits)
            * adjusted MinShareProduction numbers to account for substitution
                (use "Biomass substitution fuel" variable to set allowable 
                candidates)
        """

        ##  INITIALIZATION

        # initialize list of output dataframes 
        df_out = []

        # some function-based indices and model variables
        _, ind_entc_biomass = self.get_ind_entc_pp_biomass()
        _, modvar_bcl_mass = self.get_modvars_for_unit_targets_bcl()
        
        # some stuff from attributes
        modvar_cr = self.modvar_entc_fuel_constraint_crop_residues
        modvar_fw = self.modvar_entc_fuel_constraint_fuelwood
        modvar_ged_enfu = self.model_enercons.modvar_enfu_energy_density_gravimetric

        # scalars (units_mass_ged/units_mass_bcl)
        scalar_bcl_to_ged_to_mass = self.model_attributes.get_variable_unit_conversion_factor(
            modvar_bcl_mass,
            modvar_ged_enfu,
            "mass",
        )

        scalar_ged_to_cr = self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ged_enfu,
            modvar_cr,
            "energy",
        )

        scalar_ged_to_fw = self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ged_enfu,
            modvar_fw,
            "energy",
        )


        ##  GET TOTAL ENERGY DEMAND AVAILABLE FROM CROP RESIDUES
        #
        #   (1) arr_agrc_rfu_energy gives total *mass* of residuals available in 
        #       terms of ILU, which means we can pass it to 
        #       get_bcl_residue_equalivalent_fuelwood_from_energy()

        vec_rfu_total_energy_available_ged = np.zeros(arr_agrc_rfu_energy.shape[0], )
        
        for j in range(arr_agrc_rfu_energy.shape[0]):
            vec_energy_by_residue_type, _ = self.get_bcl_residue_equalivalent_fuelwood_from_energy(
                j,
                vec_enfu_ged_biomass[j],
                arr_agrc_rfu_energy[j],
            )

            vec_rfu_total_energy_available_ged[j] = vec_energy_by_residue_type.sum()
        
        vec_rfu_total_energy_available_ged *= scalar_ged_to_cr

        # initialize blank array, then assign column vector
        arr_fill_cr = modvar_cr.get_from_dataframe(
            modvar_cr.spawn_default_dataframe(
                None, 
                0.0, 
                length = vec_rfu_total_energy_available_ged.shape[0],
            ),
            expand_to_all_categories = True,
            extraction_logic = "any",
            return_type = "array",
        )

        arr_fill_cr[:, ind_entc_biomass] = vec_rfu_total_energy_available_ged

        # build array for ENTC variable
        df_out.append(
            self.model_attributes.array_to_df(
                arr_fill_cr,
                modvar_cr,
                reduce_from_all_cats_to_specified_cats = True,
            )
        )


        ##  GET FUELWOOD ENERGY AVAILABILITY

        # extract some variables
        arr_ged_enfu = self.model_attributes.extract_model_variable(
            df_afolu_trajectories,
            modvar_ged_enfu,
            override_vector_for_single_mv_q = False,
            return_type = "array_base",
            var_bounds = (0, np.inf),
        ) 

        # initialize blank array, then assign column vector
        arr_fill_fw = modvar_fw.get_from_dataframe(
            modvar_fw.spawn_default_dataframe(
                None, 
                0.0, 
                length = vec_biomass_demands_fuel_entc.shape[0],
            ),
            expand_to_all_categories = True,
            extraction_logic = "any",
            return_type = "array",
        )

        # get c fraction
        vec_frst_c_frac = self.arrays_frst.arr_frst_frac_c_per_dm

        # update with expected total and convert to:
        #   1. GED mass (HERE123)
        vec_energy_fw = (
            vec_biomass_demands_fuel_entc
            *vec_biomass_scalar_from_bcl
            *scalar_bcl_to_ged_to_mass
        )
        
        
        # X. Biomass total (is currently c, not biomass)
        # vec_energy_fw = np.nan_to_num(
        #     vec_energy_fw/vec_frst_c_frac,
        #     nan = 0.0,
        #     posinf = 0.0,
        # )

        # convert to energy and update in df
        vec_energy_fw *= arr_ged_enfu[:, self.ind_enfu_biomass]*scalar_ged_to_fw
        arr_fill_fw[:, ind_entc_biomass] = vec_energy_fw

        # build array for ENTC variable
        df_out.append(
            self.model_attributes.array_to_df(
                arr_fill_fw,
                modvar_fw,
                reduce_from_all_cats_to_specified_cats = True,
            )
        )


        ##  ADD AVERAGE COMBUSTION FACTORS

        df_out += self.get_ilu_avg_biomass_energy_emission_factors(
            df_afolu_trajectories,
            arr_fill_cr[:, ind_entc_biomass],
            arr_fill_fw[:, ind_entc_biomass],
        )

        return df_out
    


    def get_bcl_biomass_scalar_vec(self,
        ledger: 'BiomassCarbonLedger',
        vec_agrc_rfu_passed_to_energy_bcl_fwe_terms: np.ndarray,
    ) -> np.ndarray:
        """Get the scalar vector to apply to removal demands. Returns a tuple
            of the following form:

            (
                demand_scalar_fuel,     # Demand scalar to apply to biomass 
                                        #   demands. Accounts for adjustments 
                                        #   sent to the BCL.

                demand_scalar_hwp,      # Demand scalar to apply to harvested 
                                        #   wood product demands. Estimates 
                                        #   changes in demand satisfaction for 
                                        #   HWP.
                
                demand_scalar_rc_agg,   # Aggregate fraction of demand from 
                                        #   removals and conversion met. 
                                        #   Includes endogenous adjustments to
                                        #   demand as a consequence of 
                                        #   removals behavioral adjustment 
                                        #   factor (RBAF), so may be closer to
                                        #   1 with a higher RBAF
                
                demand_scalar_rc_orig,  # Aggregate fraction of demand from 
                                        #   removals and conversion met. 
                                        #   EXCLUDES endogenous adjustments to
                                        #   demand as a consequence of 
                                        #   removals behavioral adjustment 
                                        #   factor (RBAF), so may be closer to
                                        #   0 with a higher RBAF

                supplies_met_fw,        # Supplies met for fuelwood. Counts 
                                        #   toward forest remaining forest
                                        #   removals. Excludes biomass supplies
                                        #   from residues.
                
                supplies_met_hwp,       # Supplies met for fuelwood. Counts 
                                        #   toward harvested wood product
                                        #   emissions.
            )
                                    
        """

        
        ## 

        # get original demand
        vec_demand_adjusted = ledger.vec_total_removals_demanded_adjusted       
        vec_demand_with_exog_adjustments = ledger.vec_total_removals_demanded
        vec_demand_adjustments = ledger.vec_total_removals_demanded_adjustments

        # fraction fw
        vec_frac_fw = ledger.vec_removals_fraction_satisfiable_from_dw
    

        # adjustments are AG/LVST dem for biomass - Residues replacing biomass 
        #   (RRB); 
        #   add RRB back in with vec_agrc_rfu_passed_to_energy_bcl_fwe_terms
        #   to get total demand for biomass
        vec_demand_total = vec_demand_with_exog_adjustments + vec_agrc_rfu_passed_to_energy_bcl_fwe_terms

        # supplied values
        vec_supplied_total = ledger.vec_total_removals_met          # total supplies
        vec_supplied_dw = ledger.vec_biomass_c_removed_from_dw      # supplies from deadwood
        vec_supplied_rc = vec_supplied_total - vec_supplied_dw      # supplies from removals and conversion

        #
        vec_demand_fw = vec_demand_with_exog_adjustments*vec_frac_fw + vec_agrc_rfu_passed_to_energy_bcl_fwe_terms
        vec_demand_hwp = vec_demand_with_exog_adjustments*(1 - vec_frac_fw)


        ##  ALLOCATE SUPPLIED FOREST REMOVALS (non-dw) TO FUELWOOD AND HWP

        # demand for RC (removals and conversion) removals for fuelwood and 
        #   harvested wood products
        #   1. asssume that removals from forests and conversion are distributed
        #       proportionally between FW and HWP
        #   2. fw pulls exclusively from the DW pool
        #   3. HWP demand is fraction exog_adjusted demand that cannot be 
        #       satisfied from DW 
        vec_demand_rc_fw = np.clip(
            vec_demand_with_exog_adjustments*vec_frac_fw - vec_supplied_dw,
            0.0,
            np.inf,
        )
        vec_demand_rc_hwp = vec_demand_with_exog_adjustments*(1 - vec_frac_fw)     
        vec_demand_rc_denom = vec_demand_rc_fw + vec_demand_rc_hwp

        # get removals allocation from supplies in RC
        vec_alloc_rc_fw = np.nan_to_num(
            vec_supplied_rc*vec_demand_rc_fw/vec_demand_rc_denom,
            nan = 0.0,
            posinf = 0.0,
        )
        vec_alloc_rc_hwp = np.nan_to_num(
            vec_supplied_rc*vec_demand_rc_hwp/vec_demand_rc_denom,
            nan = 0.0,
            posinf = 0.0,
        )

        # total biomass, including removals + residues
        supply_rc_met_rmv = vec_alloc_rc_fw + vec_supplied_dw
        supply_biomass_met_fw = supply_rc_met_rmv + vec_agrc_rfu_passed_to_energy_bcl_fwe_terms
        supply_biomass_met_hwp = vec_alloc_rc_hwp
        

        ##  GET THE SCALARS

        vec_scalar_agg = np.nan_to_num(
            vec_supplied_total/vec_demand_adjusted,
            nan = 0.0,
            posinf = 0.0,
        )

        vec_scalar_orig = np.nan_to_num(
            vec_supplied_total/vec_demand_with_exog_adjustments,
            nan = 0.0,
            posinf = 0.0,
        )

        vec_biomass_scalar_fw_for_adjustment = np.nan_to_num(
            supply_biomass_met_fw/vec_demand_fw,
            nan = 0.0,
            posinf = 0.0,
        )

        vec_biomass_scalar_hwp_for_adjustment = np.nan_to_num(
            supply_biomass_met_hwp/vec_demand_hwp,
            nan = 0.0,
            posinf = 0.0,
        )

        # output tuple
        out = (
            vec_biomass_scalar_fw_for_adjustment,
            vec_biomass_scalar_hwp_for_adjustment,
            vec_scalar_agg,
            vec_scalar_orig,
            supply_rc_met_rmv,
            supply_biomass_met_hwp,
        )

        return out
    


    def get_bcl_conversion_of_stock(self,
        i: int,
        ledger: 'BiomassCarbonLedger',
        arr_transition_adj: np.ndarray,
        arr_conv_agb: np.ndarray,
        arr_conv_bgb: np.ndarray,
        vec_area_0: np.ndarray, # array at start of time step
        vec_c_lndu_agb: np.ndarray,#arr_c_lndu_agb[i],
        vec_c_lndu_ratio_bg_to_ag: np.ndarray,#arr_c_lndu_agb[i],
        scalar_int_mass_to_bcl_mass: float,
        mangroves: bool = False,
        multiply_conv_by_area: bool = True,
    ) -> Tuple[np.ndarray]:
        """Get matrices of above-ground and below ground biomass emissions from 
            conversion from the BiomassCarbonLedger, adjusted transition 
            matrices, and above- and below-ground biomass stocks in each land 
            use class.

        Keyword Arguments
        -----------------
        mangroves : bool
            Set to True to use mangroves as the secondary forest class
        multiply_conv_by_area : bool
            Set to False to pass arr_conv_agb and arr_conv_bgb as carbon stock 
            totals, not carbon stock factors (mass per area). Used if passing 
            
        """

        ##  INITIALIZATION

        inds_lndu_frst = self.get_lndu_indices_fstp_fsts(include_mangroves = True, )
        ind_lndu_fstm, ind_lndu_fstp, ind_lndu_fsts = inds_lndu_frst
        inds_lndu_not_frst = [x for x in range(arr_transition_adj.shape[0]) if x not in inds_lndu_frst]

        # which index are we using for mangroves?
        ind_second = ind_lndu_fsts if not mangroves else ind_lndu_fstm
        

        ##  GET AVERAGES FROM LEDGER

        # get average biomass stock for each forest t
        vec_avg_biomass_ag_stock_factor = ledger.arr_orig_biomass_c_ag_average_per_area[i]
        vec_avg_biomass_bg_stock_factor = vec_avg_biomass_ag_stock_factor*vec_c_lndu_ratio_bg_to_ag[[ind_lndu_fstp, ind_second]]

        # get areas converted (long--j to i), then transpose areas converted matrix back to original (i -> j)
        arr_area_transitions = vec_area_0*arr_transition_adj.transpose()
        arr_converted = arr_area_transitions[:, [ind_lndu_fstp, ind_second]]
        arr_area_transitions = arr_area_transitions.transpose()

        # get difference between biomass 
        arr_biomass_ag_diff_from_target_stocks = vec_c_lndu_agb*np.ones((2, vec_c_lndu_agb.shape[0]))
        arr_biomass_bg_diff_from_target_stocks = arr_biomass_ag_diff_from_target_stocks.copy()*vec_c_lndu_ratio_bg_to_ag
        arr_biomass_ag_diff_from_target_stocks = arr_biomass_ag_diff_from_target_stocks.transpose()
        arr_biomass_bg_diff_from_target_stocks = arr_biomass_bg_diff_from_target_stocks.transpose()


        ##  GET ALLOCATIONS BY TARGET CLASSES
        
        # get the allocation of biomass conversion -- above-ground
        arr_alloc_biomass_to_target_stocks_ag = vec_avg_biomass_ag_stock_factor - arr_biomass_ag_diff_from_target_stocks
        arr_alloc_biomass_to_target_stocks_ag *= arr_converted
        arr_alloc_biomass_to_target_stocks_ag[inds_lndu_frst, :] = 0

        # get the allocation of biomass conversion -- below-ground
        arr_alloc_biomass_to_target_stocks_bg = vec_avg_biomass_bg_stock_factor - arr_biomass_bg_diff_from_target_stocks
        arr_alloc_biomass_to_target_stocks_bg *= arr_converted
        arr_alloc_biomass_to_target_stocks_bg[inds_lndu_frst, :] = 0

        # normalize
        # arr_alloc_biomass_to_target_stocks_ag /= arr_alloc_biomass_to_target_stocks_ag.sum(axis = 0, )
        # arr_alloc_biomass_to_target_stocks_bg /= arr_alloc_biomass_to_target_stocks_bg.sum(axis = 0, )
        arr_alloc_biomass_to_target_stocks_ag = np.nan_to_num(
            arr_alloc_biomass_to_target_stocks_ag/arr_alloc_biomass_to_target_stocks_ag.sum(axis = 0, ),
            nan = 0.0,
            posinf = 0.0,
        )

        arr_alloc_biomass_to_target_stocks_bg = np.nan_to_num(
            arr_alloc_biomass_to_target_stocks_bg/arr_alloc_biomass_to_target_stocks_bg.sum(axis = 0, ),
            nan = 0.0,
            posinf = 0.0,
        )


        ##  GET CONVERSION MASS FROM LEDGER AND OVERWRITE BASIC MATRIX

        # get the amount of C to attribute to conversion from the ledger
        vec_biomass_converted_ag = ledger.arr_biomass_c_ag_lost_conversion[i]/scalar_int_mass_to_bcl_mass
        vec_biomass_converted_bg = ledger.arr_biomass_c_bg_lost_conversion[i]/scalar_int_mass_to_bcl_mass

        #  distribute via fractional allocation
        arr_alloc_biomass_to_target_stocks_ag *= vec_biomass_converted_ag
        arr_alloc_biomass_to_target_stocks_bg *= vec_biomass_converted_bg
        
        # get total biomass converted from basic matrix
        mult = arr_area_transitions if multiply_conv_by_area else 1.0
        arr_conv_agb_out = arr_conv_agb.copy() * mult
        arr_conv_bgb_out = arr_conv_bgb.copy() * mult


        ##  OVERWRITE BASE MATRIX TO SET OUTPUT MATRICES
        
        # if mangroves, only overwrite the mangroves row
        if not mangroves:
            arr_conv_agb_out[[ind_lndu_fstp, ind_lndu_fsts], :] = arr_alloc_biomass_to_target_stocks_ag.transpose()
            arr_conv_bgb_out[[ind_lndu_fstp, ind_lndu_fsts], :] = arr_alloc_biomass_to_target_stocks_bg.transpose()

        else:
            arr_conv_agb_out[ind_lndu_fstm, :] = arr_alloc_biomass_to_target_stocks_ag[:, 1]#.transpose()
            arr_conv_bgb_out[ind_lndu_fstm, :] = arr_alloc_biomass_to_target_stocks_bg[:, 1]#.transpose()


        out = (
            arr_conv_agb_out,
            arr_conv_bgb_out,
        )
        
        return out
        


    def get_bcl_demand_removals(self,
        df_afolu_trajectories: pd.DataFrame,
        mangroves: bool = False,
        vec_gdp_growth: Union[np.ndarray, None] = None,
    ) -> Tuple[np.ndarray]:
        """Get the estimated demand for biomass removals. 
        """
        # approach:
        # estimate demand
        # Specify TotalTechnologyAnnualUpperLimit
        # adjust Estimated MSP so that it doesn't conflict with TotalTechnologyAnnualUpperLimit
        # Allow for biomass imports to avoid infeasibilities, but they should be expected to be small 
        #       (will have to account for those differently)

        # if mangroves, no demand
        if mangroves:
                
            out = (
                0.0,
                0.0,
                0.0,
                0.0,
                {},
                {},
            )

            return out
        

        # get target mass
        _, modvar_target_mass = self.get_modvars_for_unit_targets_bcl()
        self.modvar_target_mass = modvar_target_mass

        # check if growth rate needs to be inferred
        if not isinstance(vec_gdp_growth, np.ndarray):
            vec_gdp_growth = self.model_attributes.extract_model_variable(
                df_afolu_trajectories,
                self.model_socioeconomic.modvar_econ_gdp,
                return_type = "array_base",
            )

            vec_gdp_growth = vec_gdp_growth[1:]/vec_gdp_growth[0:-1] - 1
        
        (
            vec_biomass_fuel,
            vec_biomass_fuel_entc,
            vec_biomass_hwp_paper,
            vec_biomass_hwp_wood,
            dict_subsec_to_frst_biomass_demand,   # BCL units of C equivalent by subsec
            dict_subsec_to_fuel_demand_biomass,     # configuration units for energy by energy consumption subsec
        ) = self.estimate_biomass_demand_for_hwp_and_fuelwood_removals(
            df_afolu_trajectories,
            vec_gdp_growth,
            units_mass_out = modvar_target_mass,
        )
        
        # HERE123--temporary assignments for debugging
        self.vec_biomass_fuel = vec_biomass_fuel
        self.vec_biomass_hwp_paper = vec_biomass_hwp_paper
        self.vec_biomass_hwp_wood = vec_biomass_hwp_wood
        
        # get total demand for removals
        vec_biomass_total = vec_biomass_fuel + vec_biomass_hwp_paper + vec_biomass_hwp_wood
        
        out = (
            vec_biomass_fuel_entc,
            vec_biomass_hwp_paper,
            vec_biomass_hwp_wood,
            vec_biomass_total,
            dict_subsec_to_frst_biomass_demand,
            dict_subsec_to_fuel_demand_biomass,
        )

        return out
    


    def get_bcl_residue_equalivalent_fuelwood_from_energy(self,
        i: int,
        ged_enfu_biomass_unscaled: float,
        vec_agrc_residues_avail_for_energy: np.ndarray, 
    ) -> np.ndarray:
        """Using crop residues available for energy, convert residues to 
            energy units, then use this energy level to convert back to 
            BCL mass for stock removals.

        This adjustment is then used to reduce demands for forest stock 
            removals.

        Returns:
        
            out = (
                vec_energy_residues_avail,      # Energy available in terms
                                                #   of Gravimetric Energy Demand
                                                #   units.
                vec_fuelwood_mass_equivalent,   # Equivalent mass of firewood
                                                #   in terms of BCL mass units.
            )
        fuelwood equivalent mass in BLC units


        Function Arguments
        ------------------
        ged_enfu_biomass_unscaled : float
            Unscaled (raw retrieval) gravimetric energy density of 
            biomass (fuelwood)
        """
        # get modvars used for units
        modvar_bcl_area, modvar_bcl_mass = self.get_modvars_for_unit_targets_bcl()
        modvar_ilu_area, modvar_ilu_mass = self.get_modvars_for_unit_targets_ilu()
        modvar_ged_enfu = self.model_enercons.modvar_enfu_energy_density_gravimetric

        # get some model variables
        modvar_ged_residues = self.modvar_agrc_ged_residues
        vec_ged_residues = self.arrays_agrc.arr_agrc_ged_residues[i].copy()

        
        ##  GET SCALARS

        # convert to per BCL mass units (per mass)
        scalar_ged_enfu_to_bcl_mass = self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ged_enfu,
            modvar_bcl_mass,
            "mass",
        )

        # convert to per BCL mass units (per mass)
        scalar_ged_res_to_bcl_mass = self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ged_residues,
            modvar_bcl_mass,
            "mass",
        )

        # convert residue GED to ENFU GED
        scalar_ged_res_to_ged_enfu_energy = self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ged_residues,
            modvar_ged_enfu,
            "energy",
        )

        # ILU units to BCL mass units
        scalar_ilu_to_bcl_mass = self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ilu_mass,
            modvar_bcl_mass,
            "mass",
        )

        
        ##  APPLY SCALARS 
        #
        # put variables in terms of:
        #   - energy:   ged_enfu
        #   - mass:     BCL mass
        ged_enfu_biomass_scaled = ged_enfu_biomass_unscaled/scalar_ged_enfu_to_bcl_mass
        vec_ged_residues = vec_ged_residues*scalar_ged_res_to_ged_enfu_energy/scalar_ged_res_to_bcl_mass
        vec_residues_avail = vec_agrc_residues_avail_for_energy*scalar_ilu_to_bcl_mass
        
        # get energy available and convert 
        vec_energy_residues_avail = vec_residues_avail*vec_ged_residues
        vec_fuelwood_mass_equivalent = vec_energy_residues_avail/ged_enfu_biomass_scaled

        # output
        out = (
            vec_energy_residues_avail,
            vec_fuelwood_mass_equivalent,
        )
        
        return out
    

    
    def get_bcl_growth_rates_and_stocks(self,
        df_afolu_trajectories: pd.DataFrame,
        mangroves: bool = False,
        normalize_sfs: bool = True, 
        **kwargs,
    ) -> Tuple[np.ndarray]:
        """For a given input DataFrame, retrieve the stocks and growth rates
            associated with primary and secondary (and young) forests. Returns
            a tuple with the following BiomassCarbonLedger initialization 
            arguments:

            (
                vec_biomass_c_ag_init_stst_storage,
                vec_sf_nominal_initial,
                vec_young_sf_curve_specification,
            )

            Returns BIOMASS mass, not C stock mass.

        Function Arguments
        ------------------
        df_afolu_trajectories : pd.DataFrame
            DataFrame containing input trajectories

        Keyword Arguments
        -----------------
        mangroves : bool
            Get rate and stocks for mangroves?
        normalize_sfs : bool
            Normalize sequestration? If True, uses best fit NPP curve fit to
            estimate stock in equilibrium (x_est) from NPP curve and compares 
            to primary forest starting stock (x_p(0)). Then, the sequestration 
            factors--secondary, primary, and young--are scaled by x_p(0)/x_est
        **kwargs :
            Passed to get_bcl_sequestration_factors()
        """

        ##  INITIALIZATION

        # shortcuts
        matt = self.model_attributes
        modvar_targunits_area, modvar_targunits_mass = self.get_modvars_for_unit_targets_bcl()


        ##  GET BIOMASS GROWTH RATES AND DECOMP

        # primary, secondary, and young sequestration factors
        (
            factors_initial, 
            arr_young_sf, 
            vec_young_sf,
            vec_breakpoints,
        ) = self.get_bcl_sequestration_factors(
            df_afolu_trajectories, 
            mangroves = mangroves,
            **kwargs,
        )
        
        # get decomposition fraction
        vec_fraction_decomp = np.zeros(df_afolu_trajectories.shape[0], )
        frac_decomp = None

        for ind_decomp in range(vec_fraction_decomp.shape[0]):

            # note that 0 is always in the breakpoints
            if ind_decomp in vec_breakpoints: 
                frac_decomp = bcl.estimate_decomposition_fraction(
                    arr_young_sf[ind_decomp], 
                    return_frac = True, 
                )

            vec_fraction_decomp[ind_decomp] = frac_decomp


        ##  GET INITIAL STOCK FACTORS

        # get the initial stock factors
        arr_stock_init = self.scale_bcl_mass_per_area_array(
            self.arrays_lndu.arr_lndu_biomass_stock_factor_ag,
            self.modvar_lndu_biomass_stock_factor_ag,
            modvar_targunits_area,
            modvar_targunits_mass,
        )

        # indices
        ind_fstm, ind_fstp, ind_fsts = self.get_lndu_indices_fstp_fsts(include_mangroves = True, )

        # adjust for mangrove-based etimate?
        if mangroves:
            vec_scale = arr_stock_init[:, ind_fstm]/arr_stock_init[:, ind_fstp]
            arr_stock_init = sf.do_array_mult(
                arr_stock_init,
                vec_scale,
            )

        
        ##  GET NORM?
        
        scalar = 1

        if normalize_sfs:
            for ind_decomp in range(vec_fraction_decomp.shape[0]):
                # note that 0 is always in the breakpoints
                if ind_decomp in vec_breakpoints: 
                    # get the stock implied by NPP
                    vec_cm = bcl.calculate_cumulative_mass(
                        arr_young_sf[ind_decomp], 
                        vec_fraction_decomp[ind_decomp], 
                    )
                    stock_npp = vec_cm.max()

                    # primary stock
                    stock_primary = arr_stock_init[ind_decomp, ind_fstp]
                    scalar = stock_primary/stock_npp

                # adjust
                if ind_decomp == 0:
                    factors_initial *= scalar

                arr_young_sf[ind_decomp] = arr_young_sf[ind_decomp]*scalar


        # build outputs, ordered for direct entrance to ledger
        # vec_biomass_c_ag_init_stst_storage
        # vec_sf_nominal_initial
        # vec_young_sf_curve_specification

        out = (
            arr_stock_init[0, [ind_fstp, ind_fsts]],
            factors_initial,
            arr_young_sf,
            vec_fraction_decomp,
        )
        
        return out



    def get_bcl_other_parameters(self,
        mangroves: bool = False,
        **kwargs,
    ) -> Dict[str, np.ndarray]:
        """Retrieve other parameters and format for BiomassCarbonLedger, 
            including:

            * vec_biomass_c_bg_to_ag_ratio
            * vec_frac_biomass_from_conversion_available_for_use

        Returns a tuple of the form:

            (
                vec_biomass_c_bg_to_ag_ratio,
                vec_frac_biomass_from_conversion_available_for_use,
            )

        Function Arguments
        ------------------
        df_afolu_trajectories : pd.DataFrame
            DataFrame of input data
        
        Keyword Arguments
        -----------------
        mangroves : bool
            Get for Mangroves?
        """


        # get attribute for land use
        matt = self.model_attributes

        # indices of forest classes in LNDU
        (
            ind_lndu_fstm,
            ind_lndu_fstp, 
            ind_lndu_fsts,
        ) = self.get_lndu_indices_fstp_fsts(
            include_mangroves = True,
        )
        
        
        ##  GET OTHER PARAMETERS

        # land use below ground to above ground stock ratio
        array_lndu_ratio_bg_to_ag = self.arrays_lndu.arr_lndu_biomass_stock_ratio_bg_to_ag 
        ind_second = ind_lndu_fsts if not mangroves else ind_lndu_fstm
        vec_biomass_c_bg_to_ag_ratio = array_lndu_ratio_bg_to_ag[0, [ind_lndu_fstp, ind_second]].copy()

        # fraction of converted biomass available for use
        vec_frac_biomass_from_conversion_available_for_use = self.arrays_frst.arr_frst_frac_c_converted_available
        vec_frac_rmv_priority_yf = self.arrays_frst.arr_frst_bcl_frac_rmv_priority_yf

        # fraction of DOM that is deadwood and fraction of deadwood removed
        vec_frac_dom_dead_wood = self.arrays_frst.arr_frst_bcl_frac_dom_deadwood
        vec_frac_dw_removed = self.arrays_frst.arr_frst_bcl_frac_deadwood_removed

        # removals behavioral adjutment 
        vec_removals_behavioral_response_factor = self.arrays_frst.arr_frst_bcl_rbaf


        out = (
            vec_biomass_c_bg_to_ag_ratio,
            vec_frac_biomass_from_conversion_available_for_use,
            vec_frac_dom_dead_wood,
            vec_frac_dw_removed,
            vec_frac_rmv_priority_yf,
            vec_removals_behavioral_response_factor,
        )

        return out
    


    def get_bcl_removal_adjustment(self,
        i: int,
        df_afolu_trajectories: pd.DataFrame,
        ledger: 'BiomassCarbonLedger',
        arr_agrc_residues_avail_energy: np.ndarray,
        arr_agrc_rfu_energy: np.ndarray,
        arr_agrc_yield: np.ndarray,
        vec_agrc_rfu_energy_avail_in_terms_bcl_mass: np.ndarray,
        vec_c_fuel_demands_entc: np.ndarray,
        vec_lvst_aggregate_animal_mass: np.ndarray,
        residues_to_entc_only: bool = True,
    ) -> Tuple[np.ndarray]:
        """Get adjustments to demands for fuelwood removal demands based on 
            livestock residuals (which reduce demands in carbon stock) and new 
            demands from AGRC and LVST (which increase it) 
        """

        # mass variables for conversion
        _, modvar_bcl_mass = self.get_modvars_for_unit_targets_bcl()
        _, modvar_ilu_mass = self.get_modvars_for_unit_targets_ilu()

        # scalar for mass converison
        scalar_mass_bcl_to_ilu = self.model_attributes.get_variable_unit_conversion_factor(
            modvar_bcl_mass,
            modvar_bcl_mass,
            "mass",
        )


        # existing demands for c
        vec_dem_total = ledger.vec_total_removals_demanded

        # get additional removal demands from AGRC/LVST
        vec_additional_biomass_removals = self.estimate_energy_demand_agrc_lvst(
            df_afolu_trajectories.iloc[0:(i + 1)],
            arr_agrc_yield[0:(i + 1), :],
            vec_lvst_aggregate_animal_mass[0:(i + 1)],
        )

        
        # assume that residues only can be used or ENTC if kwarg is True (default)--fwe is fuelwood equivalent
        mass_fwe_avail_from_residues = vec_agrc_rfu_energy_avail_in_terms_bcl_mass[i]
        sup_afr = vec_dem_total[i] + vec_additional_biomass_removals[-1]
        sup_afr = vec_c_fuel_demands_entc[i] if residues_to_entc_only else sup_afr  # note that vec_c_fuel_demands_entc <= sup_afr
        mass_afr_passable = min(mass_fwe_avail_from_residues, sup_afr, )            # maximum amount of adjustment from residues

        # set adjustments and update RFU--amount sent--based on how much was passed
        adjustment = vec_additional_biomass_removals[-1] - mass_afr_passable
        arr_agrc_rfu_energy[i] = np.nan_to_num(
            arr_agrc_residues_avail_energy[i]*mass_afr_passable/mass_fwe_avail_from_residues,
            nan = 0.0,
            posinf = 0.0,
        )


        out = (
            adjustment,             # adjustment to BCL demands
            mass_afr_passable,      # residues actually passed as energy in FWE equivalent
                                    # (reduces) demand for fuelwood; if no residues, increases based on ag production
        )

        return out
    


    def get_bcl_removal_thresholds(self,
        df_afolu_trajectories: pd.DataFrame,
        **kwargs,
    ) -> Dict[str, np.ndarray]:
        """Retrieve other parameters and format for BiomassCarbonLedger, 
            including:

            * vec_biomass_c_bg_to_ag_ratio
            * vec_frac_biomass_adjustment_threshold
            * vec_frac_biomass_buffer
            * vec_frac_biomass_dead_storage
            * vec_frac_biomass_from_conversion_available_for_use

        Returns a tuple of the form:

            (
                arr_frac_biomass_buffer,
                arr_frac_biomass_dead_storage,
                vec_frac_biomass_adjustment_threshold,
            )

        Function Arguments
        ------------------
        df_afolu_trajectories : pd.DataFrame
            DataFrame of input data

        Keyword Arguments
        -----------------
        **kwargs : 
            Passed to get_bcl_adjusted_thresholds()
        """

        # indices of forest classes in LNDU
        ind_fstp, ind_fsts = self.get_lndu_indices_fstp_fsts()

        # initialize output dictinary
        dict_out = {}

        
        ##  EXTRACT KEY VARIABLES
        
        # below-ground biomass to above-ground biomass ratio
        vec_biomass_c_bg_to_ag_ratio = (
            self
            .model_attributes
            .extract_model_variable(
                df_afolu_trajectories,
                self.modvar_lndu_biomass_stock_ratio_bg_to_ag,
                expand_to_all_cats = True, 
                return_type = "array_base",
                var_bounds = (0, np.inf)
            )
        )
        dict_out.update({"vec_biomass_c_bg_to_ag_ratio": vec_biomass_c_bg_to_ag_ratio[0]})


        ##  ADJUSTMENT THRESHOLD NEEDS TO BE CHECKED AGAINST DEAD STORAGE AND BUFFER
        
        # get the adjustment threshold
        vec_frac_biomass_adjustment_threshold = (
            self
            .model_attributes
            .extract_model_variable(
                df_afolu_trajectories,
                self.modvar_frst_bcl_frac_adjustment_thresh,
                return_type = "array_base",
                var_bounds = (0, 1)
            )
        )

        # get the buffer
        vec_frac_biomass_buffer = (
            self
            .model_attributes
            .extract_model_variable(
                df_afolu_trajectories,
                self.modvar_frst_bcl_frac_buffer,
                return_type = "array_base",
                var_bounds = (0, 1)
            )
        )

        # get the adjustment threshold
        vec_frac_biomass_dead_storage = (
            self
            .model_attributes
            .extract_model_variable(
                df_afolu_trajectories,
                self.modvar_frst_bcl_frac_dead_storage,
                return_type = "array_base",
                var_bounds = (0, 1)
            )
        )

        
        out = self.get_bcl_adjusted_thresholds(
            df_afolu_trajectories,
            vec_frac_biomass_adjustment_threshold,
            vec_frac_biomass_buffer,
            vec_frac_biomass_dead_storage,
            **kwargs,
        )

        return out
    


    def get_bcl_sequestration_factors(self,
        df_afolu_trajectories: pd.DataFrame,
        field_ord_1: str = _FIELD_NPP_ORD_1,
        field_ord_2: str = _FIELD_NPP_ORD_2,
        field_ord_3: str = _FIELD_NPP_ORD_3,
        mangroves: bool = False,
        maxiter: int = 1000,
        **kwargs,
    ) -> None:
        """Initialize the BiomassCarbonLedger for use in AFOLU emissions
            estimates and biomass C availability for energy and industry.
        """
        ##  BUILD SF CURVE

        matt = self.model_attributes

        # get target units
        modvar_targunits_area, modvar_targunits_mass = self.get_modvars_for_unit_targets_bcl()

        
        df_sf_groups = self.get_npp_frst_sequestration_factor_vectors(
            df_afolu_trajectories,
            field_ord_1 = field_ord_1,
            field_ord_2 = field_ord_2,
            field_ord_3 = field_ord_3,
            mangroves = mangroves,
            modvar_to_correct_to_area = modvar_targunits_area,
            modvar_to_correct_to_mass = modvar_targunits_mass,
            return_factors = False,
        )
        curve = self.curves_npp.get_curve(self.npp_curve, )

        # fit, even if we don't use the dictionary
        dict_curves = self.get_npp_biomass_sequestration_curves(
            df_sf_groups,#.iloc[0:1],
            first_only = False,#True,
            force_convergence = True, 
            maxiter = maxiter,
        )


        ##  GET THE CURVES AND PROJECT
        
        curve = self.curves_npp.get_curve(self.npp_curve, )
        params = curve.defaults

        ind = 0   # curve to pull from
        n_row = matt.get_dimensional_attribute_table(matt.dim_time_period).n_key_values

        # initialize array of curves and vector of breakpoints
        widths = self.npp_integration_windows
        n_row = int(sum(widths[0:2]) + widths[-1]/2)
        arr_sf_curves = np.zeros((n_row, n_row), )

        vec_breakpoints = []

        for i in range(n_row):

            v = dict_curves.get((i, self.npp_curve, ))
            if v is None:
                v = dict_curves.get((ind, self.npp_curve, ))
            else:
                # if the value is defined, update ind so the next one pulls from the closest change point
                ind = i
                vec_breakpoints.append(ind)

            params = v.get("params").x
            widths = v.get("widths")

            # project out sequestration factor; should be in equilibrium in primary phase
            # note that vec_sf is in:
            #                        - mass terms of self.modvar_frst_biomass_growth_rate
            #                        - area terms of self.modvar_gnrl_area
            #n_tp_to_eq = sum(self.curves_npp.widths[0:2]) 
            n_tp_to_eq = sum(widths[0:2]) 
            n_tp_to_eq += widths[-1]/2
            vec_sf = np.array([curve(x, *params) for x in range(int(n_tp_to_eq))])

            arr_sf_curves[i] = vec_sf#[0:n_row]


        # get base initial sequestration factors
        factors_initial = (
            df_sf_groups[[field_ord_3, field_ord_2]]
            .iloc[0]
            .to_numpy()
            .copy()
        )

        vec_breakpoints = np.array(vec_breakpoints).astype(int)


        # return as tuple
        out = (
            factors_initial, 
            arr_sf_curves, 
            vec_sf, 
            vec_breakpoints,
        )

        return out
    


    def get_bcl_update_args(self,
        arr_transition_adj: np.ndarray,
        biomass_demands_fuelwood_adjusted: float,
        biomass_demands_hwp_total: float,
        vec_lndu_area_0: np.ndarray,   # x at beginning
        vec_lndu_area_protected: np.ndarray,
        vec_lndu_biomass_c_average_ag_stock: np.ndarray,
        vec_lndu_biomass_c_ratio_bg_to_ag: np.ndarray,
        scalar_int_area_to_bcl_area: float,
        scalar_int_mass_to_bcl_mass: float,
        mangroves: bool = False,
    ) -> Tuple:
        """Get the ordered input arguments to ledger._update(). Includes units
            adjustments. 
        """
        # HEREHERE
        # get key indicies
        inds_lndu_frst = self.get_lndu_indices_fstp_fsts(include_mangroves = True, )
        ind_lndu_fstm, ind_lndu_fstp, ind_lndu_fsts = inds_lndu_frst
        inds_lndu_not_frst = [x for x in range(arr_transition_adj.shape[0]) if x not in inds_lndu_frst]
        
        # get the index to use for secondary
        ind_second = ind_lndu_fsts if not mangroves else ind_lndu_fstm


        ##  AREAS

        arr_transition_adj_area = (vec_lndu_area_0*arr_transition_adj.transpose()).transpose()

        # get area transitioning into forests newly
        area_into_fsts = arr_transition_adj_area[inds_lndu_not_frst, ind_second].sum()
        area_into_fsts *= scalar_int_area_to_bcl_area
 
        # get areas converted AWAY from primary and secondary forest
        arr_transition_adj_frst_window = arr_transition_adj_area[
            np.ix_(
                [ind_lndu_fstp, ind_second], 
                inds_lndu_not_frst,
            )
        ]
        
        vec_area_converted_away_fsts = arr_transition_adj_frst_window.sum(axis = 1, )
        vec_area_converted_away_fsts *= scalar_int_area_to_bcl_area


        ##  AVERAGE MASS PER UNIT AREA IN TARGETS

        vec_lndu_avg_biomass_ag = vec_lndu_biomass_c_average_ag_stock.copy()/scalar_int_area_to_bcl_area
        vec_lndu_avg_biomass_ag *= scalar_int_mass_to_bcl_mass
        vec_lndu_avg_biomass_bg = vec_lndu_avg_biomass_ag * vec_lndu_biomass_c_ratio_bg_to_ag

        # normalize shares of land use targets to 1 for use in weighting land use
        arr_lndu_shares_by_frst = np.nan_to_num(
            sf.check_row_sums(
                arr_transition_adj_frst_window,
                thresh_correction = None,
            ),
            nan = 0.0,
            posinf = 0.0,
        )

        # get weighted averages
        vec_avg_stock_ag_in_targets_in_ledger = (
            arr_lndu_shares_by_frst*vec_lndu_avg_biomass_ag[inds_lndu_not_frst]
        ).sum(axis = 1)

        vec_avg_stock_bg_in_targets_in_ledger = (
            arr_lndu_shares_by_frst*vec_lndu_avg_biomass_bg[inds_lndu_not_frst]
        ).sum(axis = 1)

        # adjust as inputs to ledger
        vec_area_protected_in_ledger = vec_lndu_area_protected[[ind_lndu_fstp, ind_second]]*scalar_int_area_to_bcl_area

        # some specific overwrites if building the mangroves ledger
        if mangroves:
            vec_area_converted_away_fsts[0] = 0.0
            vec_area_protected_in_ledger[0] = 0.0
            vec_avg_stock_ag_in_targets_in_ledger[0] = 0.0
            vec_avg_stock_bg_in_targets_in_ledger[0] = 0.0


        ##  REMOVAL FROM DEADWOOD POOL

        fraction_removals_satisfiable_from_dw = biomass_demands_fuelwood_adjusted/(
            biomass_demands_fuelwood_adjusted + biomass_demands_hwp_total
        )


        out = (
            area_into_fsts,
            fraction_removals_satisfiable_from_dw,
            vec_area_converted_away_fsts,
            vec_area_protected_in_ledger,
            vec_avg_stock_ag_in_targets_in_ledger,
            vec_avg_stock_bg_in_targets_in_ledger,
        )

        return out
    


    def get_dicts_drywet_temptrop(self,
        df_afolu_trajectories: pd.DataFrame,
    ) -> Tuple[Dict]:
        """Get the following dictionaries:

            (
                dict_arrs_agrc_frac_drywet,
                dict_arrs_agrc_frac_temptrop,
                dict_arrs_frst_frac_temptrop,
                dict_arrs_lndu_frac_drywet,
                dict_arrs_lndu_frac_temptrop,
            )

        """
        # agriculture fractions in dry/wet climate
        dict_arrs_agrc_frac_drywet = self.model_attributes.get_multivariables_with_bounded_sum_by_category(
            df_afolu_trajectories,
            self.modvar_list_agrc_frac_drywet,
            1,
            force_sum_equality = True,
            msg_append = """Agriculture dry/wet fractions by category do not sum to 1. 
                See definition of dict_arrs_agrc_frac_drywet."""
        )

        # agriculture fractions in temperate/tropical climate
        dict_arrs_agrc_frac_temptrop = self.model_attributes.get_multivariables_with_bounded_sum_by_category(
            df_afolu_trajectories,
            self.modvar_list_agrc_frac_temptrop,
            1,
            force_sum_equality = True,
            msg_append = """Agriculture temperate/tropical fractions by category do not sum to 1.
                See definition of dict_arrs_agrc_frac_temptrop."""
        )

        # forest fractions in temperate/tropical climate
        dict_arrs_frst_frac_temptrop = self.model_attributes.get_multivariables_with_bounded_sum_by_category(
            df_afolu_trajectories,
            self.modvar_list_frst_frac_temptrop,
            1,
            force_sum_equality = True,
            msg_append = """Forest temperate NP/temperate NR/tropical fractions by category do not sum to 1. 
                See definition of dict_arrs_frst_frac_temptrop."""
        )
        
        # land use fractions in dry/wet climate
        dict_arrs_lndu_frac_drywet = self.model_attributes.get_multivariables_with_bounded_sum_by_category(
            df_afolu_trajectories,
            self.modvar_list_lndu_frac_drywet,
            1,
            force_sum_equality = True,
            msg_append = """Land use dry/wet fractions by category do not sum to 1. 
                See definition of dict_arrs_lndu_frac_drywet.""",
        )

        # land use fractions in temperate/tropical climate
        dict_arrs_lndu_frac_temptrop = self.model_attributes.get_multivariables_with_bounded_sum_by_category(
            df_afolu_trajectories,
            self.modvar_list_lndu_frac_temptrop,
            1,
            force_sum_equality = True,
            msg_append = """Land use temperate/tropical fractions by category do not sum to 1. 
                See definition of dict_arrs_lndu_frac_temptrop.""",
        )

        out = (
            dict_arrs_agrc_frac_drywet,
            dict_arrs_agrc_frac_temptrop,
            dict_arrs_frst_frac_temptrop,
            dict_arrs_lndu_frac_drywet,
            dict_arrs_lndu_frac_temptrop,
        )

        return out
    


    def get_dicts_tech_to_fuel(self,
        allow_multi_keys: bool = True,
        attribute_prefix: str = _PREFIX_ATTRIBUTE_ENTC_ELEC_GEN,
    ) -> Tuple[Dict[str, str], Dict[str, str]]:
        """Get dictionaries mapping techs to fuels and and fuels to techs.

            Returns a tuple of the form:

            (
                dict_cat_pp_to_cat_enfu,
                dict_cat_enfu_to_cat_pp
            )
        """
        # fuel pycategory
        pycat_enfu = self.model_attributes.get_subsector_attribute(
            self.subsec_name_enfu, 
            "pycategory_primary_element",
        )

        dict_cat_pp_to_cat_enfu = self.model_attributes.get_ordered_category_attribute(
            self.model_attributes.subsec_name_entc,
            f"{attribute_prefix}_{pycat_enfu}",
            clean_attribute_schema_q = True,
            return_type = dict,
            skip_none_q = True,
        )

        # reverse the dictionary
        dict_cat_enfu_to_cat_pp = sf.reverse_dict(
            dict_cat_pp_to_cat_enfu,
            allow_multi_keys = allow_multi_keys,
        )

        out = (
            dict_cat_pp_to_cat_enfu,
            dict_cat_enfu_to_cat_pp
        )

        return out
    



    def get_emissions_co2_from_hwp(self,
        df_afolu_trajectories: pd.DataFrame,
        vec_frst_c_paper: np.ndarray,
        vec_frst_c_wood: np.ndarray,
        multiply_by_frac_c_in_hwp: bool = True,
        units_mass: Union['ModelVariable', str, None] = None,
    ) -> List[pd.DataFrame]:
        """Estimate the CO2 emissions from Harvested Wood Products.

        Function Arguments
        ------------------
        df_afolu_trajectories : 
            DataFrame containing trajectories used to estimate wood removals
        vec_frst_c_paper : np.ndarray
            Vector of mass of forest C needed for paper
        vec_frst_c_wood : np.ndarray
            Vector of mass of forest C needed for wood products

        Keyword Arguments
        -----------------
        multiply_by_frac_c_in_hwp : bool
            Multiply vectors of biomass demands by frac C? If False, assumes
            that input vectors are already in terms of C.
        units_mass : Union['ModelVariable', str, None]
            Units of mass for vec_frst_c_paper and vec_frst_c_wood. If None, it
            is assumed that the units are configuration units.
        """

        ##  INITIALIZATION

        # back projection
        historical_method = self.model_attributes.configuration.get("historical_harvested_wood_products_method")

        # units conversion
        um_mass = self.model_attributes.get_unit("mass")
        units_mass_input = self.get_units_from_specification(units_mass, "mass", )
        units_mass_config = self.get_units_from_specification(None, "mass", )
        scalar_mass = um_mass.convert(units_mass_input, units_mass_config, )

        
        ##  PREPARE FOR FOD

        # get half-life factors for FOD model - start with paper
        vec_frst_k_hwp_paper = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories,
            self.modvar_frst_hwp_half_life_paper,
            return_type = "array_base",
        )
        vec_frst_k_hwp_paper = np.log(2)/vec_frst_k_hwp_paper

        # add wood
        vec_frst_k_hwp_wood = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories,
            self.modvar_frst_hwp_half_life_wood,
            return_type = "array_base",
        )
        vec_frst_k_hwp_wood = np.log(2)/vec_frst_k_hwp_wood

        # totals
        vec_frst_ef_c = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories,
            self.modvar_frst_frac_c_per_hwp,
            return_type = "array_base",
            var_bounds = (0, np.inf),
        )

        if multiply_by_frac_c_in_hwp:
            vec_frst_c_paper = vec_frst_c_paper*vec_frst_ef_c
            vec_frst_c_wood = vec_frst_c_wood*vec_frst_ef_c


        # set a lookback based on some number of years (max half-life to estimate some amount of carbon stock)
        if historical_method == "back_project":

            n_years_lookback = int(self.model_attributes.configuration.get("historical_back_proj_n_periods"))

            if n_years_lookback > 0:
                
                (
                    vec_frst_c_paper,
                    vec_frst_c_wood,
                    vec_frst_k_hwp_paper,
                    vec_frst_k_hwp_wood,
                ) = self.back_project_hwp_c_k(
                    n_years_lookback,
                    vec_frst_c_paper,
                    vec_frst_c_wood,
                    vec_frst_k_hwp_paper,
                    vec_frst_k_hwp_wood,
                )


        else:
            # set up n_years_lookback to be based on historical
            n_years_lookback = 0
            msg = f"""Error in get_emissions_co2_from_hwp(): 
            historical_harvested_wood_products_method 'historical' not supported 
            at the moment.
            """
            raise ValueError(msg)


        ## RUN ASSUMPTIONS USING STEADY-STATE ASSUMPTIONS (see Equation 12.4)

        # initialize using Equation 12.4 for paper and wood
        vec_frst_c_from_hwp_paper = np.zeros(len(vec_frst_k_hwp_paper))
        vec_frst_c_from_hwp_paper[0] = np.mean(
            vec_frst_c_paper[0:min(5, len(vec_frst_c_paper))]
        )/vec_frst_k_hwp_paper[0]

        vec_frst_c_from_hwp_wood = np.zeros(len(vec_frst_k_hwp_wood))
        vec_frst_c_from_hwp_wood[0] = np.mean(
            vec_frst_c_wood[0:min(5, len(vec_frst_c_wood))]
        )/vec_frst_k_hwp_wood[0]


        # First Order Decay (FOD) implementation
        for i in range(len(vec_frst_c_from_hwp_paper) - 1):
            # paper
            current_stock_paper = vec_frst_c_from_hwp_paper[0] if (i == 0) else vec_frst_c_from_hwp_paper[i]
            exp_k_paper = np.exp(-vec_frst_k_hwp_paper[i])
            vec_frst_c_from_hwp_paper[i + 1] = current_stock_paper*exp_k_paper + ((1 - exp_k_paper)/vec_frst_k_hwp_paper[i])*vec_frst_c_paper[i]

            # wood
            current_stock_wood = vec_frst_c_from_hwp_wood[0] if (i == 0) else vec_frst_c_from_hwp_wood[i]
            exp_k_wood = np.exp(-vec_frst_k_hwp_wood[i])
            vec_frst_c_from_hwp_wood[i + 1] = current_stock_wood*exp_k_wood + ((1 - exp_k_wood)/vec_frst_k_hwp_wood[i])*vec_frst_c_wood[i]

        # reduce from look back
        if n_years_lookback > 0:
            vec_frst_c_from_hwp_paper = vec_frst_c_from_hwp_paper[(n_years_lookback - 1):]
            vec_frst_c_from_hwp_wood = vec_frst_c_from_hwp_wood[(n_years_lookback - 1):]
            
        vec_frst_c_from_hwp_paper_delta = vec_frst_c_from_hwp_paper[1:] - vec_frst_c_from_hwp_paper[0:-1]
        vec_frst_c_from_hwp_wood_delta = vec_frst_c_from_hwp_wood[1:] - vec_frst_c_from_hwp_wood[0:-1]


        # get emissions from co2
        vec_frst_emissions_co2_hwp = vec_frst_c_from_hwp_paper_delta + vec_frst_c_from_hwp_wood_delta
        vec_frst_emissions_co2_hwp *= -1*self.factor_c_to_co2
        vec_frst_emissions_co2_hwp *= scalar_mass

        #*= self.model_attributes.get_scalar(
        #    self.model_ippu.modvar_ippu_demand_for_harvested_wood, 
        #    "mass",
        #)


        list_dfs_out = [
            self.model_attributes.array_to_df(
                vec_frst_emissions_co2_hwp, 
                self.modvar_frst_emissions_co2_hwp,
            )
        ]

        return list_dfs_out
    
    

    def get_lde(self,
    ) -> 'LivestockDietEstimator':
        """Get the LivestockDietEstimator used to allocate feed sources, a
            critical component of using residuals and the integrated biomass/
            energy system.
        """

        # get attribute table
        attr_lvst = self.attr_lvst

        # ordered input arguments
        args_ordered = [attr_lvst.n_key_values]
        args_ordered = tuple(args_ordered)

        # get the estimator
        lde = suo.LivestockDietEstimator(*args_ordered, )

        return lde
    


    def get_lde_costs(self,
    ) -> np.ndarray:
        """

        Function Arguments
        ------------------
        lurf : float
            Land Use Reallocation Factor value. If > 0, used to 
            
        """

        cost_lfi = 10**8
        cost_new_high = 9000
        
        #
        # costs
        # lurf_active = lurf > 0
        # costs_imports_crops = 3
        # costs_new_crops = cost_new_high if not lurf_active else 10
        # costs_new_pastures = cost_new_high if not lurf_active else 10
        #
        # CONSISTENT
        # 1. Pastures always 0
        # 2. existing crops are 1
        # 3. imports are 2 (bounded)
        # 4. "new" 

        dict_costs = {
            "crop_residues": 1,                             # look at crops residues and crops at same lvel
            "crops_cereals": 1,                             # look at crops after patures
            "crops_non_cereals": 1,                         # ""  "" 
            "pastures": 1,                                  # always leverage pastures if available
            "crop_residues_new": 3,                         # new crops + residues are always last
            "crops_cereals_new": 3,                         # ""  ""
            "crops_non_cereals_new": 3,                     # ""  ""
            "pastures_new": 3,                              # ""  ""
            "crop_imports_cereals": 2,                      # If lurf > 0, imports are fixed; otherwise, they are the slack
            "crop_imports_non_cereals": 2,                  # ""  ""
            "pasture_imports": 2                            # ""  ""
        }

        vec_out = np.array(
            [dict_costs.get(x) for x in self.lde.labels_col]
        )

        return vec_out



    def get_lde_crop_import_fracs(self,
        i: int,
        vec_agrc_yield: np.ndarray,         
    ) -> Tuple[np.ndarray]:
        """Get the import fractions of cereals and non-cereals. Returns a (2, )
            tuple of the form

            (
                vec_import_fracs,       # vector of import fractions for cereals
                                        # and non-cereals
                vec_imports,            # vector of import totals for cereals
                                        # and non-cereals

            )

        Function Arguments
        ------------------
        vec_agrc_yield : np.ndarray
            Vector of the expected yield
        """
        # set some vecs
        vec_exports = self.arrays_agrc.arr_agrc_equivalent_exports[i]
        vec_frac_feed = self.arrays_agrc.arr_agrc_frac_animal_feed[i]
        vec_frac_imports = self.arrays_agrc.arr_agrc_frac_demand_imported[i]

        # non-cereal indices
        inds_nc = self.inds_agrc_non_cereal

        # get weights for non-cereal imports
        vec_weights = (vec_agrc_yield*vec_frac_feed)[inds_nc]
        vec_weights /= vec_weights.sum()
        frac_imports_nc = np.dot(vec_weights, vec_frac_imports[inds_nc])

        # get total imports of non-cereals
        #   D = Y - E + I
        #   I = fD = I/D
        #   (I - fI)/f = Y - E
        #   I = f(Y - E)/(1 - f)
        vec_f_nc = vec_frac_imports[inds_nc]
        imports_total_nc = np.nan_to_num(
            vec_f_nc*(vec_agrc_yield[inds_nc] - vec_exports[inds_nc])/(1 - vec_f_nc),
            nan = 0.0,
            posinf = 0.0,
        )
        imports_total_nc = imports_total_nc.sum()

        # get imports of cereals
        exp = vec_exports[self.ind_agrc_cereals]
        f_cereals = vec_frac_imports[self.ind_agrc_cereals]
        y = vec_agrc_yield[self.ind_agrc_cereals]

        imports_total_c = np.nan_to_num(
            f_cereals*(y - exp)/(1 - f_cereals),
            nan = 0.0,
            posinf = 0.0,
        )


        
        ##  SET OUTPUTS
        
        # fractions of imports
        vec_frac_imports = np.array(
            [
                f_cereals,
                frac_imports_nc
            ]
        )

        # import totals
        vec_imports = np.array(
            [
                imports_total_c,
                imports_total_nc,
                0, # pasture imports
            ]
        )

        out = (
            vec_frac_imports,
            vec_imports,
        )

        return out
    


    def get_lde_dietary_bounds(self,
        i: int = 0,
    ) -> List[np.ndarray]:
        """Get dietary bound vectors for the LDE. Uses self.arrays_lvst
        """

        arrs_lvst = self.arrays_lvst
        
        vecs_out = [
            arrs_lvst.arr_lvst_frac_diet_max_from_crop_residues[i],
            arrs_lvst.arr_lvst_frac_diet_max_from_crops_cereals[i],
            arrs_lvst.arr_lvst_frac_diet_max_from_crops_non_cereals[i],
            arrs_lvst.arr_lvst_frac_diet_max_from_pastures[i],
            arrs_lvst.arr_lvst_frac_diet_min_from_crop_residues[i],
            arrs_lvst.arr_lvst_frac_diet_min_from_crops_cereals[i],
            arrs_lvst.arr_lvst_frac_diet_min_from_crops_non_cereals[i],
            arrs_lvst.arr_lvst_frac_diet_min_from_pastures[i],
        ]

        return vecs_out



    def get_lde_est_area_reqd_from_yield(self,
        area_cur: float, 
        j: int,
        lurf: float,
        mat_sol: np.ndarray,
        vec_yield_supply_carrying_capacity: np.ndarray, # vec_lde_supply_carrying_capacity
        vec_yield_supply_constraint: np.ndarray,
        yield_factor: Union[float, None] = None,
    ) -> float:
        """

        Function Arguments
        ------------------
        area_cur : float
            Current area of land use/agrc categorization 
        j : float
            Column index in LDE of base (not import or new) land 
            feed source type
        lurf : float
            Land Use Reallocation Factor
        mat_sol : np.ndarray
            (LDE.m, LDE.n) array storing feed allocation by livestock/
            source type
        vec_yield_supply_carrying_capacity : np.ndarray
            Constraint vector giving the supply available (i.e., maximum
            yield utilization for livestock feed in type j)
        vec_yield_supply_constraint : np.ndarray
            Constraint vector giving the supply available (i.e., maximum
            yield utilization for livestock feed in type j)

        Keyword Arguments
        -----------------
        yield_factor : Union[float, None]
            Optional specification of a yield factor. If specified, area_cur is
            ignored and the yield factor is used to calculate the area required.
        """

        # get the original yield available + the total calculated in LDE
        j_new = self.lde.dict_ind_to_new_ind.get(j, )
        yield_supply_orig = vec_yield_supply_constraint[j]
        yield_lde = mat_sol[:, [j, j_new]].sum()

        # get the ratio; note that the allocation factor is dependent on whether 
        # the ratio is > 1 
        # - ratio > 1: The model accounts for LURF in the demands that are 
        #               provided 
        # - ratio < 1: Land use areas are fixed, and demands are based on shifts 
        #               in LVST demands. In this case, lurf is needed to 
        #               allocate between current supply base of land and what 
        #               would be required to satisfy minimal demands

        ratio = yield_lde/yield_supply_orig

        if not sf.isnumber(yield_factor):
            if (ratio < 1):
                ratio = min(
                    yield_lde/vec_yield_supply_carrying_capacity[j],
                    1,
                )

            # get the target area for the feed source
            area_total_required = area_cur*ratio
            return area_total_required


        # reset ratio if using yield factor
        # - the "carrying capacity" base is assumed to be at full, based on
        #   unadjusted land use; we scale this by the solved 
        yield_dem = yield_lde
        if ratio < 1:
            yield_dem = (
                yield_lde*lurf
                + vec_yield_supply_constraint[j]*(1 - lurf)
            )

        area_total_required = yield_dem/yield_factor

        return area_total_required
    


    def get_lde_fraction_residues_for_feed(self,
        i: Union[int, None] = None,
    ) -> np.ndarray:
        """Get the array storing the fraction of crop residues generated that
            are available for livestock feed. Optional specification of row i
            through kwarg
        """
        # copy to avoid modifying in place
        arr_out = (
            self
            .arrays_agrc
            .dict_residue_pathways
            .get(
                self.modvar_agrc_frac_residues_removed_for_feed,
            )
            .copy()
        )

        if sf.isnumber(i, integer = True, ):
            arr_out = arr_out[i]

        return arr_out
    


    def get_lde_lndu_initial_adjustment_factors(self,
        *args,
        **kwargs,
    ) -> Tuple:
        """Get adjustment factors that represent physical/economic
            characteristics of the system, including:

            * ratio_yield:
                Use rate of available pasture land. This represents how 
                much available pasture is used. Lower average use rates are
                associated with lower intensity grazing, but may induce
                higher demands for land. Higher average use rates may do
                the opposite
            * vec_agrc_frac_imports_for_lvst:
                Fraction of imports available that are used for livestock.
                Used to set availability of imports in LDE.

        Wrapper for self.get_lde_lvst_land_demands(). Returns a tuple of the 
            form:   
                out = (
                    sol_init,
                    lvst_dietary_mass_factor,
                    ratio_yield,
                    vec_import_fracs_for_lvst,
                )
        """
        # get demands for land and feed using the LDE
        (
            sol_init,
            _,
            lvst_dietary_mass_factor, 
            ratio_yield,
            vec_import_fracs_for_lvst,
            _,
            _,
            _,
            _, 
        ) = self.get_lde_lvst_land_demands(
            *args,
            lvst_dietary_mass_factor = 1.0,     
            vec_agrc_frac_imports_for_lvst = None,
            **kwargs,
        )

        out = (
            sol_init,
            lvst_dietary_mass_factor,
            ratio_yield,
            vec_import_fracs_for_lvst,
        )

        return out
    


    def get_lde_lvst_land_demands(self,
        i: int,
        factor_lndu_yf_pasture_avg: float,
        lurf: float, 
        vec_agrc_area: np.ndarray,
        vec_agrc_regression_b: np.ndarray,
        vec_agrc_regression_m: np.ndarray,
        vec_agrc_yield_factors: np.ndarray,
        vec_lndu_area: np.ndarray,
        vec_lvst_annual_feed_per_capita: np.ndarray,
        vec_lvst_demand: np.ndarray,
        lvst_dietary_mass_factor: float = 1.0,   
        vec_agrc_frac_imports_for_lvst: Union[np.ndarray, None] = None,
        **kwargs,
    ) -> Tuple:
        """Using the LivestockDietaryEstimator, get demands for land use.
            Follows these steps:

            (A) Run the LDE with *no reallocation* in initial period. Use
                this to determine feed demands and the dietary mass factor
                that will apply for future runs. 

            (B) In other runs, do the following:
                1. Run with LURF == 1/allowing new allocations of feed with
                    LVST demand (D)
                2. Get feed allocations by livestock type
                3. Determine maximum carrying capacity (C) for fixed land 
                    (LURF = 0) based on solved feed allocations
                4. Use LURF (r) to find target population T as 
                    T = rD + (1 - r)C
                5. Solve problem with new allocations allowed and target
                    population
                6. New allocations are then passed to the QAdjuster as 
                    targets
                7. Using available land from the QAdjuter, calculate
                    available population
                    
            (3) After solving, use carrying capacity estimate to generate
                final population.

        Returns a tuple of the following form:

            (
                sol_init,
                sol_new,  
                factor_dmf, 
                ratio_yield,                    # ratio of yield used to total
                                                # available; used in first time
                                                # period
                vec_import_fracs_for_lvst,      # fraction of imports available
                                                # used for feed
                vec_carrying_capacity,
                vec_supply_carrying_capacity,
                vec_lde_supply,  
            )
        """

        ##  B.1: - PRELIMINARY RUN OF LDE

        # if initializing, run without allowing new to determine the 
        # scaling factors needed to actually support the livestock
        # population; this will be carried forth through the rest of
        # the runs

        # if initializing, *do not allow new*
        allow_new = (i != 0)
        # setup shared arguments (ordered, starting)
        args_base = (
            i,
            factor_lndu_yf_pasture_avg,
            vec_agrc_area,
            vec_agrc_regression_b,
            vec_agrc_regression_m,
            vec_agrc_yield_factors,
            vec_lndu_area,
            vec_lvst_annual_feed_per_capita,
        )

    
        (
            sol_init, 
            factor_dmf, 
            vec_lde_supply,
        ) = self.run_lde(
            *args_base,
            vec_lvst_demand,
            allow_new = allow_new,
            mass_balance_adjustment = lvst_dietary_mass_factor,
            vec_agrc_frac_imports_for_lvst = vec_agrc_frac_imports_for_lvst,
            **kwargs,
        )

        (
            ratio_yield,
            vec_import_fracs_for_lvst,
        ) = self.get_lde_use_adjustment_ratios(
            sol_init,
            vec_lde_supply,
        )
        
            
        # on first iteration, just have to return this info
        if i == 0:
            out = (
                sol_init,
                None, 
                factor_dmf, 
                ratio_yield,
                vec_import_fracs_for_lvst,
                vec_lvst_demand,        # at init, feeds are scaled so that this is met
                vec_lvst_demand,
                vec_lde_supply,
                vec_lde_supply,  
            )
            return out


        ##  B.2-5: - GET CARRYING CAPACITY, DETERMINE TARGET POP, SOLVE AGAIN

        # b2 and 3--feed shares (internal) and carrying capacity
        (
            vec_pop_carrying_capacity,
            vec_supply_carrying_capacity,
        ) = self.estimate_lde_carrying_capacity_lvst(
            *args_base,
            vec_lvst_demand,
            mass_balance_adjustment = lvst_dietary_mass_factor,
            vec_agrc_frac_imports_for_lvst = vec_agrc_frac_imports_for_lvst,
            **kwargs,
        )

        # b4--target population is determined by reallocation factor
        vec_pop_target = (
            lurf*vec_lvst_demand
            + (1 - lurf)*vec_pop_carrying_capacity
        )

        # b5--solve again with target population, 
        (
            sol_new, 
            factor_dmf,
            vec_lde_supply, 
        ) = self.run_lde(
            *args_base,
            vec_pop_target,                   # note: - set target pop here
            allow_new = True,                 #       - ensure allow_new is True
            mass_balance_adjustment = lvst_dietary_mass_factor,
            vec_agrc_frac_imports_for_lvst = vec_agrc_frac_imports_for_lvst,
            **kwargs,
        )
        
        out = (
            sol_init,
            sol_new, 
            factor_dmf, 
            ratio_yield, 
            vec_import_fracs_for_lvst,
            vec_pop_carrying_capacity,
            vec_pop_target,
            vec_supply_carrying_capacity,
            vec_lde_supply, 
        )
        
        return out
    


    def estimate_lde_lvst_new_lndu_demands(self,
        sol: Union['sco.OptimizeResult', np.ndarray],
        lurf: float,
        factor_lndu_yf_pasture_avg: float, 
        vec_agrc_area: np.ndarray, 
        vec_agrc_crop_fraction_lvst: np.ndarray,
        vec_lde_supply: np.ndarray,
        vec_lde_supply_cc: np.ndarray,
    ) -> np.ndarray:
        """Estimate new demands for land based on the results
            of the LDE

        Function Arguments
        ------------------
        sol : Union['sco.OptimizeResult', np.ndarray]
            Solution from the LDE with 
        """

        ##  INITIALIZATION

        lde = self.lde
        
        # some shortcuts--lde inds
        ind_cc = lde.ind_crops_cereals
        ind_cnc = lde.ind_crops_non_cereals
        ind_cr = lde.ind_crop_residues
        ind_p = lde.ind_pastures

        # agrc inds
        ind_agrc_c = self.ind_agrc_cereals
        inds_agrc_nc = self.inds_agrc_non_cereal
        ind_lndu_p = self.ind_lndu_pstr
        
        # get the solution matrix and other derivatives
        mat_sol = self.get_lde_mat_from_sol(sol, )
        vec_agrc_area_feed = vec_agrc_area*vec_agrc_crop_fraction_lvst

        
        ##  GET TOTAL AREA TARGET

        vec_agrc_area_target_for_lvst = np.zeros(self.attr_agrc.n_key_values, )
        
        # cereals area
        area_target_cereals = self.get_lde_est_area_reqd_from_yield(
            vec_agrc_area_feed[ind_agrc_c], 
            ind_cc,
            lurf,
            mat_sol,
            vec_lde_supply_cc, # vec_lde_supply_carrying_capacity
            vec_lde_supply,
        )
        
        # non-cereals area
        vec_area_target_non_cereals = self.get_lde_est_area_reqd_from_yield(
            vec_agrc_area_feed[inds_agrc_nc], 
            ind_cnc,
            lurf,
            mat_sol,
            vec_lde_supply_cc, 
            vec_lde_supply,
        )

        # pastures
        area_target_pastures = self.get_lde_est_area_reqd_from_yield(
            None,
            ind_p,
            lurf,
            mat_sol,
            vec_lde_supply_cc,
            vec_lde_supply,
            yield_factor = factor_lndu_yf_pasture_avg,
        )
        

        # update output vector
        vec_agrc_area_target_for_lvst[ind_agrc_c] = area_target_cereals
        vec_agrc_area_target_for_lvst[inds_agrc_nc] = vec_area_target_non_cereals
        vec_agrc_area_target_for_lvst = np.nan_to_num(
            vec_agrc_area_target_for_lvst,
            nan = 0.0,
            posinf = 0.0,
        )

        # set out
        out = (
            area_target_pastures,
            vec_agrc_area_target_for_lvst
        )

        return out
    


    def get_lde_mat_from_sol(self,
        sol: Union['sco.OptimizeResult', np.ndarray], 
    ) -> Union[np.ndarray, None]:
        """Pass a solution, vector of results (dim self.mn), or matrix with dim
            (self.m, self.n) to return matrix. Returns None if otherwise 
            invalid.
        """

        lde = self.lde
        mat_sol = sol

        # checks on input specification
        if isinstance(sol, suo.sco.OptimizeResult):
            if sol.x is None:
                return None
            mat_sol = lde.display_as_matrix(sol.x, )

        # check that type is numpy
        if not isinstance(mat_sol, np.ndarray):
            return None
        
        # reshape if set as a vector
        if mat_sol.shape == (lde.mn, ):
            mat_sol_tmp = mat_sol.reshape((lde.m, lde.n, ))
            mat_sol = mat_sol_tmp

        # verify shape
        if mat_sol.shape != (lde.m, lde.n):
            return None
        
        return mat_sol
    


    def get_lde_use_adjustment_ratios(self,
        sol: Union['sco.OptimizeResult', np.ndarray],
        vec_lde_supply: np.ndarray,
    ) -> np.ndarray:
        """Get the ratio of 
            (1) yield used to available yield in existing pastures and
            (2) import used to available imports
        
            These are used to set land use demands for future growth (after 
            initialization)
        """

        mat_sol = self.get_lde_mat_from_sol(sol, )
        ind_p = self.lde.ind_pastures

        # yields
        yield_consumed = mat_sol[:, ind_p].sum()
        yield_available = vec_lde_supply[self.lde.ind_pastures]
        ratio_yield = (
            0 
            if (yield_available == 0) 
            else yield_consumed/yield_available
        )

        # import ratios
        inds_imps = sorted(list(self.lde.dict_ind_to_imp_ind.values()))
        vec_total_imps_used = mat_sol[:, inds_imps].sum(axis = 0, )
        vec_import_fracs_for_lvst = np.nan_to_num(
            vec_total_imps_used/vec_lde_supply[inds_imps],
            nan = 0.0,
            posinf = 0.0,
        )
        

        out = (
            ratio_yield,
            vec_import_fracs_for_lvst,
        )

        return out
    


    def get_lde_vector_demand(self,
        vec_lvst_feed_per_head: np.ndarray,
        vec_lvst_pop: np.ndarray,
        mass_balance_adjustment: float = 1.0,
    ) -> np.ndarray:
        """Get the supplies to pass to the LivestockDietaryEstimator. The 
            mass_balance_adjustment can be used to pass the needed adjustment 
            to ensure mass balance of diets in the baseline. 
        """
        vec_demand = vec_lvst_pop*vec_lvst_feed_per_head
        vec_demand *= mass_balance_adjustment

        return vec_demand
    
    

    def get_lde_vector_residue_genfactors(self,
        vec_agrc_area: np.ndarray,
        vec_bagasse_factor: np.ndarray,
        vec_frac_dm: np.ndarray,
        vec_frac_residues_for_feed: np.ndarray,
        vec_regression_b: np.ndarray,
        vec_regression_m: np.ndarray,
        vec_yf: np.ndarray,
    ) -> Tuple[np.ndarray]:
        """Get the residue generation factor for the given time step. Returns a
            tuple of the form 
        
            (
                vec_residue_gfs,            # genfactors by crop
                vec_residue_gfs_for_lde,    # genfactors reduced to cereals and
                                            # non-cereals
            )

        Keyword Arguments
        -----------------
        generate_lde_input : bool
            * True:     Generates the residue generation factors for cereals and 
                        non-cereals based on crop fractions
            * False:    Returns the vector of generation factors for each crop
                        type
        """
        
    
        # get the residues total
        vec_residue_gfs = vec_regression_m*vec_yf + vec_regression_b
        vec_residue_gfs *= vec_frac_dm

        # now, divide by yield factors and multiply by how much is actually available for feed
        vec_residue_gfs = np.nan_to_num(
            vec_residue_gfs/vec_yf,
            nan = 0.0,
            posinf = 0.0,
        )

        # finally, replace bagasse generation factor--cats are mutually 
        # exclusive, so can simply add here
        # then, multiply by fraction available for feed
        vec_residue_gfs += vec_bagasse_factor
        vec_residue_gfs *= vec_frac_residues_for_feed

        
        ##  REDUCE VECTORS

        # non-cereal indices
        inds_nc = self.inds_agrc_non_cereal
        
        # get weights for non-cereal crops
        vec_weights = (vec_yf*vec_agrc_area)[inds_nc]
        vec_weights /= vec_weights.sum()
        gen_factor_avg_nc = np.dot(vec_weights, vec_residue_gfs[inds_nc])

        vec_residue_gfs_for_lde = np.array(
            [
                vec_residue_gfs[self.ind_agrc_cereals],
                gen_factor_avg_nc
            ]
        )


        # build output tuple
        out = (
            vec_residue_gfs,
            vec_residue_gfs_for_lde,
        )

        return out
    

    
    def get_lde_vector_supply(self,
        factor_pasture_yield: float,
        vec_agrc_area: np.ndarray,
        vec_agrc_genfactor_residues: np.ndarray,
        vec_agrc_frac_lvst: np.ndarray,
        vec_agrc_import_totals: np.ndarray,
        vec_agrc_yf: np.ndarray,
        vec_lndu_area: np.ndarray,
        vec_bounds_new: Union[np.ndarray, None] = None,
    ) -> np.ndarray:
        """Get the supplies to pass to the LivestockDietaryEstimator. Assume
            everything is in correct units.
        """
        # get yield available for pastures
        yield_pastures = vec_lndu_area[self.ind_lndu_pstr]*factor_pasture_yield
        
        # total yield + residues available
        vec_agrc_yield = vec_agrc_area*vec_agrc_yf
        total_residues = np.dot(vec_agrc_yield, vec_agrc_genfactor_residues)
        
        # get key constraints
        vec_agrc_yield_lvst = vec_agrc_yield*vec_agrc_frac_lvst
        yield_for_lvst_cereals = vec_agrc_yield_lvst[self.ind_agrc_cereals]
        yield_for_lvst_non_cereals = vec_agrc_yield_lvst.sum() - yield_for_lvst_cereals

        # bounds on new lands + residues
        bounds_new = (
            list(vec_bounds_new) 
            if isinstance(vec_bounds_new, np.ndarray) 
            else [np.inf for x in range(4)]
        )

        # initialize the supply
        vec_supply = [
            total_residues,
            yield_for_lvst_cereals,
            yield_for_lvst_non_cereals,
            yield_pastures
        ]

        # add in bounds on new lands + imports
        vec_supply += bounds_new
        vec_supply += list(vec_agrc_import_totals)
        vec_supply = np.array(vec_supply)


        return vec_supply
    


    def format_lndu_conversion_emissions_and_scale_secondary_forest(self,
        arrs_lndu_emissions_conv_agb_matrices: np.ndarray,
        scalar_secondary_forest_conversions: Union[np.ndarray, float] = 1.0,
    ) -> pd.DataFrame:
        """Scale conversion emissions *out* of secondary forest based on biomass
            accumulation from NPP (calculate assuming that original secondary
            is coverted first) 
        """
        arrs_out = arrs_lndu_emissions_conv_agb_matrices.copy()
        n, _ = arrs_out[0].shape
        w = np.where(np.arange(n) != self.ind_lndu_fsts)[0]

        for i, arr in enumerate(arrs_out):
            arr[self.ind_lndu_fsts, w] *= (
                scalar_secondary_forest_conversions[i]
                if isinstance(scalar_secondary_forest_conversions, np.ndarray)
                else scalar_secondary_forest_conversions
            )
            arrs_out[i] = arr

        # scale the secondary forest conversion emissions and convert land use conversion emission totals to config
        df_lndu_emissions_conv_matrices = self.format_transition_matrix_as_input_dataframe(
            arrs_out,
            exclude_time_period = True,
            modvar = self.modvar_lndu_emissions_conv,
        )

        return df_lndu_emissions_conv_matrices
        


    def format_transition_matrix_as_input_dataframe(self,
        mat: np.ndarray,
        exclude_time_period: bool = False,
        field_key: str = "key",
        key_vals: Union[List[str], None] = None,
        modvar: Union[str, 'ModelVariable', None] = None,
        vec_time_periods: Union[List, np.ndarray, None] = None,
    ) -> Union[pd.DataFrame, None]:
        """Convert an input transition matrix mat to a wide dataframe using 
            AFOLU.modvar_lndu_prob_transition as variable template

        NOTE: Returns None on error.


        Function Arguments
        ------------------
        mat : np.ndarray
            Row-stochastic transition matrix to format as wide data frame OR
            array of row-stochastic transition matrices to format. If specifying
            as array matrices, format_transition_matrix_as_input_dataframe()
            will interpret as being associated with sequential time periods. 
            * NOTE: Time periods can be specified using vec_time_periods. 
                Time periods specified in this way must have the same length
                as the array of matrices.

        Keyword Arguments
        -----------------
        exclude_time_period : bool
            Drop time period from data frame?
        field_key : str
            Temporary field to use for merging
        key_vals : Union[List[str], None]
            Ordered land use categories representing states in mat. If None, 
            defaults to attr_lndu.key_values. Should be of length n for an nxn 
            transition matrix.
        modvar : Union[str, 'ModelVariable', None]
            Optional specification of I/J model variable to use. If None,
            defaults to transition probability 
            (self.modvar_lndu_prob_transition)
        vec_time_periods : Union[List, np.ndarray, None]
            Optional vector of time periods to specify for matrices. Does not 
            affect implementation with single matrix. If None and mat is an 
            array of arrays, takes value of: 
                * ModelAttributes.time_period key_values (if mat is of same 
                    length)
                * range(len(mat)) otherwise
        """
        attr_lndu = self.attr_lndu
        field_time_period = self.model_attributes.dim_time_period
        attr_time_period = self.model_attributes.get_dimensional_attribute_table(field_time_period)
        
        key_vals = (
            attr_lndu.key_values 
            if (key_vals is None)
            else [x for x in key_vals if x in attr_lndu.key_values]
        )
        
        modvar = (
            modvar
            if self.model_attributes.get_variable(modvar) is not None
            else self.modvar_lndu_prob_transition
        )


        ##  INITIALIZATION AND CHECKS

        # shared variables in melt/pivot
        field_field = "field"
        field_value = "value"
        field_variable = "variable"

        # check if is a single matrix; if so, treat as list and reduce later
        is_single_matrix = (len(mat.shape) == 2)
        mat = np.array([mat]) if is_single_matrix else mat
        mat_shape = mat.shape
        vec_time_periods = np.zeros(1) if is_single_matrix else vec_time_periods

        # check specification of time periods
        if vec_time_periods is None:
            # default to model attributes time period key values if same length
            vec_time_periods = (
                np.arange(mat_shape[0]).astype(int)
                if mat_shape[0] != len(attr_time_period.key_values)
                else attr_time_period.key_values
            )

        elif not sf.islistlike(vec_time_periods):
            tp = str(type(vec_time_periods))
            self._log(
                f"Error in format_transition_matrix_as_input_dataframe: invalid type specifiation '{tp}' of vec_time_periods.",
                type_log = "error"
            )
            return None

        elif len(vec_time_periods) != len(mat):
            self._log(
                f"Error in format_transition_matrix_as_input_dataframe: invalid specifiation of vec_time_periods. The length of vec_time_periods ({len(vec_time_periods)}) and mat ({mat.shape[0]}) must be the same.",
                type_log = "error"
            )
            return None


        ##  BUILD DATA FRAME

        # setup new fields - key values and time periods
        field_key_vals = [x[1] for x in itertools.product(np.ones(mat_shape[0]), key_vals)]
        field_time_periods = (
            np.concatenate(
                np.outer(
                    vec_time_periods, 
                    np.ones(mat.shape[1])
                )
            )
            .astype(int)
        )

        # generate data frame before melting
        df_mat = pd.DataFrame(
            np.concatenate(mat), 
            columns = key_vals
        )
        df_mat[field_key] = field_key_vals
        df_mat[field_time_period] = field_time_periods


        ##  MELT, APPLY VARIABLES, THEN PIVOT

        # note: sorting is important here to ensure that variable names generated below are in correct order
        df_out = (
            pd.melt(
                df_mat, 
                id_vars = [field_time_period, field_key], 
                value_vars = key_vals,
                var_name = field_variable,
                value_name = field_value,
            )
            .sort_values(by = [field_time_period, field_key, field_variable])
            .reset_index(drop = True)
        )

        # get vars and expand 
        field_variables = self.model_attributes.build_variable_fields(
            modvar,
            restrict_to_category_values = key_vals,
        )
        field_variables = [x[1] for x in itertools.product(np.ones(mat_shape[0]), field_variables)]
        df_out[field_field] = field_variables

        # pivot and drop time period if returning as single matrix
        df_out = sf.pivot_df_clean(
            df_out[[field_time_period, field_value, field_field]],
            [field_field],
            [field_value]
        )
        (
            df_out.drop([field_time_period], axis = 1, inplace = True)
            if is_single_matrix | exclude_time_period
            else None
        )

        return df_out
    


    def get_ilu_agrc_area_target_nonfeed(self,
        i: int,
        lurf: float,
        arr_agrc_yield_factors: np.ndarray,
        arr_lndu_frac_increasing_net_exports_met: np.ndarray,
        arr_lndu_frac_increasing_net_imports_met: np.ndarray,
        arr_agrc_production_nonfeed_unadj: np.ndarray,
        vec_agrc_cropland_area_proj: np.ndarray,
    ) -> Tuple[np.ndarray]:
        """Estimate target area by crop for non-feed purposes (human 
            consumption and fuels etc.). EXCLUDES estimates for feed, which
            are taken from self.estimate_lde_lvst_new_lndu_demands()
        """

        # some init
        vec_agrc_frac_feed = self.arrays_agrc.arr_agrc_frac_animal_feed[i + 1]
        vec_agrc_total_dem_yield = arr_agrc_production_nonfeed_unadj[i + 1].copy()
        vec_agrc_cropland_area_proj_nonfeed = vec_agrc_cropland_area_proj*(1 - vec_agrc_frac_feed)

        # calculate net surplus for yields
        vec_agrc_proj_yields = vec_agrc_cropland_area_proj_nonfeed*arr_agrc_yield_factors[i + 1]

        # get unmet demands
        vec_agrc_unmet_demand_yields = vec_agrc_total_dem_yield - vec_agrc_proj_yields
        vec_agrc_unmet_demand_yields_to_impexp = (
            sf.vec_bounds(
                vec_agrc_unmet_demand_yields, 
                (0, np.inf)
            )
            *arr_lndu_frac_increasing_net_imports_met[i + 1, self.ind_lndu_crop]
        )
        vec_agrc_unmet_demand_yields_to_impexp += (
            sf.vec_bounds(
                vec_agrc_unmet_demand_yields, (-np.inf, 0)
            )
            *arr_lndu_frac_increasing_net_exports_met[i + 1, self.ind_lndu_crop]
        )
        vec_agrc_unmet_demand_yields_lost = vec_agrc_unmet_demand_yields - vec_agrc_unmet_demand_yields_to_impexp
        
        # adjust yields for import/export scalar
        vec_agrc_proj_yields_adj = vec_agrc_proj_yields + vec_agrc_unmet_demand_yields_lost
        vec_agrc_yield_factors_adj = np.nan_to_num(
            vec_agrc_proj_yields_adj/vec_agrc_cropland_area_proj_nonfeed, 
            nan = 0.0, 
            posinf = 0.0,
        ) # replaces arr_agrc_yield_factors[i + 1] below
        vec_agrc_total_dem_yield = vec_agrc_proj_yields_adj + vec_agrc_unmet_demand_yields_to_impexp

        # now, generate modified crop areas and net surplus of crop areas
        vec_agrc_dem_cropareas = np.nan_to_num(
            vec_agrc_total_dem_yield/vec_agrc_yield_factors_adj, 
            nan = 0.0, 
            posinf = 0.0,
        )
        vec_agrc_unmet_demand = vec_agrc_dem_cropareas - vec_agrc_cropland_area_proj_nonfeed
        vec_agrc_reallocation_target = vec_agrc_unmet_demand*lurf
        
        # get surplus yield (increase to net imports)
        vec_agrc_net_imports_increase = (vec_agrc_unmet_demand - vec_agrc_reallocation_target)*vec_agrc_yield_factors_adj
        vec_agrc_cropareas_adj_nonfeed = vec_agrc_cropland_area_proj_nonfeed + vec_agrc_reallocation_target

        # add outputs here
        out = (
            vec_agrc_cropareas_adj_nonfeed,
            vec_agrc_net_imports_increase,
            vec_agrc_reallocation_target,
            vec_agrc_unmet_demand_yields_lost,
        )

        return out
    


    def get_ilu_arrays_for_fuel_shift(self,
        df_input: pd.DataFrame,
        subsec: str,
    ) -> Dict[str, np.ndarray]:
        """Retrieve array of fuel fractions by category within a subsector. Used
            for setting target allocations in the time series simplex shifter 
            for biomass. 
        """

        ##  INITIALIZATION

        # shortcuts and dictionary mapping fuels to model variables
        matt = self.model_attributes
        attr = matt.get_attribute_table(subsec, )
        attr_enfu = matt.get_attribute_table(matt.subsec_name_enfu, )
        dict_fuel_to_frac = self.model_enercons.get_subsec_dict_fuel_to_fuel_modvar(
            subsec, 
        )


        # all categories to build for
        cats = sorted(
            list(
                set(
                    sum(
                        [matt.get_variable_categories(x) for x in dict_fuel_to_frac.values()],
                        []
                    )
                )
            )
        )

        dict_out = {}
        
        
        # iterate over each category/fuel combo
        for cat in cats:

            # initialize the array
            arr = np.zeros((df_input.shape[0], attr_enfu.n_key_values), )
            
            for j, fuel in enumerate(attr_enfu.key_values):

                # get associated variable
                modvar = matt.get_variable(dict_fuel_to_frac.get(fuel, ), )
                skip = modvar is None
                skip |= (
                    cat not in matt.get_variable_categories(modvar, )
                    if not skip
                    else skip
                )
                
                if skip: continue
                
                # get field and add
                field = modvar.build_fields(category_restrictions = cat, )
                arr[:, j] = df_input[field].to_numpy()
            
            dict_out.update({cat: arr, })

        return dict_out



    def get_ilu_avg_biomass_energy_emission_factors(self,
        df_afolu_trajectories: pd.DataFrame,
        vec_cr_energy: np.ndarray,
        vec_fw_energy: np.ndarray,
    ) -> pd.DataFrame:
        """Get emission factors to pass. Produces two variables:
            
        * modvar_enfu_ef_combustion_co2
            - overwrite CO2 emission factor for biomass in other sectors
        * modvar_entc_ef_combustion_co2_biomass_integrated  
            - integrated average CO2 emissions from biomass in ENTC


        Methodological Notes
        --------------------
        Residue factors as being per mass of dry matter (excl. H2O mass)
            Okello et al. (2013, 
            http://dx.doi.org/10.1016/j.biombioe.2013.06.003) in Table 1 
            demonstrate calculations of energy density (and available) of 
            residues using dry matter
        
        Function Arguments
        ------------------
        df_afolu_trajectories : DataFrame
            DataFrame storing input trajectories
        vec_cr_energy : DataFrame
            Vector storing energy constraint availability for crop residues (in 
            terms of modvar_entc_fuel_constraint_crop_residues)
        vec_fw_energy : DataFrame
            Vector storing energy constraint availability for fuelwood (in terms 
            of modvar_entc_fuel_constraint_fuelwood)
        """
        ##  GET MODEL VARIABLES

        matt = self.model_attributes

        # fuel constraint for residues and fuelwood
        modvar_cr = matt.get_variable(
            self.modvar_entc_fuel_constraint_crop_residues,
        )
        modvar_fw = matt.get_variable(
            self.modvar_entc_fuel_constraint_fuelwood,
        )

        # emission factor vars
        modvar_enfu_ef_avg = matt.get_variable(
            self.model_enercons.modvar_enfu_ef_combustion_co2,
        )
        modvar_entc_ef_avg = matt.get_variable(
            self.modvar_entc_ef_combustion_co2_biomass_integrated,
        )

        # gravimetric energy densities
        modvar_agrc_ged = matt.get_variable(self.modvar_agrc_ged_residues, )
        modvar_enfu_ged = matt.get_variable(
            self.model_enercons.modvar_enfu_energy_density_gravimetric,
        )

        # carbon fraction dry matter
        vec_frst_frac_c_dm = self.arrays_frst.arr_frst_frac_c_per_dm


        ##  GET RESIDUE ESTIMATES

        # average ged residues in terms of modvar_agrc_ged_residues
        vec_agrc_avg_ged_residues = np.nan_to_num(
            (
                self.arrays_agrc.arr_agrc_residue_final_use_energy
                *self.arrays_agrc.arr_agrc_ged_residues
            )
            .sum(axis = 1, )
            /self.arrays_agrc.arr_agrc_residue_final_use_energy.sum(axis = 1, ),
            nan = 0.0,
            posinf = 0.0,
        )

        # average C per mass of dry matter/ Energy/Mass => Mass C/unit Energy
        # convert to appropriate units (modvar_entc_ef_avg)
        vec_ef_avg_cr = (
            self.factor_c_to_co2
            *np.nan_to_num(
                vec_frst_frac_c_dm/vec_agrc_avg_ged_residues,  # 0.47/(15 mj/tonne) -> 0.47 tonne C /15 mj
                nan = 0,
                posinf = 0,
            )
            *self.model_attributes.get_variable_unit_conversion_factor(
                modvar_agrc_ged, 
                modvar_entc_ef_avg, 
                "mass",
            )
            /self.model_attributes.get_variable_unit_conversion_factor(
                modvar_agrc_ged, 
                modvar_entc_ef_avg, 
                "energy",
            )
        )


        ##  FUELWOOD ESTIMATE

        # 
        vec_enfu_avg_ged_biomass = modvar_enfu_ged.get_from_dataframe(
            df_afolu_trajectories,
            expand_to_all_categories = True,
            return_type = "array",
        )[:, self.ind_enfu_biomass]

        # average C per mass of dry matter/ Energy/Mass => Mass C/unit Energy
        # convert to appropriate units (modvar_entc_ef_avg)
        vec_ef_avg_fw = (
            self.factor_c_to_co2
            *np.nan_to_num(
                vec_frst_frac_c_dm/vec_enfu_avg_ged_biomass,  # 0.47/(15 mj/tonne) -> 0.47 tonne C /15 mj
                nan = 0,
                posinf = 0,
            )
            *self.model_attributes.get_variable_unit_conversion_factor(
                modvar_enfu_ged, 
                modvar_entc_ef_avg, 
                "mass",
            )
            /self.model_attributes.get_variable_unit_conversion_factor(
                modvar_enfu_ged, 
                modvar_entc_ef_avg, 
                "energy",
            )
        )


        ##  GET MIX OF CR/FW FOR ENTC COMBUSTION FACTOR (reporting)

        vec_cr_energy_comp = (
            vec_cr_energy
            *self.model_attributes.get_variable_unit_conversion_factor(
                modvar_cr, 
                modvar_fw, 
                "energy",
            )
        )

        vec_energy_total = vec_cr_energy_comp + vec_fw_energy
        vec_entc_ef_avg = (vec_ef_avg_cr*vec_cr_energy_comp + vec_ef_avg_fw*vec_fw_energy)/vec_energy_total

        # set to reduce from dataframe
        arr_entc_ef_avg = modvar_entc_ef_avg.get_from_dataframe(
            modvar_entc_ef_avg.spawn_default_dataframe(
                length = df_afolu_trajectories.shape[0],
            ),
            expand_to_all_categories = True,
            return_type = "array",
        )

        _, ind_entc_bmass = self.get_ind_entc_pp_biomass()
        arr_entc_ef_avg[:, ind_entc_bmass] = vec_entc_ef_avg
         

        df_out = [
            self.model_attributes.array_to_df(
                arr_entc_ef_avg,
                modvar_entc_ef_avg,
                reduce_from_all_cats_to_specified_cats = True,
            )
        ]


        ##  ADD OUTPUT FOR COMBUSTION FACTOR FOR 

        vec_ef_avg_fw *= (
            self.model_attributes.get_variable_unit_conversion_factor(
                modvar_entc_ef_avg, 
                modvar_enfu_ef_avg,
                "mass",
            )
            /self.model_attributes.get_variable_unit_conversion_factor(
                modvar_entc_ef_avg, 
                modvar_enfu_ef_avg, 
                "energy",
            )
        )

        # build the dataframe and add to output DataFrame list
        df_enfu_ef = modvar_enfu_ef_avg.build_fields(
            category_restrictions = self.cat_enfu_biomass,
        )
        df_enfu_ef = pd.DataFrame({df_enfu_ef: vec_ef_avg_fw, })

        df_out += [df_enfu_ef]

        return df_out



    def get_ilu_fuel_shifts_from_biomass(self,
        df_afolu_trajectories: pd.DataFrame,
        vec_biomass_scalar: np.ndarray,
    ) -> pd.DataFrame:
        """Using biomass demands satsifed from BCL, scale fuel fractions if 
            reductions are required due to stock depletion.

        Function Arguments
        ------------------
        df_afolu_trajectories : pd.DataFrame
            Input DataFrame containing EnergyConsumption fuel fraciton variables
            for INEN, SCOE, and TRNS
        vec_biomass_scalar : np.ndarray
            Vector to scale biomass demands, estimated as 

            vec_demand_met/vec_demanded

            
        """

        # initialize some SSP indices
        matt = self.model_attributes
        attr_enfu = matt.get_attribute_table(matt.subsec_name_enfu, )
        ind_biomass = self.ind_enfu_biomass
        ind_charcoal = self.ind_enfu_charcoal

        # set the dictionary mapping biomass to the scalar
        dict_vec_scalars = {
            ind_biomass: vec_biomass_scalar, 
            ind_charcoal: vec_biomass_scalar,
        }

        # initialize output dataframe
        df_out = []
        

        ##  ITERATE OVER EACH ENERGY CONSUMPTION SUBSECTOR TO SCALE
        
        subsecs = [
            matt.subsec_name_inen,
            matt.subsec_name_scoe,
            matt.subsec_name_trns
        ]

        for subsec in subsecs:
            dict_cat_to_fuel_shares = self.get_ilu_arrays_for_fuel_shift(
                df_afolu_trajectories,
                subsec,
            )

            # map fuels to associated model variables
            dict_fuel_to_frac = (
                self
                .model_enercons
                .get_subsec_dict_fuel_to_fuel_modvar(
                    subsec, 
                    values_as_modvars = True,
                )
            )

    
            for cat, arr in dict_cat_to_fuel_shares.items():

                # get a shifter
                arr_out = self.check_tss_arrays(arr, dict_vec_scalars, )
                tss = suc.TimeSeriesSimplexShifter(arr_out, )
                arr_out = tss.shift_mass_scalar_vectors(arr_out, dict_vec_scalars, )
                
                # output array is set for every fuel category; iterate to build
                #   fields and extraction column indices
                inds_extract = []
                fields = []
                
                for j, fuel in enumerate(attr_enfu.key_values):
                    
                    modvar = dict_fuel_to_frac.get(fuel, )
                    if modvar is None: continue

                    # build field
                    field = modvar.build_fields(category_restrictions = cat, )
                    if field is None: continue
                
                    fields.append(field)
                    inds_extract.append(j)

                # convert to an output dataframe
                df_cur = pd.DataFrame(
                    arr_out[:, inds_extract], 
                    columns = fields, 
                )

                df_out.append(df_cur, )

        df_out = pd.concat(df_out, axis = 1, )
            

        return df_out



    def get_ilu_lvst_vec_ccs(self,
    ) -> np.ndarray:
        """Get and format the carrying capacity scalar
        """
        vec_lvst_carrying_capacity_scalar = self.arrays_lvst.arr_lvst_carrying_capacity_scalar.copy()
        if vec_lvst_carrying_capacity_scalar[0] == 0:
            raise ValueError(f"Error in carrying capacity scalar; cannot be 0 at time 0.")

        vec_lvst_carrying_capacity_scalar = vec_lvst_carrying_capacity_scalar/vec_lvst_carrying_capacity_scalar[0]

        return vec_lvst_carrying_capacity_scalar
    


    def get_ilu_residues_available_for_biomass(self,
        i: int,
        sol: 'sco.OptimizationResult',
        vec_agrc_area: np.ndarray,
        vec_agrc_bagasse_genfactor: np.ndarray,     # arr_agrc_bagasse_factor[i]
        vec_agrc_dm_frac_crops: np.ndarray,         # arr_dm_frac_crops[i]
        vec_agrc_regression_b: np.ndarray,
        vec_agrc_regression_m: np.ndarray,
        vec_agrc_yield_factors: np.ndarray,
    ) -> np.ndarray:
        """Using the results of the LDE, get biomass from crop residues,
            including Bagasse, available for energy. This is used to 
            adjusted demand for biomass in ENTC, since biomass plants 
            can use residues or wood. 
        """

        # some shorcuts
        vec_frac_for_energy = self.arrays_agrc.arr_agrc_frac_residues_removed_for_energy[i]
        vec_frac_for_feed = self.arrays_agrc.arr_agrc_frac_residues_removed_for_feed[i]

        # get generation factor for residues
        vec_agrc_genfactor_residues, _ = self.get_lde_vector_residue_genfactors(
            vec_agrc_area,
            vec_agrc_bagasse_genfactor,
            vec_agrc_dm_frac_crops,
            np.ones(self.attr_agrc.n_key_values),   # want total residues available, so just set feed frac to 1
            vec_agrc_regression_b,          
            vec_agrc_regression_m,          
            vec_agrc_yield_factors,         
        )

        # vector of residues generated + available residues generated for feed
        vec_agrc_yield = vec_agrc_yield_factors*vec_agrc_area
        vec_agrc_residues_gen = vec_agrc_genfactor_residues*vec_agrc_yield
        vec_agrc_residues_for_feed_avail = vec_agrc_residues_gen*vec_frac_for_feed

        # total residues *used* for feed
        mat_sol = self.lde.display_as_matrix(sol.x, )
        total_residues_for_feed = mat_sol[:, self.lde.ind_crop_residues].sum()
        vec_agrc_residues_for_feed_used = (
            total_residues_for_feed*vec_agrc_residues_for_feed_avail/vec_agrc_residues_for_feed_avail.sum()
        )

        # fraction of all non-feed use that energy represents
        vec_cond_frac_residues_energy = np.nan_to_num(
            vec_frac_for_energy/(1 - vec_frac_for_feed),
            nan = 0.0,
            posinf = 0.0,
        )

        # then, allocate residues not used for feed to energy
        vec_agrc_residues_gen_not_feed = np.clip(
            vec_agrc_residues_gen - vec_agrc_residues_for_feed_used,
            0.0,
            np.inf,
        )

        vec_agrc_residues_gen_available_for_energy = vec_agrc_residues_gen_not_feed*vec_cond_frac_residues_energy

        # return residue totals
        out = (
            vec_agrc_residues_for_feed_used,
            vec_agrc_residues_gen_not_feed,
            vec_agrc_residues_gen_available_for_energy,
        )

        return out



    def get_ilu_unmet_demand_vars(self,
        frac_increasing_net_imports_met: np.ndarray,
        frac_increasing_net_exports_met: np.ndarray,
        vec_dem: np.ndarray,
        vec_prod: np.ndarray,
    ) -> Tuple[np.ndarray]:
        """Get the unmet demand lost and change to net imports from LVST or AGRC
            results. Returns a tuple of the form

            (
                vec_net_import_increase,
                vec_unmet_demand_lost,
            )
        """

        vec_unmet_demand = np.nan_to_num(
            vec_dem - vec_prod,
            nan = 0.0,
            posinf = 0.0,
        )

        vec_unmet_demand_to_impexp = (
            sf.vec_bounds(vec_unmet_demand, (0, np.inf))
            *frac_increasing_net_imports_met
        )
        vec_unmet_demand_to_impexp += (
            sf.vec_bounds(vec_unmet_demand, (-np.inf, 0))
            *frac_increasing_net_exports_met
        )

        vec_unmet_demand_lost = vec_unmet_demand - vec_unmet_demand_to_impexp

        out = (
            vec_unmet_demand_to_impexp,
            vec_unmet_demand_lost,
        )

        return out
    


    def get_ippu_inds_hwp(self,
    ) -> Tuple[int]:
        """Get IPPU indices for paper and wood, respectively
        """
        ind_paper = self.attr_ippu.get_key_value_index(self.cat_ippu_paper, )
        ind_wood = self.attr_ippu.get_key_value_index(self.cat_ippu_wood, )

        out = (
            ind_paper, 
            ind_wood, 
        )

        return out
    


    def get_lndu_area_converted_away_from_convmats(self,
        arrs_lndu_land_conv: np.ndarray,
    ) -> np.ndarray:
        """Shortcut function to calculate the area converted to each type from
            conversion matrices.
        """
        arrs_lndu_conv_away = np.array(
            [
                np.sum(x - np.diag(np.diagonal(x)), axis = 1) 
                for x in arrs_lndu_land_conv
            ]
        )

        return arrs_lndu_conv_away



    def get_lndu_area_converted_into_from_convmats(self,
        arrs_lndu_land_conv: np.ndarray,
    ) -> np.ndarray:
        """Shortcut function to calculate the area converted to each type from
            conversion matrices.
        """

        arrs_lndu_conv_into = np.array(
            [
                np.sum(x - np.diag(np.diagonal(x)), axis = 0, )
                for x in arrs_lndu_land_conv
            ]
        )

        return arrs_lndu_conv_into
    


    def get_lndu_area_drained_organic_soils(self,
        df_afolu_trajectories: pd.DataFrame,
        arr_land_use: np.ndarray,
        arrs_lndu_land_conv: np.ndarray,
    ) -> pd.DataFrame:
        """Get the area of drained organic soils in terms of arr_land_use
            areas.
        
        Function Arguments
        ------------------
        df_afolu_trajectories : pd.DataFrame
            DataFrame containing input trajectories
        arr_land_use : np.ndarray
            Array of land use areas by land use classification in terms of
            region area variable
        arrs_lndu_land_conv : np.ndarray
            Array of land use conversion areas by land use classification 
            in terms of region area variable
            
        Keyword Arguments
        -----------------
        
        """
        ##  INITIALIZE SOME MODEL ATTRIBUTES ELEMENTS

        # land use attribute table and land use pyategory element
        attr_lndu = self.attr_lndu
        pycat_lndu = self.model_attributes.get_subsector_attribute(
            self.model_attributes.subsec_name_lndu,
            "pycategory_primary_element",
        )

        # model variable for fraction drained organic soil
        modvar_dos = self.model_attributes.get_variable(
            self.modvar_lndu_initial_frac_area_dos,
        )

        
        # get fraction variables here
        arr_lndu_frac_drained_organic = self.model_attributes.extract_model_variable(
            df_afolu_trajectories,
            modvar_dos,
            all_cats_missing_val = 0.0,
            expand_to_all_cats = True,
            return_type = "array_base",
        )
        arr_lndu_area_drained_organic = arr_lndu_frac_drained_organic*arr_land_use
        

        ##  ITERATE OVER TIME PERIODS TO ESTIMATE AREA WITH DOS
        #
        # - assume transitions out of classes are uniform across 
        #   land use
        # - use transition matrices to estimate DOS
        #
        
        # get categories and indices 
        cats_lndu_dos = modvar_dos.dict_category_keys.get(pycat_lndu)
        inds_lndu_dos = [attr_lndu.get_key_value_index(x) for x in cats_lndu_dos]
        inds_lndu_not_dos = [attr_lndu.get_key_value_index(x) for x in attr_lndu.key_values if x not in cats_lndu_dos]

        # initialize the fraction of each class that is DOS, then iterate over time periods
        vec_frac_dos = arr_lndu_frac_drained_organic[0].copy()

        for t in range(arr_lndu_area_drained_organic.shape[0] - 1):

            # use vec_fraction * arr_conv to calculate new area of DOS; then, filter to only include valid categories
            vec_frac_dos[self.ind_lndu_wetl] = 1.0
            vec_area_dos = vec_frac_dos.dot(arrs_lndu_land_conv[t])
            vec_area_dos[inds_lndu_not_dos] = 0

            #  update
            arr_lndu_area_drained_organic[t + 1] = vec_area_dos
            vec_frac_dos = np.nan_to_num(
                vec_area_dos/arr_land_use[t + 1],
                nan = 0.0,
                posinf = 0.0,
            )

        
        return arr_lndu_area_drained_organic



    def get_lndu_area_target_settlements(self,
        df_afolu_trajectories: pd.DataFrame,
        vec_lndu_area_initial: np.ndarray,
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """Estimate the target area for settlements based on population and
            density scalar adjustments. Returns a tuple of the form

            (
                df_pop_density_urban,   # output variable for population density
                vec_area_target,        # target settlement area in terms of 
                                        #   vec_lndu_area_initial units (ILU)
            )
            
        
        Function Arguments
        ------------------
        df_afolu_trajectories : pd.DataFrame
            DataFrame containing input trajectories
        vec_lndu_area_initial : np.ndarray
            Vector (shape (N, ), where N is number of land use categories) 
            storing initial land use areas
            
        Keyword Arguments
        -----------------
        """

        ##  EXTRACT SOME VARIABLES

        cat_gnrl_urban = self.model_attributes.filter_keys_by_attribute(
            self.subsec_name_gnrl,
            {"urban_population": 1}
        )[0]
        ind_gnrl_urban = self.attr_gnrl.get_key_value_index(cat_gnrl_urban, )

        # urban population 
        arr_pop = self.model_attributes.extract_model_variable(
            df_afolu_trajectories,
            self.model_socioeconomic.modvar_gnrl_subpop,
            expand_to_all_cats = True,
            override_vector_for_single_mv_q = True,
            return_type = "array_base",
            var_bounds = (0, np.inf),
        )
        vec_pop_urban = arr_pop[:, ind_gnrl_urban]

        # scalar to apply to urban population density    
        vec_scalar_pop_density = self.model_attributes.extract_model_variable(
            df_afolu_trajectories,
            self.model_socioeconomic.modvar_gnrl_scalar_pop_density,
            override_vector_for_single_mv_q = False,
            return_type = "array_base",
            var_bounds = (0, np.inf),
        )

        # ensure relative to first time period
        vec_scalar_pop_density = np.nan_to_num(
            vec_scalar_pop_density/vec_scalar_pop_density[0],
            nan = 1,
            posinf = 1,
        )

        
        ##  GET DENSITY, SCALE, AND CONVERT TO AREA

        # get initial area
        area_init = vec_lndu_area_initial[self.ind_lndu_stlm]
        density_init = vec_pop_urban[0]/area_init
        vec_density = density_init*vec_scalar_pop_density

        # use density to generate estimated target area
        vec_area_target = np.nan_to_num(
            vec_pop_urban/vec_density, 
            nan = 1.0,
            posinf = 1.0,
        )


        ##  GET OUTPUT DENSITY DATAFRAME

        modvar_ilu_area, _ = self.get_modvars_for_unit_targets_ilu()

        # invert since is density PER area
        scalar_density_out = self.model_attributes.get_variable_unit_conversion_factor(
            self.model_socioeconomic.modvar_gnrl_pop_density,
            modvar_ilu_area,
            "area",
        )

        df_pop_density_urban = self.model_attributes.array_to_df(
            scalar_density_out*vec_density,
            self.model_socioeconomic.modvar_gnrl_pop_density,
        )

        # set output
        out = (
            df_pop_density_urban,
            vec_area_target,
        )

        return out



    def get_lndu_areas_to_from_remaining(self,
        arr_converted: np.ndarray, 
        ind: int,
    ) -> Tuple[float, float]:
        """For a conversion matrix `arr_converted` and land use index, calculate 
            how much secondary area was added to (column sums) and lost from 
            (row sums).

            Returns a tuple with 

            (
                area_to,
                area_from,
                area_remaining
            )
        """
        n, _ = arr_converted.shape
        w = np.array([i for i in range(n) if i != ind])

        area_to = arr_converted[w, ind].sum()
        area_from = arr_converted[ind, w].sum()
        area_remaining = arr_converted[w, w]
        out = (area_to, area_from, area_remaining, )

        return out



    def get_frst_area_from_df(self,
        df_land_use: pd.DataFrame,
    ) -> np.ndarray:
        """Retrieve the area of forest types as a numpy array. 
        """

        # get ordered fields from land use
        fields_lndu_forest_ordered = [
            self.dict_cats_frst_to_cats_lndu.get(x) 
            for x in self.attr_frst.key_values
        ]
        
        fields_ext = self.model_attributes.build_variable_fields(
            self.modvar_lndu_area_by_cat,
            restrict_to_category_values = fields_lndu_forest_ordered,
        )

        arr_area_frst = np.array(df_land_use[fields_ext])
        
        return arr_area_frst
    

    
    def get_frst_emissions_fire(self,
        df_afolu_trajectories: pd.DataFrame,
        df_land_use_ilu: pd.DataFrame,
        dict_arrs_frst_frac_temptrop: Dict[str, np.ndarray],
        modvar_area_target: 'ModelVariable',
    ) -> pd.DataFrame:
        """Get emissions associated with forest fires.
        """

        arr_area_frst = self.get_frst_area_from_df(df_land_use_ilu, )
        

        ##  FOREST FIRES

        # initialize some variables that are called below
        arr_frst_frac_burned = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_frst_average_fraction_burned_annually,
            expand_to_all_cats = True,
            override_vector_for_single_mv_q = True, 
            return_type = "array_base", 
            var_bounds = (0, 1)
        )
        arr_frst_ef_co2_fires = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_frst_ef_co2_fires,
            expand_to_all_cats = True, 
            override_vector_for_single_mv_q = True, 
            return_type = "array_base", 
        )

        # temperate biomass burned
        arr_frst_biomass_consumed_temperate = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_frst_biomass_consumed_fire_temperate, 
            expand_to_all_cats = True, 
            override_vector_for_single_mv_q = True,
            return_type = "array_base", 
            var_bounds = (0, 1),
        )
        arr_frst_biomass_consumed_temperate *= self.model_attributes.get_scalar(
            self.modvar_frst_biomass_consumed_fire_temperate, 
            "mass"
        )
        arr_frst_biomass_consumed_temperate /= self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_frst_biomass_consumed_fire_temperate,
            modvar_area_target,
            "area"
        )

        # tropical biomass burned
        arr_frst_biomass_consumed_tropical = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_frst_biomass_consumed_fire_tropical, 
            expand_to_all_cats = True, 
            override_vector_for_single_mv_q = True, 

            return_type = "array_base", 
            var_bounds = (0, 1),
        )


        ##  CONVERSIONS

        arr_frst_biomass_consumed_tropical *= self.model_attributes.get_scalar(
            self.modvar_frst_biomass_consumed_fire_tropical, 
            "mass",
        )
        arr_frst_biomass_consumed_tropical /= self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_frst_biomass_consumed_fire_tropical,
            modvar_area_target,
            "area",
        )

        # setup biomass arrays as a dictionary
        dict_frst_modvar_to_array_forest_fires = {
            self.modvar_frst_frac_temperate_nutrient_poor: arr_frst_biomass_consumed_temperate,
            self.modvar_frst_frac_temperate_nutrient_rich: arr_frst_biomass_consumed_temperate,
            self.modvar_frst_frac_tropical: arr_frst_biomass_consumed_tropical
        }

        # loop over tropical/temperate NP/temperate NR
        arr_frst_emissions_co2_fires = 0.0
        
        for modvar in self.modvar_list_frst_frac_temptrop:

            # get forest area
            arr_frst_area_temptrop_burned_cur = (
                arr_area_frst
                *dict_arrs_frst_frac_temptrop.get(modvar)
                *arr_frst_frac_burned
            )

            arr_frst_total_dry_mass_burned_cur = (
                arr_frst_area_temptrop_burned_cur
                *dict_frst_modvar_to_array_forest_fires.get(modvar)
            )
            arr_frst_emissions_co2_fires += arr_frst_total_dry_mass_burned_cur*arr_frst_ef_co2_fires

        # add to output
        df_out = [
            self.model_attributes.array_to_df(
                np.sum(arr_frst_emissions_co2_fires, axis = 1), 
                self.modvar_frst_emissions_co2_fires
            )
        ]

        return df_out



    def get_frst_emissions_methane(self,
        df_land_use_ilu: pd.DataFrame,
        modvar_area_target: 'ModelVariable',
    ) -> List[pd.DataFrame]:
        """Get forest methane emission factors in terms of output emission mass 
            and modvar_area_target units.
        """

        # get forest area
        arr_area_frst = self.get_frst_area_from_df(df_land_use_ilu, )

        # get factors
        arr_frst_ef_methane = (
            self.arrays_frst.arr_frst_ef_ch4
            * self.model_attributes.get_variable_unit_conversion_factor(
                modvar_area_target,
                self.modvar_frst_ef_ch4,
                "area",
            )
        )

        # return output
        df_out = [
            self.model_attributes.array_to_df(
                arr_area_frst*arr_frst_ef_methane, 
                self.modvar_frst_emissions_ch4
            )
        ]

        return df_out



    def get_frst_inventory_aligned_sequestration(self,
        arrs_lndu_land_conv: np.ndarray,
    ) -> pd.DataFrame:
        """National inventories account for sequestration as a carbon potential
            times area converted. This calcualtion allows for closer calculation
            of sequestration to inventories.

        Function Arguments
        ------------------
        arrs_lndu_land_conv : np.ndarray
            In terms of ILU area
        """

        ##  INITIALIZATION

        # get model variable for area basis
        modvar_ilu_area, _ = self.get_modvars_for_unit_targets_ilu()
        modvar_out = self.modvar_frst_emissions_co2_sequestration_potential

        # get ordered LNDU indices for forests (same as col ordering of output var)
        cats_frst = self.model_attributes.get_variable_categories(modvar_out, )
        inds_lndu_ord = self.get_lndu_indices_fstp_fsts(cats_ordered = cats_frst, )


        ##  GET ARRAYS AND CONVERSIONS

        # get area converted to each land use class
        arrs_lndu_conv_to = self.get_lndu_area_converted_into_from_convmats(
            arrs_lndu_land_conv,
        )

        # biomass factors in terms of all forest classes
        arr_lndu_stock = (
            self.scale_bcl_mass_per_area_array(
                self.arrays_lndu.arr_lndu_biomass_stock_factor_ag,
                self.modvar_lndu_biomass_stock_factor_ag,
                modvar_ilu_area,
                None,
            )
            *(1 + self.arrays_lndu.arr_lndu_biomass_stock_ratio_bg_to_ag)
        )

        scalar_to_config = self.model_attributes.get_scalar(
            self.modvar_lndu_biomass_stock_factor_ag,
            "mass",
        )

        # get sequestration potential--the area of land converted to forest*secondary stock
        arr_frst_seq_potential = -1*(
            sf.do_array_mult(
                (arr_lndu_stock*arrs_lndu_conv_to)[:, inds_lndu_ord],
                self.arrays_frst.arr_frst_frac_c_per_dm,
            )
            *self.factor_c_to_co2
            *scalar_to_config
        ) 
        # set output, should be in terms of 
        df_out = self.model_attributes.array_to_df(
            arr_frst_seq_potential,
            modvar_out,
        )

        return df_out
    


    def _get_frst_sequestration_from_npp_build_cmf_df(self,
        df_afolu_trajectories: pd.DataFrame,
        cmf: np.ndarray, 
        field_cmf: str,
        field_tp: str,
        return_type: str = "dataframe",
    ) -> pd.DataFrame:
        """Support function for get_frst_sequestration_from_npp()
        
        Arguments
        ---------
        cmf : np.ndarray
            2d numpy array (column 1 -> time periods, column 2 -> values)
        return_type : str
            "dataframe" or "array"
        """
        # build the cmf data frame
        df_cmf = (
            pd.merge(
                df_afolu_trajectories[[field_tp]],
                pd.DataFrame(
                    cmf,
                    columns = [field_tp, field_cmf],
                ),
                how = "left",
            )
        )

        # fill in values
        sf.df_fillna_propagate_value(df_cmf, 0.0, field_cmf, forward = False,)
        sf.df_fillna_propagate_value(df_cmf, 1.0, field_cmf, forward = True,)
        df_cmf.interpolate(
            inplace = True,
            method = "linear",
        )

        if return_type == "array":
            df_cmf = df_cmf.to_numpy()

        return df_cmf



    def get_frst_sequestration_factors(self,
        df_afolu_trajectories: pd.DataFrame,
        modvar_to_correct_to_area: Union[str, 'ModelVariable', None] = None,
        modvar_to_correct_to_mass: Union[str, 'ModelVariable', None] = None,
        modvar_sequestration: Union[str, 'ModelVariable', None] = None,
        override_vector_for_single_mv_q: bool = True,
        **kwargs,
    ) -> Tuple:
        """Retrieve the sequestration factors for forest in terms of 
            modvar_sequestration units and modvar_area

        Function Arguments
        ------------------
        df_afolu_trajectories : pd.DataFrame
            Input DataFrame storing input data

        Keyword Arguments
        -----------------
        modvar_to_correct_to_area : Union[str, 'ModelVariable', None]
            Optional variable to correct area units. If None, no adjustment is
            performed and outputs keep area units of modvar_sequestration.
        modvar_to_correct_to_mass : Union[str, 'ModelVariable', None]
            Optional variable to use to correct mass units. If None, no 
            adjustment is performed and outputs keep mass units of 
            modvar_sequestration. Enter "config" to correct to output 
            (configuration) mass units.
        modvar_sequestration : Union[str, 'ModelVariable', None]
            ModelVariable to use for returning growth rate. If None, defaults
            to self.modvar_frst_biomass_growth_rate
        override_vector_for_single_mv_q : bool
            If a single or field category: 
                * True:     Return an array
                * False:    Return a vector 

        """
        # get area variable
        output_mass_as_config = isinstance(modvar_to_correct_to_mass, str)
        output_mass_as_config &= (
            (modvar_to_correct_to_mass == "config") 
            if output_mass_as_config
            else False
        )

        # check--the "mass" check protects against the minute possibility that someone names a variable config
        modvar_to_correct_to_area = self.model_attributes.get_variable(modvar_to_correct_to_area, )
        modvar_to_correct_to_mass = (
            self.model_attributes.get_variable(modvar_to_correct_to_mass, )
            if not output_mass_as_config
            else None
        )

        
        ##  GET SEQUESTRATION VARIABLE

        modvar_sequestration = self.model_attributes.get_variable(modvar_sequestration, )
        if modvar_sequestration is None:
            modvar_sequestration = self.modvar_frst_biomass_growth_rate

        # get sequestration factor--correct if specified
        return_type = (
            "array_units_corrected" 
            if output_mass_as_config 
            else "array_base"
        )

        arr_frst_ef_sequestration = self.model_attributes.extract_model_variable(
            df_afolu_trajectories, 
            modvar_sequestration, 
            override_vector_for_single_mv_q = override_vector_for_single_mv_q, 
            return_type = return_type,
            **kwargs,
        )

        # correct to target units (based on modvar_to_correct_to_ ... )
        arr_frst_ef_sequestration = self.scale_bcl_mass_per_area_array(
            arr_frst_ef_sequestration,
            modvar_sequestration,
            modvar_to_correct_to_area,
            modvar_to_correct_to_mass,
        )

        return arr_frst_ef_sequestration



    def get_lndu_class_bounds(self,
        vec_lndu_area_init: np.ndarray,
        modvar_area_target: Union[str, 'ModelVariable', None] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Check constraints specified for land use classes. Ensures that 
            initial conditions do not conflict with constraints by adjusting any 
            specified constraints. Returns the tuple:
            
            (
                arr_constraints_inf,
                arr_constratins_sup
            )

            in terms of modvar_area_target

        Function Arguments
        ------------------
        df_afolu_trajectories : pd.DataFrame
            DataFrame containing input trajectories
        vec_lndu_area_init : np.ndarray
            Initial land use prevalance vector in terms of 
            AFOLU.Socioeconomic.modvar_gnrl_area

        Keyword Arguments
        -----------------
        modvar_area_target : Union[str, ModelVariable, None]
            ModelVariable to use for output units. If not properly specified as 
            a varable name or model variable, defaults to
            AFOLU.model_socioeconomic.modvar_gnrl_area
        """ 
        ##  INITIALIZE

        # get the target units
        modvar_at_area, _ = self.get_modvars_for_unit_targets_ilu()

        # check specification
        modvar_area_target = self.model_attributes.get_variable(modvar_area_target)
        modvar_area_target = (
            modvar_at_area
            if modvar_area_target is None
            else modvar_area_target
        )

        # get the supremum
        arr_constraint_sup = self.arrays_lndu.arr_lndu_constraint_area_max
        arr_constraint_sup = arr_constraint_sup*self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_lndu_constraint_area_max, 
            modvar_area_target, 
            "area",
        )

        # get the infimum
        arr_constraint_inf = self.arrays_lndu.arr_lndu_constraint_area_min
        arr_constraint_inf = arr_constraint_inf*self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_lndu_constraint_area_min, 
            modvar_area_target, 
            "area",
        )

        
        # check the initial state of the maximum (must be the greater of the initial value and the max)
        arr_constraint_sup_first = [
            (
                max(arr_constraint_sup[0, i], vec_lndu_area_init[i]) 
                if arr_constraint_sup[0, i] != self.flag_ignore_constraint
                else self.flag_ignore_constraint
            )
            for i in range(len(vec_lndu_area_init))
        ]
        arr_constraint_sup[0] = np.array(arr_constraint_sup_first)

        # check the initial state
        arr_constraint_inf_first = [
            (
                min(arr_constraint_inf[0, i], vec_lndu_area_init[i]) 
                if arr_constraint_inf[0, i] != self.flag_ignore_constraint
                else self.flag_ignore_constraint
            )
            for i in range(len(vec_lndu_area_init))
        ]
        arr_constraint_inf[0] = np.array(arr_constraint_inf_first)

        # prep output and return
        tuple_out = (arr_constraint_inf, arr_constraint_sup, )

        return tuple_out



    def get_lndu_indices_fstp_fsts(self,
        cats_ordered: Union[List[str], None] = None,
        include_mangroves: bool = False,
        return_categories: bool = False,
    ) -> Tuple:
        """Get the indices of primary forest and secondary forest in
            Land Use. Ordered for specific use in BCL contexts.
        
        Returns
        -------
        For return_categories == False (default)
        - If cats_ordered is None (default):
            * if include_mangroves == False:
                (ind_lndu_fstp, ind_lndu_fsts, )
            * if include_mangroves == True:
                (ind_lndu_fstm, ind_lndu_fstp, ind_lndu_fsts)
            Otherwise, returns lndu indices in order of cats_ordered

         For return_categories == True
            Returns lndu categories only (not lndu indices) in ordering
            described above

        Keyword Arguments
        -----------------
        cats_ordered
            Option to specify ordered forest categories using cats_ordered;
            overrides ordering suited to BCL (don't use in that context)
        include_mangroves : bool
            Include mangroves in the ordering?
        return_categories : bool 
            Return categories only?
        """

        # initialize output
        if not sf.islistlike(cats_ordered):
            cats_ordered = [self.cat_frst_prim, self.cat_frst_scnd]
            if include_mangroves: 
                cats_ordered = [self.cat_frst_mang] + cats_ordered
        
        cats_ordered = [x for x in cats_ordered if x in self.attr_frst.key_values]
        
        # get the output categories (in terms of land use)
        out = [self.dict_cats_frst_to_cats_lndu.get(x) for x in cats_ordered]
        if return_categories:
            return tuple(out)
        
        # otherwise, get ordered indices
        out = tuple([self.attr_lndu.get_key_value_index(x, ) for x in out])

        return out
    


    def get_lndu_n_volatilisation_factor_ef4(self,
        df_afolu_trajectories: pd.DataFrame,
        dict_arrs_lndu_frac_drywet: Dict[str, np.ndarray],
    ) -> np.ndarray:
        """Get n volatilisation factor EF4 and the associated dictionary of 
            fraction dry/wet by land use type. Returns a tuple of the form

            (
                arr_lndu_ef4_n_volatilisation,
                dict_arrs_lndu_frac_drywet,
            )
        """

        ##  GET EF4

        # get the emission factor by soil type
        arr_soil_ef4_n_volatilisation = self.model_attributes.extract_model_variable(
            df_afolu_trajectories,
            self.modvar_soil_ef4_n_volatilisation,
            expand_to_all_cats = True,
            return_type = "array_base",
        )

        # get EF4 for land use categories based on dry/wet (only applies to grassland)
        arr_lndu_ef4_n_volatilisation = 0.0

        for modvar_lndu_frac_drywet, arr_lndu_fdw in dict_arrs_lndu_frac_drywet.items():

            _, ind_soil = self.get_soil_cat_ind_from_modvar(modvar_lndu_frac_drywet, )

            arr_lndu_ef4_n_volatilisation += sf.do_array_mult(
                arr_lndu_fdw, 
                arr_soil_ef4_n_volatilisation[:, ind_soil],
            )

        # set output tuple
        out = arr_lndu_ef4_n_volatilisation

        return out
    


    def get_lndu_variables_other(self,
        df_afolu_trajectories: pd.DataFrame,
        df_land_use_ilu: pd.DataFrame,
        arr_lndu_area: np.ndarray,
        arrs_lndu_land_conv: np.ndarray,
    ) -> List[pd.DataFrame]:
        """Get:

            * Emissions
                - CH4 emissions in wetlands
                - CO2 Sequestration annually in land use types (non-forest)
                - Inventory aligned-sequestration (seq. potential by forest
                    type)
            * Other
                - Area of seasonal wetlands

        arr_lndu_area : np.ndarray
            Direct output of project_integrated_land_use(), with area in terms
            of ILU area
        """
        modvar_ilu_area, _ = self.get_modvars_for_unit_targets_ilu()

        
        ##  BIOMASS SEQUESTRATION EACH YEAR

        arr_lndu_ef_sequestration = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_lndu_biomass_growth_rate, 
            expand_to_all_cats = True,
            override_vector_for_single_mv_q = True, 
            return_type = "array_units_corrected",
        )
        arr_lndu_ef_sequestration *= self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ilu_area,
            self.modvar_lndu_biomass_growth_rate,
            "area",
        )


        # get land use sequestration in biomass IMPORTANT HERE123 - ADD C fraction of biomass
        arr_lndu_sequestration_co2e = -1*arr_lndu_area*arr_lndu_ef_sequestration
        arr_lndu_sequestration_co2e *= self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_lndu_biomass_growth_rate,
            self.modvar_lndu_emissions_co2_sequestration,
            "mass",
        )

        # get fraction C and apply to the sequestration factor
        arr_lndu_sequestration_co2e = sf.do_array_mult(
            arr_lndu_sequestration_co2e,
            self.arrays_frst.arr_frst_frac_c_per_dm,    # is a vector
        )

        
        ##  CH4 FROM WETLANDS

        arr_lndu_ef_ch4_boc = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_lndu_ef_ch4_boc, 
            override_vector_for_single_mv_q = True, 
            return_type = "array_units_corrected",
        )
        arr_lndu_ef_ch4_boc *= self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ilu_area,
            self.modvar_lndu_ef_ch4_boc,
            "area",
        )

        fields_lndu_for_ch4_boc = self.model_attributes.build_target_variable_fields_from_source_variable_categories(
            self.modvar_lndu_ef_ch4_boc,  # source
            self.modvar_lndu_area_by_cat, # target
        )
        arr_lndu_area_ch4_boc = np.array(df_land_use_ilu[fields_lndu_for_ch4_boc])
        

        ##  AREA OF SEASONAL WETLANDS

        # get in terms of config area
        arr_area_seasonal = (
            arr_lndu_area
            *self.arrays_lndu.arr_lndu_frac_seasonal_wetlands
            *self.model_attributes.get_scalar(
                modvar_ilu_area,
                "area",
            )
        )


        ##  BUILD OUTPUT LIST OF DFs

        df_out = [
            # wetland CH4
            self.model_attributes.array_to_df(
                arr_lndu_area_ch4_boc*arr_lndu_ef_ch4_boc, 
                self.modvar_lndu_emissions_ch4_from_wetlands
            ),

            # biomass sequestration
            self.model_attributes.array_to_df(
                arr_lndu_sequestration_co2e, 
                self.modvar_lndu_emissions_co2_sequestration,
                reduce_from_all_cats_to_specified_cats = True,
            ),

            # inventory aligned sequestration potential
            self.get_frst_inventory_aligned_sequestration(
                arrs_lndu_land_conv,
            ),

            # seasonal wetland area
            self.model_attributes.array_to_df(
                arr_area_seasonal, 
                self.modvar_lndu_area_seasonal_wetlands,
                reduce_from_all_cats_to_specified_cats = True,
            )
        ]

        return df_out
    


    def get_lndu_scalar_max_out_states(self,
        scalar_in: Union[int, float],
        attribute_land_use: AttributeTable = None,
        cats_max_out: Union[List[str], None] = None,
        lmo_approach: Union[str, None] = None,
    ) -> np.ndarray:
        """Retrieve the vector of scalars to apply to land use based on an input 
            preliminary scalar and configuration parameters for "maxing out" 
            transition probabilities.

        Function Arguments
        ------------------
        scalar_in : Union[int, float]
            Input scalar

        Keyword Arguments
        -----------------
        attribute_land_use : AttributeTable
            AttributeTable for $CAT-LANDUSE$. If None, use self.model_attributes 
            default.
        cats_max_out : Union[List[str], None]
            Categories that are available to be maxed out. If None, defaults to 
            AFOLU.cats_lndu_max_out_transition_probs
        lmo_approach : Union[str, None]
            Approach to take for land use max out approach. If None, defaults to 
            configuration. Values are:

            * "decrease_only": apply "max_out" approach only if scalar < 1
            * "increase_only": apply "max_out" approach only if scalar > 1
            * "decrease_and_increase": apply "max_out" to categories in either 
                case
        """
        attribute_land_use = (
            self.attr_lndu
            if (attribute_land_use is None) 
            else attribute_land_use
        )
        cats_max_out = (
            self.cats_lndu_max_out_transition_probs
            if not isinstance(cats_max_out, list)
            else [x for x in attribute_land_use.key_values if x in cats_max_out]
        )

        # check specification of land use max out approach
        valid_lmo = [
            "decrease_only",
            "decrease_and_increase",
            "increase_only"
        ]
        lmo_approach = (
            self.model_attributes.configuration.get("land_use_reallocation_max_out_directionality")
            if lmo_approach not in valid_lmo
            else lmo_approach
        )
        lmo_approach = (
            "decrease_only" 
            if (lmo_approach is None) 
            else lmo_approach
        )

        # proceed only if any of the following 3 conditions are true
        proceed_q = False
        proceed_q |= ((lmo_approach == "decrease_only") & (scalar_in < 1))
        proceed_q |= ((lmo_approach == "increase_only") & (scalar_in > 1))
        proceed_q |= (lmo_approach == "decrease_and_increase")

        out = (
            np.array([int(x in cats_max_out) for x in attribute_land_use.key_values]).astype(int)
            if proceed_q
            else np.zeros(attribute_land_use.n_key_values).astype(int)
        )

        return out
    
        

    def get_lndu_soil_soc_factors(self,
        arr_agrc_crop_area: np.ndarray,
        arr_lndu_prevalence: np.ndarray,
        default_fmg_grassland_not_pasture: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate soil SOC factors and areas of land-use types under improved 
            management (in terms of configuration units).
        
        NOTE: Important that this is called AFTER project_integrated_land_use().
            Relies on self.get_agrc_frac_residues_on_field(), which populates
            arrays based on project_integrated_land_use()
        
        NOTE: Treats F_I and F_MG as independent; right now, F_I is scaled by 
            the fraction of residues that are not removed or burned, and it is 
            assumed that inputs can be used without no till.

        Returns a tuple of np.ndarrays

            arr_lndu_factor_soil_management, arr_lndu_area_improved

        Function Arguments
        ------------------
        arr_agrc_crop_area : np.ndarray
            Array giving crop areas in terms of ILU
        arr_lndu_prevalence : np.ndarray
            Array giving land use prevalence in terms of ILU

        Keyword Arguments
        -----------------
        default_fmg_grassland_not_pasture : float
            F_MG for grasslands not pasture. Default is 1 (can be read in later)
        """

        ##  SET SOME VARIABLES

        # fraction of croplands using no-till
        arr_agrc_frac_improved_by_crop = self.arrays_agrc.arr_agrc_frac_no_till

        # upper bound for F_I, or input component w/o manure
        arr_lndu_factor_soil_inputs_no_manure_sup = self.arrays_lndu.arr_lndu_factor_soil_inputs_supremum_no_manure
       
        # lower and upper bounds for F_MG 
        arr_lndu_factor_soil_management_inf = self.arrays_lndu.arr_lndu_factor_soil_management_infinum
        arr_lndu_factor_soil_management_sup = self.arrays_lndu.arr_lndu_factor_soil_management_supremum

        # fraction of pastures that are improved
        vec_lndu_frac_pastures_improved = self.arrays_lndu.arr_lndu_frac_pastures_improved


        ##  1. START WITH CROPLAND FACTORS

        # start by calculating average management factor, based on the fraction using no-till (sup) and unimproved (inf) 
        arr_agrc_crop_area_improved = arr_agrc_crop_area*arr_agrc_frac_improved_by_crop
        vec_lndu_frac_cropland_improved = (
            arr_agrc_crop_area_improved.sum(axis = 1, )
            /arr_lndu_prevalence[:, self.ind_lndu_crop]   # should be a denominator of 1, but just to be safe
        )

        # get the cropland management factor
        vec_lndu_fmg_cropland = vec_lndu_frac_cropland_improved*arr_lndu_factor_soil_management_sup[:, self.ind_lndu_crop]
        vec_lndu_fmg_cropland += (1 - vec_lndu_frac_cropland_improved)*arr_lndu_factor_soil_management_inf[:, self.ind_lndu_crop]

        # get fraction of crop areas left on field (assumed to be under conservation ag)
        arr_agrc_frac_residue_inputs = self.get_agrc_frac_residues_on_field()

        # average fraction of residue inputs
        vec_agrc_frac_residue_inputs = (
            np.nan_to_num(
                sf.do_array_mult(
                    arr_agrc_crop_area*arr_agrc_frac_residue_inputs,
                    1/arr_agrc_crop_area.sum(axis = 1),
                ),
                nan = 0.0,
                posinf = 0.0,
            )
            .sum(axis = 1, )
        )

        # get the inputs component from residues
        vec_agrc_inputs_component = (
            sf.vec_bounds(
                arr_lndu_factor_soil_inputs_no_manure_sup[:, self.ind_lndu_crop] - 1, 
                (0, 1),
            )
        )
        vec_agrc_inputs_component *= vec_agrc_frac_residue_inputs
        vec_agrc_inputs_component += 1.0

        # assume that inputs can be provided independently of 
        vec_lndu_fmg_cropland *= vec_agrc_inputs_component


        ##  2. GET PASTURE (AND GRASSLAND) FACTOR

        # get pasture
        vec_lndu_fmg_pasture = (1 - vec_lndu_frac_pastures_improved)*arr_lndu_factor_soil_management_inf[:, self.ind_lndu_pstr]
        vec_lndu_fmg_pasture += vec_lndu_frac_pastures_improved*arr_lndu_factor_soil_management_sup[:, self.ind_lndu_pstr]
        vec_lndu_area_pasture_improved = arr_lndu_prevalence[:, self.ind_lndu_pstr]*vec_lndu_frac_pastures_improved

        # update output array
        arr_lndu_factor_soil_management = np.ones(arr_lndu_factor_soil_management_sup.shape)
        arr_lndu_factor_soil_management[:, self.ind_lndu_crop] = vec_lndu_fmg_cropland
        arr_lndu_factor_soil_management[:, self.ind_lndu_grss] = default_fmg_grassland_not_pasture
        arr_lndu_factor_soil_management[:, self.ind_lndu_pstr] = vec_lndu_fmg_pasture

        # build output areas
        arr_lndu_area_improved = np.ones(arr_lndu_factor_soil_management_sup.shape)
        arr_lndu_area_improved[:, self.ind_lndu_crop] = arr_agrc_crop_area_improved.sum(axis = 1)
        arr_lndu_area_improved[:, self.ind_lndu_pstr] = vec_lndu_area_pasture_improved

        out = (
            arr_lndu_factor_soil_management, 
            arr_lndu_area_improved,
        )

        return out
    


    def get_lsmm_emissions(self,
        df_afolu_trajectories: pd.DataFrame,
        arr_lvst_pop: np.ndarray,
        dict_arrs_lndu_frac_drywet: Dict[str, np.ndarray],
    ) -> Tuple[List[pd.DataFrame]]:
        """Get Livestock Manure Management emissions
        """

        ##  INITIALIZE SOME ELEMENTS

        # some model variables
        modvar_ilu_area, modvar_ilu_mass = self.get_modvars_for_unit_targets_ilu()
        modvar_lvst_mass = self.modvar_lvst_animal_mass
        
        # days to use per year
        days_per_year = self.model_attributes.configuration.get("days_per_year", )

        # some derivative arrays
        arr_lvst_total_animal_mass = arr_lvst_pop*self.arrays_lvst.arr_lvst_animal_mass

        # initialize output data frame
        df_out = []


        ####################
        #    GET ARRAYS    #
        ####################

        ##  LAND USE ARRAYS 
        
        # ef4 n volatilization
        arr_lndu_ef4_n_volatilisation = self.get_lndu_n_volatilisation_factor_ef4(
            df_afolu_trajectories,
            dict_arrs_lndu_frac_drywet,
        )

        ##  LIVESTOCK ARRAYS--NITROGEN AND VOLATILE SOLIDS GENERATED
        #
        # - passed to manure management
        # - these factors are unitless, so they take the mass of modvar_lvst_animal_mass
        arr_lvst_nitrogen = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_lvst_genfactor_nitrogen,
            expand_to_all_cats = True,
            override_vector_for_single_mv_q = True, 
            return_type = "array_base",
        )
        arr_lvst_nitrogen *= arr_lvst_total_animal_mass*days_per_year

        # volatile solids
        arr_lvst_volatile_solids = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_lvst_genfactor_volatile_solids,
            expand_to_all_cats = True,
            override_vector_for_single_mv_q = True, 
            return_type = "array_base",
        )
        arr_lvst_volatile_solids *= arr_lvst_total_animal_mass*days_per_year

        # 
        arr_lvst_b0 = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_lvst_b0_manure_ch4,
            expand_to_all_cats = True,
            override_vector_for_single_mv_q = True, 
            return_type = "array_units_corrected_gas",
        )

        # get ratio of n to volatile solids
        arr_lvst_ratio_vs_to_n = arr_lvst_volatile_solids/arr_lvst_nitrogen


        ##  LIVESTOCK MANURE MANAGEMENT VARIABLES

        # first, retrieve energy fractions and ensure they sum to 1
        dict_arrs_lsmm_frac_manure = self.model_attributes.get_multivariables_with_bounded_sum_by_category(
            df_afolu_trajectories,
            self.modvar_list_lvst_mm_fractions,
            1,
            force_sum_equality = True,
            msg_append = "Energy fractions by category do not sum to 1. See definition of dict_arrs_inen_frac_energy.",
        )

        # get variables that can be indexed below 
        arr_lsmm_ef_direct_n2o = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_lsmm_ef_direct_n2o,
            expand_to_all_cats = True, 
            override_vector_for_single_mv_q = True,
            return_type = "array_base",
        )

        arr_lsmm_frac_lost_leaching = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_lsmm_frac_loss_leaching,
            expand_to_all_cats = True,
            override_vector_for_single_mv_q = True,
            return_type = "array_base",
            var_bounds = (0, 1),
        )

        arr_lsmm_frac_lost_volatilisation = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_lsmm_frac_loss_volatilisation,
            expand_to_all_cats = True, 
            override_vector_for_single_mv_q = True,
            return_type = "array_base", 
            var_bounds = (0, 1),
        )

        arr_lsmm_frac_used_for_fertilizer = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_lsmm_frac_n_available_used,
            expand_to_all_cats = True, 
            override_vector_for_single_mv_q = True,
            return_type = "array_base", 
            var_bounds = (0, 1),
        )

        arr_lsmm_mcf_by_pathway = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_lsmm_mcf_by_pathway,
            expand_to_all_cats = True, 
            override_vector_for_single_mv_q = True,
            return_type = "array_base",
            var_bounds = (0, 1),
        )

        arr_lsmm_n_from_bedding = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_lsmm_n_from_bedding,
            expand_to_all_cats = True, 
            override_vector_for_single_mv_q = True,
            return_type = "array_base",
        )

        arr_lsmm_n_from_codigestates = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_lsmm_n_from_codigestates,
            expand_to_all_cats = True,  
            override_vector_for_single_mv_q = True,
            return_type = "array_base",
            var_bounds = (0, np.inf),
        )

        arr_lsmm_rf_biogas = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_lsmm_rf_biogas,
            expand_to_all_cats = True, 
            override_vector_for_single_mv_q = True,
            return_type = "array_base", 
            var_bounds = (0, 1),
        )

        vec_lsmm_frac_n_in_dung = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_lvst_frac_exc_n_in_dung, 
            return_type = "array_base",
            var_bounds = (0, 1),
        )

        vec_lsmm_ratio_n2_to_n2o = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_lsmm_ratio_n2_to_n2o, 
            return_type = "array_base",
        )

        # soil EF4/EF5 from Table 11.3 - use average fractions from grasslands
        vec_soil_ef_ef4 = self.attr_lndu.get_key_value_index(self.cat_lndu_grss)
        vec_soil_ef_ef4 = arr_lndu_ef4_n_volatilisation[:, vec_soil_ef_ef4]
        vec_soil_ef_ef5 = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_soil_ef5_n_leaching, 
            return_type = "array_base",
        )

        # convert bedding/co-digestates to animal weight masses
        arr_lsmm_n_from_bedding *= self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_lsmm_n_from_bedding,
            modvar_lvst_mass,
            "mass"
        )

        
        ##  INITIALIZE OUTPUT ARRAYS AND VECTORS

        arr_lsmm_biogas_recovered = np.zeros(arr_lsmm_ef_direct_n2o.shape)
        arr_lsmm_emission_ch4 = np.zeros(arr_lsmm_ef_direct_n2o.shape)
        arr_lsmm_emission_n2o_direct = np.zeros(arr_lsmm_ef_direct_n2o.shape)
        arr_lsmm_emission_n2o_indirect = np.zeros(arr_lsmm_ef_direct_n2o.shape)
        arr_lsmm_nitrogen_available = np.zeros(arr_lsmm_ef_direct_n2o.shape)

        # initialize some aggregations
        vec_lsmm_nitrogen_to_other = 0.0
        vec_lsmm_nitrogen_to_fertilizer_dung = 0.0
        vec_lsmm_nitrogen_to_fertilizer_urine = 0.0
        vec_lsmm_nitrogen_to_pasture = 0.0

        # categories that allow for manure retrieval and use in fertilizer
        cats_lsmm_manure_retrieval = self.model_attributes.get_variable_categories(self.modvar_lsmm_frac_n_available_used)

        # loop over manure pathways to
        for var_lvst_mm_frac in self.modvar_list_lvst_mm_fractions:
            # get the current variable
            arr_lsmm_fracs_by_lvst = dict_arrs_lsmm_frac_manure[var_lvst_mm_frac]
            arr_lsmm_total_nitrogen_cur = arr_lvst_nitrogen*arr_lsmm_fracs_by_lvst

            # retrieve the livestock management category
            cat_lsmm = clean_schema(
                self.model_attributes.get_variable_attribute(
                    var_lvst_mm_frac, 
                    self.pycat_lsmm
                )
            )
            

            index_cat_lsmm = self.attr_lsmm.get_key_value_index(cat_lsmm)


            ##  METHANE EMISSIONS

            # get MCF, b0, and total volatile solids - USE EQ. 10.23
            vec_lsmm_mcf_cur = arr_lsmm_mcf_by_pathway[:, index_cat_lsmm]
            arr_lsmm_emissions_ch4_cur = arr_lvst_b0*arr_lvst_volatile_solids*arr_lsmm_fracs_by_lvst
            arr_lsmm_emissions_ch4_cur = (arr_lsmm_emissions_ch4_cur.transpose()*vec_lsmm_mcf_cur).transpose()
            
            # get biogas recovery
            arr_lsmm_biogas_recovered_cur = (arr_lsmm_emissions_ch4_cur.transpose()*arr_lsmm_rf_biogas[:, index_cat_lsmm]).transpose()
            arr_lsmm_emissions_ch4_cur -= arr_lsmm_biogas_recovered_cur
            arr_lsmm_biogas_recovered[:, index_cat_lsmm] = np.sum(arr_lsmm_biogas_recovered_cur, axis = 1)
            
            # adjust
            arr_lsmm_emissions_ch4_cur *= self.model_attributes.get_scalar(modvar_lvst_mass, "mass")
            arr_lsmm_emission_ch4[:, index_cat_lsmm] = np.sum(arr_lsmm_emissions_ch4_cur, axis = 1)


            ##  NITROGEN EMISSIONS AND FERTILIZER AVAILABILITY

            # get total nitrogen deposited
            vec_lsmm_nitrogen_treated_cur = np.sum(arr_lsmm_total_nitrogen_cur, axis = 1)
            vec_lsmm_n_from_bedding = arr_lsmm_n_from_bedding[:, index_cat_lsmm]
            vec_lsmm_n_from_codigestates = arr_lsmm_n_from_codigestates[:, index_cat_lsmm]

            # get nitrogen from bedding per animal
            vec_lsmm_n_from_bedding *= np.sum(arr_lvst_pop*arr_lsmm_fracs_by_lvst, axis = 1)

            # get totals lost to different pathways
            vec_lsmm_frac_lost_direct = sf.vec_bounds(
                (1 + vec_lsmm_ratio_n2_to_n2o)*arr_lsmm_ef_direct_n2o[:, index_cat_lsmm], 
                (0, 1),
            )
            vec_lsmm_frac_lost_leaching = arr_lsmm_frac_lost_leaching[:, index_cat_lsmm]
            vec_lsmm_frac_lost_volatilisation = arr_lsmm_frac_lost_volatilisation[:, index_cat_lsmm]

            # apply the limiter, which prevents their total from exceeding 1
            vec_lsmm_frac_lost_direct, vec_lsmm_frac_lost_leaching, vec_lsmm_frac_lost_volatilisation = sf.vector_limiter(
                [
                    vec_lsmm_frac_lost_direct,
                    vec_lsmm_frac_lost_leaching,
                    vec_lsmm_frac_lost_volatilisation
                ],
                (0, 1)
            )
            vec_lsmm_frac_loss_ms = vec_lsmm_frac_lost_leaching + vec_lsmm_frac_lost_volatilisation + vec_lsmm_frac_lost_direct
            vec_lsmm_n_lost = vec_lsmm_nitrogen_treated_cur*(1 + vec_lsmm_n_from_codigestates)*self.factor_n2on_to_n2o

            # EQUATION 10.25 FOR DIRECT EMISSIONS
            arr_lsmm_emission_n2o_direct[:, index_cat_lsmm] = vec_lsmm_n_lost*arr_lsmm_ef_direct_n2o[:, index_cat_lsmm]
            
            # EQUATION 10.28 FOR LOSSES DUE TO VOLATILISATION
            arr_lsmm_emission_n2o_indirect[:, index_cat_lsmm] = vec_lsmm_n_lost*vec_soil_ef_ef4*vec_lsmm_frac_lost_volatilisation
            
            # EQUATION 10.29 FOR LOSSES DUE TO LEACHING
            arr_lsmm_emission_n2o_indirect[:, index_cat_lsmm] += vec_lsmm_n_lost*vec_soil_ef_ef5*vec_lsmm_frac_lost_leaching

            # BASED ON EQ. 10.34A in IPCC GNGHGI 2019R FOR NITROGEN AVAILABILITY - note: co-digestates are entered as an inflation factor
            vec_lsmm_nitrogen_available = (
                (
                    vec_lsmm_nitrogen_treated_cur*(1 + vec_lsmm_n_from_codigestates)
                )
                *(1 - vec_lsmm_frac_loss_ms) 
                + vec_lsmm_n_from_bedding
            )

            # check categories
            if cat_lsmm in cats_lsmm_manure_retrieval:
                if cat_lsmm == self.cat_lsmm_incineration:

                    ##  MANURE (VOLATILE SOLIDS) FOR INCINERATION:

                    vec_lsmm_volatile_solids_incinerated = np.sum(arr_lvst_volatile_solids*arr_lsmm_fracs_by_lvst, axis = 1)
                    vec_lsmm_volatile_solids_incinerated *= self.model_attributes.get_variable_unit_conversion_factor(
                        modvar_lvst_mass,
                        self.modvar_lsmm_dung_incinerated,
                        "mass"
                    )


                    ##  N2O WORK

                    # if incinerating, send urine nitrogen to pasture
                    vec_lsmm_nitrogen_to_pasture += vec_lsmm_nitrogen_available*(1 - vec_lsmm_frac_n_in_dung)

                    # get incinerated N in dung - not used yet
                    vec_lsmm_nitrogen_to_incinerator = vec_lsmm_nitrogen_available*vec_lsmm_frac_n_in_dung
                    vec_lsmm_nitrogen_to_incinerator *= self.model_attributes.get_variable_unit_conversion_factor(
                        modvar_lvst_mass,
                        self.modvar_lsmm_dung_incinerated,
                        "mass"
                    )

                    # add to output
                    df_out += [
                        self.model_attributes.array_to_df(vec_lsmm_volatile_solids_incinerated, self.modvar_lsmm_dung_incinerated)
                    ]

                else:
                    # account for fraction used for fertilizer
                    vec_lsmm_nitrogen_cur = vec_lsmm_nitrogen_available*arr_lsmm_frac_used_for_fertilizer[:, index_cat_lsmm]
                    vec_lsmm_nitrogen_to_other += vec_lsmm_nitrogen_available - vec_lsmm_nitrogen_cur
                    
                    # add to total by animal and splits by dung/urea (used in Soil Management subsector)
                    arr_lsmm_nitrogen_available[:, index_cat_lsmm] += vec_lsmm_nitrogen_cur
                    vec_lsmm_nitrogen_to_fertilizer_dung += vec_lsmm_nitrogen_cur*vec_lsmm_frac_n_in_dung
                    vec_lsmm_nitrogen_to_fertilizer_urine += vec_lsmm_nitrogen_cur*(1 - vec_lsmm_frac_n_in_dung)

            elif cat_lsmm == self.cat_lsmm_pasture:
                vec_lsmm_nitrogen_to_pasture += vec_lsmm_nitrogen_available


        ##  UNITS CONVERSTION

        # biogas recovery
        arr_lsmm_biogas_recovered *= self.model_attributes.get_variable_unit_conversion_factor(
            modvar_lvst_mass,
            self.modvar_lsmm_recovered_biogas,
            "mass"
        )

        # total nitrogen available for fertilizer by pathway
        arr_lsmm_nitrogen_available *= self.model_attributes.get_variable_unit_conversion_factor(
            modvar_lvst_mass,
            self.modvar_lsmm_n_to_fertilizer,
            "mass"
        )

        # total nitrogen available for other uses by pathway
        vec_lsmm_nitrogen_to_other *= self.model_attributes.get_variable_unit_conversion_factor(
            modvar_lvst_mass,
            self.modvar_lsmm_n_to_other_use,
            "mass"
        )

        # total nitrogen sent to pasture
        vec_lsmm_nitrogen_to_pasture *= self.model_attributes.get_variable_unit_conversion_factor(
            modvar_lvst_mass,
            self.modvar_lsmm_n_to_pastures,
            "mass"
        )

        # nitrogen available from dung/urea
        vec_lsmm_nitrogen_to_fertilizer_dung *= self.model_attributes.get_variable_unit_conversion_factor(
            modvar_lvst_mass,
            self.modvar_lsmm_n_to_fertilizer_agg_dung,
            "mass"
        )

        vec_lsmm_nitrogen_to_fertilizer_urine *= self.model_attributes.get_variable_unit_conversion_factor(
            modvar_lvst_mass,
            self.modvar_lsmm_n_to_fertilizer_agg_urine,
            "mass"
        )

        # n2o emissions - direct and indirect
        scalar_lsmm_n2o_di = self.model_attributes.get_scalar(self.modvar_lsmm_emissions_direct_n2o, "gas", )
        scalar_lsmm_n2o_di *= self.model_attributes.get_scalar(self.modvar_lvst_animal_mass, "mass", )
        arr_lsmm_emission_n2o_direct *= scalar_lsmm_n2o_di
        arr_lsmm_emission_n2o_indirect *= scalar_lsmm_n2o_di


        ##  SET OUTPUT
        
        df_out += [
            self.model_attributes.array_to_df(
                arr_lsmm_emission_ch4, 
                self.modvar_lsmm_emissions_ch4
            ),
            self.model_attributes.array_to_df(
                arr_lsmm_emission_n2o_direct, 
                self.modvar_lsmm_emissions_direct_n2o,
            ),
            self.model_attributes.array_to_df(
                arr_lsmm_emission_n2o_indirect, 
                self.modvar_lsmm_emissions_indirect_n2o,
            ),
            self.model_attributes.array_to_df(
                vec_lsmm_nitrogen_to_pasture, 
                self.modvar_lsmm_n_to_pastures
            ),
            self.model_attributes.array_to_df(
                arr_lsmm_nitrogen_available, 
                self.modvar_lsmm_n_to_fertilizer
            ),
            self.model_attributes.array_to_df(
                vec_lsmm_nitrogen_to_other, 
                self.modvar_lsmm_n_to_other_use
            ),
            self.model_attributes.array_to_df(
                vec_lsmm_nitrogen_to_fertilizer_dung, 
                self.modvar_lsmm_n_to_fertilizer_agg_dung
            ),
            self.model_attributes.array_to_df(
                vec_lsmm_nitrogen_to_fertilizer_urine, 
                self.modvar_lsmm_n_to_fertilizer_agg_urine
            ),
            self.model_attributes.array_to_df(
                arr_lsmm_biogas_recovered, 
                self.modvar_lsmm_recovered_biogas, 
                reduce_from_all_cats_to_specified_cats = True
            )
        ]


        out = (
            df_out,
            vec_lsmm_nitrogen_to_fertilizer_dung,
            vec_lsmm_nitrogen_to_fertilizer_urine,
            vec_lsmm_nitrogen_to_pasture,
        )

        return out
    


    def get_lvst_dict_lsmm_categories_to_lvst_fraction_variables(self,
    ) -> Dict:
        """
        Return a dictionary with Livestock Manure Management categories as keys 
            based on the Livestock attribute table:

            {
                cat_lsmm: {
                    "mm_fraction": VARNAME_MANURE_MANAGEMENT, 
                    ...
                }
            }

            for each key, the dict includes variables associated with the 
                livestock manure management cat_lsmm: 

            - "mm_fraction"
        """
        subsec_lvst = self.model_attributes.subsec_name_lvst
        subsec_lsmm = self.model_attributes.subsec_name_lsmm
        pycat_lsmm = self.model_attributes.get_subsector_attribute(
            subsec_lsmm, 
            "pycategory_primary_element"
        )

        dict_out = self.model_attributes.assign_keys_from_attribute_fields(
            subsec_lvst,
            pycat_lsmm,
            {
                "Livestock Manure Management Fraction": "mm_fraction"
            },
        )

        return dict_out



    def get_lvst_emissions_ef_ch4(self,
        df_afolu_trajectories: pd.DataFrame,
        arr_lvst_pop: np.ndarray,
    ) -> List[pd.DataFrame]:
        """Get enteric fermentation emissions (CH4) from available CH4
            factors and dietary mixes.
        """
        # get the enteric fermentation emission factor
        arr_lvst_emissions_ch4_ef = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.modvar_lvst_ef_ch4_ef, 
            override_vector_for_single_mv_q = True, 
            return_type = "array_units_corrected",
        )


        # add to output dataframe
        df_out = [
            self.model_attributes.array_to_df(
                arr_lvst_emissions_ch4_ef*arr_lvst_pop, 
                self.modvar_lvst_emissions_ch4_ef
            )
        ]

        return df_out
    


    def get_lvst_feed_demand(self,
        df_afolu_trajectories: pd.DataFrame,
        arr_mass_avg: Union[np.ndarray, None] = None,
        arr_pop: Union[np.ndarray, None] = None,
        arr_ratio_mass_to_diet: Union[np.ndarray, None] = None,
        per_head: bool = False,
        units_out_mass: Union[str, 'ModelVariable', None] = None,
    ) -> np.ndarray:
        """Retrieve the feed demand. Note that, if all arrays are passed in
            keyword arguments, they can be the same shape (e.g., vectors).

        Keyword Arguments
        -----------------
        arr_mass_avg : Union[np.ndarray, None]
            Optional vector (length is number of livestock categories) 
            specifying animal mass.
        arr_pop : Union[np.ndarray, None]
            Optional vector (length is number of livestock categories) 
            specifying populations.
        arr_ratio_mass_to_diet : Union[np.ndarray, None]
            Optional vector (length is number of livestock categories) 
            specifying ratio of livestock average mass to daily feed demand.
        per_head : bool
            Return the demand per head?
        units_out_mass : Union[str, 'ModelVariable', None]

        """

        modvar_mass = self.model_attributes.get_variable(
            self.modvar_lvst_animal_mass,
        )
        
        # get 
        if not isinstance(arr_mass_avg, np.ndarray, ):
            arr_lvst_animal_mass = self.model_attributes.extract_model_variable(#
                df_afolu_trajectories, 
                modvar_mass,
                expand_to_all_cats = True,
                override_vector_for_single_mv_q = True,
                return_type = "array_base",
            )

        if not isinstance(arr_pop, np.ndarray, ):
            arr_lvst_pop = self.model_attributes.extract_model_variable(#
                df_afolu_trajectories, 
                self.modvar_lvst_pop_init,
                expand_to_all_cats = True,
                override_vector_for_single_mv_q = True,
                return_type = "array_base",
            )

        if not isinstance(arr_pop, np.ndarray, ):
            arr_ratio_mass_to_diet = self.model_attributes.extract_model_variable(#
                df_afolu_trajectories, 
                self.modvar_lvst_factor_feed_to_mass,
                expand_to_all_cats = True,
                override_vector_for_single_mv_q = True,
                return_type = "array_base",
            )

        # get output
        arr_out = arr_lvst_animal_mass*arr_ratio_mass_to_diet
        if not per_head:
            arr_out *= arr_lvst_pop

        # convert units if needed
        if units_out_mass is not None:
            units_out_mass = self.get_units_from_specification(
                units_out_mass,
                "mass",
            )

            um_energy = self.model_attributes.get_unit("mass")
            scalar = um_energy.convert(
                modvar_mass.attribute("unit_mass"),
                units_out_mass,
            )

            arr_out *= scalar
        
        return 
    


    def get_ind_entc_pp_biomass(self,
    ) -> Tuple[str, int]:
        """Get the ENTC index for the biomass powerplant. Returns a tuple of the
            form 
            
            (
                cat_entc_pp_biomass,
                ind_entc_pp_biomass,
            )
        """

        (
            dict_cat_pp_to_cat_enfu,
            dict_cat_enfu_to_cat_pp,
        ) = self.get_dicts_tech_to_fuel()

        # get category and index
        cat_entc_pp_biomass = dict_cat_enfu_to_cat_pp.get(self.cat_enfu_biomass, )
        cat_entc_pp_biomass = (
            cat_entc_pp_biomass[0] 
            if sf.islistlike(cat_entc_pp_biomass) 
            else cat_entc_pp_biomass
        )
        ind_entc_pp_biomass = self.attr_entc.get_key_value_index(cat_entc_pp_biomass, )

        # set return tuple
        out = (
            cat_entc_pp_biomass,
            ind_entc_pp_biomass,
        )

        return out
    

    
    def get_init_lvst_pasture_and_feed_vars(self,
        vec_lndu_area_initial: np.ndarray,
    ) -> np.ndarray:
        """Get some data related 

            out = (
                arr_lvst_annual_feed_per_capita,
                total_yield_init_lndu_pasture_avg,
                total_yield_init_lndu_pasture_sup,
                vec_lndu_yf_pasture_avg,
                vec_lndu_yf_pasture_sup,
                vec_lvst_production_init,
                vec_lvst_total_feed_required,
            )

        Returns consumption (area, mass) in terms of modvars returns by

            self.get_modvars_for_unit_targets_ilu()

        
        Function Arguments
        ------------------
        df_afolu_trajectories: pd.DataFrame
            DataFrame containing AFOLU trajectory inputs to use in modeling
        vec_lndu_area_initial : np.ndarray 
            n x 1, where n is number of land use categories. Vector giving 
            initial areas of each land use category. Area is in terms of input 
            area of region.

        NOTE
        ----
        The maximum feasible carrying capacity is defined using the pasture 
            "Maximum Pasture Dry Matter Yield Factor" in combination with the 
            pasture area. If the initial consumption by livestock implied by 
            total heads and dry matter consumption per head exceeds this, the 
            threshold is changed to reflect the initial state.
        """

        modvar_targ_area, modvar_targ_mass = self.get_modvars_for_unit_targets_ilu()


        ##  GET SPECIFIED MAXIMUM YIELD
        
        # get initial pasture area and maximum feasible production
        area_lndu_pasture_init = vec_lndu_area_initial[self.ind_lndu_pstr]
        dpy = self.model_attributes.configuration.get("days_per_year")

        # some arrays
        arr_lvst_annual_feed_per_capita = (
            self.arrays_lvst.arr_lvst_animal_mass
            * self.arrays_lvst.arr_lvst_factor_feed_to_mass
            * dpy
        )

        # get upper bound of annual dry matter production and convert area
        vec_lndu_yf_pasture_avg = self.arrays_lndu.arr_lndu_yf_pasture_avg
        vec_lndu_yf_pasture_sup = self.arrays_lndu.arr_lndu_yf_pasture_sup
        vec_lvst_production_init = self.arrays_lvst.arr_lvst_pop_init[0]


        ##  UNIT CONVERSIONS
        
        # get scalars
        scalar_lndu_ddm_to_targ_mass = self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_lvst_animal_mass,
            modvar_targ_mass,
            "mass",
        )

        scalar_lndu_yf_avg_to_targ_mass = self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_lndu_yf_pasture_avg,
            modvar_targ_mass,
            "mass",
        )

        scalar_lndu_yf_avg_to_targ_area = self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_lndu_yf_pasture_avg, 
            modvar_targ_area, 
            "area",
        )

        scalar_lndu_yf_sup_to_targ_mass = self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_lndu_yf_pasture_sup,
            modvar_targ_mass,
            "mass",
        )

        scalar_lndu_yf_sup_to_targ_area = self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_lndu_yf_pasture_sup, 
            modvar_targ_area, 
            "area",
        )

        # convert units to align with ILU targets
        arr_lvst_annual_feed_per_capita = arr_lvst_annual_feed_per_capita*scalar_lndu_ddm_to_targ_mass

        vec_lndu_yf_pasture_avg = (
            vec_lndu_yf_pasture_avg
            *scalar_lndu_yf_avg_to_targ_mass
            /scalar_lndu_yf_avg_to_targ_area
        )

        vec_lndu_yf_pasture_sup = (
            vec_lndu_yf_pasture_sup
            *scalar_lndu_yf_sup_to_targ_mass
            /scalar_lndu_yf_sup_to_targ_area
        )

        # total yield supremum at time 0
        total_yield_init_lndu_pasture_avg = area_lndu_pasture_init*vec_lndu_yf_pasture_avg[0]
        total_yield_init_lndu_pasture_sup = area_lndu_pasture_init*vec_lndu_yf_pasture_sup[0]


        ##  CALCULATE TOTAL DRY MATTER REQUIRED FOR INITIAL POPULATION

        # set annual total required by livestock category in terms of yield supremum
        vec_lvst_total_feed_required = vec_lvst_production_init*arr_lvst_annual_feed_per_capita[0]


        # output tuple
        out = (
            arr_lvst_annual_feed_per_capita,
            total_yield_init_lndu_pasture_avg,
            total_yield_init_lndu_pasture_sup,
            vec_lndu_yf_pasture_avg,
            vec_lndu_yf_pasture_sup,
            vec_lvst_production_init,
            vec_lvst_total_feed_required,
        )
        
        return out



    def get_markov_matrices(self,
        df_ordered_trajectories: pd.DataFrame,
        decimals_round_default: Union[int, None] = _DEFAULT_DECIMALS_ROUND_Q,
        modvar_target_units_area: Union[str, 'ModelVariable', None] = None,
        modvar_target_units_mass: Union[str, 'ModelVariable', None] = None,
        n_tp: Union[int, None] = None,
        return_c_stock_conversion_factors: bool = True,
        thresh_correct: float = 0.0001,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Get the transition and emission factors matrices from the data frame 
            df_ordered_trajectories. Assumes that the input data frame is 
            ordered by time_period

        Function Arguments
        ------------------
        df_ordered_trajectories : DataFrame
            Input DataFrame containing columnar variables for conversion 
            transition probabilities and emission factors.

        Keyword Arguments
        -----------------
        decimals_round_default: Union[int, None]
            Decimal rounding to apply to transition matrices; note that very
            small values (esp. for eps ≈ 0) can lead to unintended solutions
            since non-zero transitions are allowed to reallocate.
            * NOTE:     If entered as an integer, must be > 6. Cannot be 5 or
                        less.
        modvar_target_units_area : Union[str, 'ModelVariable', None]
            ModelVariable used to identify target area units for output
            * If None:  no adjustment is made (remain in terms of 
                        self.modvar_lndu_biomass_stock_factor_ag)
        modvar_target_units_mass : Union[str, 'ModelVariable', None]
            ModelVariable used to identify target mass units for the outputs
            * If None:  no adjustment is made (remain in terms of 
                        self.modvar_lndu_biomass_stock_factor_ag)
        modvar_target_units_mass : Union[str, 'ModelVariable', None]
            ModelVariable used to identify target mass units for the
            BiomassCarbonLedger and all associated 
        n_tp : Union[int, None]
            The number of time periods. Default value is None, which implies all 
            time periods
        return_c_stock_conversion_factors : bool
            Return C stock converion factors as well?
            * False:    Returns ONLY the array of transition probabilities (not
                        as a tuple, but as an individual array)
            * True:     Returns a tuple of the form:

                        (
                            arrs_pr,        # array of transition probabilities
                            arrs_c_agb,     # array of C stock change from 
                                            # i -> j for above-ground biomass
                            arrs_c_bgb,     # array of C stock change from 
                                            # i -> j for below-ground biomass
                            arr_c_lndu_agb, # array of c above ground biomass
                        )
        thresh_correct : float 
            Used to decide whether or not to correct the transition matrix 
            (assumed to be row stochastic) to sum to 1; if the absolute value of 
            the sum is outside this range, an error will be thrown

        Notes
        -----
        fields_pij and fields_efc will be properly ordered by categories for 
            this transformation
        """

        attr_lndu = self.attr_lndu
        n_cats = attr_lndu.n_key_values
        n_tp = n_tp if sf.isnumber(n_tp, integer = True) else self.n_time_periods

        # get fields that are needed
        dict_mv_to_fields = self.model_attributes.dict_model_variables_to_variable_fields
        fields_agb = dict_mv_to_fields.get(self.modvar_lndu_biomass_stock_factor_ag.name, )
        fields_bgb = dict_mv_to_fields.get(self.modvar_lndu_biomass_stock_ratio_bg_to_ag.name, )
        fields_pij = dict_mv_to_fields.get(self.modvar_lndu_prob_transition.name, )
        
        # return None?
        return_none = fields_pij is None
        return_none |= (((fields_agb is None) | (fields_bgb is None)) & return_c_stock_conversion_factors)
        if return_none:
            return None

        # verify fields are present
        fields_check = (
            fields_pij + fields_agb + fields_bgb
            if return_c_stock_conversion_factors
            else fields_pij
        )
        sf.check_fields(df_ordered_trajectories, fields_check)


        ##  GET TRANSITION PROBABILITIES

        # if not return C factors, return on the transition probabilities
        arr_pr = np.array(df_ordered_trajectories[fields_pij])
        arr_pr = arr_pr.reshape((n_tp, n_cats, n_cats))

        # round the transition probabilities?
        if sf.isnumber(decimals_round_default, integer = True, ):
            if decimals_round_default > 6:
                self._log(
                    f"Rounding transition matrices to {decimals_round_default} decimals", 
                    type_log = "debug", 
                )
                arr_pr = np.round(arr_pr, decimals_round_default, )

        # if not returning anything else, we can stop
        if not return_c_stock_conversion_factors:
            return arr_pr

        

        ##  GET C CONVERSION FACTORS

        arrs_c_agb, arrs_c_bgb, arr_c_lndu_agb = self.build_c_conversion_matrices(
            df_ordered_trajectories,
            attr_lndu = attr_lndu,
        )

        # convert units to target?
        modvar_target_units_mass = self.model_attributes.get_variable(modvar_target_units_mass, )
        if modvar_target_units_mass is not None:
            scalar = self.model_attributes.get_variable_unit_conversion_factor(
                self.modvar_lndu_biomass_stock_factor_ag,
                modvar_target_units_mass,
                "mass",
            )

            arrs_c_agb *= scalar
            arrs_c_bgb *= scalar
            arr_c_lndu_agb *= scalar

        # ensure area is accounted for
        modvar_target_units_area = self.model_attributes.get_variable(modvar_target_units_area, )
        if modvar_target_units_area is not None:
            scalar = self.model_attributes.get_variable_unit_conversion_factor(
                modvar_target_units_area,
                self.modvar_lndu_biomass_stock_factor_ag,
                "area",
            )

            arrs_c_agb *= scalar
            arrs_c_bgb *= scalar
            arr_c_lndu_agb *= scalar
        
        # build output tuple
        out = (
            arr_pr,
            arrs_c_agb,
            arrs_c_bgb,
            arr_c_lndu_agb,
        )

        return out
    


    def get_matrix_column_scalar(self,
        mat_column: np.ndarray,
        target_scalar: np.ndarray,
        vec_x: np.ndarray,
        eps: float = 0.000001,
        mask_max_out_states: np.ndarray = None,
        max_iter: int = 100,
    ) -> float:

        """
        Return a vector of scalars that need to be applied to acheieve a 
            specified scaled change in state, i.e. finds the true matrix column 
            scalar required to achieve x(1)_i -> x(0)_i*target_scalar. If any 
            transition probabilities are 1 w/scalar > 1 (or 0 with scalar < 0), 
            the scalar becomes inadequate; iterative function will search for 
            adequate column scalar.

        Function Arguments
        ------------------
        - mat_column: column in transition matrix (assuming row-stochastic) 
            representing probabilities of entry into a state
        - target_scalar: the target change in output area to achieve
        - vec_x: current state of areas. Target area is sum(vec_x)*target_scalar

        Keyword Arguments
        -----------------
        - eps: area convergence tolerance.
        - mask_max_out_states: np.array of same length as mat_column that 
            contains a mask for states that should be "maxed out" (sent to 0 
            or 1) first. The default is for all states to be scalable.
            * For example, to ensure that masses of area are first shifted 
                to/from state 1 out of states 0, 1, 2, 3, 4, 5, the vector 
                should be

                mask_max_out_states = np.array([0, 1, 0, 0, 0])

            * Default is None. If None, all states are scalable states.

        - max_iter: maximum number of iterations. Default is 100.


        Notes and Expanded Description
        ------------------------------

        For x(0), x(1) \in \mathbb{R}^(1 x n) and a row-stochastic transition 
            matrix Q in \mathbb{R}^{n x n}, the value

            x(1) = x(0)Q

        transforms the state vector x(0) -> x(1). In some cases, it is desirable 
            to ensure that x(1)_i = \alpha*x(0)_i, i.e., that a transition 
            matrix enforces an observed growth from period 0 -> 1. This can 
            generally be acheived in AFOLU using the 
            AFOLU.adjust_transition_matrix() method.

        However, some transition matrices may have 0s or 1s in column entries, 
            meaning that specified input scalar may be unable to acheieve a 
            desired scalar change in input area, so other columnar entries may 
            have to be scaled more to acheive the desired outcome of 
            x(1)_i = \alpha*x(0)_i.

        """
        # check input
        if not sf.islistlike(mask_max_out_states):
            # LOG HERE - INVALID STATE
            mask_max_out_states = None
        elif len(mask_max_out_states) != len(mask_max_out_states):
            mask_max_out_states = None
        else:
            mask_max_out_states = sf.vec_bounds(np.round(mask_max_out_states).astype(int), (0, 1))

        if mask_max_out_states is None:
            mask_max_out_states = np.zeros(len(mat_column))


        ##  START BY GETTING AREA THAT CAN BE MAXED OUT FROM INPUT CLASSES

        # true area, target area, and area incoming from
        area = np.dot(vec_x, mat_column)
        area_target = target_scalar*area
        area_incoming_from_max_out_states_at_full = np.sum(mask_max_out_states*vec_x)
        area_incoming_from_max_out_states_at_current = np.sum(mask_max_out_states*vec_x*mat_column)
        
        delta_area  = area_target - area    
        scalar_adj = (1 - mask_max_out_states)
    
        if np.sum(mask_max_out_states) > 0:
            # if the max-out states can't absorb the required change, then max them out and allow the rest to continue
            max_scale = (
                area_incoming_from_max_out_states_at_full/area_incoming_from_max_out_states_at_current
                if area_incoming_from_max_out_states_at_current != 0
                else 1.0
            )
            
            scale_max_out_states = np.nan_to_num(
                delta_area/area_incoming_from_max_out_states_at_current, 
                nan = 0.0, 
                posinf = 0.0,
            )
            scale_max_out_states = min(max(1 + scale_max_out_states, 0), max_scale)
            scalar_adj += mask_max_out_states*scale_max_out_states


        q_j = sf.vec_bounds(mat_column*scalar_adj, (0, 1))
        area_target = target_scalar*np.dot(vec_x, mat_column)

        # index of probabilities that are scalable
        w_scalable = np.where((q_j < 1) & (q_j > 0))[0]
        w_unscalable = np.where((q_j == 1) | (q_j == 0))[0]
        i = 0
        n = len(vec_x)
        n_iter = max_iter#*2 if (sum(mask_max_out_states) < len(mat_column)) else max_iter

        # prevent iterating if every entry is a 1/0, double number of iterations to allow to turn off mask halfway through (after max_iter) if still non-convergent
        while (np.abs(area/area_target - 1) > eps) and (len(w_unscalable) < n) and (i < n_iter):
            # scalar is capped at one, so we are effectively applying this to only scalable indices
            area = np.dot(vec_x, q_j)
            area_unscalable = np.dot(vec_x[w_unscalable], q_j[w_unscalable])
            scalar_cur = np.nan_to_num(
                (area_target - area_unscalable)/(area - area_unscalable), 
                nan = 1.0, 
                posinf = 1.0,
            )
            if (scalar_cur < 0):
                break
            scalar_adj *= scalar_cur

            # recalculate vector + implied area
            q_j = sf.vec_bounds(mat_column*scalar_adj, (0, 1))

            w_scalable = np.where((q_j < 1) & (q_j > 0))[0]
            w_unscalable = np.where((q_j == 1) | (q_j == 0))[0]
            i += 1

        return scalar_adj



    def get_mineral_soc_change_matrices(self,
        arr_agrc_crop_area: np.ndarray,
        arr_lndu_area: np.ndarray,
        arr_lndu_factor_soil_carbon: np.ndarray,
        arr_lndu_factor_soil_management: np.ndarray,
        arr_lndu_frac_mineral_soils: np.ndarray,
        arr_soil_ef1_organic: np.ndarray,
        arr_soil_soc_stock: np.ndarray,
        vec_soil_area_crop_pasture: np.ndarray,
        dict_soil_fracs_to_use_agrc: Dict[str, np.ndarray],
        dict_soil_fracs_to_use_frst: Dict[str, np.ndarray],
        dict_soil_fracs_to_use_lndu: Dict[str, np.ndarray]
    ) -> tuple:
        """Retrieve matrices of delta SOC (- means loss of SOC, + indicates 
            sequestration) for conversion from class i to class j in each time 
            period, as well as a land-area weighted average EF1 for each time 
            period. Note that all areas should be in the same units.

        Returns: tuple of form (arrs_delta_soc, vec_avg_ef1)

        Function Arguments
        ------------------
        arr_agrc_crop_area : np.ndarray 
            `array giving crop areas
        arr_lndu_area : np.ndarray
            Array of land use areas (ordered by attr_lndu.key_values)
        arr_lndu_factor_soil_carbon : np.ndarray
            Aarray of F_LU SOC factors by land use type
        arr_lndu_factor_soil_management : np.ndarray
            Array of F_MG SOC adjustment factors by land use type
        arr_lndu_frac_mineral_soils : np.ndarray
            Array giving the fraction of soils that are mineral by each land use 
            category
        arr_soil_ef1_organic : np.ndarray
            N2O Organic EF1 by soil type
        arr_soil_soc_stock : np.ndarray
            Array giving soil carbon content of soil types (30cm) for each time 
            period (n_tp x attr_soil.n_key_values)
        vec_soil_area_crop_pasture : np.ndarray
            Area of crop and pasture by time period
        dict_soil_fracs_to_use_agrc : Dict[str, np.ndarray]
            Dictionary mapping soil fraction model variable string to array 
            (wide by crop categories)
        dict_soil_fracs_to_use_frst : Dict[str, np.ndarray]
            Dictionary mapping soil fraction model variable string to fraction 
            array (wide by forest categories)
        dict_soil_fracs_to_use_lndu : Dict[str, np.ndarray]
            Dictionary mapping soil fraction model variable string to fraction 
            array (wide by land use categories)
        """

        # get attribute tables
        attr_frst = self.attr_frst
        attr_lndu = self.attr_lndu

        # initialize SOC transition arrays
        n_tp = len(arr_agrc_crop_area)
        arrs_delta_soc_source = np.zeros((n_tp, attr_lndu.n_key_values, attr_lndu.n_key_values))
        arrs_delta_soc_target = arrs_delta_soc_source.copy()
        
        # initialize dictionary for building matrix lists out and vector of average ef1 soild
        dict_lndu_avg_soc_vecs = {}
        vec_soil_ef1_soc_est = 0.0


        ##  GET AVERAGE SOC CONTENT IN CROPLANDS

        vec_agrc_area = np.sum(arr_agrc_crop_area, axis = 1)
        vec_agrc_avg_soc = 0.0
        
        for modvar in dict_soil_fracs_to_use_agrc.keys():

            # soil category
            _, ind_soil = self.get_soil_cat_ind_from_modvar(modvar, )

            #
            vec_agrc_avg_soc_cur = np.sum(
                arr_agrc_crop_area*dict_soil_fracs_to_use_agrc[modvar], 
                axis = 1,
            )
            vec_soil_ef1_soc_est += vec_agrc_avg_soc_cur*arr_soil_ef1_organic[:, ind_soil]/vec_soil_area_crop_pasture

            vec_agrc_avg_soc_cur = np.nan_to_num(
                vec_agrc_avg_soc_cur/vec_agrc_area, 
                nan = 0.0, 
                posinf = 0.0, 
            )
            vec_agrc_avg_soc_cur *= (
                arr_soil_soc_stock[:, ind_soil]
                *arr_lndu_factor_soil_carbon[:, self.ind_lndu_crop]
                *arr_lndu_factor_soil_management[:, self.ind_lndu_crop]
            )

            # add component from current soil type
            vec_agrc_avg_soc += vec_agrc_avg_soc_cur*arr_lndu_frac_mineral_soils[:, self.ind_lndu_crop]
            
        dict_lndu_avg_soc_vecs.update({self.ind_lndu_crop: vec_agrc_avg_soc, })


        ##  GET AVERAGE SOC CONTENT IN FORESTS

        arr_frst_avg_soc = 0.0

        dict_lndu_forest_to_frst_forest = self.model_attributes.get_ordered_category_attribute(
            self.subsec_name_lndu,
            attr_frst.key,
            clean_attribute_schema_q = True,
            return_type = dict,
            skip_none_q = True
        )

        inds_frst = np.array([(attr_lndu.get_key_value_index(x), attr_frst.get_key_value_index(dict_lndu_forest_to_frst_forest[x])) for x in dict_lndu_forest_to_frst_forest.keys()])
        inds_lndu = inds_frst[:, 0]
        inds_frst = inds_frst[:, 1]


        for modvar in dict_soil_fracs_to_use_frst.keys():
            # soil category
            _, ind_soil = self.get_soil_cat_ind_from_modvar(modvar, )

            arr_frst_avg_soc_cur = (
                dict_soil_fracs_to_use_frst[modvar][:, inds_frst]
                .copy()
                .transpose()
            )

            arr_frst_avg_soc_cur *= arr_soil_soc_stock[:, ind_soil]*arr_lndu_factor_soil_carbon[:, inds_lndu].transpose()
            arr_frst_avg_soc += arr_frst_avg_soc_cur.transpose()*arr_lndu_frac_mineral_soils[:, inds_lndu]

        for i in enumerate(inds_lndu):
            i, ind = i
            dict_lndu_avg_soc_vecs.update({ind: arr_frst_avg_soc[:, i]})


        ##  GET AVERAGE SOC CONTENT IN ADDITIONAL LAND USE CATEGORIES HEREHEREHERE

        arr_lndu_avg_soc = 0.0
        cats_lndu = list(set(sum([self.model_attributes.get_variable_categories(x) for x in dict_soil_fracs_to_use_lndu.keys()], [])))
        cats_lndu = [x for x in attr_lndu.key_values if x in cats_lndu]
        inds_lndu = sorted([attr_lndu.get_key_value_index(x) for x in cats_lndu])
        w_pstr = np.where(np.array(inds_lndu) == self.ind_lndu_pstr)[0]

        for modvar, arr_frac in dict_soil_fracs_to_use_lndu.items():

            # soil category
            _, ind_soil = self.get_soil_cat_ind_from_modvar(modvar, )

            # 
            arr_lndu_avg_soc_cur = arr_lndu_area[:, inds_lndu]*arr_frac[:, inds_lndu]
            vec_soil_ef1_soc_est += (
                arr_lndu_avg_soc_cur[:, w_pstr[0]]*arr_soil_ef1_organic[:, ind_soil]/vec_soil_area_crop_pasture
                if len(w_pstr) > 0
                else 0.0
            )

            # get average SOC for the curent soil type
            arr_lndu_avg_soc_cur = (
                arr_frac[:, inds_lndu]
                .copy()
                .transpose()
            )

            arr_lndu_avg_soc_cur *= (
                arr_soil_soc_stock[:, ind_soil]
                *arr_lndu_factor_soil_carbon[:, inds_lndu].transpose()
                *arr_lndu_factor_soil_management[:, inds_lndu].transpose()
            )

            # add to weighted average by soil type
            arr_lndu_avg_soc += arr_lndu_avg_soc_cur.transpose()*arr_lndu_frac_mineral_soils[:, inds_lndu]

        for i, ind in enumerate(inds_lndu):
            dict_lndu_avg_soc_vecs.update({ind: arr_lndu_avg_soc[:, i], })

        
        ##  APPLY AN AVERAGE TO MISSING LAND USE TYPES

        # calculate an average to apply to other land use classes
        vec_lngu_avg_soc = (arr_lndu_avg_soc * arr_lndu_area[:, inds_lndu]).sum(axis = 1, )
        vec_lngu_avg_soc /= arr_lndu_area[:, inds_lndu].sum(axis = 1, )
        vec_lngu_avg_soc = np.nan_to_num(vec_lngu_avg_soc, nan = 0.0, posinf = 0.0, )

        # add a missing
        inds_missing = [x for x in range(attr_lndu.n_key_values) if x not in dict_lndu_avg_soc_vecs.keys()]
        for ind in inds_missing:
            dict_lndu_avg_soc_vecs.update({ind: vec_lngu_avg_soc, })
        

        ##  UPDATE SOURCE/TARGET ARRAYS USING AVERAGE SOC

        for k, v in dict_lndu_avg_soc_vecs.items():

            # ensure we're not overwriting dict
            vec = v.copy()
            w = np.where(vec != 0)[0]
            vec = np.interp(range(len(vec)), w, vec[w]) if (len(w) > 0) else vec

            for i in range(n_tp):
                arrs_delta_soc_source[i, k, :] = vec[i]
                arrs_delta_soc_target[i, :, k] = vec[i]

        arrs_delta = arrs_delta_soc_target - arrs_delta_soc_source

        # output tuple
        out = (
            arrs_delta, 
            vec_soil_ef1_soc_est,
        )

        return out
    


    def get_modvars_for_unit_targets_bcl(self,
    ) -> Tuple['ModelVariable']:
        """Get ModelVariables to use for target units of area and mass. Returns
            a tuple of the form:

                (modvar_area, modvar_mass, )
        """
        # area
        modvar_area = self.model_attributes.get_variable(
            self.modvar_ledger_target_units_area, 
            stop_on_missing = True, 
        )


        modvar_mass = self.model_attributes.get_variable(
            self.modvar_ledger_target_units_mass, 
            stop_on_missing = True, 
        )
        
        out = (modvar_area, modvar_mass, )

        return out
    


    def get_modvars_for_unit_targets_ilu(self,
    ) -> Tuple['ModelVariable']:
        """Get ModelVariables to use for target units of area and mass in the 
            Integrated Land Use model. Returns a tuple of the form:

                (modvar_area, modvar_mass, )
        """
        # area
        modvar_area = self.model_attributes.get_variable(
            self.model_socioeconomic.modvar_gnrl_area, 
            stop_on_missing = True, 
        )

        modvar_mass = self.model_attributes.get_variable(
            self.modvar_lndu_biomass_stock_factor_ag, 
            stop_on_missing = True, 
        )
        
        out = (modvar_area, modvar_mass, )

        return out
    


    def get_npp_biomass_sequestration_curves(self,
        df_ordered_sequestration: pd.DataFrame,
        curve_npp: Union[str, npp.NPPCurve, None] = None,
        field_ord_1: str = _FIELD_NPP_ORD_1,
        field_ord_2: str = _FIELD_NPP_ORD_2,
        field_ord_3: str = _FIELD_NPP_ORD_3,
        first_only: bool = True,
        force_convergence: bool = False,
        include_primary_forest_in_npp: Union[bool, None] = None,
        key_cmf: str = "cmf",
        key_factors: str = "factors",
        key_params: str = "params",
        key_widths: str = "widths",
        maxiter: int = 500,
        method: str = "SLSQP",
        params_init: Union[np.ndarray, None] = None,
        vec_widths: Union[np.ndarray, None] = None,
        **kwargs,
    ) -> Dict[int, 'scipy.optimize._optimize.OptimizeResult']:
        """Get sets of sequestration curves as specified in input trajectories.
            Reduces the number of times that optimization is called to only 
            deal with unique sets of 

            (young, secondary, primary, )

            sequestration factors. 

        Notes
        -----
        Can be called from any sector--in agrc (woody perennial), exclude
            primary forest. 


        Arguments
        ---------
        df_ordered_sequestration : pd.DataFrame
            data frame containing ordered sequestration by time period group   
            (output of, e.g., get_npp_frst_sequestration_factor_vectors())

        Keyword Arguments
        -----------------
        curve_npp : Union[str, npp.NPPCurve, None]
            Curve to use for NPP. Valid string options are:
                - "gamma"
                - "sem"
        field_ord_i : str
            ordered field name to use as sequestration factors
        first_only : bool
            Keep only the first sequestration factors--set to False to keep
            all possible curves, based on unique conminations of values in 
            field_ord_1, field_ord_2, and field_ord_3
        force_convergence : bool
            force parameter a in SEM to converge to final value? Only applies
            if curve_npp is "sem"
        include_primary_forest_in_npp : bool
            Include primary forest in the NPP curve fitting? If None, defaults 
            to self.npp_include_primary_forest
        key_cmf : str
            Key in subdictionaries storing cmf
        key_factors : str
            Key in subdictionaries storing factors used to fit
        key_params : str
            Key in subdictionaries storing parameters
        key_widths : str
            Key in subdictionaries storing the integration widths
        maxiter : int
            maximum number of iterations of solver
        method : str
            valid solver for scipy.optimize.minimize
        params_init : Union[np.ndarray, None]
            Initial parameters to perturb for sequestration curve shape
        vec_widths : Union[np.ndarray, None]
            Vector of widths to use for integral estimate in NPP curve
        """

        ##  INITIALIZATION

        curve_npp = self.npp_curve if curve_npp is None else curve_npp
        curve_npp = self.curves_npp.get_curve(curve_npp, )
        if curve_npp is None:
            return None

        # initialize info for NPPCurves input
        vec_widths = (
            self.npp_integration_windows.copy()
            if vec_widths is None
            else vec_widths
        )

        # include primary forest in curve fitting? 
        # reduce the targets/widths if not including it
        include_primary_forest_in_npp = (
            self.npp_include_primary_forest
            if not isinstance(include_primary_forest_in_npp, bool)
            else include_primary_forest_in_npp
        )

        fields_targets = [field_ord_1, field_ord_2, field_ord_3]
        if not include_primary_forest_in_npp:
            fields_targets = fields_targets[0:2]
            vec_widths = vec_widths[0:2]

        dict_out = {}


        ##  ITERATE OVER EACH GROUP TO BUILD PARAMETERS
        
        for i, row in df_ordered_sequestration.iterrows():

            if first_only and (i > 0):
                continue

            # get the factors and the parameter curve
            vec_factors = row[fields_targets].to_numpy()
            tol = self.get_npp_convergence_tolerance(row, **kwargs)

            # update internal curves and get parameters
            inputs = list(zip(vec_factors, vec_widths, ))
            self.curves_npp._initialize_sequestration_targets(
                inputs,
                dt = self.curves_npp.dt,
            )
            
            self._log(
                f"Fitting NPP curve for time period {i}...",
                type_log = "info",
            )
            t0 = time.time()


            ##  GET PARAMETERS AND CMF

            params = self.curves_npp.fit(
                curve_npp,
                assign_as_default = first_only,
                force_convergence = force_convergence,
                method = method,
                options = {
                    "maxiter": maxiter,
                },
                tol = tol, 
                vec_params_0 = params_init,
            )

            arr_cmf = self.curves_npp.get_assumed_steady_state_sem_cumulative_mass(
                *params.x,
                return_type = "array_collapsed_to_tp",
                vec_widths = vec_widths,
            )

            # report fit time
            t_elapse = sf.get_time_elapsed(t0)
            self._log(
                f"NPP curve for time period {i} complete in {t_elapse} seconds.",
                type_log = "info",
            )
    
            tp = int(row[self.model_attributes.dim_time_period])
            dict_out.update(
                {
                    (tp, curve_npp.name, ): {
                        key_cmf: arr_cmf,
                        key_factors: vec_factors,
                        key_params: params, 
                        key_widths: vec_widths,
                    }
                }
            )
            
            
        # remove existing inputs
        if not first_only:
            self.curves_npp._initialize_sequestration_targets(
                [],
                dt = self.curves_npp.dt,
                
            )

        return dict_out



    def get_npp_convergence_tolerance(self,
        series_factors: pd.Series,
        tol_base: float = 0.0000001,
        **kwargs,
    ) -> Tuple:
        """For optimization, rescale values so that minimum sequestration factor 
            has log_10 > 0. Returns the convergence tolerance.
        """
        logs = np.array(
            [
                np.log10(v) for k, v in series_factors.to_dict().items() 
                if k != self.model_attributes.dim_time_period
            ]
        )
        
        # 
        min_log = logs.min()
        exponent = np.sign(min_log)*np.ceil(np.abs(min_log))
        
        tol = tol_base*(10**exponent) if np.sign(min_log) < 0 else tol_base

        return tol



    def get_npp_factor_rescale(self,
        series_factors: pd.Series,
    ) -> Tuple:
        """For optimization, rescale values so that minimum sequestration factor 
            has log_10 > 0. Returns the mofified scalar.
        """
        logs = np.array(
            [
                np.log10(v) for k, v in series_factors.to_dict().items() 
                if k != self.model_attributes.dim_time_period
            ]
        )

        # 
        min_log = logs.min()
        exponent = np.ceil(np.abs(min_log)) if min_log < 0 else 0
        scalar = 10**exponent

        return scalar



    def get_npp_frst_sequestration_factor_vectors(self,
        df_afolu_trajectories: pd.DataFrame,
        field_ord_1: str = _FIELD_NPP_ORD_1,
        field_ord_2: str = _FIELD_NPP_ORD_2,
        field_ord_3: str = _FIELD_NPP_ORD_3,
        mangroves: bool = False,
        modvar_to_correct_to_area: Union['ModelVariable', str, None] = None,
        modvar_to_correct_to_mass: Union['ModelVariable', str, None] = None,
        return_factors: bool = False,
        **kwargs,
    ) -> Union[pd.DataFrame, Tuple[pd.DataFrame]]:
        """Retrieve sequestration factor vectors for use in building estimated 
            curve. 

        Return
        ------    
        Set return_factors = True to return a tuple of the form
            (
                df_duplicates,
                arr_frst_ef_sequestration,
                arr_frst_ef_sequestration_young,
            )

            with sequestration factors in terms of (self.modvar_frst_biomass_growth_rate)
            units of mass and self.model_socioeconomic.modvar_gnrl_area area.


        Keyword Arguments
        -----------------
        mangroves : bool
            Set to True to return values for mangroves. Mangroves are assumed to
            have characteristics of primary forests, and all other inputs to NPP
            fit curves (secondary and young biomass growth factors)  
        """

        ##  GET SEQUESTRATION FACTORS
        #   - LU prevalence and incidence
        #   - put everything in terms of modvar_frst_biomass_growth_rate
            
        arr_frst_ef_sequestration = self.get_frst_sequestration_factors(
            df_afolu_trajectories, 
            modvar_to_correct_to_area = modvar_to_correct_to_area,
            modvar_to_correct_to_mass = modvar_to_correct_to_mass,
            expand_to_all_cats = True,
        )

        arr_frst_ef_sequestration_young = self.get_frst_sequestration_factors(
            df_afolu_trajectories, 
            modvar_sequestration = self.modvar_frst_biomass_growth_rate_young_secondary, 
            modvar_to_correct_to_area = modvar_to_correct_to_area,
            modvar_to_correct_to_mass = modvar_to_correct_to_mass,
            override_vector_for_single_mv_q = False, 
        )
        
        # set mangroves as primary?
        if mangroves:
            vec_mang = arr_frst_ef_sequestration[:, self.ind_frst_mang]
            vec_prim = arr_frst_ef_sequestration[:, self.ind_frst_scnd]
            vec_scale = vec_mang/vec_prim

            # adjust
            arr_frst_ef_sequestration = sf.do_array_mult(
                arr_frst_ef_sequestration,
                vec_scale,
            )

            arr_frst_ef_sequestration_young = sf.do_array_mult(
                arr_frst_ef_sequestration_young,
                vec_scale,
            )

        
        # build data frame that is ordered--use this for sorting and dropping duplicates
        field_tp = self.model_attributes.dim_time_period
        
        df_duplicates = (
            pd.DataFrame(
                {
                    field_tp: df_afolu_trajectories[field_tp].to_numpy().copy(),
                    field_ord_1: arr_frst_ef_sequestration_young,
                    field_ord_2: arr_frst_ef_sequestration[:, self.ind_frst_scnd],
                    field_ord_3: arr_frst_ef_sequestration[:, self.ind_frst_prim],
                }
            )
            .drop_duplicates(subset = [field_ord_1, field_ord_2, field_ord_3])
            .sort_values(by = [field_tp])
        )

        out = (
            df_duplicates
            if not return_factors
            else (
                df_duplicates, 
                arr_frst_ef_sequestration, 
                arr_frst_ef_sequestration_young, 
            )
        )

        return out



    def get_removals_logistic_window(self,
        removals_logistic_window: Union[Tuple[int], None] = None,
    ) -> Tuple[int]:
        """Get the removals logistic window
        """
    
        removals_logistic_window = (
            removals_logistic_window
            if self.check_removals_logistic_window(removals_logistic_window)
            else self.removals_logistic_window
        )

        return removals_logistic_window



    def get_soil_arrs_ef_c_drained_organic_soils(self,
        df_afolu_trajectories: pd.DataFrame,
        modvar_area_target: Union[str, 'ModelVariable', None] = None,
    ) -> Dict[str, np.ndarray]:
        """Get arrays for C drained organic soils emission factors. Converts to

            (a) output mass units
            (b) area of modvar_ilu_area 
                (modvar_ilu_area from self.get_modvars_for_unit_targets_ilu())

        Returns a dictionary mapping each land use class associated with DOS to
            the associated C factor variable in Soil Management, e.g., 

            {
                "croplands": arr_soil_ef_c_dos_croplands,    # for croplands
                "pastures": arr_soil_ef_c_dos_pastures,      # for managed grasslands
            }

        Keyword Arguments
        -----------------
        modvar_area_target : Union[str, 'ModelVariable', None]
            Optional ModelVariable specification to use for area units. If None,
            defaults to modvar_ilu_area
        """

        # get target area unit variable
        modvar_ilu_area, _ = self.get_modvars_for_unit_targets_ilu()
        modvar_area_target = self.model_attributes.get_variable(
            modvar_area_target, 
        )
        if modvar_area_target is None:
            modvar_area_target = modvar_ilu_area

        dict_out = {}

        for k, v in self.dict_lndu_categories_to_soil_variables.items():
            
            modvar_cur = v.get("c_factor_drained_organic_soils")

            arr_soil_ef_c_dos = self.model_attributes.extract_model_variable(#
                df_afolu_trajectories, 
                modvar_cur, 
                expand_to_all_cats = True,
                override_vector_for_single_mv_q = True, 
                return_type = "array_base",
            )

            arr_soil_ef_c_dos *= self.model_attributes.get_scalar(modvar_cur, "mass", )
            arr_soil_ef_c_dos /= self.model_attributes.get_variable_unit_conversion_factor(
                modvar_cur,
                modvar_area_target,
                "area",
            )

            dict_out.update({k: arr_soil_ef_c_dos, })

        return dict_out
    


    def get_soil_cat_ind_from_modvar(self,
        modvar: 'ModelVariable',
    ) -> Tuple[str, int]:
        """Commonly called throughout the SOIL subsector. Retrieves a soil 
            category and associated index in SOIL subsector from the modvar.
        """
        # try retrieving
        cat_soil = self.model_attributes.get_variable_attribute(
            modvar, 
            self.pycat_soil,
        )

        if cat_soil is None:
            out = (None, None, )
            return out
        

        cat_soil = clean_schema(cat_soil, )
        ind_soil = self.attr_soil.get_key_value_index(cat_soil, )

        out = (
            cat_soil,
            ind_soil,
        )

        return out



    def get_soil_dict_lndu_categories_to_soil_c_dos_variables(self,
    ) -> Dict:
        """Return a dictionary with land use categories as keys based on the 
            Soil Management attribute table

            {
                cat_lndu: {
                    "c_factor_drained_organic_soils": VARNAME_C_DOS, 
                    ...
                }
            }

            for each key, the dict includes variables associated with the land
            use category cat_lndu:

            - "c_factor_drained_organic_soils"
        """

        dict_out = self.model_attributes.assign_keys_from_attribute_fields(
            self.model_attributes.subsec_name_soil,
            "cat_landuse",
            {
                "C Annual": "c_factor_drained_organic_soils"
            },
        )

        return dict_out
    


    def get_soil_dos_components(self,
        df_afolu_trajectories: pd.DataFrame,
        n_projection_time_periods: int,
        arr_agrc_frac_cropland_area: np.ndarray,
        arr_area_frst: np.ndarray,                          # in terms of modvar_ilu_mass
        arr_land_use: np.ndarray,                           # in terms of modvar_ilu_area
        arr_lndu_frac_organic_soils: np.ndarray,
        arrs_lndu_land_conv: np.ndarray,                    # in terms of modvar_ilu_area
        arr_soil_ef2: np.ndarray,
        dict_arrs_agrc_frac_temptrop: Dict['ModelVariable', np.ndarray],
        dict_arrs_frst_frac_temptrop: Dict['ModelVariable', np.ndarray],
        dict_arrs_lndu_frac_temptrop: Dict['ModelVariable', np.ndarray],
    ) -> Tuple[np.ndarray]:
        """Get drained organic soil (DOS) components for soil estimates.


        """
        # soil C factors for drained organic soils
        # dict_soil_ef_c_dos, arr_lndu_frac_organic_soils
        # HEREHEREHERE arr_soil_ef_c_organic_cultivated_soils
        # get the emission factors for C in drained organic soils as part of soil carbon
        # NOTE: The factors are in terms of output unit emission mass (config) per modvar_ilu_area (can be adjusted w/kwarg)
        dict_soil_ef_c_dos = self.get_soil_arrs_ef_c_drained_organic_soils(
            df_afolu_trajectories, 
        )

        # get areas of drained organic soils by time period (in ILU units)
        arr_lndu_area_dos = self.get_lndu_area_drained_organic_soils(
            df_afolu_trajectories,
            arr_land_use, 
            arrs_lndu_land_conv,
        )


        ##  ITERATE OVER TROPICAL/TEMPERATE SOIL TYPES TO GET EMISSIONS ASSOCIATED WITH DOS
        
        # initialize the array of DOS emissions for CO2
        arr_lndu_emission_co2_drained_organic_soils = np.zeros(
            (
                n_projection_time_periods, 
                self.attr_lndu.n_key_values,
            )
        )

        # initialize direct N2O emissions from drained organic soils
        vec_soil_n2on_direct_organic = 0.0


        ##  CROPLAND (SINCE CROPS HAVE DATA BY WET/TEMPERATE/ETC)

        arr_agrc_ef_c_dos = dict_soil_ef_c_dos.get(self.cat_lndu_crop, )

        for modvar in self.modvar_list_agrc_frac_temptrop:
            # get appropriate soil category
            cat_soil, ind_soil = self.get_soil_cat_ind_from_modvar(modvar, )
            
            # area of DOS by crop
            arr_agrc_area_dos_by_crop = sf.do_array_mult(
                arr_agrc_frac_cropland_area,
                arr_lndu_area_dos[:, self.ind_lndu_crop]
            )
            vec_soil_dos_temptrop_cur = (
                arr_agrc_area_dos_by_crop
                *dict_arrs_agrc_frac_temptrop[modvar]
            ).sum(axis = 1, )

            # N component
            vec_soil_n2on_direct_organic += vec_soil_dos_temptrop_cur*arr_soil_ef2[:, ind_soil]

            # DOS Carbon - skip if not defined for crops
            if arr_agrc_ef_c_dos is None: continue
            vec_component = vec_soil_dos_temptrop_cur*arr_agrc_ef_c_dos[:, ind_soil]
            arr_lndu_emission_co2_drained_organic_soils[:, self.ind_lndu_crop] += vec_component

        
        ##  OTHER LAND USE DOS

        for k, v in dict_soil_ef_c_dos.items():
            
            # croplands are dealt with above
            if k == self.cat_lndu_crop: continue
            ind_lndu_cur = self.attr_lndu.get_key_value_index(k)

            for modvar in self.modvar_list_lndu_frac_temptrop:
                # get appropriate soil category
                _, ind_soil = self.get_soil_cat_ind_from_modvar(modvar, )

                # get DOS total area in the current climate specification
                vec_lndu_area_dos_cur_climate = (
                    arr_lndu_area_dos
                    *dict_arrs_lndu_frac_temptrop[modvar]
                ).sum(axis = 1, )

                # DOS Carbon
                arr_lndu_emission_co2_drained_organic_soils[:, ind_lndu_cur] += vec_lndu_area_dos_cur_climate*v[:, ind_soil]

                # update N2O component for pastures
                if ind_lndu_cur == self.ind_lndu_pstr:
                    vec_soil_n2on_direct_organic += vec_lndu_area_dos_cur_climate*arr_soil_ef2[:, ind_soil]


        ##  FORESTS 

        for modvar in self.modvar_list_frst_frac_temptrop:
            # soil category
            cat_soil, ind_soil = self.get_soil_cat_ind_from_modvar(modvar, )

            # get land use category for soil carbon factor
            cats_lndu = [
                clean_schema(x) for x in self.model_attributes.get_ordered_category_attribute(
                    self.subsec_name_frst, 
                    self.pycat_lndu
                )
            ]
            inds_lndu = [self.attr_lndu.get_key_value_index(x) for x in cats_lndu]

            arr_soil_frst_temptrop_cur = np.sum(
                arr_area_frst
                *dict_arrs_frst_frac_temptrop.get(modvar, )
                *arr_lndu_frac_organic_soils[:, inds_lndu], 
                axis = 1,
            )
            arr_soil_frst_temptrop_cur *= arr_soil_ef2[:, ind_soil]
            vec_soil_n2on_direct_organic += arr_soil_frst_temptrop_cur

        
        ##  PREP OUTPUTS

        # get soil carbon from organic drained soils
        arr_lndu_emission_co2_drained_organic_soils *= self.factor_c_to_co2*self.model_attributes.get_gwp("co2")

        # initialize output emission vector
        vec_soil_emission_n2o_organic_soils = vec_soil_n2on_direct_organic

        out = (
            arr_lndu_emission_co2_drained_organic_soils,
            vec_soil_emission_n2o_organic_soils,
        )

        return out
    


    def get_soil_ef1_components_fcr(self,
        arr_agrc_frac_n_content_ag_residues: np.ndarray,
        arr_agrc_frac_n_content_bg_residues: np.ndarray,
        arr_agrc_yield: np.ndarray,
        arr_soil_ef1_organic: np.ndarray,
        dict_arrs_agrc_frac_drywet: Dict['ModelVariable', np.ndarray],
        ind_rice: int,
        vec_soil_ef1_rice: np.ndarray,
        modvar_fert_mass: 'ModelVariable',
        modvar_ilu_mass: 'ModelVariable',
    ) -> Tuple[np.ndarray]:
        """Get EF1 components F_{CR} from AGRC

        Gets:
            F_{CR}, or residue input component
        
        Equations
        ---------
        F_{CR} from V4-C11-E11.6

        Notes
        -----
        (1) In Equation 11.6, total N from ABOVE-ground residues is sum of:
            1. residues left on fields 
            2. unburned residues, which is burned*(1 - C_f)

        (2) In Equation 11.6, total N from BELOW-ground residues is sum of:
            1. dry-matter fraction of total yields
            2. mass of above ground residues
        """

        # total AGRC residues
        arr_agrc_residues_total = (
            self.arrays_agrc.arr_agrc_residue_final_use_burned
            + self.arrays_agrc.arr_agrc_residue_final_use_energy
            + self.arrays_agrc.arr_agrc_residue_final_use_feed
            + self.arrays_agrc.arr_agrc_residue_final_use_field
        )


        # In 11.6, total above-ground N residues is sum of
        #   1. residues left on fields 
        #   2. unburned residues, which is burned*(1 - C_f)
        arr_agrc_total_n_above_ground_residues = (
            self.arrays_agrc.arr_agrc_residue_final_use_field
            + (
                self.arrays_agrc.arr_agrc_residue_final_use_burned
                * np.clip( # this shouldn't be strictly necessary, but just in case
                    1 - self.arrays_agrc.arr_agrc_combustion_factor,
                    0.0,
                    1.0,
                )
            )
        )

        # multiply by N factor
        arr_agrc_total_n_above_ground_residues *= arr_agrc_frac_n_content_ag_residues


        # In 11.6, total below-ground N residues is sum of
        #   1. dry-matter fraction of total yields
        #   2. mass of above ground residues
        arr_agrc_total_n_below_ground_residues = (
            (
                arr_agrc_yield*self.arrays_agrc.arr_agrc_frac_dry_matter_in_crop
                + arr_agrc_residues_total
            )
            *self.arrays_agrc.arr_agrc_ratio_below_ground_biomass_to_above_ground_biomass
        )

        # multiply by N factor
        arr_agrc_total_n_below_ground_residues *= arr_agrc_frac_n_content_bg_residues


        # do above- and below-ground rice adjustments
        vec_agrc_total_n_above_ground_residues_rice = arr_agrc_total_n_above_ground_residues[:, ind_rice].copy()
        arr_agrc_total_n_above_ground_residues[:, ind_rice] = 0
        vec_agrc_total_n_below_ground_residues_rice = arr_agrc_total_n_below_ground_residues[:, ind_rice].copy()
        arr_agrc_total_n_below_ground_residues[:, ind_rice] = 0
        
        
        ##  SPLIT INTO DRY/WET

        # above-ground
        vec_agrc_total_n_above_ground_residues_dry = np.sum(
            arr_agrc_total_n_above_ground_residues
            *dict_arrs_agrc_frac_drywet[self.modvar_agrc_frac_dry], 
            axis = 1,
        )
        vec_agrc_total_n_above_ground_residues_wet = np.sum(
            arr_agrc_total_n_above_ground_residues
            *dict_arrs_agrc_frac_drywet[self.modvar_agrc_frac_wet],
            axis = 1,
        )
        
        # below-ground
        vec_agrc_total_n_below_ground_residues_dry = np.sum(
            arr_agrc_total_n_below_ground_residues
            *dict_arrs_agrc_frac_drywet.get(self.modvar_agrc_frac_dry, ), 
            axis = 1,
        )
        vec_agrc_total_n_below_ground_residues_wet = np.sum(
            arr_agrc_total_n_below_ground_residues
            *dict_arrs_agrc_frac_drywet.get(self.modvar_agrc_frac_wet, ), 
            axis = 1,
        )
        

        ##  GET TOTAL RESIDUE N BY TYPE AND CONVERT TO CORRECT UNITS

        scalar_soil_residue_to_fertilizer_equivalent = self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ilu_mass,
            modvar_fert_mass,
            "mass",
        )

        # dry
        vec_agrc_total_n_residue_dry = (
            vec_agrc_total_n_above_ground_residues_dry 
            + vec_agrc_total_n_below_ground_residues_dry
        )*scalar_soil_residue_to_fertilizer_equivalent

        # wet
        vec_agrc_total_n_residue_wet = (
            vec_agrc_total_n_above_ground_residues_wet 
            + vec_agrc_total_n_below_ground_residues_wet
        )*scalar_soil_residue_to_fertilizer_equivalent

        # rice
        vec_agrc_total_n_residue_rice = (
            vec_agrc_total_n_above_ground_residues_rice 
            + vec_agrc_total_n_below_ground_residues_rice
        )*scalar_soil_residue_to_fertilizer_equivalent
        

        ##  NOW WE CAN CALCULATE THE EF1 COMPONENT F_{CR}

        dict_agrc_modvar_to_n_residue = {
            self.modvar_agrc_frac_dry: vec_agrc_total_n_residue_dry,
            self.modvar_agrc_frac_wet: vec_agrc_total_n_residue_wet,
        }
        
        # init F_{CR} components
        vec_soil_n2odirectn_fcr = 0.0
        vec_soil_n2odirectn_fcr_rice = vec_agrc_total_n_residue_rice*vec_soil_ef1_rice

        # loop over dry/wet to update generic F_{CR}
        for modvar in self.modvar_list_agrc_frac_drywet:
            _, ind_soil = self.get_soil_cat_ind_from_modvar(modvar, )
            vec_soil_n2odirectn_fcr += dict_agrc_modvar_to_n_residue[modvar]*arr_soil_ef1_organic[:, ind_soil]
        

        out = (
            vec_agrc_total_n_residue_dry,
            vec_agrc_total_n_residue_rice,
            vec_agrc_total_n_residue_wet,
            vec_soil_n2odirectn_fcr,
            vec_soil_n2odirectn_fcr_rice,
        )

        return out
    


    def get_soil_ef1_components_fon_fsn(self,
        arr_agrc_crop_area: np.ndarray,
        arr_land_use: np.ndarray,
        arr_lndu_frac_fertilized: np.ndarray,
        arr_soil_ef1_organic: np.ndarray,
        arr_soil_ef1_synthetic: np.ndarray,
        dict_arrs_agrc_frac_drywet: Dict['ModelVariable', np.ndarray],
        dict_arrs_lndu_frac_drywet: Dict['ModelVariable', np.ndarray],
        ind_rice: int,
        vec_soil_area_fertilized: np.ndarray,
        vec_soil_ef1_rice: np.ndarray,
        vec_soil_n_fertilizer_use_organic: np.ndarray,
        vec_soil_n_fertilizer_use_synthetic: np.ndarray,
    ) -> Tuple[np.ndarray]:
        """Get EF1 components F_{ON} (organic N amendments) and F_{SN} 
            (synthetic N amendments) for AGRC and LNDU based on soil type for 
            each crop and land use type. Used to calculate:

        Equations
        ---------
        F_{ON} and F_{SN} from V4-C11-E11.1
        F_{ON} - V4-C11-E11.3
        """

        # initialize some components
        dict_soil_fertilizer_application_by_climate_organic = {}
        dict_soil_fertilizer_application_by_climate_synthetic = {}
        vec_soil_n2odirectn_fon = 0.0
        vec_soil_n2odirectn_fsn = 0.0
        vec_soil_n2odirectn_fon_rice = 0.0
        vec_soil_n2odirectn_fsn_rice = 0.0


        ##  DIRECT + EF1 IN CROPS 

        for modvar in self.modvar_list_agrc_frac_drywet:
            
            cat_soil, ind_soil = self.get_soil_cat_ind_from_modvar(modvar, )
            
            # get current factors
            arr_agrc_cur_wetdry_fertilized_crop = dict_arrs_agrc_frac_drywet.get(modvar, )*arr_agrc_crop_area
            arr_agrc_cur_wetdry_fertilized_crop = (
                arr_agrc_cur_wetdry_fertilized_crop.transpose()
                *arr_lndu_frac_fertilized[:, self.ind_lndu_crop]
            )
            
            # get fraction of fertilized land represented by current area of cropland
            arr_soil_frac_cur_drywet_crop = (arr_agrc_cur_wetdry_fertilized_crop/vec_soil_area_fertilized)
            arr_soil_frac_cur_drywet_crop_organic = arr_soil_frac_cur_drywet_crop*vec_soil_n_fertilizer_use_organic
            arr_soil_frac_cur_drywet_crop_synthetic = arr_soil_frac_cur_drywet_crop*vec_soil_n_fertilizer_use_synthetic
            
            # update dictionaries for use later
            dict_soil_fertilizer_application_by_climate_organic.update(
                {
                    cat_soil: np.sum(arr_soil_frac_cur_drywet_crop_organic, axis = 0)
                }
            )
            dict_soil_fertilizer_application_by_climate_synthetic.update(
                {
                    cat_soil: np.sum(arr_soil_frac_cur_drywet_crop_synthetic, axis = 0)
                }
            )
            
            # get rice components
            vec_soil_n2odirectn_fon_rice += arr_soil_frac_cur_drywet_crop_organic[ind_rice, :]*vec_soil_ef1_rice
            vec_soil_n2odirectn_fsn_rice += arr_soil_frac_cur_drywet_crop_synthetic[ind_rice, :]*vec_soil_ef1_rice
            
            # remove rice and carry on
            arr_soil_frac_cur_drywet_crop_organic[ind_rice, :] = 0.0
            arr_soil_frac_cur_drywet_crop_synthetic[ind_rice, :] = 0.0
            vec_soil_n2odirectn_fon += np.sum(arr_soil_frac_cur_drywet_crop_organic, axis = 0)*arr_soil_ef1_organic[:, ind_soil]
            vec_soil_n2odirectn_fsn += np.sum(arr_soil_frac_cur_drywet_crop_synthetic, axis = 0)*arr_soil_ef1_synthetic[:, ind_soil]


        ##  DIRECT + EF1 IN PASTURES 

        for modvar in self.modvar_list_lndu_frac_drywet:
            
            cat_soil, ind_soil = self.get_soil_cat_ind_from_modvar(modvar, )
            
            # get current factors
            vec_soil_cur_wetdry_fertilized_pstr = dict_arrs_lndu_frac_drywet[modvar]*arr_land_use
            vec_soil_cur_wetdry_fertilized_pstr = (vec_soil_cur_wetdry_fertilized_pstr*arr_lndu_frac_fertilized)[:, self.ind_lndu_pstr]
            
            # get fraction of fertilized land represented by current area of cropland
            vec_soil_frac_cur_drywet_pstr = (vec_soil_cur_wetdry_fertilized_pstr/vec_soil_area_fertilized)
            vec_ef1_cur = arr_soil_ef1_organic[:, ind_soil]

            vec_soil_n2odirectn_fon += (vec_soil_frac_cur_drywet_pstr*vec_soil_n_fertilizer_use_organic)*vec_ef1_cur
            vec_soil_n2odirectn_fsn += (vec_soil_frac_cur_drywet_pstr*vec_soil_n_fertilizer_use_synthetic)*vec_ef1_cur
            
            # update the dictionary for use later
            v_cur = dict_soil_fertilizer_application_by_climate_organic[cat_soil].copy()
            dict_soil_fertilizer_application_by_climate_organic.update(
                {
                    cat_soil: v_cur + vec_soil_frac_cur_drywet_pstr*vec_soil_n_fertilizer_use_organic,
                }
            )

            v_cur = dict_soil_fertilizer_application_by_climate_synthetic[cat_soil].copy()
            dict_soil_fertilizer_application_by_climate_synthetic.update(
                {
                    cat_soil: v_cur + vec_soil_frac_cur_drywet_pstr*vec_soil_n_fertilizer_use_synthetic,
                }
            )

        
        ##  SET OUTPUT

        out = (
            dict_soil_fertilizer_application_by_climate_organic,
            dict_soil_fertilizer_application_by_climate_synthetic,
            vec_soil_n2odirectn_fon,
            vec_soil_n2odirectn_fsn,
            vec_soil_n2odirectn_fon_rice,
            vec_soil_n2odirectn_fsn_rice,
        )

        return out



    def get_soil_ef1_components_fsom_fso(self,
        arr_agrc_crop_area: np.ndarray,
        arr_land_use: np.ndarray,
        arr_lndu_factor_soil_carbon: np.ndarray,
        arr_lndu_frac_mineral_soils: np.ndarray,
        arrs_lndu_land_conv: np.ndarray,
        arr_soil_ef1_organic: np.ndarray,
        arr_soil_organic_c_stocks: np.ndarray,
        dict_arrs_agrc_frac_drywet: Dict['ModelVariable', np.ndarray],
        dict_arrs_frst_frac_temptrop: Dict['ModelVariable', np.ndarray],
        dict_arrs_lndu_frac_drywet: Dict['ModelVariable', np.ndarray],
        vec_soil_ratio_c_to_n_soil_organic_matter: np.ndarray,
        vec_soil_area_crop_pasture: np.ndarray,
        modvar_fert_mass: 'ModelVariable',
    ) -> Tuple[np.ndarray]:
        """Get EF1 components F_{SOM} and the soil organic carbon emissions from
            mineral soils. 

        Gets:
            F_{SOM}, or residue input component
            SOC emissions
        
        Equations
        ---------
        F_{SOM} from V4-C11-E11.7
        SOC from ...

        Notes
        -----
        """
        # get soil management factors
        arr_lndu_factor_soil_management, arr_lndu_area_improved = self.get_lndu_soil_soc_factors(
            arr_agrc_crop_area, 
            arr_land_use,
        )


        # get arrays of SOC conversion per area by land use
        arrs_lndu_soc_conversion_factors, vec_soil_ef1_soc_est = self.get_mineral_soc_change_matrices(
            arr_agrc_crop_area,
            arr_land_use,
            arr_lndu_factor_soil_carbon,
            arr_lndu_factor_soil_management,
            arr_lndu_frac_mineral_soils,
            arr_soil_ef1_organic,
            arr_soil_organic_c_stocks,
            vec_soil_area_crop_pasture,
            dict_arrs_agrc_frac_drywet,
            dict_arrs_frst_frac_temptrop,
            dict_arrs_lndu_frac_drywet
        )

        vec_soil_delta_soc_mineral = self.calculate_soc_stock_change_with_time_dependence(
            arrs_lndu_land_conv,
            arrs_lndu_soc_conversion_factors,
            20, # get from config HEREHERE
        )


        """
        Alternate approach to calculating SOC stock changes
        # calculate the change in soil carbon year over year for all and for mineral
        vec_soil_delta_soc = self.calculate_ipcc_soc_deltas(vec_soil_soc_total, 2)
        vec_soil_delta_soc_mineral = self.calculate_ipcc_soc_deltas(vec_soil_soc_total_mineral, 2)
        vec_soil_ratio_c_to_n_soil_organic_matter = vec_soil_ratio_c_to_n_soil_organic_matter
        """;

        # calculate FSOM from fraction mineral
        vec_soil_n2odirectn_fsom = -(
            sf.vec_bounds(
                vec_soil_delta_soc_mineral, 
                (-np.inf, 0),
            )/vec_soil_ratio_c_to_n_soil_organic_matter
        )*vec_soil_ef1_soc_est
        
        # get final soil emission co2 from mineral soils
        vec_soil_emission_co2_soil_carbon_mineral = -self.factor_c_to_co2*vec_soil_delta_soc_mineral
        vec_soil_emission_co2_soil_carbon_mineral *= self.model_attributes.get_scalar(
            modvar_fert_mass,
            "mass",
        )

        vec_soil_emission_co2_soil_carbon_mineral *= self.model_attributes.get_gwp("co2")


        # set outputs
        out = (
            arr_lndu_area_improved,
            vec_soil_delta_soc_mineral,
            vec_soil_emission_co2_soil_carbon_mineral,
            vec_soil_n2odirectn_fsom,
        )

        return out
    


    def get_soil_emissions_liming_and_urea(self,
        vec_soil_area_fertilized: np.ndarray,
        vec_soil_n_fertilizer_use_synthetic_urea: np.ndarray,
        modvar_fert_mass: 'ModelVariable',
    ) -> List[pd.DataFrame]:
        """Get CO2 emissions from liming and dolomite use and urea as well
            as total lime and urea use.
        """
        ##  INITIALIZATION

        # lime use per unit demand scalar
        vec_soil_demscalar_liming = self.arrays_soil.arr_soil_demscalar_liming
        
        # c emission factors for dolomite and limestone
        vec_soil_ef_liming_dolomite = self.arrays_soil.arr_soil_ef_c_liming_dolomite
        vec_soil_ef_liming_limestone = self.arrays_soil.arr_soil_ef_c_liming_limestone
        vec_soil_ef_urea = self.arrays_soil.arr_soil_ef_c_urea

        # initial use of dolomite and limestone
        vec_soil_lime_init_dolomite = self.arrays_soil.arr_soil_qtyinit_liming_dolomite
        vec_soil_lime_init_limestone = self.arrays_soil.arr_soil_qtyinit_liming_limestone

        # write in terms of dolomite
        vec_soil_lime_init_limestone *= self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_soil_qtyinit_liming_limestone,
            self.modvar_soil_qtyinit_liming_dolomite,
            "mass"
        )


        ##  ESTIMATE LIMING DEMAND USING THE AREA OF LAND THAT'S FERTILIZED 

        # estimate liming demand using the area of land that's fertilized
        vec_soil_lime_use_growth_rate = np.concatenate(
            [
                np.ones(1), 
                np.cumprod(vec_soil_area_fertilized[1:]/vec_soil_area_fertilized[0:-1])
            ]
        )

        vec_soil_lime_use_growth_rate *= vec_soil_demscalar_liming
        vec_soil_lime_use_dolomite = vec_soil_lime_init_dolomite[0]*vec_soil_lime_use_growth_rate
        vec_soil_lime_use_limestone = vec_soil_lime_init_limestone[0]*vec_soil_lime_use_growth_rate
    
        # get output emissions
        vec_soil_emission_co2_lime_use = (
            vec_soil_lime_use_dolomite*vec_soil_ef_liming_dolomite 
            + vec_soil_lime_use_limestone*vec_soil_ef_liming_limestone
        )
        vec_soil_emission_co2_lime_use *= (
            self.model_attributes.get_scalar(
                self.modvar_soil_qtyinit_liming_dolomite,
                "mass",
            )
            *self.factor_c_to_co2
            *self.model_attributes.get_gwp("co2")
        )
        
        # total lime applied
        vec_soil_lime_use_total = vec_soil_lime_use_limestone + vec_soil_lime_use_dolomite
        vec_soil_lime_use_total *= self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_soil_qtyinit_liming_dolomite,
            self.modvar_soil_limeuse_total,
            "mass",
        )
        

        ##  UREA

        vec_soil_emission_co2_urea_use = (
            vec_soil_ef_urea
            *vec_soil_n_fertilizer_use_synthetic_urea
            *self.model_attributes.get_scalar(
                modvar_fert_mass,
                "mass",
            )
            *self.factor_c_to_co2
            *self.model_attributes.get_gwp("co2")
        )

        # get total urea applied (based on synthetic fertilizer, which was in terms of modvar_lsmm_n_to_fertilizer_agg_dung)
        vec_soil_n_fertilizer_use_synthetic_urea *= self.model_attributes.get_variable_unit_conversion_factor(
            modvar_fert_mass,
            self.modvar_soil_ureause_total,
            "mass",
        )
        

        ##  OUTPUT DFs

        df_out = [
            # CO2 EMISSIONS FROM LIMING
            self.model_attributes.array_to_df(
                vec_soil_emission_co2_lime_use, 
                self.modvar_soil_emissions_co2_lime
            ),
            # CO2 EMISSIONS FROM UREA
            self.model_attributes.array_to_df(
                vec_soil_emission_co2_urea_use, 
                self.modvar_soil_emissions_co2_urea
            ),
            # TOTAL LIME USE
            self.model_attributes.array_to_df(
                vec_soil_lime_use_total, 
                self.modvar_soil_limeuse_total
            ),
            # TOTAL UREA USE
            self.model_attributes.array_to_df(
                vec_soil_n_fertilizer_use_synthetic_urea, 
                self.modvar_soil_ureause_total
            )
        ]

        return df_out
    


    def get_soil_emissions_n_leaching(self,
        vec_agrc_total_n_residue_dry: np.ndarray,
        vec_agrc_total_n_residue_rice: np.ndarray,
        vec_agrc_total_n_residue_wet: np.ndarray,
        vec_lsmm_nitrogen_to_pasture_ito_fert_mass: np.ndarray,
        vec_soil_delta_soc_mineral: np.ndarray,
        vec_soil_emission_n2o_crop_residue: np.ndarray,
        vec_soil_emission_n2o_fertilizer: np.ndarray,
        vec_soil_emission_n2o_mineral_soils: np.ndarray,
        vec_soil_emission_n2o_ppr: np.ndarray,
        vec_soil_n_fertilizer_use_organic: np.ndarray,
        vec_soil_n_fertilizer_use_organic_to_pasture: np.ndarray,
        vec_soil_n_fertilizer_use_synthetic: np.ndarray,
        vec_soil_ratio_c_to_n_soil_organic_matter: np.ndarray,
        modvar_fert_mass: 'ModelVariable',
    ) -> Tuple[np.ndarray]:
        """Get N2O-N emissions associated with N leaching

        Equations
        ---------
        V4-C11-E11.10
        """
        # get some variables
        vec_soil_ef5 = self.arrays_soil.arr_soil_ef5_n_leaching
        vec_soil_frac_leaching = self.arrays_soil.arr_soil_frac_n_lost_leaching
        

        ##  ADD UP THE DIFFERENT N SOURCES

        # fertilizer
        vec_soil_n2on_indirect_leaching_fert = vec_soil_n_fertilizer_use_organic + vec_soil_n_fertilizer_use_synthetic
        vec_soil_n2on_indirect_leaching_fert *= vec_soil_frac_leaching*vec_soil_ef5
        
        # paddock, pasture, range
        vec_soil_n2on_indirect_leaching_ppr = vec_lsmm_nitrogen_to_pasture_ito_fert_mass + vec_soil_n_fertilizer_use_organic_to_pasture
        vec_soil_n2on_indirect_leaching_ppr *= vec_soil_frac_leaching*vec_soil_ef5

        # leaching from crop residues
        vec_soil_n2on_indirect_leaching_cr = vec_agrc_total_n_residue_dry + vec_agrc_total_n_residue_rice + vec_agrc_total_n_residue_wet
        vec_soil_n2on_indirect_leaching_cr *= vec_soil_frac_leaching*vec_soil_ef5
        
        # indirect leaching in mineral soils
        vec_soil_n2on_indirect_leaching_mineral_soils = vec_soil_delta_soc_mineral/vec_soil_ratio_c_to_n_soil_organic_matter
        vec_soil_n2on_indirect_leaching_mineral_soils *= vec_soil_frac_leaching*vec_soil_ef5
        
        
        ##  BUILD AGGREGATE EMISSIONS

        vec_soil_n2on_indirect_leaching = (vec_soil_n2on_indirect_leaching_fert + vec_soil_n2on_indirect_leaching_ppr + vec_soil_n2on_indirect_leaching_cr + vec_soil_n2on_indirect_leaching_mineral_soils)
        vec_soil_emission_n2o_crop_residue += vec_soil_n2on_indirect_leaching_cr
        vec_soil_emission_n2o_fertilizer += vec_soil_n2on_indirect_leaching_fert
        vec_soil_emission_n2o_mineral_soils += vec_soil_n2on_indirect_leaching_mineral_soils
        vec_soil_emission_n2o_ppr += vec_soil_n2on_indirect_leaching_ppr

        
        ##  UNITS CONVERSION

        # fertilizer use for organic/synthetic
        vec_soil_n_fertilizer_use_organic *= self.model_attributes.get_variable_unit_conversion_factor(
            modvar_fert_mass,
            self.modvar_soil_fertuse_final_organic,
            "mass",
        )
        vec_soil_n_fertilizer_use_synthetic *= self.model_attributes.get_variable_unit_conversion_factor(
            modvar_fert_mass,
            self.modvar_soil_fertuse_final_synthetic,
            "mass",
        )

        # fertilizer use for total fertilizer N
        vec_soil_n_fertilizer_use_total = vec_soil_n_fertilizer_use_organic*self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_soil_fertuse_final_organic,
            self.modvar_soil_fertuse_final_total,
            "mass",
        )
        vec_soil_n_fertilizer_use_total += vec_soil_n_fertilizer_use_synthetic*self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_soil_fertuse_final_synthetic,
            self.modvar_soil_fertuse_final_total,
            "mass",
        )

        # set return
        out = (
            vec_soil_emission_n2o_crop_residue,
            vec_soil_emission_n2o_fertilizer,
            vec_soil_emission_n2o_mineral_soils,
            vec_soil_emission_n2o_ppr,
            vec_soil_n_fertilizer_use_organic,
            vec_soil_n_fertilizer_use_synthetic,
            vec_soil_n_fertilizer_use_total,
        )
        
        return out
    


    def get_soil_emissions_n_volatilisation(self,
        dict_soil_fertilizer_application_by_climate_organic: Dict[str, np.ndarray],
        dict_soil_fertilizer_application_by_climate_synthetic: Dict[str, np.ndarray],
        dict_soil_ppr_n_by_climate: Dict[str, np.ndarray],
        vec_soil_emission_n2o_fertilizer: np.ndarray,
        vec_soil_emission_n2o_ppr: np.ndarray,
        vec_soil_frac_synthetic_fertilizer_urea: np.ndarray,
    ) -> Tuple[np.ndarray]:
        """Get N2O volatised emissions (N20-N)

        Equations
        ---------
        V4-C11-E11.9
        """
        # get volatilisation arrays-NOTE: THIS SHOULD PROBABLY COME FROM get_lndu_n_volatilisation_factor_ef4()
        arr_soil_ef4 = self.arrays_soil.arr_soil_ef4_n_volatilisation

        # vectors
        vec_soil_frac_gasf_non_urea = self.arrays_soil.arr_soil_frac_n_lost_volatilisation_sn_non_urea
        vec_soil_frac_gasf_urea = self.arrays_soil.arr_soil_frac_n_lost_volatilisation_sn_urea
        vec_soil_frac_gasm = self.arrays_soil.arr_soil_frac_n_lost_volatilisation_on


        # loop over dry/wet
        vec_soil_n2on_indirect_volatilisation = 0.0
        vec_soil_n2on_indirect_volatilisation_gasf = 0.0
        vec_soil_n2on_indirect_volatilisation_gasm_on = 0.0
        vec_soil_n2on_indirect_volatilisation_gasm_ppr = 0.0

        for modvar in self.modvar_list_lndu_frac_drywet:
        
            # soil category
            cat_soil, ind_soil = self.get_soil_cat_ind_from_modvar(modvar, )

            # GASF component--synthetic by urea/non-urea
            vec_soil_fert_sn_cur_non_urea = dict_soil_fertilizer_application_by_climate_synthetic[cat_soil].copy()
            vec_soil_fert_sn_cur_urea = vec_soil_fert_sn_cur_non_urea*vec_soil_frac_synthetic_fertilizer_urea
            vec_soil_fert_sn_cur_non_urea -= vec_soil_fert_sn_cur_urea

            vec_soil_component_gasf_cur = (
                vec_soil_fert_sn_cur_non_urea*vec_soil_frac_gasf_non_urea 
                + vec_soil_fert_sn_cur_urea*vec_soil_frac_gasf_urea
            )
            vec_soil_component_gasf_cur *= arr_soil_ef4[:, ind_soil]

            # GASM component--organic
            vec_soil_component_gasm_on_cur = (
                dict_soil_fertilizer_application_by_climate_organic[cat_soil]
                *vec_soil_frac_gasm
                *arr_soil_ef4[:, ind_soil]
            )
            vec_soil_component_gasm_ppr_cur = (
                dict_soil_ppr_n_by_climate[cat_soil]
                *vec_soil_frac_gasm
                *arr_soil_ef4[:, ind_soil]
            )

            # aggregates
            vec_soil_n2on_indirect_volatilisation_gasf += vec_soil_component_gasf_cur
            vec_soil_n2on_indirect_volatilisation_gasm_on += vec_soil_component_gasm_on_cur
            vec_soil_n2on_indirect_volatilisation_gasm_ppr += vec_soil_component_gasm_ppr_cur
            
            vec_soil_n2on_indirect_volatilisation += (
                vec_soil_component_gasf_cur 
                + vec_soil_component_gasm_on_cur 
                + vec_soil_component_gasm_ppr_cur
            )

        # update emissions
        vec_soil_emission_n2o_fertilizer += vec_soil_n2on_indirect_volatilisation_gasf + vec_soil_n2on_indirect_volatilisation_gasm_on
        vec_soil_emission_n2o_ppr += vec_soil_n2on_indirect_volatilisation_gasm_ppr

        out = (
            dict_soil_fertilizer_application_by_climate_synthetic,
            vec_soil_emission_n2o_fertilizer,
            vec_soil_emission_n2o_ppr,
        )

        return out
    


    def get_soil_fertilizer_vectors(self,
        arr_land_use: np.ndarray,
        arr_lndu_frac_fertilized: np.ndarray,
        vec_lsmm_nitrogen_to_fertilizer_dung: np.ndarray,
        vec_lsmm_nitrogen_to_fertilizer_urine: np.ndarray,
        vec_soil_demscalar_fertilizer: np.ndarray,
        vec_soil_frac_synthetic_fertilizer_urea: np.ndarray,
        vec_soil_init_n_fertilizer_synthetic: np.ndarray,
        modvar_fert_mass: 'ModelVariable',
    ) -> Tuple[np.ndarray]:
        """Support function for project_soil()
        """

        ##  GET TOTAL ORGANIC FERTILIZER AND TOTAL FERTILIZER N

        # get total organic fertilizer use N, from LSMM; start with urine
        vec_soil_n_fertilizer_use_organic = (
            vec_lsmm_nitrogen_to_fertilizer_urine
            *self.model_attributes.get_variable_unit_conversion_factor(
                self.modvar_lsmm_n_to_fertilizer_agg_urine,
                modvar_fert_mass,
                "mass",
            )
        )
        # add dung
        vec_soil_n_fertilizer_use_organic += ( 
            vec_lsmm_nitrogen_to_fertilizer_dung
            *self.model_attributes.get_variable_unit_conversion_factor(
                self.modvar_lsmm_n_to_fertilizer_agg_dung,
                modvar_fert_mass,
                "mass",

            )
        )

        # total N fertilizer from synthetic and organic sources
        vec_soil_init_n_fertilizer_total = vec_soil_init_n_fertilizer_synthetic + vec_soil_n_fertilizer_use_organic


        ##  ESTIMATE DEMANDS

        # estimate fertilizer demand
        vec_soil_area_fertilized = np.sum(
            arr_lndu_frac_fertilized*arr_land_use, 
            axis = 1,
        )
        vec_soil_n_fertilizer_use_total = np.concatenate([
            np.ones(1), 
            np.cumprod(vec_soil_area_fertilized[1:]/vec_soil_area_fertilized[0:-1])
        ])

        vec_soil_n_fertilizer_use_total *= vec_soil_demscalar_fertilizer
        vec_soil_n_fertilizer_use_total *= vec_soil_init_n_fertilizer_total[0]
        
        # estimate synthetic fertilizer demand - send extra manure back to pasture/paddock/range treatment flow
        vec_soil_n_fertilizer_use_synthetic = vec_soil_n_fertilizer_use_total - vec_soil_n_fertilizer_use_organic
        vec_soil_n_fertilizer_use_organic_to_pasture = sf.vec_bounds(
            vec_soil_n_fertilizer_use_synthetic, 
            (0, np.inf),
        )
        
        vec_soil_n_fertilizer_use_organic_to_pasture -= vec_soil_n_fertilizer_use_synthetic
        vec_soil_n_fertilizer_use_synthetic = sf.vec_bounds(vec_soil_n_fertilizer_use_synthetic, (0, np.inf))
        
        # 
        vec_soil_n_fertilizer_use_synthetic_urea = vec_soil_n_fertilizer_use_synthetic*vec_soil_frac_synthetic_fertilizer_urea
        vec_soil_n_fertilizer_use_synthetic_nonurea = vec_soil_n_fertilizer_use_synthetic - vec_soil_n_fertilizer_use_synthetic_urea

        
        # set output
        out = (
            vec_soil_area_fertilized,
            vec_soil_init_n_fertilizer_total,
            vec_soil_n_fertilizer_use_organic,
            vec_soil_n_fertilizer_use_organic_to_pasture,
            vec_soil_n_fertilizer_use_synthetic,
            vec_soil_n_fertilizer_use_synthetic_nonurea,
            vec_soil_n_fertilizer_use_synthetic_urea,
        )

        return out
    


    def get_soil_ppr_component(self,
        arr_land_use: np.ndarray,
        arr_soil_ef3: np.ndarray,
        dict_arrs_lndu_frac_drywet: Dict['ModelVariable', np.ndarray],
        vec_lsmm_nitrogen_to_pasture: np.ndarray,
        vec_soil_n_fertilizer_use_organic_to_pasture: np.ndarray,
        modvar_fert_mass: 'ModelVariable',                   
    ) -> Tuple[Dict, np.ndarray]:
        """Get paddock/pasture/range inputs N component N_{PRP}

        N2O DIRECT - PASTURE/RANGE/PADDOCK (PT. 3 of "where" in V4-C11-E11.1)

        Equation
        --------
        N_{PRP}
        """

        # N to pasture in terms of fert_mass variable
        vec_lsmm_nitrogen_to_pasture_ito_fert_mass = (
            vec_lsmm_nitrogen_to_pasture
            *self.model_attributes.get_variable_unit_conversion_factor(
                self.modvar_lsmm_n_to_pastures,
                modvar_fert_mass,
                "mass",
            )
        )

        # loop over dry/wet for EF3, pasture, range, and paddock
        vec_soil_n2on_direct_prp = 0.0
        dict_soil_ppr_n_by_climate = {}

        for modvar in self.modvar_list_lndu_frac_drywet:
            # soil category
            cat_soil, ind_soil = self.get_soil_cat_ind_from_modvar(modvar, )
            vec_soil_frac_pstr_drywet_cur = (
                arr_land_use
                *dict_arrs_lndu_frac_drywet.get(modvar, )
            )
            vec_soil_frac_pstr_drywet_cur = (
                vec_soil_frac_pstr_drywet_cur[:, self.ind_lndu_pstr]
                /arr_land_use[:, self.ind_lndu_pstr]
            )
            
            # add component to EF1 estimate for F_SOM
            vec_soil_prp_cur = (
                vec_lsmm_nitrogen_to_pasture_ito_fert_mass 
                + vec_soil_n_fertilizer_use_organic_to_pasture
            )
            vec_soil_prp_cur *= vec_soil_frac_pstr_drywet_cur

            vec_soil_n2on_direct_prp += vec_soil_prp_cur*arr_soil_ef3[:, ind_soil]
            dict_soil_ppr_n_by_climate.update({cat_soil: vec_soil_prp_cur, })

        # initialize output emissions
        vec_soil_emission_n2o_ppr = vec_soil_n2on_direct_prp

        out = (
            dict_soil_ppr_n_by_climate,
            vec_soil_emission_n2o_ppr,
            vec_lsmm_nitrogen_to_pasture_ito_fert_mass,
        )

        return out
    


    def get_soil_variables_trade(self,
        vec_soil_n_fertilizer_use_synthetic: np.ndarray,
        modvar_in_n_fert_mass: 'ModelVariable',
    ) -> List[pd.DataFrame]:
        """Get Synethetic fertilize trade variables, which are used to calculate
            demands for ammonia production domestically.

        Gets:
            - Total synthetic fertilizer N imports
            - Total production demand for fertilizer N

        Function Arguments
        ------------------
        vec_soil_n_fertilizer_use_synthetic : np.ndarray
            Synethetic fertilizer use in terms of 
        modvar_in_n_fert_mass : ModelVariable
            Modvar giving mass units for vec_soil_n_fertilizer_use_synthetic  
        """

        ##  INITIALIZE VARIABLES

        vec_soil_exports_nsynth = self.arrays_soil.arr_soil_exports_synthetic_fert_n
        vec_soil_frac_nsynth_imported = self.arrays_soil.arr_soil_frac_synthetic_fert_n_imported

        # some model variables
        modvar_out_imports = self.modvar_soil_fert_n_synthetic_imports
        modvar_out_prod = self.modvar_soil_fert_n_synthetic_production_demand


        ##  UNITS CONVERSION

        # total imports
        vec_soil_n_synth_imps = (
            vec_soil_n_fertilizer_use_synthetic
            *self.model_attributes.get_variable_unit_conversion_factor(
                modvar_in_n_fert_mass,
                modvar_out_imports,
                "mass",
            )
            *vec_soil_frac_nsynth_imported
        )

        # get production requirements--use*(1 - import frac)
        vec_soil_n_synth_prod = (
            vec_soil_n_fertilizer_use_synthetic
            *self.model_attributes.get_variable_unit_conversion_factor(
                modvar_in_n_fert_mass,
                modvar_out_prod,
                "mass",
            )
            *(1 - vec_soil_frac_nsynth_imported)
        )
        # add in exports
        vec_soil_n_synth_prod += (
            vec_soil_exports_nsynth
            *self.model_attributes.get_variable_unit_conversion_factor(
                self.modvar_soil_exports_synthetic_fert_n,
                modvar_out_prod,
                "mass",
            )
        )


        ##  BUILD OUTPUT DFS

        df_out = [
            self.model_attributes.array_to_df(
                vec_soil_n_synth_imps,
                modvar_out_imports,
            ),

            self.model_attributes.array_to_df(
                vec_soil_n_synth_prod,
                modvar_out_prod,
            )
        ]

        return df_out
    


    def get_transition_matrix_from_long_df(self,
        df_transition: pd.DataFrame,
        field_i: str,
        field_j: str,
        field_pij: str,
    ) -> np.ndarray:
        """
        Convert a long data frame to a transition matrix
        
        Function Arguments
        ------------------
        - df_transition: data frame storing transition probabilities in long form
        - field_i: field storing source class
        - field_j: field sotring target class
        - field_pij: field storing probabilities
        """
        
        # get attribute table
        attr_lndu = self.attr_lndu
        
        return_df = not isinstance(df_transition, pd.DataFrame)
        return_df |= (
            not set([field_i, field_j, field_pij]).issubset(set(df_transition.columns))
            if not return_df
            else return_df
        )
        
        if return_df:
            return df_transition
        
        
        # filter out invalid rows
        df_transition_out = (
            df_transition[
                df_transition[field_i].isin(attr_lndu.key_values)
                & df_transition[field_j].isin(attr_lndu.key_values)
            ]
            .copy()
            .reset_index(drop = True)
        )
        
        # initialize output matrix and fill in
        n = attr_lndu.n_key_values
        mat_out = np.zeros(n**2)
        
        # indices
        vec_i = np.array(
            df_transition_out[field_i]
            .apply(attr_lndu.get_key_value_index)
        )
        
        vec_j = np.array(
            df_transition_out[field_j]
            .apply(attr_lndu.get_key_value_index)
        )
        
        vec_inds = vec_i*n + vec_j
        vec_probs = df_transition_out[field_pij].to_numpy()
        
        # overwrite values in the matrix and reshape
        np.put(mat_out, vec_inds, vec_probs)
        mat_out = mat_out.reshape((n, n))
        
        return mat_out
    


    def get_units_from_specification(self,
        units_specifier: Union['ModelVariable', str, None],
        units_type: str,
    ) -> Union[str, None]:
        """Based on a units specifier, get the units. Returns None if invalid
            units_type is set.

        Function Arguments
        ------------------
        units_specifier : Union['ModelVariable', str, None]
            Optional specification of units; if a variable, attempts to match
            units from the variable. If a string, attempts to set that as the 
            units, but must be of valid units_type. If None, defaults to 
            configuration values. 
        units_type : str
            "energy", "mass"
        """

        # only types supported in this shortcut
        dict_type_to_config = {
            "energy": "energy_units",
            "mass": "emissions_mass",
        }

        key_config = dict_type_to_config.get(units_type, )
        if key_config is None:
            return None

        # start with energy
        um = self.model_attributes.get_unit(units_type)
        if is_model_variable(units_specifier):
            units_specifier = units_specifier.attribute(f"unit_{units_type}")

        if isinstance(units_specifier, str):
            units_specifier = um.get_unit_key(units_specifier)

        if units_specifier is None:
            units_specifier = self.model_attributes.configuration.get(key_config, )
        
        return units_specifier
    


    def get_vec_ged_biomass(self,
        df_afolu_trajectories: pd.DataFrame,
    ) -> np.ndarray:
        """Retrieve the biomass 
        """

        # get model variables--start with gravimetric energy demand
        modvar_ged = self.model_attributes.get_variable(
            self.model_enercons.modvar_enfu_energy_density_gravimetric,
        )

        arr_enfu_ged = modvar_ged.get_from_dataframe(
            df_afolu_trajectories,
            return_type = "array",
        )

        vec_out = arr_enfu_ged[:, self.ind_enfu_biomass]

        return vec_out
    


    def pil_update_ledgers(self,
        i: int,
        ledger: bcl.BiomassCarbonLedger,
        ledger_mangroves: bcl.BiomassCarbonLedger,
        arr_c_agb: np.ndarray,
        arr_c_bgb: np.ndarray,
        arr_transition_adj: np.ndarray,
        biomass_demands_fuelwood_total: float,
        biomass_demands_hwp_total: float,
        vec_area_start_of_period: np.ndarray,
        vec_c_lndu_agb: np.ndarray,
        vec_c_lndu_ratio_bg_to_ag: np.ndarray,
        vec_lndu_constraints_inf: np.ndarray,
        scalar_int_area_to_bcl_area: float,
        scalar_int_mass_to_bcl_mass: float,
        c_removals_additional: Union[np.ndarray, None] = None,
    ) -> Tuple[np.ndarray]:
        """Update the standard + mangrove ledger and return

            arr_emissions_agb_conv_matrix,
            arr_emissions_bgb_conv_matrix 

            in each case
        """

        ##  UPDATE STANDARD LEDGER

        biomass_demands_fuelwood_adjusted = max(biomass_demands_fuelwood_total - c_removals_additional, 0)

        # get arguments in order
        args_bcl = self.get_bcl_update_args(
            arr_transition_adj,
            biomass_demands_fuelwood_adjusted,      # total fuelwood demand
            biomass_demands_hwp_total,              # total hwp demand
            vec_area_start_of_period,
            vec_lndu_constraints_inf,
            vec_c_lndu_agb,
            vec_c_lndu_ratio_bg_to_ag,
            scalar_int_area_to_bcl_area,
            scalar_int_mass_to_bcl_mass,
        )

        ledger._update(
            i, 
            *args_bcl, 
            biomass_c_removals_adjustment = c_removals_additional, 
        )


        # get biomass loss from conversion
        (
            arr_emissions_agb_conv_matrix,
            arr_emissions_bgb_conv_matrix,
        ) = self.get_bcl_conversion_of_stock(
            i,
            ledger,
            arr_transition_adj,
            arr_c_agb, #arrs_c_agb[i],
            arr_c_bgb, #arrs_c_bgb[i],
            vec_area_start_of_period,                              # area of land at beginning of time period
            vec_c_lndu_agb,
            vec_c_lndu_ratio_bg_to_ag,
            scalar_int_mass_to_bcl_mass,
        )


        ##  UPDATE MANGROVES LEDGER

        # get arguments in order
        args_bcl_mangroves = self.get_bcl_update_args(
            arr_transition_adj,
            biomass_demands_fuelwood_adjusted,
            biomass_demands_hwp_total,
            vec_area_start_of_period,
            vec_lndu_constraints_inf,
            vec_c_lndu_agb,
            vec_c_lndu_ratio_bg_to_ag,
            scalar_int_area_to_bcl_area,
            scalar_int_mass_to_bcl_mass,
            mangroves = True,
        )
        ledger_mangroves._update(i, *args_bcl_mangroves, )

        # get biomass loss from conversion
        (
            arr_emissions_agb_conv_matrix,
            arr_emissions_bgb_conv_matrix,
        ) = self.get_bcl_conversion_of_stock(
            i,
            ledger_mangroves,
            arr_transition_adj,
            arr_emissions_agb_conv_matrix, #arrs_c_agb[i],
            arr_emissions_bgb_conv_matrix, #arrs_c_bgb[i],
            vec_area_start_of_period,                              # area of land at beginning of time period
            vec_c_lndu_agb,
            vec_c_lndu_ratio_bg_to_ag,
            scalar_int_mass_to_bcl_mass,
            mangroves = True,
            multiply_conv_by_area = False,
        )

        out = (
            arr_emissions_agb_conv_matrix,
            arr_emissions_bgb_conv_matrix,
        )

        return out



    def plot_npp_get_window(self,
        x_range: Union[tuple, None] = None,
    ) -> tuple:
        """Get the plot x_range for showing the fit NPP curve

        Arguments
        ---------
        x_range : Union[tuple, None]
            Optional range. If None, defaults to sum over 
            self.npp_integration_windows. If excluding primary, only takes
            first two elements of the window.
        """
        # check if valid
        if isinstance(x_range, tuple):
            ret = sf.isnumber(x_range[0])
            ret &= sf.isnumber(x_range[1])
            ret &= (x_range[0] >= 0) if ret else ret
            ret &= (x_range[0] < x_range[1]) if ret else ret
            
            if ret:
                return x_range

        # otherwise, use default
        window = self.npp_integration_windows.copy()
        if not self.npp_include_primary_forest:
            window = window[0:-1]
        window = (0, sum(window))

        return window



    def plot_npp_fit_curve(self,
        key: tuple,
        dict_fit_parameters: dict,
        figtuple: Union[tuple, None] = None,
        x_range: Union[tuple, None] = None,
        **kwargs,
    ) -> Union['plt.Plot', None]:
        """Plot a fitted NPP curve

        Arguments
        ---------
        key : tuple
            (tp_group, npp_curve) tuple to plot in dict_fit_parameters
        dict_fit_parameters : dict
            Dictionary of fit curve parameters to pull from
        figtuple : tuple
            Optional fig, ax tuple to pass from matplotlib.pyplot
        x_range : optional specification of x_range to plot
        """
        # try the result
        result = dict_fit_parameters.get(key)
        if result is None:
            return None 

        # some init of curve
        tp, curve_name = key
        curve = self.curves_npp.get_curve(curve_name)
        if curve is None:
            return None

        # get the per time-period estimated average 
        estimated_averages = self.curves_npp.estimate_integral(curve_name, *result.x, )
        x_range = self.plot_npp_get_window(x_range, )
        
        t = np.arange(x_range[0], x_range[1], self.curves_npp.dt)
        y = curve(t, *result.x)

        fig, ax = (
            subplots(figsize = (10, 8))
            if not is_valid_figtuple(figtuple, )
            else figtuple
        )
            
        
        out = ax.plot(
            t, 
            y,
            **kwargs,
        )
        
        return out
    


    def project_agrc_lvst_integrated_demands(self, # MODIFY HERE
        df_afolu_trajectories: pd.DataFrame,
        vec_modvar_lndu_initial_area: np.ndarray,
        vec_pop: np.ndarray,
        vec_rates_gdp_per_capita: np.ndarray,
    ) -> tuple:
        """Calculate agricultural and livestock demands, imports, exports, and 
            production. Agriculture and Livestock demands are related through 
            feed demands, requiring integration.

        Function Arguments
        ------------------
        df_afolu_trajectories : pd.DataFrame
            DataFrame containing input variables
        vec_modvar_lndu_initial_area : np.ndarray
            Vector (long by category) of initial areas by land use class
        vec_pop : np.ndarray
            Vector of population
        vec_rates_gdp_per_capita : np.ndarray
            Vector of gdp/capita growth rates

        Notes
        -----

        Let:
            D = Domestic production to satisfy domestic demand
            E = Exports
            F = Fraction of domestic demand met by imports
            I = Imports
            M = Domestic demand
            P = Domestic production

        Then:
            P = D + E, MF = I, M - I = D => M - MF = D =>

            P = M - MF + E : Domestic Production
            M = (P - E)/(1 - F) : Domestic Demand

        """
        
        ##  INITIALIZE SOME VARIABLE SHORTCUTS

        modvar_ilu_area, modvar_ilu_mass = self.get_modvars_for_unit_targets_ilu()
        
        # AGRC arrays required for demand
        arr_agrc_elas_crop_demand = self.arrays_agrc.arr_agrc_elas_crop_demand_income 
        arr_agrc_exports_unadj = self.arrays_agrc.arr_agrc_equivalent_exports 
        arr_agrc_frac_feed = self.arrays_agrc.arr_agrc_frac_animal_feed 
        arr_agrc_frac_imported = self.arrays_agrc.arr_agrc_frac_demand_imported 
        arr_agrc_yf = self.arrays_agrc.arr_agrc_yf 

        # LVST arrays requried to estimate demand 
        arr_lvst_elas_demand = self.arrays_lvst.arr_lvst_elas_demand
        arr_lvst_exports_unadj = self.arrays_lvst.arr_lvst_equivalent_exports
        arr_lvst_frac_imported = self.arrays_lvst.arr_lvst_frac_demand_imported

        # vectors 
        vec_agrc_frac_production_wasted = self.arrays_agrc.arr_agrc_frac_production_lost
        vec_lndu_diet_exchange_scalar = self.arrays_lndu.arr_lndu_vdes 
        vec_lvst_production_init = self.arrays_lvst.arr_lvst_pop_init[0]

        # fraction of population eating red meat (or fraction of average )
        vec_gnrl_frac_eating_red_meat = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories,
            self.model_socioeconomic.modvar_gnrl_frac_eating_red_meat,
            return_type = "array_base",
            var_bounds = (0, 1),
        )


        ##  UNIT CONVERSION

        # do some unit conversion--important not to use *= operater to avoid modifying arrays in obj
        arr_agrc_exports_unadj = arr_agrc_exports_unadj*self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_agrc_equivalent_exports,
            modvar_ilu_mass,
            "mass"
        )
        arr_agrc_yf = arr_agrc_yf*self.model_attributes.get_variable_unit_conversion_factor(
            self.modvar_agrc_yf,
            modvar_ilu_mass,
            "mass",
        )
        arr_agrc_yf = arr_agrc_yf*self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ilu_area,
            self.modvar_agrc_yf,
            "area",
        )


        ###########################
        #    LIVESTOCK DEMANDS    #
        ###########################

        ##  1. CALCULATE DOMESTIC DEMAND
        
        # adjust exports to have cap at production; modify series downward
        vec_lvst_exports_modifier = sf.vec_bounds(vec_lvst_production_init - arr_lvst_exports_unadj[0], (-np.inf, 0))
        arr_lvst_exports_unadj = sf.vec_bounds(arr_lvst_exports_unadj + vec_lvst_exports_modifier, (0, np.inf))
        
        # get the demand
        vec_lvst_domestic_demand_init = sf.vec_bounds(vec_lvst_production_init - arr_lvst_exports_unadj[0], (0, np.inf))
        vec_lvst_domestic_demand_init /= (1 - arr_lvst_frac_imported[0])
        vec_lvst_domestic_demand_init = sf.vec_bounds(
            np.nan_to_num(
                vec_lvst_domestic_demand_init, 
                nan = 0.0, 
                posinf = 0.0,
            ), 
            (0, np.inf),
        )
        
        # project LVST aggregate domestic demand forward
        vec_gnrl_frac_eating_red_meat_scalar = sf.vec_bounds(vec_gnrl_frac_eating_red_meat/vec_gnrl_frac_eating_red_meat[0], (0, 1))
        arr_lvst_domestic_demand_unadj = self.project_per_capita_demand(
            vec_lvst_domestic_demand_init,
            vec_pop,
            vec_rates_gdp_per_capita,
            arr_lvst_elas_demand,
            vec_gnrl_frac_eating_red_meat_scalar,
            int
        )

        # get imports, domestic production for domestic demand (unadj), and domestic production
        arr_lvst_imports_unadj = arr_lvst_domestic_demand_unadj*arr_lvst_frac_imported
        arr_lvst_domestic_production_for_domestic_demand_unadj = arr_lvst_domestic_demand_unadj - arr_lvst_imports_unadj
        arr_lvst_domestic_production_unadj = arr_lvst_domestic_production_for_domestic_demand_unadj + arr_lvst_exports_unadj



        ##  2. get weights for allocating grazing area and feed requirement to animals - based on first year only
      
        # get carrying capacity scalar, adjusted for maximum dry matter production and scaled to ensure first element is 1
        out = (
            arr_lvst_annual_feed_per_capita,
            total_yield_init_lndu_pasture_avg,
            total_yield_init_lndu_pasture_sup,
            vec_lndu_yf_pasture_avg,
            vec_lndu_yf_pasture_sup,
            vec_lvst_production_init,
            vec_lvst_total_feed_required,
        ) = self.get_init_lvst_pasture_and_feed_vars(
            vec_modvar_lndu_initial_area,
        )


        #############################
        #    AGRICULTURE DEMANDS    #
        #############################

        ##   1. get initial cropland areas and yields
        
        # get yield factors and calculate yield
        vec_agrc_frac_cropland_area = self.check_cropland_fractions(df_afolu_trajectories, "initial")[0]
        vec_agrc_cropland_area = vec_modvar_lndu_initial_area[self.ind_lndu_crop]*vec_agrc_frac_cropland_area
        vec_agrc_yield_init = arr_agrc_yf[0]*vec_agrc_cropland_area

        ##  2. get dietary demand scalar for crop demand 
        #      - increases based on reduction in red meat demand 
        #      - depends on how many people eat red meat (vec_gnrl_frac_eating_red_meat)
        vec_agrc_demscale = vec_gnrl_frac_eating_red_meat + vec_lndu_diet_exchange_scalar - vec_gnrl_frac_eating_red_meat*vec_lndu_diet_exchange_scalar
        vec_agrc_demscale = np.nan_to_num(
            vec_agrc_demscale/vec_agrc_demscale[0], 
            nan = 1.0, 
            posinf = 1.0, 
        )
        
        # get categories that need to be scaled
        vec_agrc_scale_demands_for_veg = np.array(
            self.model_attributes.get_ordered_category_attribute(
                self.subsec_name_agrc, 
                "apply_vegetarian_exchange_scalar"
            )
        )
        arr_agrc_demscale = np.outer(vec_agrc_demscale, vec_agrc_scale_demands_for_veg)
        arr_agrc_demscale = arr_agrc_demscale + np.outer(np.ones(len(vec_agrc_demscale)), 1 - vec_agrc_scale_demands_for_veg)


        ##  3. Calculate crop demands split into yield for livestock feed 
        #      - responsive to changes in domestic livestock population and 
        #        yield for consumption and export (nonlvstfeed)
        
        # get production for domestic purposes + production for lvst feed
        vec_agrc_domestic_production_init = sf.vec_bounds(vec_agrc_yield_init - arr_agrc_exports_unadj[0], (0, np.inf))
        
        # get demand for each
        vec_agrc_domestic_demand_init = vec_agrc_domestic_production_init/(1 - arr_agrc_frac_imported[0])
        vec_agrc_domestic_demand_init = sf.vec_bounds(
            np.nan_to_num(
                vec_agrc_domestic_demand_init, 
                nan = 0.0,
                posinf = 0.0,
            ), 
            (0, np.inf)
        )
  
        # split out livestock demands and human consumption 
        vec_agrc_domestic_demand_init_lvstfeed = vec_agrc_domestic_demand_init*arr_agrc_frac_feed[0]
        vec_agrc_init_imports_feed_unadj = vec_agrc_domestic_demand_init_lvstfeed*arr_agrc_frac_imported[0]
        vec_agrc_init_domestic_production_feed = vec_agrc_domestic_demand_init_lvstfeed - vec_agrc_init_imports_feed_unadj

        vec_agrc_domestic_demand_init_nonlvstfeed = vec_agrc_domestic_demand_init - vec_agrc_domestic_demand_init_lvstfeed

        # project domestic demand for crops

        arr_agrc_domestic_demand_nonfeed_unadj = self.project_per_capita_demand(
            vec_agrc_domestic_demand_init_nonlvstfeed,
            vec_pop,
            vec_rates_gdp_per_capita,
            arr_agrc_elas_crop_demand,
            arr_agrc_demscale,
            float,
        )
        arr_agrc_imports_nonfeed_unadj = arr_agrc_domestic_demand_nonfeed_unadj*arr_agrc_frac_imported
        arr_agrc_production_nonfeed_unadj = arr_agrc_domestic_demand_nonfeed_unadj - arr_agrc_imports_nonfeed_unadj + arr_agrc_exports_unadj
 

        ##  3. Apply production wasted scalar to projected supply requirements, then re-calculate demand (reducing domestic production loss will drop future demands)
        
        vec_agrc_frac_production_wasted_scalar = np.nan_to_num(
            (1 - vec_agrc_frac_production_wasted[0])/(1 - vec_agrc_frac_production_wasted), 
            nan = 0.0, 
            posinf = 0.0,
        )

        arr_agrc_production_nonfeed_unadj = (arr_agrc_production_nonfeed_unadj.transpose()*vec_agrc_frac_production_wasted_scalar).transpose()
        arr_agrc_domestic_demand_nonfeed_unadj = arr_agrc_production_nonfeed_unadj + arr_agrc_imports_nonfeed_unadj
    
            
        out = (
            # agrc vars
            arr_agrc_domestic_demand_nonfeed_unadj,
            arr_agrc_exports_unadj,
            arr_agrc_imports_nonfeed_unadj,
            arr_agrc_production_nonfeed_unadj,
            arr_agrc_yf,
            vec_agrc_frac_cropland_area,
            vec_agrc_frac_production_wasted,
            vec_agrc_init_domestic_production_feed,
            vec_agrc_init_imports_feed_unadj,
            # lndu vars
            total_yield_init_lndu_pasture_avg,
            total_yield_init_lndu_pasture_sup,
            vec_lndu_yf_pasture_avg,
            vec_lndu_yf_pasture_sup,
            # lvst vars
            arr_lvst_annual_feed_per_capita,
            arr_lvst_domestic_demand_unadj,
            arr_lvst_exports_unadj,
            arr_lvst_imports_unadj,
            arr_lvst_domestic_production_unadj,
            vec_lvst_production_init,
            vec_lvst_total_feed_required,
        )

        return out



    def project_per_capita_demand(self,
        dem_0: np.ndarray, 
        pop: np.ndarray,
        gdp_per_capita_rates: np.ndarray, 
        elast: np.ndarray,
        dem_pc_scalar_exog: Union[float, None] = None, 
        return_type: type = float, # return type of array
    ) -> np.ndarray:
        """Project per capita demand for agriculture and/or livestock

        Function Arguments
        ------------------
        dem_0 : np.ndarray
            Initial demand (e.g., total yield/livestock produced per acre)
        pop : np.ndarray
            Population (vec_pop)
        gdp_per_capita_rates driver of demand growth : np.ndarray
            GDP/capita (vec_rates_gdp_per_capita)
        elast :  np.ndarray
            Elasticity of demand per capita to growth in gdp/capita (e.g., 
            arr_lvst_elas_demand)
        
        Keyword Arguments
        -----------------
        dem_pc_scalar_exog : Union[float, None]
            Exogenous demand per capita scalar representing other changes in the 
            exogenous per-capita demand (can be used to represent population 
            changes)
        return_type : type
            Return type of array
        """
        
        # get the demand scalar to apply to per-capita demands
        dem_scale_proj_pc = (gdp_per_capita_rates.transpose()*elast[0:-1].transpose()).transpose()
        dem_scale_proj_pc = np.cumprod(1 + dem_scale_proj_pc, axis = 0)
        dem_scale_proj_pc = np.concatenate([np.ones((1,len(dem_scale_proj_pc[0]))), dem_scale_proj_pc])
        
        # estimate demand for livestock (used in CBA) - start with livestock population per capita
        dem_pc_scalar_exog = np.ones(pop.shape) if (dem_pc_scalar_exog is None) else dem_pc_scalar_exog

        if dem_pc_scalar_exog.shape == pop.shape:
            arr_dem_base = np.outer(pop*dem_pc_scalar_exog, dem_0/pop[0])

        elif dem_pc_scalar_exog.shape == dem_scale_proj_pc.shape:
            arr_pc = (dem_0/pop[0])*dem_pc_scalar_exog
            arr_dem_base = (pop*arr_pc.transpose()).transpose()
            
        else:
            raise ValueError(f"Invalid shape of dem_pc_scalar_exog: valid shapes are '{pop.shape}' and '{dem_scale_proj_pc.shape}'.")

        # get the total demand
        arr_dem_base = np.array(dem_scale_proj_pc*arr_dem_base).astype(return_type)

        return arr_dem_base



    def project_integrated_land_use(self,
        df_afolu_trajectories: pd.DataFrame,
        vec_initial_area: np.ndarray,
        arrs_transitions: np.ndarray,
        arr_c_lndu_agb: np.ndarray,
        arrs_c_agb: np.ndarray,
        arrs_c_bgb: np.ndarray,
        arr_agrc_production_nonfeed_unadj: np.ndarray,
        arr_agrc_yield_factors: np.ndarray,
        arr_lndu_constraints_inf: np.ndarray,
        arr_lndu_constraints_sup: np.ndarray,
        arr_lvst_annual_feed_per_capita: np.ndarray,
        arr_lvst_dem: np.ndarray,
        tup_residue_info: Tuple[np.ndarray],
        vec_agrc_frac_cropland_area: np.ndarray,
        vec_lndu_yrf: np.ndarray,
        vec_gnrl_area: np.ndarray,
        force_lurf_for_settlements: Union[bool, None] = None,
        lde_method: str = _DEFAULT_LDE_SOLVER,
        n_tp: Union[int, None] = None,
        prohibit_forest_transitions: Union[bool, None] = None,
        quadprog_solver: Union[str, List[str]] = suo._SOLVERS_DEFAULT_QADJ,
        removals_logistic_window: Union[Tuple[int], None] = None,
        residues_to_entc_only: bool = True,
        vec_rates_gdp: Union[np.ndarray, None] = None,
    ) -> Tuple:
        """Integrated land use model, which performs required land use 
            transition adjustments.

        NOTE: constraints are used to bound areas. However, they are not
            binding in the same way.

            * Minimum area constraints *do not* allow any land use transitions
                out of a state if, without accounting for inflows, the area
                of that state would fall below the minimum. This better reflects 
                the behavior of protected areas, where a fixed minimum area 
                does not change (if we assume the land cover mix within the
                protected area does not change)
            * Maximum area constraints are calculated after accounting for both
                inflows and outflows. 


        Function Arguments
        ------------------
        df_afolu_trajectories : pd.DataFrame
            Needed for accessing variables to estimate HWP/Biomass demands
        vec_initial_area : np.ndarray
            Initial state vector of area
        arrs_transitions : np.ndarray
            Array of transition matrices, ordered by time period
        arr_c_lndu_agb: np.ndarray
            Array storing above ground biomass
        arrs_c_agb: np.ndarray
            Array (T x N x N) storing conversion loss of above-ground biomass
            when converting from from i -> j (unadjusted, from default factors) 
            for each time period
        arrs_c_bgb: np.ndarray
            Array (T x N x N) storing conversion loss of below-ground biomass
            when converting from from i -> j (unadjusted, from default factors) 
            for each time period
        arr_agrc_production_nonfeed_unadj : np.ndarray
            Array of agricultural non-feed demand yield (human consumption)
        arr_agrc_yield_factors : np.ndarray
            Array of agricultural yield factors
        arr_lndu_constraints_inf : np.ndarray
            Minimum bounds on areas of each land use class (columns) for each 
            time period (rows). To set no constraint, use 
            AFOLU.flag_ignore_constraint (-999)
        arr_lndu_constraints_sup : np.ndarray
            Maximum bounds on areas of each land use class (columns) for each 
            time period (rows). To set no constraint, use 
            AFOLU.flag_ignore_constraint (-999)
        arr_lndu_frac_increasing_net_exports_met : np.ndarray
            Fraction--by land use type--of increases to net exports that are 
            met. Adjusts production demands downward if less than 1.
        arr_lndu_frac_increasing_net_exports_met : np.ndarray
            Fraction--by land use type--of increases to net imports that are 
            met. Adjusts production demands upward if less than 1.
        arr_lndu_yield_by_lvst : np.ndarray
            Array of lvst yield by land use category (used to project future 
            livestock supply). Array gives the total yield of crop type i 
            allocated to livestock type j at time 0 
            (attr_agriculture.n_key_values x attr_livestock.n_key_values)
        factor_lndu_init_avg_consumption_pstr : float
            Per unit area of pasture initial consumption by livestock 
            (estimated). Estimated as proxy for production of dry matter.
                * UNITS : pasture yield factor/gnrl area
        arr_lvst_annual_feed_per_capita : np.ndarray
            Annual feed requirement per head of liveosck
                * UNITS : modvar_ilu_mass/head
        arr_lvst_dem : np.ndarray
            Array of livestock production requiremenets (unadjusted)
        arr_lvst_mass_per_animal : np.ndarray
            Array of weight per animal for livestock. Needed to estimate energy
            demands for biomass.
        tup_residue_info : Tuple[np.ndarray]
            Tuple output of self.get_agrc_residue_vars()
        vec_agrc_frac_cropland_area : np.ndarray
            Vector of fractions of agricultural area fractions by classes
        vec_lndu_yrf : np.ndarray
            Vector of land use reallocation factor 
        vec_lvst_scale_cc : np.ndarray
            Vector of livestock carrying capacity scalar to apply
        vec_rates_gdp : np.ndarray
            Vector of GDP growth rates

        Keyword Argumentss
        ------------------
        n_tp : int
            Number of time periods to run. If None, runs AFOLU.n_time_periods
        force_lurf_for_settlements : bool
            Force Settlements to follow the Land Use Reallocation Factor? If 
            False, reallocated for settlements (since they are generally very
            small). 
            * If None, defaults to self.force_lurf_for_settlements
        prohibit_forest_transitions : Union[bool, None]
            Prohibit transitions between forests? If so, disallows:
            - Mangroves to Secondary
            - Mangroves to Primary
            - Primary to Mangroves
            - Primary to Secondary
            - Secondary to Mangroves
            - Secondary to Primary
            These transitions are generally reasonable to avoid. 
            * If None, defaults to self.prohibit_forest_transitions.
        quadprog_solver : Union[str, List[str]]
            Specificaiton of solvers to try using with qpsolvers. Defaults to 
            ["quadprog", "scs"]
        residues_to_entc_only : bool
            Send crop residues for energy ONLY to ENTC? If not True, can be
            used to offset fuelwood demands in other subsecotrs then

        
        Returns
        -------
        Tuple with 29 elements:
        (
            arr_agrc_change_to_net_imports_lost,
            arr_agrc_crop_drymatter_above_ground,   # total drymatter residue in terms of ILU mass
            arr_agrc_crop_drymatter_per_unit,
            arr_agrc_frac_cropland,
            arr_agrc_net_import_increase,
            arr_agrc_yield,
            arr_emissions_conv_ag,
            arr_emissions_conv_bg,
            arr_emissions_conv_agb_matrices,
            arr_emissions_conv_bgb_matrices,
            arr_land_use,
            arr_lvst_change_to_net_imports_lost,
            arr_lvst_net_import_increase,
            arr_lvst_pop_adj,
            arrs_land_conv,
            arrs_transitions_adj,
            arrs_yields_per_livestock,
            vec_lvst_aggregate_animal_mass,
            df_energy_ippu_inputs_adjusted,
            df_out_pop_density,
            ledger,
            ledger_mangroves,
            vec_biomass_demands_hwp_paper,
            vec_biomass_demands_hwp_wood,
            vec_biomass_demands_total,
            vec_lde_crop_imports_cereals,
            vec_lde_crop_imports_non_cereals,
        )
        """
        
        ##  BASE INITIALIZATION

        t0 = time.time()

        # check shapes
        n_tp = n_tp if (n_tp != None) else self.n_time_periods

        self.check_markov_shapes(arrs_transitions, "arrs_transitions", )
        self.check_markov_shapes(arrs_c_agb, "arrs_efs", )
        self.check_markov_shapes(arrs_c_bgb, "arrs_efs", )

        # get attributes
        attr_agrc = self.attr_agrc
        attr_lndu = self.attr_lndu
        attr_lvst = self.attr_lvst

        # set some commonly called attributes and indices in arrays
        inds_frst = [
            attr_lndu.get_key_value_index(x) 
            for x in self.dict_cats_lndu_to_cats_frst.keys()
        ]
        m = attr_lndu.n_key_values

        # get some bools
        force_lurf_for_settlements = (
            self.force_lurf_for_settlements
            if not isinstance(force_lurf_for_settlements, bool)
            else force_lurf_for_settlements
        )

        prohibit_forest_transitions = (
            self.prohibit_forest_transitions
            if not isinstance(prohibit_forest_transitions, bool)
            else prohibit_forest_transitions
        )

        # scalar to convert input area values to biomass carbon ledger values
        modvar_bcl_area, modvar_bcl_mass = self.get_modvars_for_unit_targets_bcl() 
        modvar_ilu_area, modvar_ilu_mass = self.get_modvars_for_unit_targets_ilu()

        scalar_int_area_to_bcl_area = self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ilu_area,
            modvar_bcl_area,
            "area",
        )

        scalar_int_mass_to_bcl_mass = self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ilu_mass,
            modvar_bcl_mass,
            "mass",
        )

        # get target area for settlements
        (
            df_out_pop_density,
            vec_lndu_target_area_settlements,
        ) = self.get_lndu_area_target_settlements(
            df_afolu_trajectories, 
            vec_initial_area,
        )
        

        # get some information used to estimate residues, which have to be included in-line 
        (
            arr_agrc_regression_b,      # intercept (mass/area)
            arr_agrc_regression_m,      # slope (dimensionless)
            dict_agrc_residue_pathways, # where residues go
            scalar_agrc_mass_b_to_bcl,  # convert agrc mass to bcl
            scalar_agrc_regression_b,   # into ILU units (mass/area)
        ) = tup_residue_info

        


        ##  INITIALIZE OUTPUT ARRAYS AND VARIABLES

        # AGRC VARS
        arr_agrc_area = np.zeros((n_tp, attr_agrc.n_key_values))
        arr_agrc_change_to_net_imports_lost = np.zeros((n_tp, attr_agrc.n_key_values))
        arr_agrc_crop_drymatter_above_ground = np.zeros((n_tp, attr_agrc.n_key_values))
        arr_agrc_crop_drymatter_per_unit = np.zeros((n_tp, attr_agrc.n_key_values))
        arr_agrc_frac_cropland = np.array([vec_agrc_frac_cropland_area for k in range(n_tp)])
        arr_agrc_net_import_increase = np.zeros((n_tp, attr_agrc.n_key_values))
        arr_agrc_residues_avail_for_energy = np.zeros((n_tp, attr_agrc.n_key_values))
        arr_agrc_rfu_energy = np.zeros((n_tp, attr_agrc.n_key_values))
        arr_agrc_rfu_feed = np.zeros((n_tp, attr_agrc.n_key_values))
        arr_agrc_residues_non_feed = np.zeros((n_tp, attr_agrc.n_key_values))

        # initialize area
        arr_agrc_area[0] = vec_initial_area[self.ind_lndu_crop]*arr_agrc_frac_cropland[0]

        # get yield
        arr_agrc_yield = np.array([
            (vec_initial_area[self.ind_lndu_crop]*vec_agrc_frac_cropland_area*arr_agrc_yield_factors[0]) 
            for k in range(n_tp)
        ])

        # lde tracking vectors
        vec_lde_crop_imports_cereals = np.zeros(n_tp, )
        vec_lde_crop_imports_non_cereals  = np.zeros(n_tp, )

        # residue final use vectors
        vec_agrc_rfu_energy_avail = np.zeros(n_tp, )
        vec_agrc_rfu_energy_avail_in_terms_bcl_mass = np.zeros(n_tp, )#attr_agrc.n_key_values)
        vec_agrc_rfu_passed_to_energy_bcl_fwe_terms = np.zeros(n_tp, )

        #  LNDU VARS
        arr_emissions_conv_ag = np.zeros((n_tp, attr_lndu.n_key_values))
        arr_emissions_conv_bg = np.zeros((n_tp, attr_lndu.n_key_values))
        arr_emissions_conv_agb_matrices = np.zeros(arrs_transitions.shape)
        arr_emissions_conv_bgb_matrices = np.zeros(arrs_transitions.shape)
        arr_land_use = np.array([vec_initial_area for k in range(n_tp)])

        arrs_land_conv = np.zeros((n_tp, attr_lndu.n_key_values, attr_lndu.n_key_values))
        arrs_transitions_adj = np.zeros(arrs_transitions.shape)


        # LVST VARS
        arr_lvst_dem_adj = arr_lvst_dem.copy().astype(int)
        arr_lvst_pop_adj = arr_lvst_dem.copy().astype(int)
        arr_lvst_net_import_increase = np.zeros((n_tp, attr_lvst.n_key_values))
        arr_lvst_change_to_net_imports_lost = np.zeros((n_tp, attr_lvst.n_key_values))

        arrs_yields_per_livestock = np.array([arr_lvst_annual_feed_per_capita for k in range(n_tp)])

        vec_lvst_aggregate_animal_mass = np.zeros(n_tp, )
        vec_lvst_carrying_capacity_scalar = self.get_ilu_lvst_vec_ccs()
        vec_lvst_dem_gr_iterator = np.ones(len(arr_lvst_dem[0]))

        
        # initialize the ledgers and associated fuel demands for biomass
        (
            ledger,
            _,
            _,
            vec_biomass_demands_fuel_entc,
            vec_biomass_demands_hwp_paper,
            vec_biomass_demands_hwp_wood,
            vec_biomass_demands_total,
        ) = self.get_bcl(
            df_afolu_trajectories, 
            removals_logistic_window = removals_logistic_window,
            vec_rates_gdp = vec_rates_gdp, 
        )

        # ledger assignment is TEMP
        vec_biomass_demands_hwp_total = vec_biomass_demands_hwp_paper + vec_biomass_demands_hwp_wood
        vec_biomass_demands_fuelwood_total = vec_biomass_demands_total - vec_biomass_demands_hwp_total
        self.ledger = ledger

        (
            ledger_mangroves,
            _,
            _,
            _,
            _,
            _,
            _,
        ) = self.get_bcl(
            df_afolu_trajectories, 
            mangroves = True, 
            removals_logistic_window = removals_logistic_window,
            vec_rates_gdp = vec_rates_gdp, 
        )
        

        ######################################### 
        #    INITIALIZE SOME INPUT VARIABLES    #
        #########################################

        arr_agrc_bagasse_factor = self.arrays_agrc.arr_agrc_bagasse_yield_factor
        arr_agrc_frac_feed = self.arrays_agrc.arr_agrc_frac_animal_feed
        arr_c_lndu_ratio_bg_to_ag = self.arrays_lndu.arr_lndu_biomass_stock_ratio_bg_to_ag
        arr_dm_frac_crops = self.arrays_agrc.arr_agrc_frac_dry_matter_in_crop
        vec_enfu_ged_biomass = self.get_vec_ged_biomass(df_afolu_trajectories, )

        # land use
        arr_lndu_frac_increasing_net_exports_met = self.arrays_lndu.arr_lndu_frac_increasing_net_exports_met
        arr_lndu_frac_increasing_net_imports_met = self.arrays_lndu.arr_lndu_frac_increasing_net_imports_met
        vec_lndu_yf_pasture_avg = np.clip(
            self.arrays_lndu.arr_lndu_yf_pasture_avg,
            0,
            self.arrays_lndu.arr_lndu_yf_pasture_sup,
        )

        # livestock
        arr_lvst_mass_per_animal = (
            self.arrays_lvst.arr_lvst_animal_mass
            * self.model_attributes.get_variable_unit_conversion_factor(
                self.modvar_lvst_animal_mass,
                modvar_ilu_mass,
                "mass",
            )
        )

        # total animal mass
        vec_lvst_aggregate_animal_mass[0] = np.dot(
            arr_lvst_dem[0], 
            arr_lvst_mass_per_animal[0]
        )


        """
        Rough note on the transition adjustment process:

        a. Start with land use prevalance at time ind_first_nz 
            i. estimated as prevalence at 
                x_{ind_first_nz - 1}Q_{ind_first_nz - 1}
        b. Using land use carrying capacity and pasture fraction & crop demands,
             get requirements for livestock and use to adjust pasture and
             cropland requirement (see scalar_lndu_pstr and scalar_lndu_crop,
             respectively)
            i. Use `AFOLU.get_lndu_scalar_max_out_states` to get true 
                positional scalars. This accounts for states that might 
                "max out" (as determined by 
                AFOLU.mask_lndu_max_out_states), or reach 1 or 0 
                probability during the scaling process.
        c. Then, with the scalars obtained, adjust the matrix using 
            AFOLU.adjust_transition_matrix
        """
        

        ##  ITERATE OVER EACH TIME PERIOD
        #
        # 1. Calculate initial states
        # 2. Adjust based on land use reallocation factor and land class protections
        # 3. Update balances for demand (imp/exp)
        # 4. Update carbon ledger in forests

        # initialize running matrix of land use and iteration index i
        x = vec_initial_area
        i = 0


        # initialize some factors for LDE
        #   factor_lvst_dietary_mass_balance_adjustment:
        #       adjustment to population mass to ensure that mass balance can be 
        #       met in first time step
        #   factor_lvst_graze_rate:
        #       use rate of pastures; this is inferred from assumptions around 
        #       feed. carrying capacity can increase this
        #   vec_agrc_frac_imports_for_lvst:
        #       estimated fraction of imports that are used for feed


        (
            sol_init,
            factor_lvst_dietary_mass_balance_adjustment,
            factor_lvst_graze_rate,
            vec_agrc_frac_imports_for_lvst,
        ) = self.get_lde_lndu_initial_adjustment_factors(
            i,
            vec_lndu_yf_pasture_avg[i],     # average pasture yield in time 0
            0.0,                            # lurf in basleline must be 0
            arr_agrc_area[i],               # initialized above
            arr_agrc_regression_b[i],
            arr_agrc_regression_m[i],
            arr_agrc_yield_factors[i],
            x,
            arr_lvst_annual_feed_per_capita[i],
            arr_lvst_dem[i],
            method = lde_method,
        )

        
        # initialize imports
        self._update_lde_tracking_vectors(
            i,
            sol_init,
            vec_lde_crop_imports_cereals,
            vec_lde_crop_imports_non_cereals,
        )
        self.sol_init = sol_init


        global dict_sol_final
        global dict_sol_prelim
        global dict_supplies
        dict_sol_prelim = {}
        dict_sol_final = {}
        dict_supplies = {}

        while i < n_tp - 1:

            # check transition matrix index
            i_tr = i if (i < len(arrs_transitions)) else len(arrs_transitions) - 1
            if i_tr != i:
                self._log(
                    f"No transition matrix found for time period {self.time_periods[i]}; using the matrix from period {len(arrs_transitions) - 1}.",
                    type_log = "warning"
                )


            ##  GET PROJECTED (UNADJUSTED) LAND USE PREVALENCE

            x_proj_unadj = np.dot(x, arrs_transitions[i_tr])

            # crop values
            area_crop_cur = x[self.ind_lndu_crop]
            area_crop_proj = x_proj_unadj[self.ind_lndu_crop]
            vec_agrc_cropland_area_cur = area_crop_cur*arr_agrc_frac_cropland[i]
            vec_agrc_cropland_area_proj = area_crop_proj*arr_agrc_frac_cropland[i + 1]

            if i > 0:
                arr_agrc_area[i] = vec_agrc_cropland_area_cur

            # land use reallocation factor
            lurf = vec_lndu_yrf[i + 1]


            ####################################################
            #    (1) GET LAND USE DEMANDS FOR LVST AND AGRC    #
            ####################################################

            # scale the graze rate by carrying capacity scalar and set the adjusted yield factor for pastures
            factor_lvst_graze_rate_adj = max(
                min(
                    factor_lvst_graze_rate*vec_lvst_carrying_capacity_scalar[i],
                    1,
                ),
                0
            )
            yf_lndu_pasture_avg_adj = vec_lndu_yf_pasture_avg[i + 1]*factor_lvst_graze_rate_adj


            # demands for livestock
            (
                _,
                sol_preliminary,
                _, 
                _,
                _,
                vec_lde_carrying_capacity,
                vec_lde_lvst_pop_target,
                vec_lde_supply_carrying_capacity,
                vec_lde_supply, 
            ) = self.get_lde_lvst_land_demands(
                i + 1,
                yf_lndu_pasture_avg_adj,
                lurf,
                vec_agrc_cropland_area_proj,
                arr_agrc_regression_b[i + 1],
                arr_agrc_regression_m[i + 1],
                arr_agrc_yield_factors[i + 1],
                x_proj_unadj,
                arr_lvst_annual_feed_per_capita[i + 1],
                arr_lvst_dem[i + 1],
                method = lde_method,
                lvst_dietary_mass_factor = factor_lvst_dietary_mass_balance_adjustment,     
                vec_agrc_frac_imports_for_lvst = vec_agrc_frac_imports_for_lvst,
            )
            dict_sol_prelim.update({i: sol_preliminary})


            ##  GET TARGET AREAS FOR LAND USE CLASSES
            #       - croplands
            #       - pastures/managed grazelands
            #       - settlements

            # get target areas for pastures and crops for lvst
            area_target_pstr, vec_agrc_area_target_for_lvst = self.estimate_lde_lvst_new_lndu_demands(
                sol_preliminary,
                lurf,
                yf_lndu_pasture_avg_adj, 
                vec_agrc_cropland_area_proj,
                arr_agrc_frac_feed[i + 1],
                vec_lde_supply,
                vec_lde_supply_carrying_capacity,
            )
            vec_dem = arr_lvst_dem[i + 1].astype(int)


            ##  AGRICULTURE - calculate demand increase in crops, which is a 
            #                 function of gdp/capita (exogenous) and livestock 
            #                 demand (used for feed)

            (
                vec_agrc_area_target_nonfeed,
                _, 
                _,
                _,
            ) = self.get_ilu_agrc_area_target_nonfeed(
                i,
                lurf,
                arr_agrc_yield_factors,
                arr_lndu_frac_increasing_net_exports_met,
                arr_lndu_frac_increasing_net_imports_met,
                arr_agrc_production_nonfeed_unadj,
                vec_agrc_cropland_area_proj,
            )

            # get total crop area required
            vec_agrc_cropareas_target = vec_agrc_area_target_nonfeed + vec_agrc_area_target_for_lvst
            area_target_crop = vec_agrc_cropareas_target.sum()


            # get settlement areas
            area_stlm_unadj = x[self.ind_lndu_stlm]
            area_target_stlm = vec_lndu_target_area_settlements[i]
            area_target_stlm = (
                area_target_stlm
                if not force_lurf_for_settlements
                else area_target_stlm*lurf + area_stlm_unadj*(1 - lurf)
            )


            ##  DO TRANSITION ADJUSTMENT (CALL OPTIMIZATION)

            # the reallocation may not have succeeded due to constraints on area
            dict_area_targets_exog = {
                self.ind_lndu_crop: area_target_crop,
                self.ind_lndu_pstr: area_target_pstr,
                self.ind_lndu_stlm: area_target_stlm,
            }


            # though math *ideally* works if lurf==0, why go through the 
            #   computational hassle if not needed? 
            #   Additionally, numerical issues can lead to some differences in
            #   solutions if transitions are small or demands are small
            arr_transition_adj = (
                self.qadj_adjust_transitions(
                    arrs_transitions[i_tr],
                    x,
                    dict_area_targets_exog,
                    arr_lndu_constraints_inf[i + 1],
                    arr_lndu_constraints_sup[i + 1],
                    area = vec_gnrl_area[i],
                    prohibit_forest_transitions = prohibit_forest_transitions,
                    x_proj_unadj = x_proj_unadj,
                    solver = quadprog_solver,
                )
                if lurf > 0 
                else arrs_transitions[i_tr]
            )
            
            x_next  = np.matmul(x, arr_transition_adj)


            #########################################################################################                                                                             ###
            #    (2) AFTER RUNNING OPT, WE HAVE TO ADJUST AREAS AND FINAL BALANCES, YIELDS, ETC.    #
            #########################################################################################

            # get vector of available crops
            vec_agrc_cropfracs_final = vec_agrc_cropareas_target/vec_agrc_cropareas_target.sum()
            vec_agrc_cropland_area_final = x_next[self.ind_lndu_crop]*vec_agrc_cropfracs_final

            ##  LVST LDE 
            #   - run LDE again with target pop as demand
            #   - use "for_carrying_capacity" and cap the carrying capacity 
            #       scalar at 1
            #   - this will get as close as possible to the target pop and 
            #       obtain it if the land use reallocation successfully met 
            #       target areas. If not (e.g., due to constraints), target pop
            #       may be low
            (
                _,
                sol_final,
                _, 
                _,
                _,
                vec_lvst_pop_final,
                _,
                vec_lde_supply_carrying_capacity,
                vec_lde_supply, 
            ) = self.get_lde_lvst_land_demands(
                i + 1,
                yf_lndu_pasture_avg_adj,
                lurf,                                   # unused in carrying capacity context
                vec_agrc_cropland_area_final,           # use solved crop areas
                arr_agrc_regression_b[i + 1],       
                arr_agrc_regression_m[i + 1],
                arr_agrc_yield_factors[i + 1],
                x_next,                                 # use solved land use areas
                arr_lvst_annual_feed_per_capita[i + 1],
                vec_lde_lvst_pop_target,                # use target LVST population
                for_carrying_capacity = True,
                lvst_dietary_mass_factor = factor_lvst_dietary_mass_balance_adjustment,     
                method = lde_method,
                sup_carrying_capacity_scalar = 1.0,
                vec_agrc_frac_imports_for_lvst = vec_agrc_frac_imports_for_lvst,
            )
            
            
            ##  CALCULATE NET SURPLUSES

            (
                vec_lvst_net_import_increase,
                vec_lvst_unmet_demand_lost,
            ) = self.get_ilu_unmet_demand_vars(
                arr_lndu_frac_increasing_net_imports_met[i + 1, self.ind_lndu_pstr],
                arr_lndu_frac_increasing_net_exports_met[i + 1, self.ind_lndu_pstr],
                arr_lvst_dem[i + 1],
                vec_lvst_pop_final,
            )

            # update output arrays
            arr_lvst_pop_adj[i + 1] = np.round(vec_lvst_pop_final).astype(int)
            vec_lvst_aggregate_animal_mass[i + 1] = np.dot(arr_lvst_mass_per_animal[i + 1], arr_lvst_pop_adj[i + 1])


            ##  AGRC 

            vec_agrc_yield_dem = vec_agrc_cropareas_target*arr_agrc_yield_factors[i + 1]
            vec_agrc_yield_prod = vec_agrc_cropland_area_final*arr_agrc_yield_factors[i + 1]

            (
                vec_agrc_net_imports_increase,
                vec_agrc_unmet_demand_yields_lost,
            ) = self.get_ilu_unmet_demand_vars(
                arr_lndu_frac_increasing_net_imports_met[i + 1, self.ind_lndu_crop],
                arr_lndu_frac_increasing_net_exports_met[i + 1, self.ind_lndu_crop],
                vec_agrc_yield_dem,
                vec_agrc_yield_prod,
            )


            # update AGRC and LVST arrays
            if i + 1 < n_tp:

                self._update_lde_tracking_vectors(
                    i + 1,
                    sol_final,
                    vec_lde_crop_imports_cereals,
                    vec_lde_crop_imports_non_cereals,
                )

                # update agriculture arrays
                rng_agrc = list(range((i + 1)*attr_agrc.n_key_values, (i + 2)*attr_agrc.n_key_values))
                np.put(arr_agrc_change_to_net_imports_lost, rng_agrc, vec_agrc_unmet_demand_yields_lost)
                np.put(arr_agrc_frac_cropland, rng_agrc, vec_agrc_cropfracs_final)
                np.put(arr_agrc_net_import_increase, rng_agrc, np.round(vec_agrc_net_imports_increase), 2)
                np.put(arr_agrc_yield, rng_agrc, vec_agrc_yield_prod)

                # update livestock arrays
                arr_lvst_change_to_net_imports_lost[i + 1] = vec_lvst_unmet_demand_lost
                arr_lvst_net_import_increase[i + 1] = np.round(vec_lvst_net_import_increase).astype(int)


            ######################################################################
            #    (3) ESTIMATE BIOMASS REMOVAL DEMANDS AND UPDATE LEDGER FOR i    #
            ######################################################################

            # modifies three arrays in place to get biomass available
            self._update_ilu_residues_available_for_biomass(
                i,
                df_afolu_trajectories,
                sol_init,
                sol_final,
                arr_agrc_residues_avail_for_energy,             # modified in place (ILU units)
                arr_agrc_rfu_feed,                              # modified in place
                arr_agrc_residues_non_feed,                     # modified in place
                arr_agrc_bagasse_factor,
                arr_dm_frac_crops,
                arr_agrc_regression_b,
                arr_agrc_regression_m,
                arr_agrc_yield_factors,
                vec_agrc_cropland_area_cur,
                vec_agrc_cropland_area_final,
                vec_agrc_rfu_energy_avail,                      # modified in place
                vec_agrc_rfu_energy_avail_in_terms_bcl_mass,    # modified in place
                vec_enfu_ged_biomass,
            )

            """
            # get area and yield in terms of units needed to use regression for biomass
            vec_agrc_crop_area_m = vec_agrc_cropareas_adj*scalar_agrc_area_to_m
            vec_agrc_yield_units_m = vec_agrc_yield_adj*scalar_agrc_yield_to_m
            vec_agrc_crop_drymatter_per_unit = np.nan_to_num(
                vec_agrc_yield_units_m/vec_agrc_crop_area_m, 
                nan = 0.0, 
                posinf = 0.0, 
            )


            # calculate drymatter per unit and assign to arrays
            vec_agrc_crop_drymatter_per_unit = arr_agrc_regression_m[i]*vec_agrc_crop_drymatter_per_unit + arr_agrc_regression_b[i]
            vec_agrc_crop_drymatter_above_ground = vec_agrc_crop_drymatter_per_unit*vec_agrc_crop_area_m
            arr_agrc_crop_drymatter_above_ground[i] = vec_agrc_crop_drymatter_above_ground
            arr_agrc_crop_drymatter_per_unit[i] = vec_agrc_crop_drymatter_per_unit
            """

            ##  UPDATE REMOVAL DEMANDS

            # this will *reduce* fuelwood removal demands in ENTC based on crop 
            #   residue availability and *increase* removals based on AGRC and
            #   LVST demands 

            adjustment_bcl, mass_residuals_to_energy_fwe = self.get_bcl_removal_adjustment(
                i,
                df_afolu_trajectories,
                ledger,
                arr_agrc_residues_avail_for_energy,
                arr_agrc_rfu_energy,
                arr_agrc_yield,
                vec_agrc_rfu_energy_avail_in_terms_bcl_mass,
                vec_biomass_demands_fuel_entc,
                vec_lvst_aggregate_animal_mass,
                residues_to_entc_only = residues_to_entc_only,
            )
            vec_agrc_rfu_passed_to_energy_bcl_fwe_terms[i] = mass_residuals_to_energy_fwe


            ##  CALCULATE FINAL LAND CONVERSION AND EMISSIONS 

            (
                arr_emissions_agb_conv_matrix,
                arr_emissions_bgb_conv_matrix,
            ) = self.pil_update_ledgers(
                i,
                ledger,
                ledger_mangroves,
                arrs_c_agb[i],
                arrs_c_bgb[i],
                arr_transition_adj,
                vec_biomass_demands_fuelwood_total[i],
                vec_biomass_demands_hwp_total[i],
                x,
                arr_c_lndu_agb[i],
                arr_c_lndu_ratio_bg_to_ag[i],
                arr_lndu_constraints_inf[i],
                scalar_int_area_to_bcl_area,
                scalar_int_mass_to_bcl_mass,
                c_removals_additional = adjustment_bcl,     # vec_additional_biomass_removals[-1], 
            )

            arr_land_conv = (arr_transition_adj.transpose()*x.transpose()).transpose()
            vec_emissions_conv_ag = arr_emissions_agb_conv_matrix.sum(axis = 1)
            vec_emissions_conv_bg = arr_emissions_bgb_conv_matrix.sum(axis = 1)


            ##  UPDATE ARRAYS
        
            # non-ag arrays
            rng_put = np.arange((i)*attr_lndu.n_key_values, (i + 1)*attr_lndu.n_key_values)
            np.put(arr_land_use, rng_put, x)
            np.put(arr_emissions_conv_ag, rng_put, vec_emissions_conv_ag)
            np.put(arr_emissions_conv_bg, rng_put, vec_emissions_conv_bg)

            arr_emissions_conv_agb_matrices[i] = arr_emissions_agb_conv_matrix
            arr_emissions_conv_bgb_matrices[i] = arr_emissions_bgb_conv_matrix
            arrs_land_conv[i] = arr_land_conv
            arrs_transitions_adj[i] = arr_transition_adj


            ####################################################################################
            #    (4) FINALLY, UPDATE THE LAND USE PREVALENCE AND MOVE TO THE NEXT ITERATION    #
            ####################################################################################

            x = np.matmul(x, arr_transition_adj)
            i += 1


        
        ##  MUST UPDATE THE LEDGER IN THE FINAL TIME PERIOD

        adjustment_bcl, mass_residuals_to_energy_fwe = self.get_bcl_removal_adjustment(
            i,
            df_afolu_trajectories,
            ledger,
            arr_agrc_residues_avail_for_energy,
            arr_agrc_rfu_energy,
            arr_agrc_yield,
            vec_agrc_rfu_energy_avail_in_terms_bcl_mass,
            vec_biomass_demands_fuel_entc,
            vec_lvst_aggregate_animal_mass,
            residues_to_entc_only = residues_to_entc_only,
        )
        vec_agrc_rfu_passed_to_energy_bcl_fwe_terms[i] = mass_residuals_to_energy_fwe
        
        (
            arr_emissions_agb_conv_matrix,
            arr_emissions_bgb_conv_matrix,
        ) = self.pil_update_ledgers(
            i,
            ledger,
            ledger_mangroves,
            arrs_c_agb[i],
            arrs_c_bgb[i],
            arr_transition_adj,  
            vec_biomass_demands_fuelwood_total[i],
            vec_biomass_demands_hwp_total[i],
            x,
            arr_c_lndu_agb[i],
            arr_c_lndu_ratio_bg_to_ag[i],
            arr_lndu_constraints_inf[i],
            scalar_int_area_to_bcl_area,
            scalar_int_mass_to_bcl_mass,
            c_removals_additional = adjustment_bcl, 
        )

        # get final matrices and update
        arr_land_conv = (arr_transition_adj.transpose()*x.transpose()).transpose()
        vec_emissions_conv_ag = arr_emissions_agb_conv_matrix.sum(axis = 1)
        vec_emissions_conv_bg = arr_emissions_bgb_conv_matrix.sum(axis = 1)

        # add to tables
        rng_put = np.arange((i)*attr_lndu.n_key_values, (i + 1)*attr_lndu.n_key_values)
        np.put(arr_land_use, rng_put, x)
        np.put(arr_emissions_conv_ag, rng_put, vec_emissions_conv_ag)
        np.put(arr_emissions_conv_bg, rng_put, vec_emissions_conv_bg)

        # update matrix lists
        arr_emissions_conv_agb_matrices[i] = arr_emissions_agb_conv_matrix
        arr_emissions_conv_bgb_matrices[i] = arr_emissions_bgb_conv_matrix
        arrs_land_conv[i] = arr_land_conv
        arrs_transitions_adj[i] = arr_transition_adj  # trans_adj

        # udpdate output vectors tracking residue mass pathways
        self._update_ilu_residue_vectors(  
            arr_agrc_residues_non_feed,
            arr_agrc_rfu_energy,
            arr_agrc_rfu_feed,
        )


        ##  HAVE TO ADJUST ENERGY DEMANDS IN RESPONSE
        #
        #   get_bcl_adjusted_energy_and_ippu_inputs() returns new energy inputs
        #   - fractional shares of INEN, SCOE, and TRNS are adjusted
        #       based on ratio of demand_met/demand
        #   - Biomass is converted to a TechnologyActivityLimit (upper and 
        #       lower), similarly to Waste and Biogas 

        # get energy and IPPU inputs (as well some ENTC outs) that are adjusted
        df_energy_ippu_inputs_adjusted = self.get_bcl_adjusted_energy_and_ippu_inputs(
            df_afolu_trajectories,
            ledger,
            arr_agrc_rfu_energy, # total energy from residues in terms of ILU mass
            vec_agrc_rfu_energy_avail_in_terms_bcl_mass,
            vec_biomass_demands_fuel_entc,
            vec_enfu_ged_biomass,
        )
        

        ##  RETURNS

        out = (
            arr_agrc_change_to_net_imports_lost,
            arr_agrc_crop_drymatter_above_ground,
            arr_agrc_crop_drymatter_per_unit,
            arr_agrc_frac_cropland,
            arr_agrc_net_import_increase,
            arr_agrc_yield,
            arr_emissions_conv_ag,
            arr_emissions_conv_bg,
            arr_emissions_conv_agb_matrices,
            arr_emissions_conv_bgb_matrices,
            arr_land_use,
            arr_lvst_change_to_net_imports_lost,
            arr_lvst_net_import_increase,
            arr_lvst_pop_adj,
            arrs_land_conv,
            arrs_transitions_adj,
            arrs_yields_per_livestock,
            vec_lvst_aggregate_animal_mass,
            df_energy_ippu_inputs_adjusted,
            df_out_pop_density,
            ledger,
            ledger_mangroves,
            vec_agrc_rfu_passed_to_energy_bcl_fwe_terms,
            vec_biomass_demands_hwp_paper,
            vec_biomass_demands_hwp_wood,
            vec_biomass_demands_total,
            vec_lde_crop_imports_cereals,
            vec_lde_crop_imports_non_cereals,
        )
        
        return out



    def project_land_use(self,
        vec_initial_area: np.ndarray,
        arrs_transitions: np.ndarray,
        arrs_efs: np.ndarray,
        n_tp: Union[int, None] = None,
    ) -> Tuple:

        """Basic version of project_land_use_integrated() that only projects
            land use dynamics (performing Markov Chain forward linear algebra 
            arithmetic)

        Function Arguments
        ------------------
        """

        t0 = time.time()

        np.seterr(divide = "ignore", invalid = "ignore")

        # check shapes
        n_tp = n_tp if (n_tp != None) else self.n_time_periods
        self.check_markov_shapes(arrs_transitions, "arrs_transitions")
        self.check_markov_shapes(arrs_efs, "arrs_efs")

        # get land use info
        attr_lndu = self.attr_lndu

        # intilize the land use and conversion emissions array
        shp_init = (n_tp, attr_lndu.n_key_values)
        arr_land_use = np.zeros(shp_init)
        arr_emissions_conv = np.zeros(shp_init)
        arrs_land_conv = np.zeros((n_tp, attr_lndu.n_key_values, attr_lndu.n_key_values))

        # initialize running matrix of land use and iteration index i
        x = vec_initial_area
        i = 0

        while i < n_tp:
            # check emission factor index
            i_ef = i if (i < len(arrs_efs)) else len(arrs_efs) - 1
            (
                self._log(
                    f"No emission factor matrix found for time period {self.time_periods[i]}; using the matrix from period {len(arrs_efs) - 1}.",
                    type_log = "info"
                )
                if i_ef != i
                else None
            )

            # check transition matrix index
            i_tr = i if (i < len(arrs_transitions)) else len(arrs_transitions) - 1
            (
                self._log(
                    f"No transition matrix found for time period {self.time_periods[i]}; using the matrix from period {len(arrs_efs) - 1}.",
                    type_log = "info"
                )
                if i_tr != i
                else None
            )

            # calculate land use, conversions, and emissions
            vec_emissions_conv = sum((arrs_transitions[i_tr] * arrs_efs[i_ef]).transpose()*x.transpose())
            arr_land_conv = (arrs_transitions[i_tr].transpose()*x.transpose()).transpose()
            
            # update matrices
            rng_put = np.arange(i*attr_lndu.n_key_values, (i + 1)*attr_lndu.n_key_values)
            np.put(arr_land_use, rng_put, x)
            np.put(arr_emissions_conv, rng_put, vec_emissions_conv)
            np.put(arrs_land_conv, np.arange(i*attr_lndu.n_key_values**2, (i + 1)*attr_lndu.n_key_values**2), arr_land_conv)
            
            # update land use vector
            x = np.matmul(x, arrs_transitions[i_tr])

            i += 1

        t1 = time.time()
        t_elapse = round(t1 - t0, 2)
        self._log(f"Land use projection complete in {t_elapse} seconds.", type_log = "info")

        return arr_emissions_conv, arr_land_use, arrs_land_conv
    

    
    def project_soil(self,
        df_afolu_trajectories: pd.DataFrame,
        df_land_use_ilu: pd.DataFrame,
        n_projection_time_periods: int,
        arr_agrc_frac_cropland_area: np.ndarray,
        arr_agrc_yield: np.ndarray,                         # in terms of modvar_ilu_mass
        arr_land_use: np.ndarray,                           # in terms of modvar_ilu_area
        arrs_lndu_land_conv: np.ndarray,                    # in terms of modvar_ilu_area
        dict_arrs_agrc_frac_drywet: Dict['ModelVariable', np.ndarray],
        dict_arrs_agrc_frac_temptrop: Dict['ModelVariable', np.ndarray],
        dict_arrs_frst_frac_temptrop: Dict['ModelVariable', np.ndarray],
        dict_arrs_lndu_frac_drywet: Dict['ModelVariable', np.ndarray],
        dict_arrs_lndu_frac_temptrop: Dict['ModelVariable', np.ndarray],
        vec_lsmm_nitrogen_to_fertilizer_dung: np.ndarray,   # in terms of modvar_lvst_animal_mass
        vec_lsmm_nitrogen_to_fertilizer_urine: np.ndarray,  # in terms of modvar_lvst_animal_mass
        vec_lsmm_nitrogen_to_pasture: np.ndarray,           # in terms of modvar_lvst_animal_mass
    ) -> List[pd.DataFrame]:
        """Get emissions in the Soil Management sector. Includes

            * Fertilizer
            * Drained Organic Soils
            * Mineralization

        Function Arguments
        ------------------
        df_afolu_trajectories : pd.DataFrame
            DataFrame storing input variables
        arr_agrc_crop_area : np.ndarray
            Array of crop areas
            * UNITS:    modvar_ilu_area
        arr_agrc_yield : np.ndarray
            Array of agricultural yields
            * UNITS:    modvar_ilu_mass
        arr_land_use : np.ndarray
            Array of land use
            * UNITS:    modvar_ilu_area
        arrs_lndu_land_conv : np.ndarray
            Arrays of land use conversion
            * UNITS:    modvar_ilu_area
        dict_arrs_agrc_frac_drywet : Dict[str, np.ndarray]
            Dictionary mapping fractions dry/wet (ModelVariables) to arrays of
            fractions by crop type
        dict_arrs_agrc_frac_drywet : Dict[str, np.ndarray]
            Dictionary mapping fractions dry/wet (ModelVariables) to arrays of
            fractions by land use type
        vec_lsmm_nitrogen_to_fertilizer_dung : np.ndarray
            Mass of dung N from different manure management pathways to 
            fertilizer
            * UNITS:    self.modvar_lvst_animal_mass
        vec_lsmm_nitrogen_to_fertilizer_dung : np.ndarray
            Mass of urine N from different manure management pathways to 
            fertilizer
            * UNITS:    self.modvar_lvst_animal_mass
        vec_lsmm_nitrogen_to_pasture : np.ndarray
            Mass of total N to pastures from manure management
            * UNITS:    self.modvar_lvst_animal_mass
        """

        ##  INITIALIZATION

        # initial df_out
        df_out = []

        # model variables
        modvar_ilu_area, modvar_ilu_mass = self.get_modvars_for_unit_targets_ilu()
        modvar_fert_mass = self.modvar_lsmm_n_to_fertilizer_agg_dung

        # categories and indices
        ind_rice = self.attr_agrc.get_key_value_index(self.cat_agrc_rice, )

        # scalars
        scalar_ilu_area_to_config_area = self.model_attributes.get_scalar(
            modvar_ilu_area,
            "area",
        )


        ################################################
        #    GET MODEL VARIABLES FROM ARRAY CLASSES    #
        ################################################

        ##  AGRICULTURE VARIABLES
            
        # get n available in above ground residues (as a fraction of mass)
        arr_agrc_frac_n_content_ag_residues = self.arrays_agrc.arr_agrc_n_content_of_above_ground_residues
        arr_agrc_frac_n_content_bg_residues = self.arrays_agrc.arr_agrc_n_content_of_below_ground_residues


        ##  LAND USE VARIABLES

        # get carbon stocks and ratio of c to n - convert to self.modvar_lsmm_n_to_fertilizer_agg_dung units for N2O/EF1
        arr_lndu_factor_soil_carbon = self.arrays_lndu.arr_lndu_factor_soil_carbon

        # get land that's fertilized and use to project fertilizer demand - add in fraction of grassland that is pasture
        arr_lndu_frac_fertilized = self.arrays_lndu.arr_lndu_frac_fertilized
        arr_lndu_frac_mineral_soils = self.arrays_lndu.arr_lndu_frac_mineral_soils


        ##  SOIL VARIABLES

        # matrices
        arr_soil_ef1_organic = self.arrays_soil.arr_soil_ef1_n_managed_soils_org_fert
        arr_soil_ef1_synthetic = self.arrays_soil.arr_soil_ef1_n_managed_soils_syn_fert
        arr_soil_ef2 = (
            self.arrays_soil.arr_soil_ef2_n_organic_soils
            *self.model_attributes.get_variable_unit_conversion_factor(
                self.modvar_soil_ef2_n_organic_soils,
                modvar_fert_mass,
                "mass",
            )
            /self.model_attributes.get_variable_unit_conversion_factor(
                self.modvar_soil_ef2_n_organic_soils,
                modvar_ilu_area,
                "area",
            )
        )

        arr_soil_ef3 = self.arrays_soil.arr_soil_ef3_n_prp
        arr_soil_organic_c_stocks = (
            self.arrays_soil.arr_soil_organic_c_stocks
            *self.model_attributes.get_variable_unit_conversion_factor(
                self.modvar_soil_organic_c_stocks,
                modvar_fert_mass,
                "mass",
            )
            /self.model_attributes.get_variable_unit_conversion_factor(
                self.modvar_soil_organic_c_stocks,
                modvar_ilu_area,
                "area",
            )
        )

        # vectors
        vec_soil_demscalar_fertilizer = self.arrays_soil.arr_soil_demscalar_fertilizer
        vec_soil_ef1_rice = self.arrays_soil.arr_soil_ef1_n_managed_soils_rice
        vec_soil_frac_synthetic_fertilizer_urea = self.arrays_soil.arr_soil_frac_synthetic_fertilizer_urea
       
        vec_soil_init_n_fertilizer_synthetic = (
            self.arrays_soil.arr_soil_fertuse_init_synthetic
            * self.model_attributes.get_variable_unit_conversion_factor(
                self.modvar_soil_fertuse_init_synthetic,
                modvar_fert_mass,
                "mass",
            )
        )
        vec_soil_ratio_c_to_n_soil_organic_matter = self.arrays_soil.arr_soil_ratio_c_to_n_soil_organic_matter
 

        ##############################
        #    DERIVATIVE VARIABLES    #
        ##############################
        (
            vec_soil_area_fertilized,
            vec_soil_init_n_fertilizer_total,
            vec_soil_n_fertilizer_use_organic,
            vec_soil_n_fertilizer_use_organic_to_pasture,   
            vec_soil_n_fertilizer_use_synthetic,
            vec_soil_n_fertilizer_use_synthetic_nonurea,
            vec_soil_n_fertilizer_use_synthetic_urea,
        ) = self.get_soil_fertilizer_vectors(
            arr_land_use,
            arr_lndu_frac_fertilized,
            vec_lsmm_nitrogen_to_fertilizer_dung,
            vec_lsmm_nitrogen_to_fertilizer_urine,
            vec_soil_demscalar_fertilizer,
            vec_soil_frac_synthetic_fertilizer_urea,
            vec_soil_init_n_fertilizer_synthetic,
            modvar_fert_mass,
        )
        
        # get cropland area
        arr_agrc_crop_area = self.get_agrc_cropland_area(
            arr_land_use,
            arr_agrc_frac_cropland_area,
        )

        # area of forest lands by forest cat
        arr_area_frst = self.get_frst_area_from_df(df_land_use_ilu, )

        # get estimated fraction organic by land use type
        arr_lndu_frac_organic_soils = sf.vec_bounds(1 - arr_lndu_frac_mineral_soils, (0.0, 1.0))
        vec_soil_area_crop_pasture = (
            arr_land_use[:, [self.ind_lndu_crop, self.ind_lndu_pstr]]
            .sum(axis = 1)
        )


        ###################################################################
        ###                                                             ###
        ###    N2O DIRECT - INPUT EMISSIONS (PT. 1 OF EQUATION 11.1)    ###
        ###                                                             ###
        ###################################################################

        ##  F_ON AND F_SN - SYNTHETIC FERTILIZERS AND ORGANIC AMENDMENTS

        (
            dict_soil_fertilizer_application_by_climate_organic,
            dict_soil_fertilizer_application_by_climate_synthetic,
            vec_soil_n2odirectn_fon,
            vec_soil_n2odirectn_fsn,
            vec_soil_n2odirectn_fon_rice,
            vec_soil_n2odirectn_fsn_rice,
        ) = self.get_soil_ef1_components_fon_fsn(
            arr_agrc_crop_area,
            arr_land_use,
            arr_lndu_frac_fertilized,
            arr_soil_ef1_organic,
            arr_soil_ef1_synthetic,
            dict_arrs_agrc_frac_drywet,
            dict_arrs_lndu_frac_drywet,
            ind_rice,
            vec_soil_area_fertilized,
            vec_soil_ef1_rice,
            vec_soil_n_fertilizer_use_organic,
            vec_soil_n_fertilizer_use_synthetic,
        )


        ##  F_CR - CROP RESIDUES

        (
            vec_agrc_total_n_residue_dry,
            vec_agrc_total_n_residue_rice,
            vec_agrc_total_n_residue_wet,
            vec_soil_n2odirectn_fcr,
            vec_soil_n2odirectn_fcr_rice,
        ) = self.get_soil_ef1_components_fcr(
            arr_agrc_frac_n_content_ag_residues,
            arr_agrc_frac_n_content_bg_residues,
            arr_agrc_yield,
            arr_soil_ef1_organic,
            dict_arrs_agrc_frac_drywet,
            ind_rice,
            vec_soil_ef1_rice,
            modvar_fert_mass,
            modvar_ilu_mass,
        )


        ##  F_SOM (mineral soils)
        
        (
            arr_lndu_area_improved,
            vec_soil_delta_soc_mineral,
            vec_soil_emission_co2_soil_carbon_mineral,
            vec_soil_n2odirectn_fsom,
        ) = self.get_soil_ef1_components_fsom_fso(
            arr_agrc_crop_area,
            arr_land_use,
            arr_lndu_factor_soil_carbon,
            arr_lndu_frac_mineral_soils,
            arrs_lndu_land_conv,
            arr_soil_ef1_organic,
            arr_soil_organic_c_stocks,
            dict_arrs_agrc_frac_drywet,
            dict_arrs_frst_frac_temptrop,
            dict_arrs_lndu_frac_drywet,
            vec_soil_ratio_c_to_n_soil_organic_matter,
            vec_soil_area_crop_pasture,
            modvar_fert_mass,
        )

 
        ##  FINAL EF1 COMPONENTS

        # different tablulations (totals will run across EF1, EF2, EF3, EF4, and EF5)
        vec_soil_emission_n2o_crop_residue = vec_soil_n2odirectn_fcr + vec_soil_n2odirectn_fcr_rice
        vec_soil_emission_n2o_fertilizer = (
            vec_soil_n2odirectn_fon 
            + vec_soil_n2odirectn_fon_rice 
            + vec_soil_n2odirectn_fsn 
            + vec_soil_n2odirectn_fsn_rice
        )
        vec_soil_emission_n2o_mineral_soils = vec_soil_n2odirectn_fsom



        ########################################################################
        #    DRAINED ORGANIC SOILS                                             #
        #    - CO2 EMISSIONS IN CROPLANDS AND MANAGED GRASSLANDS               #
        #    - N2O DIRECT - ORGANIC SOIL EMISSIONS (PT. 2 OF EQUATION 11.1)    #
        ########################################################################
        (
            arr_lndu_emission_co2_drained_organic_soils,
            vec_soil_emission_n2o_organic_soils,
        ) = self.get_soil_dos_components(
            df_afolu_trajectories,
            n_projection_time_periods,
            arr_agrc_frac_cropland_area,
            arr_area_frst,
            arr_land_use,
            arr_lndu_frac_organic_soils,
            arrs_lndu_land_conv,
            arr_soil_ef2,
            dict_arrs_agrc_frac_temptrop,
            dict_arrs_frst_frac_temptrop,
            dict_arrs_lndu_frac_temptrop,
        )
 

        ####################################################################
        #    N2O DIRECT - PASTURE/RANGE/PADDOCK (PT. 3 OF EQUATION 11.1)   #
        ####################################################################
    
        (
            dict_soil_ppr_n_by_climate,
            vec_soil_emission_n2o_ppr,                  # passed also to get_soil_emissions_volatilisation for modification
            vec_lsmm_nitrogen_to_pasture_ito_fert_mass,
        ) = self.get_soil_ppr_component(
            arr_land_use,
            arr_soil_ef3,
            dict_arrs_lndu_frac_drywet,
            vec_lsmm_nitrogen_to_pasture,
            vec_soil_n_fertilizer_use_organic_to_pasture,
            modvar_fert_mass,
        )
        
        ###########################################################
        #    N2O INDIRECT - VOLATISED EMISSIONS (EQUATION 11.9)   #
        ###########################################################
        (
            dict_soil_fertilizer_application_by_climate_synthetic,
            vec_soil_emission_n2o_fertilizer,
            vec_soil_emission_n2o_ppr,
        ) = self.get_soil_emissions_n_volatilisation(
            dict_soil_fertilizer_application_by_climate_organic,
            dict_soil_fertilizer_application_by_climate_synthetic,
            dict_soil_ppr_n_by_climate,
            vec_soil_emission_n2o_fertilizer,
            vec_soil_emission_n2o_ppr,
            vec_soil_frac_synthetic_fertilizer_urea,
        )
            
    

        ###########################################################
        #    N2O INDIRECT - LEACHING EMISSIONS (EQUATION 11.10)   #
        ###########################################################
        (
            vec_soil_emission_n2o_crop_residue,
            vec_soil_emission_n2o_fertilizer,
            vec_soil_emission_n2o_mineral_soils,
            vec_soil_emission_n2o_ppr,
            vec_soil_n_fertilizer_use_organic,
            vec_soil_n_fertilizer_use_synthetic,
            vec_soil_n_fertilizer_use_total,
        ) = self.get_soil_emissions_n_leaching(
            vec_agrc_total_n_residue_dry,
            vec_agrc_total_n_residue_rice,
            vec_agrc_total_n_residue_wet,
            vec_lsmm_nitrogen_to_pasture_ito_fert_mass,
            vec_soil_delta_soc_mineral,
            vec_soil_emission_n2o_crop_residue,
            vec_soil_emission_n2o_fertilizer,
            vec_soil_emission_n2o_mineral_soils,
            vec_soil_emission_n2o_ppr,
            vec_soil_n_fertilizer_use_organic,
            vec_soil_n_fertilizer_use_organic_to_pasture,
            vec_soil_n_fertilizer_use_synthetic,
            vec_soil_ratio_c_to_n_soil_organic_matter,
            modvar_fert_mass,
        )
    

        #####################################################
        #    SUMMARIZE N2O EMISSIONS AS DIRECT + INDIRECT   #
        #####################################################

        scalar_n2on_to_emission_out = (
            self.factor_n2on_to_n2o
            *self.model_attributes.get_scalar(
                modvar_fert_mass, 
                "mass",
            )
            *self.model_attributes.get_gwp("n2o")
        )
        
        # build emissions outputs
        df_out = [
            self.model_attributes.array_to_df(
                vec_soil_emission_n2o_crop_residue*scalar_n2on_to_emission_out, 
                self.modvar_agrc_emissions_n2o_crop_residues,
            ),
            self.model_attributes.array_to_df(
                arr_lndu_area_improved*scalar_ilu_area_to_config_area,
                self.modvar_lndu_area_improved,
                reduce_from_all_cats_to_specified_cats = True,
            ),
            self.model_attributes.array_to_df(
                arr_lndu_emission_co2_drained_organic_soils, 
                self.modvar_lndu_emissions_co2_drained_organic_soils,
                reduce_from_all_cats_to_specified_cats = True,
            ),
            self.model_attributes.array_to_df(
                vec_soil_emission_co2_soil_carbon_mineral, 
                self.modvar_soil_emissions_co2_soil_carbon_mineral,
            ),
            self.model_attributes.array_to_df(
                vec_soil_emission_n2o_fertilizer*scalar_n2on_to_emission_out, 
                self.modvar_soil_emissions_n2o_fertilizer,
            ),
            self.model_attributes.array_to_df(
                vec_soil_emission_n2o_mineral_soils*scalar_n2on_to_emission_out, 
                self.modvar_soil_emissions_n2o_mineral_soils,
            ),
            self.model_attributes.array_to_df(
                vec_soil_emission_n2o_organic_soils*scalar_n2on_to_emission_out, 
                self.modvar_soil_emissions_n2o_organic_soils,
            ),
            self.model_attributes.array_to_df(
                vec_soil_emission_n2o_ppr*scalar_n2on_to_emission_out, 
                self.modvar_soil_emissions_n2o_ppr,
            ),
            self.model_attributes.array_to_df(
                vec_soil_n_fertilizer_use_organic, 
                self.modvar_soil_fertuse_final_organic,
            ),
            self.model_attributes.array_to_df(
                vec_soil_n_fertilizer_use_synthetic, 
                self.modvar_soil_fertuse_final_synthetic,
            ),
            self.model_attributes.array_to_df(
                vec_soil_n_fertilizer_use_total, 
                self.modvar_soil_fertuse_final_total,
            )
        ]



        ###########################################################
        #    ADD IN:                                              #
        #       - CO2 EMISSIONS FROM LIMING + UREA APPLICATION    #
        #       - FERTILIZER TRADE AND PRODUCTION VARS            #
        ###########################################################

        df_out += self.get_soil_emissions_liming_and_urea(
            vec_soil_area_fertilized,
            vec_soil_n_fertilizer_use_synthetic_urea,
            modvar_fert_mass,
        )

        df_out += self.get_soil_variables_trade(
            vec_soil_n_fertilizer_use_synthetic,
            self.modvar_soil_fertuse_final_synthetic,
        )
        
        return df_out



    def qadj_adjust_transitions(self,
        Q: np.ndarray,
        x_0: np.ndarray,
        dict_area_targets_exog: dict, 
        vec_infimum_in: np.ndarray,
        vec_supremum_in: np.ndarray,
        area: Union[np.ndarray, None] = None,
        prohibit_forest_transitions: bool = True,
        x_proj_unadj: Union[np.ndarray, None] = None,
        **kwargs,
    ) -> Dict:
        """Run the transition adjustment solver from self.q_adjuster.

        Function Arguments
        ------------------
        Q : np.ndarray
            Unadjusted transition matrix
        x_0 : np.ndarray
            Initial prevalence
        dict_area_targets_exog : dict
            Dictionary mapping indices to fixed values from reallocation
        vec_infima_in : np.ndarray
            Vector specifying class infima; use flag_ignore to set no infimum 
            for a class
        vec_suprema_in : np.ndarray
            Vector specifying class suprema; use flag_ignore to set no supremum 
            for a class
                
        Keyword Arguments
        -----------------
        area : Union[np.ndarray, None]
            Optional specification of area for normalization
        prohibit_forest_transitions : bool
            Prohibit transitions between forests? If so, disallows:
            - Mangroves to Secondary
            - Mangroves to Primary
            - Primary to Mangroves
            - Primary to Secondary
            - Secondary to Mangroves
            - Secondary to Primary
            These transitions are generally reasonable to avoid.

        x_proj_unadj : Union[np.ndarray, None]
            Unadjusted projected land use derived from exogenously specified 
            (unadjusted) transition matrix

        """

        # retrieve inputs that are normalized
        (
            Q,
            x0,
            xT,
            vec_infimum,
            vec_supremum,
            costs_x,
        ) = self.qadj_get_inputs(
            Q,
            x_0,
            dict_area_targets_exog,
            vec_infimum_in,
            vec_supremum_in,
            area = area,
            x_proj_unadj = x_proj_unadj,
        )


        prohibited_transitions = self.qadj_get_prohibited_transitions(prohibit_forest_transitions, )

        # run the optimization
        out = self.q_adjuster.solve(
            Q,
            x0,
            xT,
            vec_infimum,
            vec_supremum,
            self.flag_ignore_constraint,
            costs_x = costs_x, # definitely don't want to forget the prevalence costs   np.zeros(x0.shape),#
            prohibited_transitions = prohibited_transitions,
            #thresh_to_zero = 0.0001
            **kwargs,
        )
        self.q_adjusted_out = out
        return out



    def qadj_get_inputs(self,
        Q: np.ndarray,
        x_0: np.ndarray,
        dict_area_targets_exog: dict, 
        vec_infimum_in: np.ndarray,
        vec_supremum_in: np.ndarray, 
        area: Union[np.ndarray, None] = None, 
        x_proj_unadj: Union[np.ndarray, None] = None,
    ) -> Tuple:
        """Format inputs to the QAdjuster for land use. Renormalizes vectors and 
            builds costs for prevalence in objective function.

        Function Arguments
        ------------------
        Q : np.ndarray
            Unadjusted transition matrix
        x_0 : np.ndarray
            Initial prevalence
        dict_area_targets_exog : dict
            Dictionary mapping indices to fixed values from reallocation
        vec_infima_in : np.ndarray
            Vector specifying class infima; use flag_ignore to set no infimum 
            for a class
        vec_suprema_in : np.ndarray
            Vector specifying class suprema; use flag_ignore to set no supremum 
            for a class
                
        Keyword Arguments
        -----------------
        area : Union[np.ndarray, None]
            Optional specification of area for normalization
        x_proj_unadj : Union[np.ndarray, None]
            Unadjusted projected land use derived from exogenously specified 
            (unadjusted) transition matrix

        """
        # initialize the land area
        area = x_0.sum() if not sf.isnumber(area) else area
        x_proj_unadj = (
            x_proj_unadj
            if isinstance(x_proj_unadj, np.ndarray)
            else np.dot(x_0, Q)
        )

        # get x target
        x_target = self.qadj_get_x_target(
            dict_area_targets_exog,
            x_proj_unadj,
        )

        # get the infimum, supremum, and initial/target prevalence vectors
        vec_infimum = self.qadj_normalize_vector_for_adjustment(vec_infimum_in, area, )
        vec_supremum = self.qadj_normalize_vector_for_adjustment(vec_supremum_in, area, )
        x0 = self.qadj_normalize_vector_for_adjustment(x_0, area, )
        xT = self.qadj_normalize_vector_for_adjustment(x_target, area, )

        # get costs for prevalence targets--ignore those that don't need to hit a target
        costs_x = dict(
            (i, 0) for i, v in enumerate(xT) if (v == self.flag_ignore_constraint)
        )

        out = (
            Q,
            x0,
            xT,
            vec_infimum,
            vec_supremum,
            costs_x,
        )

        return out



    def qadj_get_prohibited_transitions(self,
        prohibit_forest_transitions: bool,
    ) -> Union[List[Tuple], None]:
        """Get the specification of prohibited transitions to pass to QAdjuster.
            If prohibit_forest_transitions, will prevent transitions between
            all forest types.
        """
        
        if not prohibit_forest_transitions:
            return None
        
        inds_lndu_frst = self.get_lndu_indices_fstp_fsts(include_mangroves = True, )
        prohibited_transitions = list(itertools.permutations(inds_lndu_frst, 2))

        return prohibited_transitions



    def qadj_get_x_target(self,
        dict_area_targets_exog: dict,
        x_proj_unadj: np.ndarray,
        attr_lndu: Union[AttributeTable, None] = None,
    ) -> np.ndarray:
        """
        Get vector of target land use prevalence areas.

        Function Arguments
        ------------------
        - dict_area_targets_exog: dictionary mapping indices to fixed values
        - x_proj_unadj: unadjusted projected land use derived from 
            exogenously specified (unadjusted) transition matrix

        Keyword Arguments
        -----------------
        - attr_lndu: Land use attribute table
        """
        
        # get the attribute table and initialize values
        attr_lndu = (
            self.attr_lndu
            if attr_lndu is None
            else attr_lndu
        )

        # initialize the target using flags and any stable categories
        x_target = self.flag_ignore_constraint*np.ones(attr_lndu.n_key_values, )
        for cat in self.cats_lndu_stable_under_reallocation:
            ind = attr_lndu.get_key_value_index(cat)
            x_target[ind] = x_proj_unadj[ind]
        
        if not isinstance(dict_area_targets_exog, dict):
            return x_target

        # try overwriting entries with dictionary specification
        for k, v in dict_area_targets_exog.items():
            try:
                x_target[k] = v
            except: 
                continue
                
        return x_target



    def qadj_normalize_vector_for_adjustment(self,
        vec: np.ndarray,
        area: float,
    ) -> Union[np.ndarray, None]:
        """
        Normalize an input prevalence vector for use in the optimization. Divides
            non-flag entries by the total area. Returns None if any input is 
            invalid. 
        """
        # check inputs
        return_none = not isinstance(vec, np.ndarray)
        return_none |= not sf.isnumber(area)
        if return_none:
            return None

        # 
        vec_out = vec.copy()
        vec_out[vec_out != self.flag_ignore_constraint] /= area

        return vec_out
    


    def reassign_pops_from_proj_to_carry(self,
        arr_lu_derived: np.ndarray,
        arr_dem_based: np.ndarray,
    ) -> np.ndarray:
        """Before assigning net imports, there are many non-grazing animals to 
            consider (note that these animals are generally not 
            emission-intensive animals).
        
        Due to 0 graze area, their estimated population is infinite, or stored 
            as a negative.

        We assign their population as the demand-estimated population.

        Function Arguments
        ------------------
        - arr_lu_derived: array of animal populations based on land use
        - arr_dem_based: array of animal populations based on demand
        """
        if arr_lu_derived.shape != arr_dem_based.shape:
            raise ValueError(f"Error in reassign_pops_from_proj_to_carry: array dimensions do not match: arr_lu_derived = {arr_lu_derived.shape}, arr_dem_based = {arr_dem_based.shape}.")

        cols = np.where(arr_lu_derived[ 0] < 0)[0]
        n_row, n_col = arr_lu_derived.shape

        for w in cols:
            rng = np.arange(w*n_row, (w + 1)*n_row)
            np.put(arr_lu_derived.transpose(), rng, arr_dem_based[:, w])

        return arr_lu_derived
    


    def run_lde(self,
        i: int,
        factor_lndu_yf_pasture_avg: float,
        vec_agrc_area: np.ndarray,
        vec_agrc_regression_b: np.ndarray,
        vec_agrc_regression_m: np.ndarray,
        vec_agrc_yield_factors: np.ndarray,
        vec_lndu_area: np.ndarray,
        vec_lvst_annual_feed_per_capita: np.ndarray,
        vec_lvst_pop_target: np.ndarray,
        allow_new: bool = True,
        for_carrying_capacity: bool = False, 
        iter_step: int = 100,
        mass_balance_adjustment: float = 1.0,
        method: str = _DEFAULT_LDE_SOLVER,
        sup_carrying_capacity_scalar: float = np.inf,
        vec_agrc_frac_imports_for_lvst: Union[np.ndarray, None] = None,
        verbose: bool = False,
    ) -> Tuple['sco.OptimizeResult', float, np.ndarray]:
        """Run the LivetockDietaryEstimator. Returns a tuple of the form:

            (
                solution,
                mass_adjustment_factor,
                vec_lde_supply,
            )

        Keyword Arguments
        -----------------
        allow_new : bool 
            If False, will scale to fit within constraints of available 
            feed. Otherwise, will find new sources 
        for_carrying_capacity : bool
            Set to True to build the constraint for the carrying capacity 
            problem, which scales a population up or down to meet land use 
            availability.
        iter_step : int
            Step size (1/iter_step) for reducing mass of livestock demands,
            which is interpreted as a change to average animal mass. Only
            takes effect if allow_new is False. 
        sup_carrying_capacity_scalar : float
            Maximum value of the carrying capacity scalar. Can be used to ensure
            carrying capacities don't exceed demand.
        """
        # cannot allow new if running for carrying capacity
        allow_new &= not for_carrying_capacity

        # shortcuts
        arr_agrc_bagasse_factor = self.arrays_agrc.arr_agrc_bagasse_yield_factor
        arr_agrc_frac_feed = self.arrays_agrc.arr_agrc_frac_animal_feed
        arr_dm_frac_crops = self.arrays_agrc.arr_agrc_frac_dry_matter_in_crop
        vec_agrc_frac_residue_for_feed = self.get_lde_fraction_residues_for_feed(i, )
       

        ##  INITIALIZE INPUTS 
        
        vec_costs = self.get_lde_costs()

        # get residue generation factors (per yield)
        vec_agrc_genfactor_residues, vec_lde_genfactor_residues = self.get_lde_vector_residue_genfactors(
            vec_agrc_area,
            arr_agrc_bagasse_factor[i],
            arr_dm_frac_crops[i],
            vec_agrc_frac_residue_for_feed, # WAS arr_agrc_frac_feed[i],
            vec_agrc_regression_b,          # arr_agrc_regression_b[i]
            vec_agrc_regression_m,          # arr_agrc_regression_m[i]
            vec_agrc_yield_factors,         # arr_agrc_yield_factors[i],
        )
        
        
        vec_lvst_feed_demands = self.get_lde_vector_demand(
            vec_lvst_annual_feed_per_capita,     # arr_lvst_annual_feed_per_capita[i],
            vec_lvst_pop_target,                 # arr_lvst_pop_adj[i]
            mass_balance_adjustment = mass_balance_adjustment,
        )
        
        # get the imports; adjust with a fraction available for LVST if provided
        _, vec_lde_imports = self.get_lde_crop_import_fracs(
            i, 
            vec_agrc_area*vec_agrc_yield_factors, 
        )

        if isinstance(vec_agrc_frac_imports_for_lvst, np.ndarray):
            vec_lde_imports = vec_lde_imports*vec_agrc_frac_imports_for_lvst

        # get supply
        vec_lde_supply = self.get_lde_vector_supply(
            factor_lndu_yf_pasture_avg,   #
            vec_agrc_area,                # vec_agrc_cropland_area_proj,
            vec_agrc_genfactor_residues,  #
            arr_agrc_frac_feed[i],        #
            vec_lde_imports,              #
            vec_agrc_yield_factors,       # arr_agrc_yield_factors[i],
            vec_lndu_area,
        )

        args_bounds = self.get_lde_dietary_bounds(i = i, )


        ##  RUN MODEL UNDER ASSUMPTION

        sol = None
        j = 0
        
        while sol is None:

            factor = (1 - j/iter_step)
            attempt = self.lde.solve(
                vec_costs,
                vec_lvst_feed_demands*factor,
                *args_bounds,
                vec_lde_genfactor_residues,
                vec_lde_supply,
                allow_new = allow_new,
                for_carrying_capacity = for_carrying_capacity,
                method = method,
                options = {"disp": verbose, },
                stop_on_error = True,
                sup_carrying_capacity_scalar = sup_carrying_capacity_scalar,
            )

            #if j == 50:
            #    self.vec_lvst_feed_demands = vec_lvst_feed_demands
            #    self.vec_lde_supply = vec_lde_supply
            #    self.args_bounds = args_bounds
            #    raise RuntimeError("stopping")
            j += 1
            sol = attempt.x
            
            if j > iter_step:
                raise IterationLimitError(f"Unable to solve; iteration limit of {iter_step} reached.")


        j -= 1
        
        # return solution and scaling factor
        out = (
            attempt,
            factor,
            vec_lde_supply,
        )

        return out
    


    def scale_bcl_mass_per_area_array(self,
        arr_to_scale: np.ndarray,
        modvar_base: Union['ModelVariable', str],
        modvar_to_correct_to_area: Union['ModelVariable', str, None],
        modvar_to_correct_to_mass: Union['ModelVariable', str, None],
    ) -> np.ndarray:
        """For an array that is mass per area, scale to match optional units 
            from mass and area variables. Shortcut to prevent repetetive uses. 
            If modvar_base isn't specified correctly, returns the original 
            array.
        """
        
        arr_out = arr_to_scale.copy()

        # model variable calls
        modvar_base = self.model_attributes.get_variable(modvar_base, )
        modvar_to_correct_to_area = self.model_attributes.get_variable(modvar_to_correct_to_area, )
        modvar_to_correct_to_mass = self.model_attributes.get_variable(modvar_to_correct_to_mass, )

        if modvar_base is None:
            return arr_out

        # correct the area
        if mv.is_model_variable(modvar_to_correct_to_area, ):
            arr_out *= self.model_attributes.get_variable_unit_conversion_factor(
                modvar_to_correct_to_area,
                modvar_base,
                "area"
            )

        # correct mass?
        if mv.is_model_variable(modvar_to_correct_to_mass, ):
            arr_out *= self.model_attributes.get_variable_unit_conversion_factor(
                modvar_base,
                modvar_to_correct_to_mass,
                "mass"
            )


        return arr_out



    def _update_lde_tracking_vectors(self,
        i: int,
        sol: 'sco.OptimizeResult',
        vec_lde_crop_imports_cereals: np.ndarray,
        vec_lde_crop_imports_non_cereals: np.ndarray,
    ) -> None:
        """Update import totals for cereals and non-cereals...
        """
        
        # get totals from solution
        mat_sol = self.lde.display_as_matrix(sol.x, )
        total_cereals = mat_sol[:, self.lde.ind_crop_imports_cereals].sum()
        total_non_cereals = mat_sol[:, self.lde.ind_crop_imports_non_cereals].sum()

        # update
        vec_lde_crop_imports_cereals[i] = total_cereals
        vec_lde_crop_imports_non_cereals[i] = total_non_cereals

        return None



    def _update_ilu_residue_vectors(self,             
        arr_agrc_residues_nonfeed: np.ndarray,
        arr_agrc_rfu_energy: np.ndarray,
        arr_agrc_rfu_feed: np.ndarray,
    ) -> None:
        """Update energy and feed use vectors of residues.


        arr_agrc_rfu_energy : np.ndarray
            Array storing, by crop (j), mass of residues used for energy
        
        """

        _, modvar_bcl_mass = self.get_modvars_for_unit_targets_bcl()
        _, modvar_ilu_mass = self.get_modvars_for_unit_targets_ilu()

        # conversion scalars
        scalar_ilu_to_burned = self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ilu_mass,
            self.modvar_agrc_residue_final_use_burned,
            "mass",
        )

        scalar_ilu_to_energy = self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ilu_mass,
            self.modvar_agrc_residue_final_use_energy,
            "mass",
        )

        scalar_ilu_to_feed = self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ilu_mass,
            self.modvar_agrc_residue_final_use_feed,
            "mass",
        )

        scalar_ilu_to_field = self.model_attributes.get_variable_unit_conversion_factor(
            modvar_ilu_mass,
            self.modvar_agrc_residue_final_use_field,
            "mass",
        )


        ##  SPLIT OUT LEFT ON FIELDS vs. BURNED

        # get amounts available for leaving on field/burning
        arr_agrc_rfu_other = np.clip(
            arr_agrc_residues_nonfeed - arr_agrc_rfu_energy,
            0,
            np.inf,
        )

        # get fractions associated with burning/leaving
        arr_totals = sum(self.arrays_agrc.dict_residue_pathways.values())
        arr_agrc_frac_remaining = 1 - arr_totals
        arr_agrc_frac_burned_or_remaining = (
            arr_agrc_frac_remaining
            + self.arrays_agrc.arr_agrc_frac_residues_burned
        )

        # get conditional fractions; i.e., given that they're burned or remaining
        arr_agrc_conditional_frac_burned = np.nan_to_num(
            self.arrays_agrc.arr_agrc_frac_residues_burned/arr_agrc_frac_burned_or_remaining,
            nan = 0.0,
            posinf = 0.0,
        )
        arr_agrc_conditional_frac_field = np.nan_to_num(
            arr_agrc_frac_remaining/arr_agrc_frac_burned_or_remaining,
            nan = 0.0,
            posinf = 0.0,
        )


        ##  GET TOTALS FOR OUTPUT VECTORS

        arr_agrc_rfu_burned = (
            arr_agrc_rfu_other
            *arr_agrc_conditional_frac_burned
            *scalar_ilu_to_burned
        )

        arr_agrc_rfu_field = (
            arr_agrc_rfu_other
            *arr_agrc_conditional_frac_field
            *scalar_ilu_to_field
        )

        #_agrc_rfu_energy = arr_agrc_rfu_energy.sum(axis = 1, )*scalar_ilu_to_energy
        #vec_agrc_rfu_feed = arr_agrc_rfu_feed.sum(axis = 1, )*scalar_ilu_to_feed

        
        ##  UPDATE VECTORS

        self.arrays_agrc.arr_agrc_residue_final_use_burned = arr_agrc_rfu_burned
        self.arrays_agrc.arr_agrc_residue_final_use_energy = arr_agrc_rfu_energy*scalar_ilu_to_energy
        self.arrays_agrc.arr_agrc_residue_final_use_feed = arr_agrc_rfu_feed*scalar_ilu_to_feed
        self.arrays_agrc.arr_agrc_residue_final_use_field = arr_agrc_rfu_field

        return None
    


    def _update_ilu_residues_available_for_biomass(self,
        i: int,
        df_afolu_trajectories: pd.DataFrame,
        sol_init: 'sco.OptimizationResult',
        sol_final: 'sco.OptimizationResult',
        arr_agrc_residues_avail_for_energy: np.ndarray,
        arr_agrc_rfu_feed: np.ndarray,
        arr_agrc_residues_non_feed: np.ndarray,
        arr_agrc_bagasse_factor: np.ndarray,
        arr_dm_frac_crops: np.ndarray,
        arr_agrc_regression_b: np.ndarray,
        arr_agrc_regression_m: np.ndarray,
        arr_agrc_yield_factors: np.ndarray,
        vec_agrc_area_cur: np.ndarray,
        vec_agrc_area_proj: np.ndarray,
        vec_agrc_rfu_energy_avail: np.ndarray,
        vec_agrc_rfu_energy_avail_in_terms_bcl_mass: np.ndarray,
        vec_enfu_ged_biomass: np.ndarray,
        **kwargs,
    ) -> np.ndarray:
        """Update 

        Function Arguments
        ------------------
        sol_init : sco.OptimizationResult
            Initial solution (before iteration)
        sol_final : sco.OptimizationResult
            Final solution (within iteration) for iteration i
        vec_agrc_rfu_energy_avail : np.ndarray
            Array storing 
        """

        _, modvar_bcl_mass = self.get_modvars_for_unit_targets_bcl()

        ##  SET WHICH INDICES ARE TO BE ITERATED OVER

        inds = []
        list_agrc_areas = []
        list_sols = []

        if i == 0:
            inds = [i]
            list_agrc_areas = [vec_agrc_area_cur]
            list_sols = [sol_init]
        
        # add value for i + 1
        inds += [i + 1]
        list_agrc_areas += [vec_agrc_area_proj]
        list_sols += [sol_final]


        ##  ITERATE

        for ind, j in enumerate(inds):
            
            sol_cur = list_sols[ind]
            vec_agrc_area = list_agrc_areas[ind]

            (
                vec_agrc_residues_gen_feed,
                vec_agrc_residues_gen_not_feed,
                vec_agrc_residues_gen_available_for_energy, # ILU Mass
            ) = self.get_ilu_residues_available_for_biomass(
                j,
                sol_cur,
                vec_agrc_area,
                arr_agrc_bagasse_factor[j], 
                arr_dm_frac_crops[j],
                arr_agrc_regression_b[j],
                arr_agrc_regression_m[j],
                arr_agrc_yield_factors[j],
            )

            # update residues available for energy and feed in terms of ILU
            arr_agrc_residues_avail_for_energy[j] = vec_agrc_residues_gen_available_for_energy
            arr_agrc_rfu_feed[j] = vec_agrc_residues_gen_feed
            arr_agrc_residues_non_feed[j] = vec_agrc_residues_gen_not_feed

            # get energy available (in units of Gravimetric Energy Density) and 
            (
                vec_residue_energy_avail,
                vec_residue_eq_fuelwood_energy_avail,
            ) = self.get_bcl_residue_equalivalent_fuelwood_from_energy(
                j,
                vec_enfu_ged_biomass[j],
                vec_agrc_residues_gen_available_for_energy,
            )
            energy_avail = vec_residue_energy_avail.sum()
            residue_eq_fuelwood_energy_avail = vec_residue_eq_fuelwood_energy_avail.sum()
            
            
            """
            # convert from energy units to mass units
            vec_consumption_biomass_eq = self.convert_fuelwood_to_biomass_c_equivalent(
                df_afolu_trajectories,
                residue_eq_fuelwood_energy_avail*np.ones(df_afolu_trajectories.shape[0], ),
                convert_to_c = False,
                modvar_frac_c = self.modvar_frst_frac_c_per_dm,
                units_energy = None,
                units_mass = modvar_bcl_mass,
            )
            """

            # update energy available (in energy and in biomass mass equivalent)
            vec_agrc_rfu_energy_avail[j] = energy_avail
            vec_agrc_rfu_energy_avail_in_terms_bcl_mass[j] = residue_eq_fuelwood_energy_avail#vec_consumption_biomass_eq[i]

        return None
    


    


    ####################################
    ###                              ###
    ###    PRIMARY MODEL FUNCTION    ###
    ###                              ###
    ####################################

    def project(self,
        df_afolu_trajectories: pd.DataFrame,
        decimals_round_default_q: Union[int, None] = _DEFAULT_DECIMALS_ROUND_Q,
        lde_method: str = _DEFAULT_LDE_SOLVER,
        passthrough_tmp: str = None,
        quadprog_solver: Union[str, List[str]] = suo._SOLVERS_DEFAULT_QADJ,
        removals_logistic_window: Union[Tuple[int], None] = None,
    ) -> pd.DataFrame:
        """Project the SISEPUEDE AFOLU model forward in time. The project() 
            method takes a data frame of input variables (ordered by time 
            series) and returns a data frame of output variables (model
            projections for agriculture and livestock, forestry, and land use) 
            the same order.

        Function Arguments
        ------------------
        df_afolu_trajectories : pd.DataFrame
            DataFrame with all required input fields as columns. The model will 
            not run if any required variables are missing, but errors will 
            detail which fields are missing.

        Keyword Arguments
        -----------------
        decimals_round_default_q: Union[int, None]
            Decimal rounding to apply to transition matrices; note that very
            small values (esp. for eps ≈ 0) can lead to unintended solutions
            since non-zero transitions are allowed to reallocate.
            * NOTE:     If entered as an integer, must be > 6. Cannot be 5 or
                        less.
        lde_method : str
            Method to pass to sco.linprog. Default is "highs". See ?sco.linprog 
            for options.
        quadprog_solver : Union[str, List[str]]
            Specificaiton of solvers to try using with qpsolvers. Defaults to 
            ["quadprog", "scs"]

        Notes
        -----
        The .project() method is designed to be parallelized or called from 
            command line via __main__ in run_sector_models.py.
        df_afolu_trajectories should have all input fields required (see 
            AFOLU.required_variables for a list of variables to be defined)
        The df_afolu_trajectories.project method will run on valid time 
            periods from 1 .. k, where k <= n (n is the number of time periods). 
            By default, it drops invalid time periods. If there are missing 
            time_periods between the first and maximum, data are interpolated.
        """

        ##  CHECKS

        # make sure socioeconomic variables are added and
        df_afolu_trajectories, df_se_internal_shared_variables = self.model_socioeconomic.project(
            df_afolu_trajectories,
        )
        
        # check that all required fields are contained—assume that it is ordered by time period
        self.check_df_fields(df_afolu_trajectories)
        (
            dict_dims, 
            df_afolu_trajectories, 
            n_projection_time_periods, 
            projection_time_periods
        ) = self.model_attributes.check_projection_input_df(
            df_afolu_trajectories, 
            True, 
            True, 
            True
        )

        # check integrated variables for HWP
        dict_check_integrated_variables = self.model_attributes.check_integrated_df_vars(
            df_afolu_trajectories, 
            self.dict_integration_variables_by_subsector, 
            "all"
        )


        ##  CATEGORY INITIALIZATION
        
        # attribute tables
        attr_agrc = self.attr_agrc
        attr_frst = self.attr_frst
        attr_lndu = self.attr_lndu
        attr_lsmm = self.attr_lsmm
        attr_lvst = self.attr_lvst
        attr_soil = self.attr_soil

        # pycat_ABRV is used to access the category elements (in context of 
        # variable schema) in the attribute tables
        pycat_lndu = self.pycat_lndu
        pycat_lsmm = self.pycat_lsmm
        pycat_soil = self.pycat_soil


        ##  ECON/GNRL VECTOR AND ARRAY INITIALIZATION

        # initialize array classes--clear with None, then update with latest
        self._initialize_array_classes(None, )
        self._initialize_array_classes(df_afolu_trajectories, )

        # get some vectors
        vec_gdp = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.model_socioeconomic.modvar_econ_gdp,  
            return_type = "array_base",
        )

        vec_gdp_per_capita = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.model_socioeconomic.modvar_econ_gdp_per_capita, 
            return_type = "array_base",
        )

        vec_hh = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.model_socioeconomic.modvar_gnrl_num_hh, 
            return_type = "array_base",
        )

        vec_pop = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories, 
            self.model_socioeconomic.modvar_gnrl_pop_total, 
            return_type = "array_base",
        )

        vec_rates_gdp = np.array(df_se_internal_shared_variables["vec_rates_gdp"].dropna())
        vec_rates_gdp_per_capita = np.array(df_se_internal_shared_variables["vec_rates_gdp_per_capita"].dropna())


        ##  INPUT/OUTPUT INITIALIZATION
        # initialize arrays
        self._initialize_arrays_from_df(df_afolu_trajectories, )

        # initialize output DataFrame as list
        df_out = [df_afolu_trajectories[self.required_dimensions].copy()]




        #################################
        #    SOME AGRICULTURE ARRAYS    #
        #################################

        tup_residue_info = self.get_agrc_residue_vars()
        
      

        ########################################
        #    LAND USE - UNADJUSTED VARIABLES   #
        ########################################

        # get target integreated land use unit variables
        modvar_ilu_area, modvar_ilu_mass = self.get_modvars_for_unit_targets_ilu()
        
        # area of the country + the applicable scalar used to convert outputs
        vec_area = self.model_attributes.extract_model_variable(#
            df_afolu_trajectories,
            self.model_socioeconomic.modvar_gnrl_area,
            return_type = "array_base",
        )

        scalar_lndu_input_area_to_output_area = self.model_attributes.get_scalar(
            self.model_socioeconomic.modvar_gnrl_area, 
            "area"
        )


        # initial land use area in terms of 
        area_init = vec_area[0]
        vec_modvar_lndu_initial_frac = self.arrays_lndu.arr_lndu_initial_frac[0]
        vec_modvar_lndu_initial_area = vec_modvar_lndu_initial_frac*area_init

        # transition matrices and carbon factors
        (
            arrs_lndu_q_unadj,
            arrs_lndu_c_agb, 
            arrs_lndu_c_bgb,
            arr_lndu_c_init_agb,
        ) = self.get_markov_matrices(
            df_afolu_trajectories, 
            decimals_round_default = decimals_round_default_q,
            modvar_target_units_area = modvar_ilu_area,
            modvar_target_units_mass = modvar_ilu_mass,
            n_tp = n_projection_time_periods,
            return_c_stock_conversion_factors = True,
        )

        # land use reallocation factor
        vec_lndu_reallocation_factor = self.arrays_lndu.arr_lndu_reallocation_factor

        # area constraints by class
        (
            arr_lndu_constraints_inf,
            arr_lndu_constraints_sup,
        ) = self.get_lndu_class_bounds(
            vec_modvar_lndu_initial_area,
        )

       
        # some dictionaries mapping classes to fractions in soil
        (
            dict_arrs_agrc_frac_drywet,
            dict_arrs_agrc_frac_temptrop,
            dict_arrs_frst_frac_temptrop,
            dict_arrs_lndu_frac_drywet,
            dict_arrs_lndu_frac_temptrop,
        ) = self.get_dicts_drywet_temptrop(df_afolu_trajectories, )
        self.dict_arrs_agrc_frac_drywet = dict_arrs_agrc_frac_drywet
        ##  GET INTEGRATED AGRICULTURE AND LIVESTOCK DEMANDS

        (
            # agrc vars
            arr_agrc_domestic_demand_nonfeed_unadj,
            arr_agrc_exports_unadj,
            arr_agrc_imports_nonfeed_unadj,
            arr_agrc_production_nonfeed_unadj,
            arr_agrc_yf,
            vec_agrc_frac_cropland_area,
            vec_agrc_frac_production_wasted,
            vec_agrc_init_domestic_production_feed,
            vec_agrc_init_imports_feed_unadj,
            # lndu vars
            total_yield_init_lndu_pasture_avg,
            total_yield_init_lndu_pasture_sup,
            vec_lndu_yf_pasture_avg,
            vec_lndu_yf_pasture_sup,
            # lvst vars
            arr_lvst_annual_feed_per_capita,
            arr_lvst_domestic_demand_unadj,
            arr_lvst_exports_unadj,
            arr_lvst_imports_unadj,
            arr_lvst_domestic_production_unadj,
            vec_lvst_production_init,
            vec_lvst_total_feed_required,
        ) = self.project_agrc_lvst_integrated_demands(
            df_afolu_trajectories,
            vec_modvar_lndu_initial_area,
            vec_pop,
            vec_rates_gdp_per_capita,
        )
    
       

        ################################################
        #    CALCULATE LAND USE + AGRC/LVST DRIVERS    #
        ################################################

        # get land use projections (np arrays) - note, arrs_land_conv returns a list of matrices for troubleshooting
        (
            arr_agrc_change_to_net_imports_lost,
            arr_agrc_crop_drymatter_above_ground,
            arr_agrc_crop_drymatter_per_unit,
            arr_agrc_frac_cropland,
            arr_agrc_net_import_increase,
            arr_agrc_yield,
            arr_lndu_emissions_conv_ag,
            arr_lndu_emissions_conv_bg,
            arrs_lndu_emissions_conv_agb_matrices,
            arrs_lndu_emissions_conv_bgb_matrices,
            arr_land_use,                               # note: this is in terms of modvar_gnrl_area (Area of Region)
            arr_lvst_change_to_net_imports_lost,
            arr_lvst_net_import_increase,
            arr_lvst_pop,
            arrs_lndu_land_conv,
            arrs_lndu_q_adj,
            arr_lvst_yields_per_livestock,
            vec_lvst_aggregate_animal_mass,             # in terms of self.modvar_lvst_animal_mass
            df_out_energy_ippu_adjustments,             # adjusted inputs to energy (biomass, both wood and residuals) and IPPU (HWP)     
            df_out_pop_density,                         # population density
            ledger,
            ledger_mangroves,
            vec_agrc_rfu_passed_to_energy_bcl_fwe_terms,
            vec_biomass_hwp_paper,
            vec_biomass_hwp_wood,
            vec_biomass_demands_total,
            vec_lde_imports_cereals,
            vec_lde_imports_non_cereals,
        ) = self.project_integrated_land_use(
            df_afolu_trajectories,
            vec_modvar_lndu_initial_area,
            arrs_lndu_q_unadj,
            arr_lndu_c_init_agb,
            arrs_lndu_c_agb,
            arrs_lndu_c_bgb,
            arr_agrc_production_nonfeed_unadj,
            arr_agrc_yf,
            arr_lndu_constraints_inf,
            arr_lndu_constraints_sup,
            arr_lvst_annual_feed_per_capita,
            arr_lvst_domestic_production_unadj,
            tup_residue_info,
            vec_agrc_frac_cropland_area,
            vec_lndu_reallocation_factor,
            vec_area,
            lde_method = lde_method,
            n_tp = n_projection_time_periods,
            quadprog_solver = quadprog_solver,
            removals_logistic_window = removals_logistic_window,
            vec_rates_gdp = vec_rates_gdp,
        )

        """
        #return ledger
        self.arr_agrc_production_nonfeed_unadj = arr_agrc_production_nonfeed_unadj.copy()
        self.arr_agrc_yield = arr_agrc_yield
        self.arr_land_use = arr_land_use
        self.arrs_lndu_land_conv = arrs_lndu_land_conv
        self.vec_lvst_aggregate_animal_mass = vec_lvst_aggregate_animal_mass
        self.arr_lvst_pop = arr_lvst_pop
        """

        # get some output variables
        df_out += [df_out_pop_density]
        df_out += df_out_energy_ippu_adjustments
        
        df_out += self.extract_variables_from_ledger(
            df_afolu_trajectories,
            arr_lndu_emissions_conv_ag,
            arr_lndu_emissions_conv_bg,
            arrs_lndu_emissions_conv_agb_matrices,
            arrs_lndu_emissions_conv_bgb_matrices,
            vec_agrc_rfu_passed_to_energy_bcl_fwe_terms,
            vec_biomass_demands_total,
            vec_biomass_hwp_paper,
            vec_biomass_hwp_wood,
            ledger,
            ledger_mangroves,
        )


        ##  GET VARIABLES FROM ILU OUTPUT

        # demand balance (dem/exp/imp/prod) in agrc
        df_out += self.build_varsout_agrc_demand_balance_from_ilu(
            arr_agrc_change_to_net_imports_lost,
            arr_agrc_exports_unadj,
            arr_agrc_imports_nonfeed_unadj,
            arr_agrc_net_import_increase,
            arr_agrc_yield,
            vec_lde_imports_cereals,
            vec_lde_imports_non_cereals,
        )

        # add in food wasted
        df_out += self.build_varsout_agrc_food_wasted(
            df_afolu_trajectories,
            arr_agrc_production_nonfeed_unadj,
            vec_agrc_frac_production_wasted,
        )
  
        # demand balance (dem/exp/imp/prod) in lvst
        df_out += self.build_varsout_lvst_demand_balance_from_ilu(
            arr_lvst_change_to_net_imports_lost,
            arr_lvst_exports_unadj,
            arr_lvst_imports_unadj,
            arr_lvst_net_import_increase,
            arr_lvst_pop,
            vec_lvst_aggregate_animal_mass,
        )

        # add in land use conversion and area
        (
            dfs_add, 
            df_agrc_frac_cropland, 
            df_land_use_ilu,
        ) = self.build_varsout_lndu_from_ilu(
            arr_agrc_frac_cropland,
            arr_land_use,
            arrs_lndu_land_conv,
        )
        df_out += dfs_add

        # Additional variables from agriculture
        #   - Pos/Neg CO2 emissions from residues
        #   - Biomass increase/loss (woody biomass) emissions
        #   - CH4 emissions from decomposition 
        #   - CH4/N2O from residue burning
        #   - Residue quantities by pathway
        df_out += self.get_agrc_variables_additional(
            df_agrc_frac_cropland,
            df_land_use_ilu,
        )


        #######################################
        #    ADDITIONAL LAND USE EMISSIONS    #
        #######################################

        df_out += self.get_frst_emissions_fire(
            df_afolu_trajectories,
            df_land_use_ilu,
            dict_arrs_frst_frac_temptrop,
            modvar_ilu_area,
        )

        df_out += self.get_frst_emissions_methane(
            df_land_use_ilu,
            modvar_ilu_area,
        )

        df_out += self.get_lndu_variables_other(
            df_afolu_trajectories,
            df_land_use_ilu,
            arr_land_use,
            arrs_lndu_land_conv, 
        )


        ###################
        #    LIVESTOCK    #
        ###################

        # enteric fermentation
        df_out += self.get_lvst_emissions_ef_ch4(
            df_afolu_trajectories,
            arr_lvst_pop,
        )
        
        # manure management--pass N fertilizer/PPR to project_soil()
        (
            df_lsmm_emissions,
            vec_lsmm_nitrogen_to_fertilizer_dung,   # in terms of modvar_lvst_animal_mass
            vec_lsmm_nitrogen_to_fertilizer_urine,  # in terms of modvar_lvst_animal_mass
            vec_lsmm_nitrogen_to_pasture,           # in terms of modvar_lvst_animal_mass
        ) = self.get_lsmm_emissions(
            df_afolu_trajectories,
            arr_lvst_pop,
            dict_arrs_lndu_frac_drywet,
        )
        df_out += df_lsmm_emissions
        


        #############################
        #    GET SOIL MANAGEMENT    #
        #############################

        df_out += self.project_soil(
            df_afolu_trajectories,
            df_land_use_ilu,
            n_projection_time_periods,
            arr_agrc_frac_cropland,
            arr_agrc_yield,
            arr_land_use,
            arrs_lndu_land_conv,
            dict_arrs_agrc_frac_drywet,
            dict_arrs_agrc_frac_temptrop,
            dict_arrs_frst_frac_temptrop,
            dict_arrs_lndu_frac_drywet,
            dict_arrs_lndu_frac_temptrop,
            vec_lsmm_nitrogen_to_fertilizer_dung,
            vec_lsmm_nitrogen_to_fertilizer_urine,
            vec_lsmm_nitrogen_to_pasture,
        )


        ##  BUILD OUTPUT DATAFRAME
        #
        #   - concatenate
        #   - add emissions aggregates

        df_out = (
            pd.concat(
                df_out, 
                axis = 1
            )
            .reset_index(drop = True, )
        )

        self.model_attributes.add_subsector_emissions_aggregates(
            df_out, 
            self.required_base_subsectors, 
            False,
        )

        # initialize output and overwrite if passthrough_tmp is specified
        out = (
            df_out
            if passthrough_tmp is None
            else (df_out, passthrough_tmp, )
        )

        return out




###################################
###                             ###
###    SOME SIMPLE FUNCTIONS    ###
###                             ###
###################################


def is_sisepuede_model_afolu(
    obj: Any,
) -> bool:
    """
    check if obj is a SISEPUEDE AFOLU model
    """

    out = hasattr(obj, "is_sisepuede_model_afolu")
    uuid = getattr(obj, "_uuid", None)
    
    out &= (
        uuid == _MODULE_UUID
        if uuid is not None
        else False
    )

    return out