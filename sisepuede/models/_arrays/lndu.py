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
"""Set up some LNDU classes for extraction. Helps clean up arrays in each model 
    class. In general, extraction from input DataFrames is performed here for
    base classes, and additional support arrays can be stored here.
"""

import numpy as np
import pandas as pd
from typing import *

import sisepuede.core.model_attributes as ma 
from sisepuede.core.model_variable import *



#################################
###                           ###
###    BUILD ARRAY CLASSES    ###
###                           ###
#################################

class ArraysLNDU(ma.SubsectorArraysCollection):
    """Store arrays for LNDU Calculations
    """

    def __init__(self,
        df_trajectories: pd.DataFrame,
        model_attributes: 'ModelAttributes',
        **kwargs,
    ) -> None:

        # get the subsector name
        subsec_name = model_attributes.subsec_name_lndu

        # initialize core properties
        super().__init__(
            model_attributes,
            subsec_name,
            **kwargs,
        )

        self._initialize_arrays(df_trajectories, )
        
        return None

    

    def _initialize_arrays(self,
        df_trajectories: pd.DataFrame,
    ) -> None:
        """Initialize LNDU arrays that are carried through
        """
        
        self._initialize_arrays_lndu_pasture_yields(df_trajectories, )

        self._initialize_arrays_lndu_standard(df_trajectories, )

        return None



    def _initialize_arrays_lndu_pasture_yields(self,
        df_trajectories: pd.DataFrame,
    ) -> None:
        """Initialize livestock demand, export, import, and production related 
            arrays. Initializes:
        """

        # pasture yield, average
        arr_avg = self.get_modvar_array(
            df_trajectories,
            self.modvar_lndu_yf_pasture_avg,
            return_type = "array_base",
            set_property = False,
            var_bounds = (0, np.inf),
        )

        # pasture yield, supremum
        arr_sup = self.get_modvar_array(
            df_trajectories,
            self.modvar_lndu_yf_pasture_sup,
            return_type = "array_base",
            set_property = False,
            var_bounds = (0, np.inf),
        )
        
        # ensure sup >= avg, then set property
        arr_sup = np.clip(arr_sup, arr_avg, np.inf)
        arr_avg = np.clip(arr_avg, 0, arr_sup)

        nm_sup = self.get_property_name_array(
            self.modvar_lndu_yf_pasture_sup,
        )
        setattr(self, nm_sup, arr_sup, )

        # set average
        nm_avg = self.get_property_name_array(
            self.modvar_lndu_yf_pasture_avg,
        )
        setattr(self, nm_avg, arr_avg, )

        return None
    


    def _initialize_arrays_lndu_standard(self,
        df_trajectories: pd.DataFrame,
    ) -> None:
        """Initialize LNDU arrays that are carried through
        """
        
        # initial stock per land use type
        self.get_modvar_array(
            df_trajectories,
            self.modvar_lndu_biomass_stock_factor_ag,
            all_cats_missing_val = 0.0,
            expand_to_all_cats = True,
            set_property = True,
            var_bounds = (0, np.inf),
        )

        # ratio of below-ground to above-ground biomass
        self.get_modvar_array(
            df_trajectories,
            self.modvar_lndu_biomass_stock_ratio_bg_to_ag,
            expand_to_all_cats = True,
            set_property = True,
            var_bounds = (0, np.inf),
        )

        # area constraint (upper)
        #   - don't set bounds, the ignore flag is -999
        self.get_modvar_array(
            df_trajectories,
            self.modvar_lndu_constraint_area_max,
            set_property = True,
        )

        # area constraint (lower)
        #   - don't set bounds, the ignore flag is -999
        self.get_modvar_array(
            df_trajectories,
            self.modvar_lndu_constraint_area_min,
            set_property = True,
        )

        # soil carbon factor
        self.get_modvar_array(
            df_trajectories,
            self.modvar_lndu_factor_soil_carbon,
            expand_to_all_cats = True,
            set_property = True,
            var_bounds = (0, np.inf),
        )

        #  upper bound for F_I, or input component w/o manure
        self.get_modvar_array(
            df_trajectories,
            self.modvar_lndu_factor_soil_inputs_supremum_no_manure,
            all_cats_missing_val = 1.0,
            expand_to_all_cats = True,
            set_property = True,
        )

        # soil management infimum
        self.get_modvar_array(
            df_trajectories,
            self.modvar_lndu_factor_soil_management_infinum,
            all_cats_missing_val = 1.0,
            expand_to_all_cats = True,
            set_property = True,
        )

        # soil management supremum
        self.get_modvar_array(
            df_trajectories,
            self.modvar_lndu_factor_soil_management_supremum,
            all_cats_missing_val = 1.0,
            expand_to_all_cats = True,
            set_property = True,
        )

        # fraction of land use fertilized
        self.get_modvar_array(
            df_trajectories,
            self.modvar_lndu_frac_fertilized,
            expand_to_all_cats = True,
            override_vector_for_single_mv_q = True, 
            set_property = True,
            var_bounds = (0, 1),
        )

        # fraction of increasing net exports met
        self.get_modvar_array(
            df_trajectories,
            self.modvar_lndu_frac_increasing_net_exports_met,
            expand_to_all_cats = True,
            set_property = True,
            var_bounds = (0, 1),
        )

        # fraction of increasing net imports met
        self.get_modvar_array(
            df_trajectories,
            self.modvar_lndu_frac_increasing_net_imports_met,
            expand_to_all_cats = True,
            set_property = True,
            var_bounds = (0, 1),
        )

        # fraction of soils, by land use type, that are mineral
        self.get_modvar_array(
            df_trajectories,
            self.modvar_lndu_frac_mineral_soils,
            expand_to_all_cats = True,
            override_vector_for_single_mv_q = True, 
            set_property = True,
            var_bounds = (0, 1),
        )

        # fraction of pastures with improved management
        self.get_modvar_array(
            df_trajectories,
            self.modvar_lndu_frac_pastures_improved,
            expand_to_all_cats = False,
            set_property = True,
            var_bounds = (0, 1),
        )

        # fraction of land use class that is seasonal wetland
        self.get_modvar_array(
            df_trajectories,
            self.modvar_lndu_frac_seasonal_wetlands,
            expand_to_all_cats = True,
            set_property = True,
            var_bounds = (0, 1),
        )

        # initial land use shares
        self.get_modvar_array(
            df_trajectories, 
            self.modvar_lndu_initial_frac, 
            set_property = True,
            var_bounds = (0, 1),
        )

        # land use reallocation factor
        self.get_modvar_array(
            df_trajectories,
            self.modvar_lndu_reallocation_factor,
            set_property = True,
            var_bounds = (0, 1),
        )

        # vegetarian dietary exchange scalar
        self.get_modvar_array(
            df_trajectories,
            self.modvar_lndu_vdes,
            set_property = True,
            var_bounds = (0, np.inf),
        )


        return None



