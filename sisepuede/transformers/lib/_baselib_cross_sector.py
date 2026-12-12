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
import numpy as np
import pandas as pd
from typing import *


from sisepuede.transformers.lib._baselib_general import *
import sisepuede.core.model_attributes as ma
import sisepuede.core.support_classes as sc
import sisepuede.models.ippu as mi
import sisepuede.utilities._toolbox as sf




##########################################
###                                    ###
###    CROSS-SECTOR TRANSFORMATIONS    ###
###                                    ###
##########################################
"""
NOTE: use MLTI for multi-sector transformations. Some are specified in one
    sector but are called from different models
"""

def transformation_mlti_industrial_carbon_capture(
    df_input: pd.DataFrame,
    magnitude_efficacy: Union[Dict[str, float], float],
    magnitude_prevalence: Union[Dict[str, float], float],
    vec_ramp: np.ndarray,
    model_attributes: ma.ModelAttributes,
    categories: Union[List[str], None] = None,
    model_ippu: Union[mi.IPPU, None] = None,
    **kwargs
) -> pd.DataFrame:
    """
    Capture carbon at point of emission in industry (excludes Fuel Production
        and electricity). Uses IPPU (input variable is associated with IPPU due
        to heavy CO2 emissions in cement and metal production)

    Function Arguments
    ------------------
    - df_input: input data frame containing baseline trajectories
    - magnitude_efficacy: float specifying capture efficacy as a final value 
        (e.g., a 90% target efficacy is entered as 0.9)  OR  dictionary mapping 
        individual categories to target efficacies (must be specified for each 
        category). 
        * If None, does not modify
        * NOTE: overrides `categories` keyword argument if both are specified
    - magnitude_prevalence: float specifying capture prevalence as a final value 
        (e.g., a 90% target prevalence is entered as 0.9)  OR  dictionary 
        mapping individual categories to target prevalence (must be specified 
        for each category)
        * If None, does not modify
        * NOTE: overrides `categories` keyword argument if both are specified
    - model_attributes: ModelAttributes object used to call strategies/
        variables
    - vec_ramp: ramp vec used for implementation

    Keyword Arguments
    -----------------
    - categories: optional subset of categories to apply to
    - field_region: field in df_input that specifies the region
    - model_circecon: optional IPPU object to pass for variable access
    - regions_apply: optional set of regions to use to define strategy. If None,
        applies to all regions.
    - strategy_id: optional specification of strategy id to add to output
        dataframe (only added if integer)
    """

    # get attribute table, CircularEconomy model for variables, and check categories
    attr_ippu = model_attributes.get_attribute_table(model_attributes.subsec_name_ippu)
    bounds = (0, 1)
    model_ippu = (
        mi.IPPU(model_attributes) 
        if model_ippu is None
        else model_ippu
    )

    # initialize model variables and output dataframe
    modvar_eff = model_ippu.modvar_ippu_capture_efficacy_co2
    modvar_prev = model_ippu.modvar_ippu_capture_prevalence_co2
    df_out = df_input.copy()

    # call from general
    if magnitude_efficacy is not None:
        df_out = transformation_general_with_magnitude_differential_by_cat(
            df_out,
            magnitude_efficacy,
            modvar_eff,
            vec_ramp,
            model_attributes,
            bounds = bounds,
            categories = categories,
            magnitude_type = "final_value_floor",
            **kwargs
        )

    if magnitude_prevalence is not None:
        df_out = transformation_general_with_magnitude_differential_by_cat(
            df_out,
            magnitude_prevalence,
            modvar_prev,
            vec_ramp,
            model_attributes,
            bounds = bounds,
            categories = categories,
            magnitude_type = "final_value_floor",
            **kwargs
        )

    return df_out