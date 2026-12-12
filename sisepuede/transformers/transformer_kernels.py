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
import datetime as dt
import logging
import numpy as np
import os, os.path
import pandas as pd
import pathlib
import re
import shutil
import time
from typing import *


from sisepuede.core.attribute_table import AttributeTable
from sisepuede.models.afolu import is_sisepuede_model_afolu
from sisepuede.models.circular_economy import is_sisepuede_model_circular_economy
from sisepuede.models.energy_consumption import is_sisepuede_model_nfp_energy
from sisepuede.models.energy_production import is_sisepuede_model_fuel_production
from sisepuede.models.ippu import is_sisepuede_model_ippu
from sisepuede.models.socioeconomic import is_sisepuede_model_socioeconomic

import sisepuede.core.model_attributes as ma
import sisepuede.core.support_classes as sc
import sisepuede.data_management.ingestion as ing
import sisepuede.manager.sisepuede_file_structure as sfs
import sisepuede.manager.sisepuede_models as sm
import sisepuede.transformers.lib._baselib_afolu as tba
import sisepuede.transformers.lib._baselib_circular_economy as tbc
import sisepuede.transformers.lib._baselib_cross_sector as tbs
import sisepuede.transformers.lib._baselib_energy as tbe
import sisepuede.transformers.lib._baselib_general as tbg
import sisepuede.transformers.lib._baselib_ippu as tbi
import sisepuede.utilities._toolbox as sf



###################################
#    SET SOME GLOBAL VARIABLES    #
###################################

# SOME DEFAULT TRANSFORMER VALUES
_DEFAULT_VALUE_TRANSFORMER_DECREASE_MCF = 0.5

# SOME DEFAULT VALUES
_DEFAULT_VALUE_VIR_ALPHA_LOGISTIC = 0.0
_DEFAULT_VALUE_VIR_RENEWABLE_CAP_DELTA_FRAC = 0.0075
_DEFAULT_VALUE_VIR_RENEWABLE_CAP_MAX_FRAC = 0.125
_DEFAULT_VALUE_VIR_WINDOW_LOGISTIC = (-8, 8)


# SOME KEYS
_DICT_KEYS = {
    "baseline": "baseline",
    "general": "general",
    "vec_implementation_ramp": "vec_implementation_ramp",
}

# FIELDS
_FIELD_TRANSFORMER_KERNEL_CODE = "transformer_kernel_code"
_FIELD_TRANSFORMER_KERNEL_ID = "transformer_kernel_id"
_FIELD_TRANSFORMER_KERNEL_NAME = "transformer_kernel"
_FIELD_TRANSFORMER_KERNEL_FP_FLAG_DESCRIPTION = "description_of_fp_model_interaction"
_FIELD_TRANSFORMER_KERNEL_FP_FLAG_FULL = "requires_fp_model_for_full_effect"
_FIELD_TRANSFORMER_KERNEL_FP_FLAG_PRIMARY = "requires_fp_model_for_primary_effect"

# MODULE INFO
_MODULE_CODE_SIGNATURE = "TFR"
_MODULE_UUID = "D3BC5456-5BB7-4F7A-8799-AFE0A44C3FFA" 




###############################################
#    SET SOME DEFAULT CONFIGURATION VALUES    #
###############################################

def get_dict_config_default(
    key_baseline: str = _DICT_KEYS.get("baseline"),
    key_general: str = _DICT_KEYS.get("general"),
) -> dict:
    """
    Retrieve the dictionary of default configuration values for transformers, 
        including "general" and "baseline"
    """
    dict_out = {
        key_baseline: {
            "magnitude_lurf": 0.0, # default to not use Land Use Reallocation Factor
        },

        key_general: {
            #
            # ENTC categories that are capped to 0 investment--default to include 
            #"categories_entc_max_investment_ramp": [
            #    "pp_hydropower"
            #],
            #[
            #        "pp_geothermal",
            #        "pp_nuclear"
            #    ]
            # - If None, no technologies investments are capped
            #
            "categories_entc_max_investment_ramp": None,

            # Power plant categories to cap in MSP ramp
            "categories_entc_pps_to_cap": None,

            # ENTC categories considered renewable sources--defaults to attribute table specs if not defined
            # - If None, defaults to attribute tables
            # "categories_entc_renewable": []
            "categories_entc_renewable": None,
            
            # INEN categories that have high heat and associated fractions (temporary until model can be revised)
            "categories_inen_high_heat_to_frac": {
                "cement": 0.88,
                "chemicals": 0.5, 
                "glass": 0.88, 
                "lime_and_carbonite": 0.88, 
                "metals": 0.92,
                "paper": 0.18, 
            },

            # Target minimum share of production fractions for power plants in the renewable target tranformation
            #"dict_entc_renewable_target_msp": {
            #    "pp_solar": 0.15,
            #    "pp_geothermal": 0.1,
            #    "pp_wind": 0.15
            #},

            # fraction of high heat that can be converted to electricity or hydrogen;
            # assume that 50% is electrified, 50% is hydrogenized
            "frac_inen_high_temp_elec_hydg": 0.45,

            # fraction of low temperature heat energy demand that can be electrified
            "frac_inen_low_temp_elec": 0.95*0.45,

            # number of time periods in the ramp
            # "n_tp_ramp": None,

            # shape values for implementing caps on new technologies (description below)
            "vec_implementation_ramp": {
                "vir_renewable_cap_delta_frac": 0.0075,
                "vir_renewable_cap_max_frac": 0.125,
            }

            # first year to start transformations--default is to 2 years from present
            # "year_0_ramp": dt.datetime.now().year + 2
        }
    }

    out = sc.YAMLConfiguration(dict_out)

    return out





################################
#    START WITH TRANSFORMER    #
################################

class TransformerKernel:
    """Create a TransformerKernel class to support construction in sectoral 
        transformations. 

    Initialization Arguments
    ------------------------
    code : str
        TransformerKernel code used to map the transformer to the attribute 
        table. Must be defined in attr_transfomers.table[attr_transfomers.key]
    func : Callable
        The function associated with the transformation OR an ordered list of \
        functions representing compositional order, e.g., 

        [f1, f2, f3, ... , fn] -> fn(f{n-1}(...(f2(f1(x))))))

    attr_transformers : AttributeTable 
        AttributeTable used to define transformers from ModelAttributes

    Keyword Arguments
    -----------------
    code_baseline : str
        Transformer code that stores the baseline code, which is applied to raw 
        data.
    include_code_in_docstr: bool
        Include the Transformer code in the docstring if overwriting?
    overwrite_docstr : bool
        overwrite the docstring if there's only one function?
    """
    
    def __init__(self,
        code: str,
        func: Callable,
        attr_transfomer: Union[AttributeTable, None],
        code_baseline: str = f"{_MODULE_CODE_SIGNATURE}:BASE",
        include_code_in_docstr: bool = True,
        overwrite_docstr: bool = True,
        **kwargs,
    ) -> None:

        self._initialize_fields(
            **kwargs,
        )

        self._initialize_code(
            code, 
            code_baseline,
            attr_transfomer, 
        )

        self._initialize_function(
            func, 
            include_code_in_docstr = include_code_in_docstr, 
            overwrite_docstr = overwrite_docstr,
        )

        self._initialize_uuid()

        return None
        

    
    def __call__(self,
        *args,
        **kwargs
    ) -> Any:
        
        val = self.function(
            *args,
            # strat = self.id,
            **kwargs
        )

        return val



    ##################################
    #    INITIALIZATION FUNCTIONS    #
    ##################################

    def _format_docstr_with_code(self,
        func: callable,
    ) -> str:
        """
        Format a docstring from func to include the transformer code
        """

        docstr = func.__doc__.replace(
            f"Parameters",
            #Notes\n\t-----\n\t
            f"Transformation Code : \n\t\t{self.code}\n\n\tParameters"
            #f"**Transformation Code**: {self.code}\n\n\tParameters"
        )

        return docstr
    


    def _initialize_code(self,
        code: str,
        code_baseline: str,
        attr_transfomer: Union[AttributeTable, None],
    ) -> None:
        """
        Initialize transfomer identifiers, including the code (key), name, and
            ID. Sets the following properties:

            * self.baseline
            * self.code
            * self.id
            * self.name
        """
        
        # check code
        if code not in attr_transfomer.key_values:
            raise KeyError(f"Invalid Transformer code '{code}': code not found in attribute table.")

        # initialize and check code/id num
        id_num = (
            attr_transfomer
            .field_maps
            .get(f"{attr_transfomer.key}_to_{self.field_transformer_kernel_id}")
            if attr_transfomer is not None
            else None
        )
        id_num = id_num.get(code) if (id_num is not None) else -1


        # initialize and check name/id num
        name = (
            attr_transfomer
            .field_maps
            .get(f"{attr_transfomer.key}_to_{self.field_transformer_kernel_name}")
            if attr_transfomer is not None
            else None
        )
        name = name.get(code) if (name is not None) else ""

        # check baseline
        baseline = (code == code_baseline)


        ##  TRY GETTING OPTIONAL PROPERTIES

        # initialize and check citations
        citations = (
            attr_transfomer
            .field_maps
            .get(f"{attr_transfomer.key}_to_{self.field_citations}")
            if attr_transfomer is not None
            else None
        )
        citations = citations.get(code) if citations is not None else None
        citations = None if sf.isnumber(citations, skip_nan = False) else citations


        # initialize and check description
        description = (
            attr_transfomer
            .field_maps
            .get(f"{attr_transfomer.key}_to_{self.field_description}")
            if attr_transfomer is not None
            else None
        )
        description = description.get(code) if description is not None else None
        description = None if sf.isnumber(description, skip_nan = False) else str(description)


        # initialize and check units descrption
        description_units = (
            attr_transfomer
            .field_maps
            .get(f"{attr_transfomer.key}_to_{self.field_description_units}")
            if attr_transfomer is not None
            else None
        )
        description_units = description_units.get(code) if description_units is not None else None
        description_units = None if sf.isnumber(description_units, skip_nan = False) else str(description_units)


        ##  SET PROPERTIES

        self.baseline = bool(baseline)
        self.citations = citations
        self.code = str(code)
        self.code_baseline = code_baseline
        self.description = description
        self.description_units = description_units
        self.id = int(id_num)
        self.name = str(name)
        
        return None

    
    
    def _initialize_function(self,
        func: Union[Callable, List[Callable]],
        include_code_in_docstr: bool = True,
        overwrite_docstr: bool = True,
    ) -> None:
        """
        Initialize the transformation function. Sets the following
            properties:

            * self.function
            * self.function_list (list of callables, even if one callable is 
                passed. Allows for quick sharing across classes)
        """
        
        function = None

        if isinstance(func, list):

            func = [x for x in func if callable(x)]

            if len(func) > 0:  
                
                overwrite_docstr &= (len(func) == 1)

                # define a dummy function and assign
                def function_out(
                    *args, 
                    **kwargs
                ) -> Any:
                    f"""
                    Composite Transformer function for {self.name}
                    """
                    out = None
                    if len(args) > 0:
                        out = (
                            args[0].copy() 
                            if isinstance(args[0], pd.DataFrame) | isinstance(args[0], np.ndarray)
                            else args[0]
                        )

                    for f in func:
                        out = f(out, **kwargs)

                    return out

                function = function_out
                function_list = func
            
            else:
                overwrite_docstr = False

        elif callable(func):
            function = func
            function_list = [func]

        
        # overwrite doc?
        if overwrite_docstr:
            self.__doc__ = (
                function_list[0].__doc__ 
                if not include_code_in_docstr
                else self._format_docstr_with_code(function_list[0])
            )

        # check if function assignment failed; if not, assign
        if function is None:
            raise ValueError(f"Invalid type {type(func)}: the object 'func' is not callable.")
        
        self.function = function
        self.function_list = function_list
        
        return None
 


    def _initialize_fields(self,
        **kwargs,
    ) -> None:
        """Set the optional and required keys used to specify a transformation.
            Can use keyword arguments to set keys.
        """

        # set some shortcut codes 

        field_citations = kwargs.get("field_citations", "citations")
        field_description = kwargs.get("field_description", "description")
        field_description_units = kwargs.get("field_description_units", "units_description")
        field_transformer_kernel_id = kwargs.get("field_transformer_kernel_id", _FIELD_TRANSFORMER_KERNEL_ID, )
        field_transformer_kernel_name = kwargs.get("field_transformer_kernel_name", _FIELD_TRANSFORMER_KERNEL_NAME, )
        

        ##  SET PARAMETERS

        self.field_citations = field_citations
        self.field_description = field_description
        self.field_description_units = field_description_units
        self.field_transformer_kernel_id = field_transformer_kernel_id
        self.field_transformer_kernel_name = field_transformer_kernel_name

        return None
    


    def _initialize_uuid(self,
    ) -> None:
        """
        Sets the following other properties:

            * self.is_transformer
            * self._uuid
        """

        self.is_transformer_kernel = True
        self._uuid = _MODULE_UUID

        return None






####################################
#    COLLECTION OF TRANSFORMERS    #
####################################

class TransformerKernels:
    """Build collection of TransformerKernals that are used to define transformations.

    Includes some information on

    Initialization Arguments
    ------------------------
    dict_config : Dict
        Configuration dictionary used to pass parameters to transformations. See 
        ?TransformerEnergy._initialize_parameters() for more information on 
        requirements.

    Optional Arguments
    ------------------
    attr_time_period : Union[str, pathlib.Path, pd.DataFrame, AttributeTable, None]
        Optional time period attribute table to pass to model attributes for
        overwriting default. 
    df_input : Union[pd.DataFrame, None]
        Optional input DataFrame to use for applying transformations; if True,
        pre-builds transofmations using this DataFrame, and, when 
        transformations are called without arguments, applies transformations to
        this DataFrame by default.
    logger : Union[logging.Logger, None]
        Optional logger object
    regex_code_structure : re.Pattern
        Regular expression defining the code structure of transformer codes
    regex_template_prepend : str
        Passed to SISEPUEDEFileStructure()
    **kwargs 
    """
    
    def __init__(self,
        dict_config: Dict,
        attr_time_period: Union[str, pathlib.Path, pd.DataFrame, AttributeTable, None] = None,
        code_baseline: str = f"{_MODULE_CODE_SIGNATURE}:BASE",
        df_input: Union[pd.DataFrame, None] = None,
        field_region: Union[str, None] = None,
        logger: Union[logging.Logger, None] = None,
        regex_code_structure: re.Pattern = re.compile(f"{_MODULE_CODE_SIGNATURE}:(\D*):(.*$)"),
        regex_template_prepend: str = "sisepuede_run",
        **kwargs
    ):

        self.logger = logger

        self._initialize_file_structure(
            attr_time_period = attr_time_period,
            regex_template_prepend = regex_template_prepend, 
        )
        self._initialize_models(**kwargs)
        self._initialize_attributes(
            field_region,
            regex_code_structure,
        )

        self._initialize_config(
            dict_config, 
            code_baseline,
        )
        self._initialize_parameters()
        self._initialize_ramp()

        # set transformations by sector, models (which come from sectoral transformations)
        self._initialize_baseline_inputs(df_input, )
        self._initialize_transformers()
        self._initialize_uuid()

        return None




    ##################################
    #    INITIALIZATION FUNCTIONS    #
    ##################################

    def _initialize_attributes(self,
        field_region: Union[str, None],
        regex_code_structure: re.Pattern,
    ) -> None:
        """
        Initialize the model attributes object. Checks implementation and throws
            an error if issues arise. Sets the following properties

            * self.attribute_transformer_kernel_code
            * self.key_region
            * self.regex_code_structure
            * self.regions (support_classes.Regions object)
            * self.time_periods (support_classes.TimePeriods object)
        """

        # run checks and throw and
        error_q = False
        error_q = error_q | (self.model_attributes is None)
        if error_q:
            raise RuntimeError(f"Error: invalid specification of model_attributes in Transformers")

        # get transformer attribute, technology attribute
        attribute_transformer_kernel_code = (
            self.model_attributes
            .get_other_attribute_table(
                self.model_attributes
                .dim_transformer_kernel_code
            )
        )

        # add technology attribute
        attribute_technology = (
            self.model_attributes
            .get_attribute_table(
                self.model_attributes
                .subsec_name_entc
            )
        )

        field_region = (
            self.model_attributes.dim_region 
            if (field_region is None) 
            else field_region
        )

        # set the structure of the transformer codes
        regex_code_structure = (
            re.compile(f"{_MODULE_CODE_SIGNATURE}:(\D*):(.*$)")
            if not isinstance(regex_code_structure, re.Pattern)
            else regex_code_structure
        )

        # set some useful classes
        time_periods = sc.TimePeriods(self.model_attributes)
        regions_manager = sc.Regions(self.model_attributes)


        ##  SET PROPERTIES
        
        self.attribute_technology = attribute_technology
        self.attribute_transformer_kernel_code = attribute_transformer_kernel_code
        self.key_region = field_region
        self.key_time_period = time_periods.field_time_period
        self.key_transformer_kernel_code = attribute_transformer_kernel_code.key
        self.regex_code_structure = regex_code_structure
        self.regions_manager = regions_manager
        self.time_periods = time_periods

        return None



    def _initialize_baseline_inputs(self,
        df_inputs: Union[pd.DataFrame, None],
    ) -> None:
        """
        Initialize the baseline inputs dataframe based on the initialization 
            value of df_inputs. It not initialied, sets as None. Sets the 
            following properties:

            * self.baseline_inputs
            * self.inputs_raw
            * self.regions

        """

        # initialize
        baseline_inputs = None
        inputs_raw = None
        regions = None

        if isinstance(df_inputs, pd.DataFrame):
            # verify that certain keys are included
            sf.check_fields(
                df_inputs,
                [
                    self.key_region,
                    self.key_time_period
                ],
                msg_prepend = "Fields required in input data frame used to initialize TransformerKernels()"
            )

            
            # get regions
            regions = [
                x for x in self.regions_manager.all_regions
                if x in df_inputs[self.key_region].unique()
            ]
            
            if len(regions) == 0:
                raise RuntimeError(f"No valid regions found in input data frame `df_input`.")

            # build baseline inputs
            baseline_inputs = self._trfunc_baseline(
                df_inputs[
                    df_inputs[self.key_region]
                    .isin(regions)
                ]
                .reset_index(drop = True, ), 
                strat = None,
            ) 

        
        ##  SET PROPERTIES
        
        self.baseline_inputs = baseline_inputs
        self.inputs_raw = df_inputs
        self.regions = regions

        return None



    def _initialize_config(self,
        dict_config: Union[Dict[str, Any], None],
        code_baseline: str,
        key_baseline: str = _DICT_KEYS.get("baseline"),
        key_general: str = _DICT_KEYS.get("general"),
    ) -> None:
        """
        Define the configuration dictionary and paramter keys. Sets the 
            following properties:

            * self.config (configuration containing general and baseline)
            * self.key_* (keys)
            
        Function Arguments
        ------------------
        - dict_config: dictionary defining the configuration of (1) the baseline
            run and (2) general shared properties used across transforations. 

            * The "baseline" configuration dictionary can include the following 
                keys:
            
            * The "general" configuration dictionary can include the following 
                keys:

                * "categories_entc_max_investment_ramp": list of categories to 
                    apply self.vec_implementation_ramp_renewable_cap to with a 
                    maximum investment cap (implemented *after* turning on 
                    renewable target)
                * "categories_entc_pps_to_cap": list of power plant categories 
                    to prevent from new growth by capping MSP
                * "categories_entc_renewable": list of categories to tag as 
                    renewable for the Renewable Targets transformation (sets 
                    self.cats_renewable)
                * "n_tp_ramp": number of time periods to use to ramp up. If None 
                    or not specified, builds to full implementation by the final 
                    time period
                * "tp_0_ramp": last time period with no diversion from baseline 
                    strategy (baseline for implementation ramp)
                * "vir_renewable_cap_delta_frac": change (applied downward from 
                    "vir_renewable_cap_max_frac") in cap for for new technology
                    capacities available to build in time period while 
                    transitioning to renewable capacties. Default is 0.01 (will 
                    decline by 1% each time period after "tp_0_ramp")
                * "vir_renewable_cap_max_frac": cap for for new technology 
                    capacities available to build in time period while 
                    transitioning to renewable capacties; entered as a fraction 
                    of estimated capacity in "tp_0_ramp". Default is 0.05
            
        """

        ##  UPDATE CONFIG

        # start with default and overwrite as necessary
        config = get_dict_config_default(
            key_baseline = key_baseline,
            key_general = key_general,
        )

        if isinstance(dict_config, dict):
            config.dict_yaml.update(dict_config)


        ##  SET PARAMETERS

        self.code_baseline = code_baseline
        self.config = config
        self.key_config_alpha_logistic = "alpha_logistic"
        self.key_config_apply_renewable_target = "apply_renewable_target"
        self.key_config_baseline = key_baseline
        self.key_config_cats_entc_max_investment_ramp = "categories_entc_max_investment_ramp"
        self.key_config_cats_entc_pps_to_cap = "categories_entc_pps_to_cap"
        self.key_config_cats_entc_renewable = "categories_entc_renewable"
        self.key_config_dict_cats_inen_high_heat_to_frac = "categories_inen_high_heat_to_frac"
        self.key_config_frac_inen_high_temp_elec_hydg = "frac_inen_low_temp_elec"
        self.key_config_frac_inen_low_temp_elec = "frac_inen_low_temp_elec"
        self.key_config_general = key_general
        self.key_config_magnitude_lurf = "magnitude_lurf" # MUST be same as kwarg in _trfunc_baseline
        self.key_config_n_tp_ramp = "n_tp_ramp"
        self.key_config_scale_non_renewables_to_match_surplus_msp = "scale_non_renewables_to_match_surplus_msp"
        self.key_config_tp_0_ramp = "tp_0_ramp" 
        self.key_config_vec_implementation_ramp = "vec_implementation_ramp"
        self.key_config_vir_renewable_cap_delta_frac = "vir_renewable_cap_delta_frac"
        self.key_config_vir_renewable_cap_max_frac = "vir_renewable_cap_max_frac"
        self.key_config_window_logistic = "window_logistic"

        return None
    


    def _initialize_file_structure(self,
        attr_time_period: Union[str, pathlib.Path, pd.DataFrame, AttributeTable, None],
        dir_ingestion: Union[str, None] = None,
        id_str: Union[str, None] = None,
        regex_template_prepend: str = "sisepuede_run"
    ) -> None:
        """
        Intialize the SISEPUEDEFileStructure object and model_attributes object.
            Initializes the following properties:

            * self.file_struct
            * self.model_attributes

        Optional Arguments
        ------------------
        attr_time_period : Union[str, pathlib.Path, pd.DataFrame, AttributeTable, None]
            Optional time period attribute table to pass to model attributes for
            overwriting default. 
        dir_ingestion : Union[str, None]
            Directory containing templates for ingestion. The ingestion 
            directory should include subdirectories for each template class that 
            may be run, including:
                * calibrated: input variables that are calibrated for each
                    region and sector
                * demo: demo parameters that are independent of region (default
                    in quick start)
                * uncalibrated: preliminary input variables defined for each
                    region that have not yet been calibrated
            The calibrated and uncalibrated subdirectories require separate
                subdrectories for each region, each of which contains an input
                template for each
        id_str: Union[str, None]
            Optional id_str used to create AnalysisID (see ?AnalysisID for more 
            information on properties). Can be used to set outputs for a 
            previous ID/restore a session.
            * If None, creates a unique ID for the session (used in output file
                names)
        """

        self.file_struct = None
        self.model_attributes = None

        try:
            self.file_struct = sfs.SISEPUEDEFileStructure(
                attribute_time_period = attr_time_period,
                initialize_directories = False,
                logger = self.logger,
                regex_template_prepend = regex_template_prepend
            )

            self._log(
                f"Successfully initialized SISEPUEDEFileStructure.", 
                type_log = "info",
                warn_if_none = False,
            )

        except Exception as e:
            self._log(f"Error trying to initialize SISEPUEDEFileStructure: {e}", type_log = "error")
            raise RuntimeError()

        self.model_attributes = self.file_struct.model_attributes

        return None



    def _initialize_models(self,
        **kwargs,
    ) -> None:
        """
        Define model objects for use in variable access and base estimates. Sets
            the following properties:

            * self.model_afolu
            * self.model_circular_economy
            * self.model_enerprod
            * self.model_enercons
            * self.model_ippu
            * self.model_socioeconomic

        Existing models can be passed to as keyword arguments
        """

        ##  INITIALIZE MODELS

        # check for specification of a default run db
        fp_nemomod_temp_sqlite_db = kwargs.get(
            "fp_nemomod_temp_sqlite_db",
            self.file_struct.fp_sqlite_tmp_nemomod_intermediate,
        )

        models = sm.SISEPUEDEModels(
            self.model_attributes,
            allow_electricity_run = True,
            fp_julia = self.file_struct.dir_jl,
            fp_nemomod_reference_files = self.file_struct.dir_ref_nemo,
            fp_nemomod_temp_sqlite_db = fp_nemomod_temp_sqlite_db,
            initialize_julia = False,
            logger = self.logger,
        )


        ##  CHECK IF ANY MODELS ARE SPECIFIED IN KEYWORD ARGUMENTS
        
        # check AFOLU
        model_afolu = kwargs.get("model_afolu")
        if not is_sisepuede_model_afolu(model_afolu):
            model_afolu = models.model_afolu


        # check CircularEconomy
        model_circular_economy = kwargs.get("model_circular_economy")
        if not is_sisepuede_model_circular_economy(model_circular_economy):
            model_circular_economy = models.model_circecon
        
        # check Energy Consumption
        model_enercons = kwargs.get("model_enercons")
        if not is_sisepuede_model_nfp_energy(model_enercons):
            model_enercons = models.model_enercons
        
        # check Energy Production
        model_enerprod = kwargs.get("model_enerprod")
        if not is_sisepuede_model_fuel_production(model_enerprod):
            model_enerprod = models.model_enerprod

        # check IPPU
        model_ippu = kwargs.get("model_ippu")
        if not is_sisepuede_model_ippu(model_ippu):
            model_ippu = models.model_ippu
        
        # check Socioeconomic
        model_socioeconomic = kwargs.get("model_socioeconomic")
        if not is_sisepuede_model_socioeconomic(model_socioeconomic):
            model_socioeconomic = models.model_socioeconomic


        ##  SET PROPERTIES

        self.model_afolu = model_afolu
        self.model_circular_economy = model_circular_economy
        self.model_enerprod = model_enerprod
        self.model_enercons = model_enercons
        self.model_ippu = model_ippu
        self.model_socioeconomic = model_socioeconomic

        return None


    
    def _initialize_parameters(self,
    ) -> None:
        """
        Define key parameters for transformation. For keys needed to initialize
            and define these parameters, see ?self._initialize_config
    
        """
        # key header for vec_implementation_ramp
        key_vir = f"{self.key_config_general}.{self.key_config_vec_implementation_ramp}"

        # get parameters from configuration dictionary if specified
        (
            alpha_logistic,
            n_tp_ramp, 
            tp_0_ramp,  
            vir_renewable_cap_delta_frac,
            vir_renewable_cap_max_frac,
            window_logistic,
        ) = self.get_ramp_characteristics(
            alpha_logistic = self.config.get(
                f"{key_vir}.{self.key_config_alpha_logistic}",
            ),
            n_tp_ramp = self.config.get(
                f"{key_vir}.{self.key_config_n_tp_ramp}",
            ),
            tp_0_ramp = self.config.get(
                f"{key_vir}.{self.key_config_tp_0_ramp}",
            ),
            vir_renewable_cap_delta_frac = self.config.get(
                f"{self.key_config_general}.{self.key_config_vir_renewable_cap_delta_frac}",
            ),
            vir_renewable_cap_max_frac = self.config.get(
                f"{self.key_config_general}.{self.key_config_vir_renewable_cap_max_frac}",
            ),
            window_logistic = self.config.get(
                f"{key_vir}.{self.key_config_window_logistic}",
            ),
        )

        # check if baseline includes partial land use reallocation factor
        baseline_with_lurf = self.config.get(
            f"{self.key_config_baseline}.{self.key_config_magnitude_lurf}"
        ) 
        if sf.isnumber(baseline_with_lurf):
            baseline_with_lurf = baseline_with_lurf > 0.0


        ##  SET PROPERTIES

        self.alpha_logistic = alpha_logistic
        self.baseline_with_lurf = baseline_with_lurf
        self.n_tp_ramp = n_tp_ramp
        self.tp_0_ramp = tp_0_ramp
        self.vir_renewable_cap_delta_frac = vir_renewable_cap_delta_frac
        self.vir_renewable_cap_max_frac = vir_renewable_cap_max_frac
        self.window_logistic = window_logistic
        
        return None
    


    def _initialize_ramp(self,
    ) -> None: 
        """
        Initialize the ramp vector for implementing transformations. Sets the 
            following properties:

            * self.vec_implementation_ramp
        """

        # init some params
        n_tp_ramp = None
        tp_0_ramp = None
        alpha_logistic = None
        d = None
        window_logistic = None


        ##  TRY GETTING DETAILS FROM CONFIG

        vec_implementation_ramp = self.config.get(
            f"{self.key_config_general}.{self.key_config_vec_implementation_ramp}"
        )

        if isinstance(vec_implementation_ramp, dict):

            n_tp_ramp = vec_implementation_ramp.get("n_tp_ramp")
            tp_0_ramp = vec_implementation_ramp.get("tp_0_ramp")
            alpha_logistic = vec_implementation_ramp.get("alpha_logistic")
            d = vec_implementation_ramp.get("d")
            window_logistic = vec_implementation_ramp.get("window_logistic")
            
            # drive to default if invalid
            if sf.islistlike(window_logistic):
                if len(window_logistic) >= 2:
                    window_logistic = tuple(window_logistic[0:2])
                
                else:
                    window_logistic = None
                    self._log(
                        "Invalid specification of window_logistic in configuration file. Setting to default...",
                        type_log = "warning",
                    )
        

        # build the vector
        vec_implementation_ramp = self.build_implementation_ramp_vector(
            n_tp_ramp = n_tp_ramp,
            tp_0_ramp = tp_0_ramp,
            alpha_logistic = alpha_logistic,
            d = d,
            window_logistic = window_logistic,
        )
        

        ##  SET PROPERTIES

        self.vec_implementation_ramp = vec_implementation_ramp

        return None



    def _initialize_transformers(self,
    ) -> None:
        """
        Initialize all Transformer objects used to build transformations.

     
        Sets the following properties:

            * self.all_tkernels
            * self.all_tkernels_non_baseline
            * self.dict_tkernels
            * self.transformer_id_baseline
            * self._trfunc_***
        """

        attr_transformer_kernel_code = self.attribute_transformer_kernel_code
        all_tkernels = []

        dict_tkernels = {}



        ##################
        #    BASELINE    #
        ##################

        self.baseline = TransformerKernel(
            self.code_baseline, 
            self._trfunc_baseline_return, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.baseline)


        #################
        #    GENERAL    #
        #################

        ##  GNRL TRANSFORMERS
        
        self.gnrl_increase_urban_density = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:GNRL:INC_DENSITY_URBAN", 
            self._trfunc_gnrl_increase_density_urban,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.gnrl_increase_urban_density)



        ###############
        #    AFOLU    #
        ###############

        ##  AGRC TRANSFORMERS

        self.agrc_improve_rice_management = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:AGRC:DEC_CH4_RICE", 
            self._trfunc_agrc_improve_rice_management,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.agrc_improve_rice_management)


        self.agrc_decrease_exports = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:AGRC:DEC_EXPORTS", 
            self._trfunc_agrc_decrease_exports,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.agrc_decrease_exports)


        self.agrc_increase_crop_productivity = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:AGRC:INC_PRODUCTIVITY", 
            self._trfunc_agrc_increase_crop_productivity,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.agrc_increase_crop_productivity)


        self.agrc_reduce_supply_chain_losses = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:AGRC:DEC_LOSSES_SUPPLY_CHAIN", 
            self._trfunc_agrc_reduce_supply_chain_losses,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.agrc_reduce_supply_chain_losses)


        self._trfunc_agrc_target_residue_management = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:AGRC:TARGET_RESIDUE_MANAGEMENT", 
            self._trfunc_agrc_target_residue_management,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self._trfunc_agrc_target_residue_management)



        ##  FRST TRANSFORMERS

        self.frst_increase_deadwood_removals = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:FRST:TARGET_REMOVALS_DW", 
            self._trfunc_frst_increase_removals_deadwood,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.frst_increase_deadwood_removals, )


        self.frst_increase_sequestration = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:FRST:INCREASE_SEQUESTRATION", 
            self._trfunc_frst_increase_biomass_growth_rates,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.frst_increase_sequestration, )

        

        ##  LNDU TRANSFORMERS

        self.lndu_bound_classes = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:LNDU:BOUND_CLASSES", 
            self._trfunc_lndu_bound_class,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.lndu_bound_classes)


        self.lndu_expand_silvopasture = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:LNDU:INC_SILVOPASTURE", 
            self._trfunc_lndu_expand_silvopasture,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.lndu_expand_silvopasture)


        self.lndu_expand_sustainable_grazing = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:LNDU:DEC_SOC_LOSS_PASTURES", 
            self._trfunc_lndu_expand_sustainable_grazing,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.lndu_expand_sustainable_grazing)

        
        self.lndu_increase_pasture_productivity = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:LNDU:INC_PRODUCTIVITY_PASTURES", 
            self._trfunc_lndu_increase_pasture_productivity,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.lndu_increase_pasture_productivity)


        self.lndu_increase_reforestation = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:LNDU:INC_REFORESTATION", 
            self._trfunc_lndu_increase_reforestation,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.lndu_increase_reforestation)


        self.lndu_partial_reallocation = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:LNDU:PLUR", 
            self._trfunc_lndu_reallocate_land,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.lndu_partial_reallocation)


        self.lndu_stop_deforestation = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:LNDU:DEC_DEFORESTATION", 
            self._trfunc_lndu_stop_deforestation,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.lndu_stop_deforestation)


        self.lndu_stop_land_class_loss = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:LNDU:DEC_CLASS_LOSS", 
            self._trfunc_lndu_stop_land_use_class_loss,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.lndu_stop_land_class_loss)




        ##  LSMM TRANSFORMATIONS

        self.lsmm_improve_manure_management_cattle_pigs = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:LSMM:INC_MANAGEMENT_CATTLE_PIGS", 
            self._trfunc_lsmm_improve_manure_management_cattle_pigs,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.lsmm_improve_manure_management_cattle_pigs)


        self.lsmm_improve_manure_management_other = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:LSMM:INC_MANAGEMENT_OTHER", 
            self._trfunc_lsmm_improve_manure_management_other,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.lsmm_improve_manure_management_other)
        

        self.lsmm_improve_manure_management_poultry = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:LSMM:INC_MANAGEMENT_POULTRY", 
            self._trfunc_lsmm_improve_manure_management_poultry,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.lsmm_improve_manure_management_poultry)


        self.lsmm_increase_biogas_capture = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:LSMM:INC_CAPTURE_BIOGAS", 
            self._trfunc_lsmm_increase_biogas_capture,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.lsmm_increase_biogas_capture)


        
        ##  LVST TRANSFORMERS
      
        self.lvst_decrease_exports = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:LVST:DEC_EXPORTS", 
            self._trfunc_lvst_decrease_exports,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.lvst_decrease_exports)


        self.lvst_increase_productivity = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:LVST:INC_PRODUCTIVITY", 
            self._trfunc_lvst_increase_productivity,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.lvst_increase_productivity)


        self.lvst_reduce_enteric_fermentation = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:LVST:DEC_ENTERIC_FERMENTATION", 
            self._trfunc_lvst_reduce_enteric_fermentation,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.lvst_reduce_enteric_fermentation)


        self.lvst_shift_dietary_bounds = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:LVST:SHIFT_DIETARY_BOUNDS", 
            self._trfunc_lvst_shift_dietary_bounds,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.lvst_shift_dietary_bounds)
        


        ##  SOIL TRANSFORMERS
        
        self.soil_reduce_excess_fertilizer = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:SOIL:DEC_N_APPLIED", 
            self._trfunc_soil_reduce_excess_fertilizer,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.soil_reduce_excess_fertilizer)


        self.soil_reduce_excess_liming = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:SOIL:DEC_LIME_APPLIED", 
            self._trfunc_soil_reduce_excess_lime,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.soil_reduce_excess_liming)



        #######################################
        #    CIRCULAR ECONOMY TRANSFORMERS    #
        #######################################

        ##  TRWW TRANSFORMERS

        self.trww_increase_biogas_capture = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:TRWW:INC_CAPTURE_BIOGAS", 
            self._trfunc_trww_increase_biogas_capture,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.trww_increase_biogas_capture)


        self.trww_increase_septic_compliance = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:TRWW:INC_COMPLIANCE_SEPTIC", 
            self._trfunc_trww_increase_septic_compliance,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.trww_increase_septic_compliance)


        ##  WALI TRANSFORMERS
 
        self.wali_improve_sanitation_industrial = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:WALI:INC_TREATMENT_INDUSTRIAL", 
            self._trfunc_wali_improve_sanitation_industrial,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.wali_improve_sanitation_industrial)


        self.wali_improve_sanitation_rural = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:WALI:INC_TREATMENT_RURAL", 
            self._trfunc_wali_improve_sanitation_rural,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.wali_improve_sanitation_rural)


        self.wali_improve_sanitation_urban = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:WALI:INC_TREATMENT_URBAN", 
            self._trfunc_wali_improve_sanitation_urban,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.wali_improve_sanitation_urban)


        ##  WASO TRANSFORMERS

        self.waso_descrease_consumer_food_waste = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:WASO:DEC_CONSUMER_FOOD_WASTE",
            self._trfunc_waso_decrease_food_waste, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.waso_descrease_consumer_food_waste)


        self.waso_descrease_mcf_landfills = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:WASO:DEC_MCF_LANDFILLS",
            self._trfunc_waso_decrease_mcf_landfills, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.waso_descrease_mcf_landfills)
        
        
        self.waso_increase_anaerobic_treatment_and_composting = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:WASO:INC_ANAEROBIC_AND_COMPOST", 
            self._trfunc_waso_increase_anaerobic_treatment_and_composting, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.waso_increase_anaerobic_treatment_and_composting)


        self.waso_increase_biogas_capture = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:WASO:INC_CAPTURE_BIOGAS", 
            self._trfunc_waso_increase_biogas_capture, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.waso_increase_biogas_capture)


        self.waso_energy_from_biogas = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:WASO:INC_ENERGY_FROM_BIOGAS", 
            self._trfunc_waso_increase_energy_from_biogas, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.waso_energy_from_biogas)


        self.waso_energy_from_incineration = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:WASO:INC_ENERGY_FROM_INCINERATION", 
            self._trfunc_waso_increase_energy_from_incineration, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.waso_energy_from_incineration)


        self.waso_increase_landfilling = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:WASO:INC_LANDFILLING", 
            self._trfunc_waso_increase_landfilling, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.waso_increase_landfilling)

        
        self.waso_increase_recycling = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:WASO:INC_RECYCLING", 
            self._trfunc_waso_increase_recycling, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.waso_increase_recycling)


        #############################
        #    ENERGY TRANSFORMERS    #
        #############################

        ##  CCSQ

        self.ccsq_increase_air_capture = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:CCSQ:INC_CAPTURE", 
            self._trfunc_ccsq_increase_air_capture, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.ccsq_increase_air_capture)


        ##  ENFU

        self.enfu_adjust_exports = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:ENFU:ADJ_EXPORTS", 
            self._trfunc_enfu_adjust_exports,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.enfu_adjust_exports)


        self.enfu_adjust_prices = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:ENFU:ADJ_PRICES", 
            self._trfunc_enfu_adjust_prices,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.enfu_adjust_prices)



        ##  ENTC

        self.entc_clean_hydrogen = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:ENTC:TARGET_CLEAN_HYDROGEN", 
            self._trfunc_entc_clean_hydrogen, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.entc_clean_hydrogen)


        self.entc_increase_efficiency_fuel_production = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:ENTC:INCREASE_EFFICIENCY_FUEL_PROD", 
            self._trfunc_entc_increase_efficiency_fuel_production, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.entc_increase_efficiency_fuel_production)

        
        self.entc_least_cost = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:ENTC:LEAST_COST_SOLUTION", 
            self._trfunc_entc_least_cost, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.entc_least_cost)

        
        self.entc_reduce_transmission_losses = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:ENTC:DEC_LOSSES", 
            self._trfunc_entc_reduce_transmission_losses, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.entc_reduce_transmission_losses)


        self.entc_renewable_electricity = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:ENTC:TARGET_RENEWABLE_ELEC", 
            self._trfunc_entc_renewables_target, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.entc_renewable_electricity)


        ##  FGTV

        self.fgtv_maximize_flaring = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:FGTV:INC_FLARE", 
            self._trfunc_fgtv_maximize_flaring, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.fgtv_maximize_flaring)

        self.fgtv_minimize_leaks = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:FGTV:DEC_LEAKS", 
            self._trfunc_fgtv_minimize_leaks, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.fgtv_minimize_leaks)


        ##  INEN

        self.inen_fuel_switch_heat = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:INEN:SHIFT_FUEL_HEAT", 
            self._trfunc_inen_fuel_switch_low_and_high_temp,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.inen_fuel_switch_heat)

        
        self.inen_maximize_energy_efficiency = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:INEN:INC_EFFICIENCY_ENERGY", 
            self._trfunc_inen_maximize_efficiency_energy, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.inen_maximize_energy_efficiency)


        self.inen_maximize_production_efficiency = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:INEN:INC_EFFICIENCY_PRODUCTION", 
            self._trfunc_inen_maximize_efficiency_production, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.inen_maximize_production_efficiency)


        ##  SCOE

        self.scoe_decrease_heat_energy_demand = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:SCOE:DEC_DEMAND_HEAT", 
            self._trfunc_scoe_decrease_heat_energy_demand, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.scoe_decrease_heat_energy_demand)
                                

        self.scoe_fuel_switch_heat = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:SCOE:SHIFT_FUEL_HEAT", 
            self._trfunc_scoe_fuel_switch_heat, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.scoe_fuel_switch_heat)


        self.scoe_increase_efficiency_appliances = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:SCOE:INC_EFFICIENCY_APPLIANCE", 
            self._trfunc_scoe_increase_applicance_efficiency, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.scoe_increase_efficiency_appliances)


        self.scoe_increase_efficiency_heat = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:SCOE:INC_EFFICIENCY_HEAT", 
            self._trfunc_scoe_increase_heat_efficiency,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.scoe_increase_efficiency_heat)




        ###################
        #    TRNS/TRDE    #
        ###################

        self.trde_reduce_demand = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:TRDE:DEC_DEMAND", 
            self._trfunc_trde_reduce_demand, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.trde_reduce_demand)

        
        self.trns_electrify_light_duty_road = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:TRNS:SHIFT_FUEL_LIGHT_DUTY", 
            self._trfunc_trns_electrify_road_light_duty, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.trns_electrify_light_duty_road)

        
        self.trns_electrify_rail = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:TRNS:SHIFT_FUEL_RAIL", 
            self._trfunc_trns_electrify_rail, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.trns_electrify_rail)

        
        self.trns_fuel_switch_maritime = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:TRNS:SHIFT_FUEL_MARITIME", 
            self._trfunc_trns_fuel_switch_maritime, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.trns_fuel_switch_maritime)


        self.trns_fuel_switch_medium_duty_road = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:TRNS:SHIFT_FUEL_MEDIUM_DUTY", 
            self._trfunc_trns_fuel_switch_road_medium_duty, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.trns_fuel_switch_medium_duty_road)


        self.trns_increase_efficiency_electric = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:TRNS:INC_EFFICIENCY_ELECTRIC", 
            self._trfunc_trns_increase_efficiency_electric,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.trns_increase_efficiency_electric)


        self.trns_increase_efficiency_non_electric = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:TRNS:INC_EFFICIENCY_NON_ELECTRIC", 
            self._trfunc_trns_increase_efficiency_non_electric,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.trns_increase_efficiency_non_electric)


        self.trns_increase_occupancy_light_duty = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:TRNS:INC_OCCUPANCY_LIGHT_DUTY", 
            self._trfunc_trns_increase_occupancy_light_duty, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.trns_increase_occupancy_light_duty)


        self.trns_mode_shift_freight = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:TRNS:SHIFT_MODE_FREIGHT", 
            self._trfunc_trns_mode_shift_freight, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.trns_mode_shift_freight)


        self.trns_mode_shift_public_private = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:TRNS:SHIFT_MODE_PASSENGER", 
            self._trfunc_trns_mode_shift_public_private, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.trns_mode_shift_public_private)


        self.trns_mode_shift_regional = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:TRNS:SHIFT_MODE_REGIONAL", 
            self._trfunc_trns_mode_shift_regional, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.trns_mode_shift_regional)


        ###########################
        #    IPPU TRANSFORMERS    #
        ###########################

        self.ippu_demand_managment = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:IPPU:DEC_DEMAND", 
            self._trfunc_ippu_reduce_demand,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.ippu_demand_managment)


        self.ippu_reduce_cement_clinker = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:IPPU:DEC_CLINKER", 
            self._trfunc_ippu_reduce_cement_clinker,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.ippu_reduce_cement_clinker)


        self.ippu_reduce_hfcs = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:IPPU:DEC_HFCS", 
            self._trfunc_ippu_reduce_hfcs,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.ippu_reduce_hfcs)


        self.ippu_reduce_other_fcs = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:IPPU:DEC_OTHER_FCS", 
            self._trfunc_ippu_reduce_other_fcs,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.ippu_reduce_other_fcs)


        self.ippu_reduce_n2o = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:IPPU:DEC_N2O", 
            self._trfunc_ippu_reduce_n2o,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.ippu_reduce_n2o)


        self.ippu_reduce_pfcs = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:IPPU:DEC_PFCS", 
            self._trfunc_ippu_reduce_pfcs,
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.ippu_reduce_pfcs)


        ######################################
        #    CROSS-SECTOR TRANSFORMATIONS    #
        ######################################

        self.plfo_healthier_diets = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:PFLO:INC_HEALTHIER_DIETS", 
            self._trfunc_pflo_healthier_diets, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.plfo_healthier_diets)



        self.pflo_industrial_ccs = TransformerKernel(
            f"{_MODULE_CODE_SIGNATURE}:PFLO:INC_IND_CCS", 
            self._trfunc_pflo_industrial_ccs, 
            attr_transformer_kernel_code
        )
        all_tkernels.append(self.pflo_industrial_ccs)


        ## specify dictionary of transformations and get all transformations + baseline/non-baseline

        dict_tkernels.update(
            dict(
                (x.code, x) 
                for x in all_tkernels
                if x.code in attr_transformer_kernel_code.key_values
            )
        )
        all_tkernels = sorted(list(dict_tkernels.keys()))
        all_tkernels_non_baseline = [
            x for x in all_tkernels 
            if not dict_tkernels.get(x).baseline
        ]

        transformer_id_baseline = [
            x for x in all_tkernels 
            if x not in all_tkernels_non_baseline
        ]
        transformer_id_baseline = (
            transformer_id_baseline[0] 
            if (len(transformer_id_baseline) > 0) 
            else None
        )

        # get some other properties
        tr_tmp = dict_tkernels.get(all_tkernels[0])
        field_transformer_kernel_id = tr_tmp.field_transformer_kernel_id
        field_transformer_kernel_name = tr_tmp.field_transformer_kernel_name


        ##  SET ADDDITIONAL PROPERTIES

        self.all_tkernels = all_tkernels
        self.all_tkernels_non_baseline = all_tkernels_non_baseline
        self.dict_tkernels = dict_tkernels
        self.field_transformer_kernel_id = field_transformer_kernel_id
        self.field_transformer_kernel_name = field_transformer_kernel_name
        self.transformer_id_baseline = transformer_id_baseline

        return None
    


    def _initialize_uuid(self,
    ) -> None:
        """
        Initialize the following properties:
        
            * self.is_transformer_kernels
            * self._uuid
        """

        self.is_transformer_kernels = True
        self._uuid = _MODULE_UUID
        
        return None

    


    ################################################
    ###                                          ###
    ###    OTHER NON-TRANSFORMATION FUNCTIONS    ###
    ###                                          ###
    ################################################

    def bounded_real_magnitude(self,
        magnitude: Union[float, int],
        default: Union[float, int],
        bounds: Tuple = (0.0, 1.0),
    ) -> float:
        """
        Shortcut function to clean up a common operation; bounds magnitude
            if specify as a float, otherwise reverts to default
        """
        out = sf.bounded_real_magnitude(
            magnitude,
            default,
            bounds = bounds,
        )

        return out



    def build_implementation_ramp_vector(self,
        alpha_logistic: Union[float, None] = None,
        d: Union[float, int, None] = 0,
        n_tp_ramp: Union[int, None] = None,
        tp_0_ramp: Union[int, None] = None,
        window_logistic: Union[tuple, None] = None,
        **kwargs,
    ) -> np.ndarray:
        """
        Build the implementation ramp vector

        Function Arguments
        ------------------

        Keyword Arguments
        -----------------
        - n_tp_ramp: number of years to go from 0 to 1
        - tp_0_ramp: last time period without change from baseline
        - alpha_logistic: fraction of the ramp that is logistic 
            (1 - alpha_logistic is linear)
        - d: centroid for the logit 
        - window_logistic: window for the standard logit function
        **kwargs: passed to sisepuede.utilities._toolbox.ramp_vector()
        """
        
        # some init
        n_tp = len(self.time_periods.all_time_periods)

        # verify the values
        (
            alpha_logistic, 
            n_tp_ramp, 
            tp_0_ramp, 
            _, 
            _,
            window_logistic,
        ) = self.get_ramp_characteristics(
            alpha_logistic = alpha_logistic,
            n_tp_ramp = n_tp_ramp,
            tp_0_ramp = tp_0_ramp,
            window_logistic = window_logistic,
            **kwargs,
        )
        

        # verify types
        #alpha_logistic = 0.0 if not sf.isnumber(alpha_logistic) else alpha_logistic
        d = 0 if not sf.isnumber(d) else d
        #window_logistic = (-8, 8) if not isinstance(window_logistic, tuple) else window_logistic
 

        vec_out = sf.ramp_vector(
            n_tp, 
            alpha_logistic = alpha_logistic, 
            r_0 = tp_0_ramp,
            r_1 = tp_0_ramp + n_tp_ramp,
            window_logistic = window_logistic,
        )

        return vec_out
    


    def build_msp_cap_vector(self,
        vec_ramp: np.ndarray,
    ) -> np.ndarray:
        """Build the cap vector for MSP adjustments. Derived from 
            vec_implementation_ramp

        Function Arguments
		------------------
        vec_ramp : np.ndarray
            Implementation ramp vector to use. Will set cap at first non-zero 
            period

        Keyword Arguments
		-----------------
        """
        vec_out = np.array([
            (self.model_enerprod.drop_flag_tech_capacities if (x == 0) else 0) 
            for x in vec_ramp
        ])

        return vec_out
    


    def check_implementation_ramp(self,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None],
        df_input: Union[pd.DataFrame, None] = None,
    ) -> Union[np.ndarray, None]:
        """
        Check that vector `vec_implementation_ramp` ramp is the same length as 
            `df_input` and that it meets specifications for an implementation
            vector. If `df_input` is not specified, use `self.baseline_inputs`. 
        
        If anything fails, return `self.vec_implementation_ramp`.
        """

        # pull input dataframe
        df_input = (
            self.baseline_inputs 
            if not isinstance(df_input, pd.DataFrame)
            else df_input
        )

        # if dictionary, try to build as vector
        if isinstance(vec_implementation_ramp, dict):
            
            n_tp_ramp = vec_implementation_ramp.get("n_tp_ramp")
            tp_0_ramp = vec_implementation_ramp.get("tp_0_ramp")

            try:
                vec_implementation_ramp = self.build_implementation_ramp_vector(
                    **vec_implementation_ramp
                    #n_tp_ramp = n_tp_ramp,
                    #tp_0_ramp = tp_0_ramp,
                )

            except Exception as e:
                None
                

        out = tbg.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
            self,
        )

        return out
    


    def check_trns_fuel_switch_allocation_dict(self,
        dict_check: dict,
        dict_alternate: dict,
        input_keys_as_fuels: bool = True,
    ) -> bool:
        """
        Check to ensure that the fuel switching dictionary is specified 
            correctly
        """

        out = dict_alternate
        if isinstance(dict_check, dict):
            dict_check_out = self.model_attributes.get_valid_categories_dict(
                dict_check,
                self.model_attributes.subsec_name_enfu,
            )

            # convert to fuel fraction variables
            if input_keys_as_fuels: 
                dict_check_out = dict(
                    (
                        self.model_enercons
                        .dict_trns_fuel_categories_to_fuel_variables
                        .get(k)
                        .get("fuel_fraction"),
                        sf.scalar_bounds(v, (0, 1))
                    )
                    for (k, v) in dict_check_out.items()
                )
    

            if sum(dict_check_out.values()) == 1.0:
                out = dict_check_out
        
        return out
    


    def check_trns_tech_allocation_dict(self,
        dict_check: dict,
        dict_alternate: dict,
        sum_check: Union[str, None] = "eq",
    ) -> bool:
        """
        Check to ensure that the fuel switching dictionary is specified 
            correctly

        Keyword Arguments
        -----------------
        - sum_check: "eq" to force values to sum to to 1, "leq" to force leq 
            than 1. By default, always must be geq 0
        """

        out = dict_alternate
        if isinstance(dict_check, dict):
            dict_check_out = self.model_attributes.get_valid_categories_dict(
                dict_check,
                self.model_attributes.subsec_name_trns,
            )

            dict_check_out = dict(
                (k, sf.scalar_bounds(v, (0, 1)))
                for (k, v) in dict_check_out.items()
            )

            if isinstance(sum_check, str):

                return_dict = (sum_check == "eq") & (sum(dict_check_out.values()) == 1.0)
                return_dict = (sum_check == "leq") & (sum(dict_check_out.values()) <= 1.0)
                if return_dict:
                    out = dict_check_out
        
        return out
    


    def get_entc_cats_max_investment_ramp(self,
        cats_entc_max_investment_ramp: Union[List[str], None] = None,
    ) -> List[str]:
        """
        Set categories to which a cap on maximum investment is applied in the 
            renewables target shift.  If dict_config is None, uses self.config.
        
        Keyword Arguments
        -----------------
        - cats_entc_max_investment_ramp: list of categories to apply a maximum
            investment capacity to
        """

        cats_entc_max_investment_ramp = (
            self.model_attributes.get_valid_categories(
                cats_entc_max_investment_ramp,
                self.model_attributes.subsec_name_entc,
            )
            if sf.islistlike(cats_entc_max_investment_ramp)
            else self.config.get(
                f"{self.key_config_general}.{self.key_config_cats_entc_max_investment_ramp}",
                return_on_none = [],
            )
        )

        if not sf.islistlike(cats_entc_max_investment_ramp):
            cats_entc_max_investment_ramp = []
        
        return cats_entc_max_investment_ramp
    


    def get_entc_cats_renewable(self,
        cats_renewable: Union[List[str], None] = None,
        key_renewable_default: str = "renewable_default",
    ) -> List[str]:

        # 1. filter if specified as a list
        if sf.islistlike(cats_renewable):
            cats_renewable = self.model_attributes.get_valid_categories(
                cats_renewable,
                self.model_attributes.subsec_name_entc,
            )
            cats_renewable = (
                None 
                if len(cats_renewable) == 0 
                else cats_renewable
            )

        # 2. if the input isn't listlike, try config
        if not sf.islistlike(cats_renewable):
            cats_renewable = self.config.get(
                f"{self.key_config_general}.{self.key_config_cats_entc_renewable}"
            )
            
            # if a list is returned, filter categories
            if cats_renewable is not None:
                cats_renewable = self.model_attributes.get_valid_categories(
                    cats_renewable,
                    self.model_attributes.subsec_name_entc,
                )

        # 3. finally, if not specified in config, shift to attribute default
        if not sf.islistlike(cats_renewable):
            cats_renewable = self.model_attributes.filter_keys_by_attribute(
                self.model_attributes.subsec_name_entc,
                {key_renewable_default: 1}
            )

        return cats_renewable
    
   

    def get_entc_dict_renewable_target_msp(self,
        cats_renewable: Union[List[str], None], 
        dict_entc_renewable_target_msp: dict,
    ) -> List[str]:
        """
        Set any targets for renewable energy categories. Relies on 
            cats_renewable to verify keys in renewable_target_entc
        
        Keyword Arguments
        -----------------
        - dict_config: dictionary mapping input configuration arguments to key 
            values. Must include the following keys:

            * dict_entc_renewable_target_msp: dictionary of renewable energy
                categories mapped to MSP targets under the renewable target
                transformation
        """
        dict_entc_renewable_target_msp = (
            {}
            if not isinstance(dict_entc_renewable_target_msp, dict)
            else dict(
                (k, v) for k, v in dict_entc_renewable_target_msp.items() 
                if (k in cats_renewable) and (sf.isnumber(v))
            )
        )

        return dict_entc_renewable_target_msp
    


    def get_inen_parameters(self,
        dict_cats_inen_high_heat_to_frac: Union[List[str], None] = None,
    ) -> List[str]:
        """
        Get INEN parameters for the implementation of transformations. Returns a 
            tuple with the following elements (dictionary keys, if present, are 
            shown within after comments; otherwise, calculated internally):

            (
                dict_cats_inen_high_heat_to_frac, # key "categories_inen_high_heat",
                cats_inen_not_high_heat,
            )
        
        If dict_config is None, uses self.config.

        NOTE: Requires keys in dict_config to set. If not found, will set the 
            following defaults:
                * dict_cats_inen_high_heat_to_frac: {
                    "cement": 0.88,
                    "chemicals": 0.5, 
                    "glass": 0.88, 
                    "lime_and_carbonite": 0.88, 
                    "metals": 0.92,
                    "paper": 0.18, 
                }
                * cats_inen_not_high_heat: derived from INEN Fuel Fraction 
                    variables and cats_inen_high_heat (complement)
                * frac_inen_high_temp_elec_hydg: (electrification and hydrogen
                    potential fractionation of industrial energy demand, 
                    targeted at high temperature demands: 50% of 1/2 of 90% of 
                    total INEN energy demand for each fuel)
                * frac_inen_low_temp_elec: 0.95*0.45 (electrification potential 
                    fractionation of industrial energy demand, targeted at low 
                    temperature demands: 95% of 1/2 of 90% of total INEN energy 
                    demand)
            
            The value of `frac_inen_shift_denom` is 
                frac_inen_low_temp_elec + 2*frac_inen_high_temp_elec_hydg


        Keyword Arguments
        -----------------
        - cats_inen_high_heat: optional specification of INEN categories that 
            include high heat 
        """


        attr_industry = self.model_attributes.get_attribute_table(
            self.model_attributes.subsec_name_ippu
        )


        ##  GET INEN HIGH HEAT CATEGORIES

        key =  f"{self.key_config_general}.{self.key_config_dict_cats_inen_high_heat_to_frac}"
        default_cats_inen_high_heat = get_dict_config_default()
        default_cats_inen_high_heat = default_cats_inen_high_heat.get(key)
        
        
        #
        dict_cats_inen_high_heat = (
            self.config.get(key)
            if not isinstance(dict_cats_inen_high_heat_to_frac, dict)
            else self.model_attributes.get_valid_categories_dict(
                dict_cats_inen_high_heat_to_frac,
                self.model_attributes.subsec_name_ippu
            )
        )

        if dict_cats_inen_high_heat is None:
            dict_cats_inen_high_heat = default_cats_inen_high_heat
       

        ##  GET INEN LOW AND MEDIUM HEAT CATEGORIES

        modvars_inen_fuel_switching = tbe.transformation_inen_shift_modvars(
            None,
            None,
            None,
            self.model_attributes,
            return_modvars_only = True
        )
        cats_inen_fuel_switching = set({})
        for modvar in modvars_inen_fuel_switching:
            cats_inen_fuel_switching = cats_inen_fuel_switching | set(self.model_attributes.get_variable_categories(modvar))

        cats_inen_not_high_heat = sorted(list(cats_inen_fuel_switching - set(dict_cats_inen_high_heat.keys()))) 

        """
        # fraction of energy that can be moved to electric/hydrogen, representing high heat transfer
        frac_inen_high_temp_elec_hydg = (
            self.config
            .get(
                f"{self.key_config_general}.{self.key_config_frac_inen_high_temp_elec_hydg}"
            )
        )
        if not sf.isnumber(frac_inen_high_temp_elec_hydg):
            tp = str(frac_inen_high_temp_elec_hydg)'
            msg = f"Invalid specification of '{self.key_config_frac_inen_high_temp_elec_hydg}' in configuration:
            type must of float, not {tp}. Check the configuration file used to initialize the
            Transformers object.
            "
            raise TypeError(tp)


        # fraction of energy that can be moved to electric, representing low heat transfer
        frac_inen_low_temp_elec = (
            self.config
            .get(
                f"{self.key_config_general}.{self.key_config_frac_inen_low_temp_elec}"
            )
        )
        if not sf.isnumber(frac_inen_low_temp_elec):
            tp = str(frac_inen_low_temp_elec)'
            msg = f"Invalid specification of '{self.frac_inen_low_temp_elec}' in configuration:
            type must of float, not {tp}. Check the configuration file used to initialize the
            Transformers object.
            "
            raise TypeError(tp)

        # shift denominator
        frac_inen_shift_denom = frac_inen_low_temp_elec + frac_inen_high_temp_elec_hydg
        """
        
        # setup return
        tup_out = (
            dict_cats_inen_high_heat,
            cats_inen_not_high_heat,
            #frac_inen_high_temp_elec_hydg,
            #frac_inen_low_temp_elec,
            #frac_inen_shift_denom,
        )
        
        return tup_out



    def get_ramp_characteristics(self,
        alpha_logistic: Union[float, None] = None,
        n_tp_ramp: Union[int, None] = None,
        tp_0_ramp: Union[int, None] = None,
        vir_renewable_cap_delta_frac: Union[float, None] = None,
        vir_renewable_cap_max_frac: Union[float, None] = None,
        window_logistic: Union[float, None] = None,
    ) -> List[str]:
        """Get parameters for the implementation of transformations. Returns a 
            tuple with the following elements:

            (
                alpha_logistic,
                n_tp_ramp,
                tp_0_ramp, 
                vir_renewable_cap_delta_frac,
                vir_renewable_cap_max_frac,
                window_logistic,
            )
        
        If dict_config is None, uses self.config.

        NOTE: Requires those keys in dict_config to set. If not found, will set
            the following defaults:
                * tp_0_ramp: current year (computational run time) + 2
                * n_tp_ramp: n_tp - t0_ramp - 1 (ramps to 1 at final time 
                    period)

        Keyword Arguments
        -----------------
        n_tp_ramp : Union[int, None]
            Number of time periods to increase to full implementation. If None, 
            defaults to final time period
        tp_0_ramp : Union[int, None]
            First time period of ramp (last == 0)
        """

        ##  FORMAT n_tp AND tp_0_ramp

        n_tp = len(self.time_periods.all_time_periods)
        
        # set y0 default if not specified correctly
        if not sf.isnumber(tp_0_ramp, integer = True):

            year_0_ramp = dt.datetime.now().year + 2
            tp_0_ramp = self.time_periods.year_to_tp(year_0_ramp)

            if tp_0_ramp is None:
                msg = f"Error setting default time period: year {year_0_ramp} undefined. Explicitly specify tp_0_ramp in Transformers"
                raise RuntimeError(msg)

        # ensure it's in the set of defined time periods
        tp_0_ramp = self.time_periods.get_closest_time_period(tp_0_ramp)

        # shift by 2--1 to account for baseline having no uncertainty, 1 for py reindexing
        default_tp_ramp = n_tp - tp_0_ramp - 1
        n_tp_ramp = (
            default_tp_ramp
            if not sf.isnumber(n_tp_ramp, integer = True)
            else min(default_tp_ramp, n_tp_ramp)
        )


        ##  CHECK alpha_logistic AND window_logistic

        alpha_logistic = (
            _DEFAULT_VALUE_VIR_ALPHA_LOGISTIC 
            if not sf.isnumber(alpha_logistic)
            else min(max(alpha_logistic, 0.0), 1.0)
        )
        
        # verify logistic window
        check_wl = isinstance(window_logistic, (tuple, list, np.ndarray))
        check_wl &= (len(window_logistic) == 2) if check_wl else False
        check_wl &= (
            sf.isnumber(window_logistic[0]) and sf.isnumber(window_logistic[1])
            if check_wl
            else False
        )
        check_wl &= (
            (window_logistic[0] < window_logistic[1])
            if check_wl
            else False
        )

        window_logistic = (
            _DEFAULT_VALUE_VIR_WINDOW_LOGISTIC
            if not check_wl
            else window_logistic
        )



        ##  GET PARAMETERS USED TO MODIFY MSPs IN CONJUNCTION WITH vec_implementation_ramp

        #
        # HEREHERE: check that these could be better specified
        # get VIR (get_vir_max_capacity) delta_frac
        #   - default_vir_renewable_cap_delta_frac = 0.01

        vir_renewable_cap_delta_frac = (
            _DEFAULT_VALUE_VIR_RENEWABLE_CAP_DELTA_FRAC
            if not sf.isnumber(vir_renewable_cap_delta_frac)
            else vir_renewable_cap_delta_frac
        )
        vir_renewable_cap_delta_frac = float(sf.vec_bounds(vir_renewable_cap_delta_frac, (0.0, 1.0)))

        # get VIR (get_vir_max_capacity) max_frac
        #   - default_vir_renewable_cap_max_frac = 0.05
        vir_renewable_cap_max_frac = (
            _DEFAULT_VALUE_VIR_RENEWABLE_CAP_MAX_FRAC
            if not sf.isnumber(vir_renewable_cap_max_frac)
            else vir_renewable_cap_max_frac
        )
        vir_renewable_cap_max_frac = float(sf.vec_bounds(vir_renewable_cap_max_frac, (0.0, np.inf)))


        ##  SET OUTPUT

        tup_out = (
            alpha_logistic,
            n_tp_ramp,
            tp_0_ramp,
            vir_renewable_cap_delta_frac,
            vir_renewable_cap_max_frac, 
            window_logistic,
        )

        return tup_out

        

    def get_tkernel(self,
        transformer_kernel: Union[int, str, None],
        return_code: bool = False,
    ) -> None:
        """
        Get `transformer_kernel` based on TransformerKernel code, id, or name
        
        If strat is None or an invalid valid of strat is entered, returns None; 
            otherwise, returns the Transformer object. 

            
        Function Arguments
        ------------------
        - transformer: transformer_id, transformer name, or transformer code to 
            use to retrieve sc.Trasnformation object
            
        Keyword Arguments
        ------------------
        - return_code: set to True to return the transformer code only
        """

        # skip these types
        is_int = sf.isnumber(transformer_kernel, integer = True)
        return_none = not is_int
        return_none &= not isinstance(transformer_kernel, str)
        if return_none:
            return None

        # Transformer objects are tied to the attribute table, so these field maps work
        dict_id_to_code = self.attribute_transformer_kernel_code.field_maps.get(
            f"{self.field_transformer_kernel_id}_to_{self.attribute_transformer_kernel_code.key}"
        )
        dict_name_to_code = self.attribute_transformer_kernel_code.field_maps.get(
            f"{self.field_transformer_kernel_name}_to_{self.attribute_transformer_kernel_code.key}"
        )

        # check strategy by trying both dictionaries
        if isinstance(transformer_kernel, str):
            code = (
                transformer_kernel
                if transformer_kernel in self.attribute_transformer_kernel_code.key_values
                else dict_name_to_code.get(transformer_kernel)
            )
        
        elif is_int:
            code = dict_id_to_code.get(transformer_kernel)

        # check returns
        if code is None:
            return None

        if return_code:
            return code


        out = self.dict_tkernels.get(code)
        
        return out
    


    def get_tkernel_codes_by_sector(self,
        key_other: str = "other",
    ) -> dict:
        """Map transformers to the sector they are associated with (by code). If
            not associated with any sector, adds to `key_other` key
        """
        
        attribute_sectors = self.model_attributes.get_sector_attribute_table()
        dict_out = dict(
            (
                attribute_sectors.get_attribute(x, "sector"), 
                []
            ) 
            for x in attribute_sectors.key_values
        )
        
        # add other key
        dict_out.update({key_other: []})
        
        
        # check all transformer codes
        for code in self.all_tkernels:
            
            # try to match the code; skip baseline
            code_match = self.regex_code_structure.match(code)
            if code_match is None:
                continue 
            
            # pull matching component and try to get the secod
            subsec = code_match.groups()[0]
            sec = self.model_attributes.get_subsector_attribute(subsec, "sector")
            sec = key_other if sec is None else sec

            dict_out.get(sec).append(code)
        
        
        return dict_out
    


    def get_tkernel_variable_fields(self,
        error_thresh: float = 10**(-3), 
        field_sample_group: str = "sample_group",
        field_tkernel_code: str = _FIELD_TRANSFORMER_KERNEL_CODE,
        field_variable: str = "variable",
        field_variable_field: str = "variable_field",
        include_all_variable_fields_by_modvar: bool = False, 
        include_sample_group: bool = True,
    ) -> pd.DataFrame:
        """Map transformer code to variable fields and variable that are 
            modified by the transformer. Creates a DataFrame map with the 
            following columns:

            field_sample_group:         Optional field storing a sample group.
                                            Sample groups are defined by all 
                                            variable fields that share 
                                            transformer kernel codes. In 
                                            general, a variable is only 
                                            affected by one transformer, but 
                                            there are some cases of overlap. 
            field_tkernel_code:         Field storing the transformer kernel 
                                            code.
            field_variable:             Field storing the SISEPUEDE variable 
                                            name associated with the variable 
                                            field that responds to the 
                                            transformer
            field_variable_field:       Field storing the variable field that 
                                            responds to the transformer 
                                            specified in field_tkernel_code.

        Keyword Arguments
        -----------------
        error_thresh : float
            Threshold for determining equality; values with a normalized error 
            less than this (i.e., eps < |1 - x_0/x_i| for x_0 baseline and x_i 
            transformed) will be considered equal
        field_sample_group : str
            Field storing the sample group
        field_tkernel_code : str
            Field storing the transformer code
        field_variable : str
            Field name for SISEPUEDE variable
        field_variable_field : str
            Field name for SISEPUEDE variable field
        include_all_variable_fields_by_modvar : bool
            * true:     include all the variable fields associated with model 
                        variables
            * false:    include onlny the variable fields that vary
        include_sample_group : bool
            
        """

        # initialize the output dataframe
        df_out = []
        
        # baseline to which others are compared
        df_base = self.baseline()
        matt = self.model_attributes
        fields_compare = matt.all_variable_fields_input

        # iterate through codes
        for code in self.all_tkernels:
            # skip baseline
            if code == self.code_baseline: continue

            # get current transformer and run
            tr_cur = self.get_tkernel(code)
            df_cur = tr_cur()


            vec_dist = (
                np.abs(
                    1 - np.nan_to_num(
                        df_cur[fields_compare]/df_base[fields_compare],
                        nan = 1.0,
                        posinf = 0.0,
                    )
                )
                .max(axis = 0, )
            )
            
            w = np.where(vec_dist >= error_thresh)[0]

            # nothing add
            if len(w) == 0: continue
            

            # otherwise, add too rows
            fields_change = [fields_compare[x] for x in w]
            modvars = [
                matt.get_variable(
                    matt.dict_variable_fields_to_model_variables.get(x)
                )
                for x in fields_change
            ]
            modvar_names = [x.name for x in modvars]

            # if not including all fields by modvar, build the DataFrame and move on
            if not include_all_variable_fields_by_modvar: 
                df_out_cur = pd.DataFrame(
                    {
                        field_tkernel_code: [code for x in range(len(fields_change))],
                        field_variable: modvar_names,
                        field_variable_field: fields_change
                    }
                )
                df_out.append(df_out_cur, )

                continue
            
            # otherwise, use the available names to build a dataframe
            mvs = sorted(list(set(modvar_names)))
            
            for mv in mvs:
                mv = matt.get_variable(mv)
                df_out_cur = pd.DataFrame(
                    {
                        field_tkernel_code: [code for x in mv.fields],
                        field_variable: [mv.name for x in mv.fields],
                        field_variable_field: mv.fields
                    }
                )

                df_out.append(df_out_cur, )

        # create output dataframe
        df_out = sf._concat_df(df_out, )
        
        return df_out
    


    def get_vectors_for_ramp_and_cap(self,
        categories_entc_max_investment_ramp: Union[List[str], None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
        **kwargs,
    ) -> Tuple: 
        """
        Get ramp vector and associated vectors for capping, including (in order)

            * dict_entc_renewable_target_cats_max_investment
            * vec_implementation_ramp
            * vec_implementation_ramp_renewable_cap
            * vec_msp_resolution_cap
        
        Keyword Arguments
        -----------------
        - categories_entc_max_investment_ramp: categories to cap investments in
        - vec_implementation_ramp: optional vector specifying the implementation
            scalar ramp for the transformation. If None, defaults to a uniform 
            ramp that starts at the time specified in the configuration.
        """

        # get the implementation ramp
        if vec_implementation_ramp is None:
            vec_implementation_ramp = self.build_implementation_ramp_vector(**kwargs)

        # build renwewable cap for MSP
        vec_implementation_ramp_renewable_cap = self.get_vir_max_capacity(vec_implementation_ramp)
        vec_msp_resolution_cap = self.build_msp_cap_vector(vec_implementation_ramp)

        # get max investment ramp categories 
        cats_entc_max_investment_ramp = self.get_entc_cats_max_investment_ramp(
            cats_entc_max_investment_ramp = categories_entc_max_investment_ramp,
        )

        dict_entc_renewable_target_cats_max_investment = dict(
            (
                x, 
                {
                    "vec": vec_implementation_ramp_renewable_cap,
                    "type": "scalar"
                }
            ) for x in cats_entc_max_investment_ramp
        )
        
        
        ##  RETURN AS TUPLE

        tuple_out = (
            dict_entc_renewable_target_cats_max_investment,
            vec_implementation_ramp,
            vec_implementation_ramp_renewable_cap,
            vec_msp_resolution_cap,
        )

        return tuple_out
    
    

    def get_vir_max_capacity(self,
        vec_implementation_ramp: np.ndarray,
        delta_frac: Union[float, None] = None,
        dict_values_to_inds: Union[Dict, None] = None,
        max_frac: Union[float, None] = None,
    ) -> np.ndarray:
        """Build a new value for the max_capacity based on 
            vec_implementation_ramp.
        
        Starts with max_frac of a technicology's maximum residual capacity in 
            the first period when vec_implementation_ramp != 0, then declines by
            delta_frac the specified number of time periods. Ramp down a cap 
            based on the renewable energy target.

        Function Arguments
        ------------------
        vec_implementation_ramp: vector of lever implementation ramp to use as
            reference

        Keyword Arguments
        -----------------
        delta_frac : Union[float, None]
            Delta to apply at each time period after the first time non-0 
            vec_implementation_ramp time_period. Defaults to 
            self.vir_renewable_cap_delta_frac if unspecified
        dict_values_to_inds : Union[Dict, None]
            Optional dictionary mapping a value to row indicies to pass the 
            value to. Can be used, for example, to provide a cap on new 
            investments in early time periods. 
        max_frac : Union[float, None]
            Fraction of maximum residual capacity to use as cap in first time 
            period where vec_implementation_ramp > 0. Defaults to
            self.vir_renewable_cap_max_frac if unspecified
        """

        delta_frac = (
            self.vir_renewable_cap_delta_frac
            if not sf.isnumber(delta_frac)
            else float(sf.vec_bounds(delta_frac, (0.0, 1.0)))
        )
        max_frac = (
            self.vir_renewable_cap_max_frac
            if not sf.isnumber(max_frac)
            else float(sf.vec_bounds(max_frac, (0.0, np.inf)))
        )

        vec_implementation_ramp_max_capacity = np.ones(len(vec_implementation_ramp))
        i0 = None

        for i in range(len(vec_implementation_ramp)):
            if vec_implementation_ramp[i] == 0:
                vec_implementation_ramp_max_capacity[i] = -999
            else:
                i0 = i if (i0 is None) else i0
                vec_implementation_ramp_max_capacity[i] = max(max_frac - delta_frac*(i - i0), 0.0)


        if isinstance(dict_values_to_inds, dict):
            for k in dict_values_to_inds.keys():
                np.put(vec_implementation_ramp_max_capacity, dict_values_to_inds.get(k), k)

        return vec_implementation_ramp_max_capacity 



    def _log(self,
        msg: str,
        type_log: str = "log",
        **kwargs
    ) -> None:
        """
        Clean implementation of sf._optional_log in-line using default logger. See ?sf._optional_log for more information

        Function Arguments
        ------------------
        - msg: message to log

        Keyword Arguments
        -----------------
        - type_log: type of log to use
        - **kwargs: passed as logging.Logger.METHOD(msg, **kwargs)
        """
        sf._optional_log(
            self.logger, 
            msg, 
            type_log = type_log, 
            **kwargs
        )

        return None
    


    def _trfunc_support_entc_change_msp_max(self,
        df_input: Union[pd.DataFrame, None],
        cats_to_cap: Union[List[str], None],
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
        vec_msp_resolution_cap: Union[np.ndarray, Dict[str, int], None] = None,
        **kwargs,
    ) -> pd.DataFrame:
        """Implement a transformation for the baseline to resolve constraint
            conflicts between TotalTechnologyAnnualActivityUpperLimit/
            TotalTechnologyAnnualActivityLowerLimit if MinShareProduction is 
            Specified. 

        This transformation will turn on the MSP Max method in EnergyProduction,
            which will cap electric production (for a given technology) at the 
            value estimated for the last non-engaged time period. 
            
        E.g., suppose a technology has the following estimated electricity 
            production (estimated endogenously and excluding demands for ENTC) 
            and associated value of msp_max (stored in the "Maximum Production 
            Increase Fraction to Satisfy MinShareProduction Electricity" 
            SISEPUEDE model variable):

            time_period     est. production     msp_max
                            implied by MSP     
            -----------     ---------------     -------
            0               10                  -999
            1               10.5                -999
            2               11                  -999
            3               11.5                -999
            4               12                  0
            .
            .
            .
            n - 2           23                  0
            n - 1           23.1                0

            Then the MSP for this technology would be adjusted to never exceed 
            the value of 11.5, which was found at time_period 3. msp_max = 0
            means that a 0% increase is allowable in the MSP passed to NemoMod,
            so the specified MSP trajectory (which is passed to NemoMod) is 
            adjusted to reflect this change.
        
        NOTE: Only the *first value* after that last non-specified time period
            affects this variable. Using the above table as an example, entering 
            0 in time_period 4 and 1 in time_period 5 means that 0 is used for 
            all time_periods on and after 4.
        

        Function Arguments
        ------------------

        Keyword Arguments
        -----------------
        - df_input: data frame containing trajectories to modify
        - cats_to_cap: list of categories to cap using the transformation
            implementation vector self.vec_implementation_ramp. If None, 
            defaults to pp_hydropower
        - strat: strategy number to pass
        - vec_implementation_ramp: optional vector specifying the implementation
            scalar ramp for the transformation. If None, defaults to a uniform 
            ramp that starts at the time specified in the configuration.
        - vec_msp_resolution_cap: MSP cap for renewables
        - **kwargs: passed to ade.transformations_general()
        """
       
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        # CHECK CATEGORIES TO CAP

        cats_to_cap = [] if not sf.islistlike(cats_to_cap) else cats_to_cap
        cats_to_cap = [x for x in self.attribute_technology.key_values if x in cats_to_cap]
        if len(cats_to_cap) == 0:
            return df_input

        # build dictionary if valid
        dict_cat_to_vector = (
            dict(
                (x, vec_msp_resolution_cap)
                for x in cats_to_cap
            )
            if sf.islistlike(vec_msp_resolution_cap)
            else {}
        )



        # USE CHANGE MSP MAX TRANSFORMATION FUNCTION

        df_out = tbe.transformation_entc_change_msp_max(
            df_input,
            dict_cat_to_vector,
            self.model_enerprod,
            drop_flag = self.model_enerprod.drop_flag_tech_capacities,
            field_region = self.key_region,
            vec_ramp = vec_implementation_ramp,
            strategy_id = strat,
            **kwargs
        )
 
        return df_out





    ##################################################
    ###                                            ###
    ###    BEGIN DEFINING TRANSFORMER FUNCTIONS    ###
    ###                                            ###
    ##################################################

    ##########################################################
    #    BASELINE - TREATED AS TRANSFORMATION TO INPUT DF    #
    ##########################################################
    """
    NOTE: needed for certain modeling approaches; e.g., preventing new hydro 
        from being built. The baseline can be preserved as the input DataFrame 
        by the Transformer as a passthrough (e.g., return input DataFrame) 

    NOTE: modifications to input variables should ONLY affect IPPU variables
    """

    def _trfunc_baseline(self,
        df_input: pd.DataFrame,
        apply_renewable_target: Union[bool, None] = None,
        categories_entc_max_investment_ramp: Union[List[str], None] = None,
        categories_entc_pps_to_cap: Union[List[str], None] = None,
        categories_entc_renewable: Union[List[str], None] = None,
        dict_entc_renewable_target_msp_baseline: dict = {},
        magnitude_lurf: Union[float, None] = None,
        scale_non_renewables_to_match_surplus_msp: Union[bool, None] = None,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """
        Implement the "Baseline" from which other transformations deviate 
            (pass through)

        Function Arguments
        ------------------
        - df_input: input dataframe

        Keyword Arguments
        -----------------
        apply_renewable_target : bool
            Apply a renewable energy target? If False, no renewable target
            variables will be used. 
        - categories_entc_max_investment_ramp: categories to cap investments in
        - categories_entc_pps_to_cap: ENTC categories to cap at current levels 
            when projecting minimum share of production (MSP) forward.
        - categories_entc_renewable: power plant energy technologies considered
            renewable. If nothing is specified, then defaults to ENTC attribute 
            table specification in field "renewable_default"
        - dict_entc_renewable_target_msp_baseline: optional dictionary to 
            specify minium share of production targets for renewables under the
            base case.
        - magnitude_lurf: magnitude of the land use reallocation factor under
            baseline
        scale_non_renewables_to_match_surplus_msp : bool
            Scale renewables if applying a baseline target? 
        - vec_implementation_ramp: optional vector specifying the implementation
            scalar ramp for the transformation. If None, defaults to a uniform 
            ramp that starts at the time specified in the configuration.
        """

        # clean production scalar so that they are always 1 in the first time period
        #df_out = tbg.prepare_demand_scalars(
        #    df_input,
        #    self.model_ippu.modvar_ippu_scalar_production,
        #    self.model_attributes,
        #    key_region = self.key_region,
        #)
        df_out = df_input.copy()


        ##  GET SOME PARAMETERS

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )
        
        # renewable categories
        categories_entc_renewable = self.get_entc_cats_renewable(
            categories_entc_renewable, 
        )

        # power plant categories to cap
        categories_entc_pps_to_cap = self.config.get(
            f"{self.key_config_general}.{self.key_config_cats_entc_pps_to_cap}",
        )

        # target magnitude of the land use reallocation factor
        if not sf.isnumber(magnitude_lurf):
            magnitude_lurf = self.config.get(
                f"{self.key_config_baseline}.{self.key_config_magnitude_lurf}",
                return_on_none = 0.0,
            )
            
        magnitude_lurf = self.bounded_real_magnitude(magnitude_lurf, 0.0)


        ##  RENEWABLE TARGETS

        if apply_renewable_target is not None:
            apply_renewable_target = self.config.get(
                f"{self.key_config_baseline}.{self.key_config_apply_renewable_target}",
                return_on_none = True,
            )

        # scale?
        if scale_non_renewables_to_match_surplus_msp is None:
            scale_non_renewables_to_match_surplus_msp = self.config.get(
                f"{self.key_config_baseline}.{self.key_config_scale_non_renewables_to_match_surplus_msp}",
                return_on_none = True,
            )

        # dictionary mapping to target minimum shares of production
        dict_entc_renewable_target_msp_baseline = self.get_entc_dict_renewable_target_msp(
            cats_renewable = categories_entc_renewable,
            dict_entc_renewable_target_msp = dict_entc_renewable_target_msp_baseline,
        )


        # characteristics for BASELINE MSP ramp 
        (
            dict_entc_renewable_target_cats_max_investment,
            vec_implementation_ramp,
            vec_implementation_ramp_renewable_cap,
            vec_msp_resolution_cap,
        ) = self.get_vectors_for_ramp_and_cap(
            categories_entc_max_investment_ramp = categories_entc_max_investment_ramp,
            vec_implementation_ramp = vec_implementation_ramp,
        )
        
        self.categories_entc_max_investment_ramp = categories_entc_max_investment_ramp


        ##  AFOLU BASE

        # set land use reallocation factor if the baseline with lurf isn't None
        if self.baseline_with_lurf is not None:
            df_out = tbg.transformation_general(
                df_out,
                self.model_attributes,
                {
                    self.model_afolu.modvar_lndu_reallocation_factor: {
                        "bounds": (0.0, 1.0),
                        "magnitude": magnitude_lurf,
                        "magnitude_type": "final_value",
                        "vec_ramp": vec_implementation_ramp
                    }
                },
                field_region = self.key_region,
                strategy_id = strat,
            )


        ##  CIRCULAR ECONOMY BASE


        ##  ENERGY BASE

        df_out = self._trfunc_support_entc_change_msp_max(
            df_out,
            categories_entc_pps_to_cap,
            strat = None,
            vec_implementation_ramp = vec_implementation_ramp,
            vec_msp_resolution_cap = vec_msp_resolution_cap,
        )


        # NEW ADDITION (2023-09-27): ALLOW FOR BASELINE INCREASE IN RENEWABLE ADOPTION

        target_renewables_value_min = sum(dict_entc_renewable_target_msp_baseline.values())
        
        if apply_renewable_target:
            # apply transformation
            df_out = tbe.transformation_entc_renewable_target(
                df_out,
                target_renewables_value_min,
                vec_implementation_ramp,
                self.model_enerprod,
                dict_cats_entc_max_investment = dict_entc_renewable_target_cats_max_investment,
                field_region = self.key_region,
                include_target = False, # only want to adjust MSPs in line with this
                magnitude_as_floor = True,
                magnitude_renewables = dict_entc_renewable_target_msp_baseline,
                scale_non_renewables_to_match_surplus_msp = scale_non_renewables_to_match_surplus_msp,
                strategy_id = strat,
                #**kwargs,
            )
        
        
        ##  IPPU BASE


        ##  ADD STRAT IF APPLICABLE 

        if sf.isnumber(strat, integer = True):
            df_out = sf.add_data_frame_fields_from_dict(
                df_out,
                {
                    self.model_attributes.dim_strategy_id: int(strat)
                },
                overwrite_fields = True,
                prepend_q = True,
            )


        return df_out
    


    def _trfunc_baseline_return(self,
        df_input: Union[pd.DataFrame, None] = None,
        strat: Union[int, None] = None,
    ) -> pd.DataFrame:
        """
        Create a return function to support the baseline transformation

        Function Arguments
        ------------------
        

        Keyword Arguments
        -----------------
        - df_input: optional input dataframe
        - strat: optional strategy id to pass
        """

        # check input dataframe
        df_out = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )


        ##  IPPU BASE


        ##  ADD STRAT IF APPLICABLE 

        if sf.isnumber(strat, integer = True):
            df_out = sf.add_data_frame_fields_from_dict(
                df_out,
                {
                    self.model_attributes.dim_strategy_id: int(strat)
                },
                overwrite_fields = True,
                prepend_q = True,
            )


        return df_out




    ###########################################
    ###                                     ###
    ###    GENERAL TRANSFORMER FUNCTIONS    ###
    ###                                     ###
    ###########################################
    
    def _trfunc_gnrl_increase_density_urban(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.2,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Increase Urban Density" GNRL transformer on input DataFrame df_input, which increases the average population density of settlements. Note that "force_lurf_for_settlements" must be False or True with a value of lurf > 0 to reflect land use changes.
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Fractional increase in average density; for example, a 10% increase in population density in urban areas is specified as 0.1. Negative numbers (>= -1) can be specified to decrease urban density.
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )
        
        # set the magnitude in case of none
        magnitude = self.bounded_real_magnitude(
            magnitude, 
            0.2, 
            bounds = (-1, np.inf),
        )
        magnitude += 1

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )
        
        df_out = tbg.transformation_general(
            df_input,
            self.model_attributes,
            {
                self.model_afolu.model_socioeconomic.modvar_gnrl_scalar_pop_density: {
                    "bounds": (0.0, np.inf),
                    "magnitude": magnitude,
                    "magnitude_type": "final_value",
                    "vec_ramp": vec_implementation_ramp
                }
            },
            field_region = self.key_region,
            strategy_id = strat,
        )

        return df_out





    #########################################
    ###                                   ###
    ###    AFOLU TRANSFORMER FUNCTIONS    ###
    ###                                   ###
    #########################################
    
    ####################################
    #    AGRC TRANSFORMER FUNCTIONS    #
    ####################################

    def _trfunc_agrc_decrease_exports(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.5,
        magnitude_type: str = "baseline_scalar",
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Decrease Exports" AGRC transformer on input DataFrame df_input (reduce by 50%)

        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Magnitude of decrease in exports. If using the default value of `magnitude_type == "scalar"`, this magnitude will scale the final time value downward by this factor. 
            NOTE: If magnitude_type changes, then the behavior of the transformation will change.
        magnitude_type : str
            Type of magnitude, as specified in `transformers.lib.general.transformations_general`. See `?transformers.lib.general.transformations_general` for more information on the specification of magnitude_type for general transformer values. 
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        magnitude = self.bounded_real_magnitude(magnitude, 0.5)

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        df_out = tbg.transformation_general(
            df_input,
            self.model_attributes,
            {
                self.model_afolu.modvar_agrc_equivalent_exports: {
                    "bounds": (0.0, 1.0),
                    "magnitude": magnitude,
                    "magnitude_type": magnitude_type,
                    "vec_ramp": self.vec_implementation_ramp
                },
            },
            field_region = self.key_region,
            strategy_id = strat,
        )
        
        return df_out



    def _trfunc_deprecated_agrc_expand_conservation_agriculture(self,
        df_input: Union[pd.DataFrame, None] = None,
        dict_categories_to_magnitude: Union[Dict[str, float], None] = None,
        magnitude_burned: float = 0.0,
        magnitude_removed: float = 0.5,
        return_dict_magnitude: bool = False,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Expand Conservation Agriculture" AGRC transformer on input DataFrame df_input. 
            
        NOTE: Sets a new floor for F_MG (as described in in V4 Equation 2.25 (2019R)) to reduce losses of soil organic carbon through no-till in cropland + reduces removals and burning of crop residues, increasing residue covers on fields.
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        dict_categories_to_magnitude : Union[Dict[str, float], None]
            Conservation agriculture is practically applied to only select crop types. Use the dictionary to map SISEPUEDE crop categories to target implementation magnitudes.
            * If None, maps to the following dictionary:

                {
                    "cereals": 0.8,
                    "fibers": 0.8,
                    "other_annual": 0.8,
                    "pulses": 0.5,
                    "tubers": 0.5,
                    "vegetables_and_vines": 0.5,
                }
                
        magnitude_burned : float
            Target fraction of residues that are burned
        magnitude_removed : float
            Maximum fraction of residues that are removed
        return_pathways : bool
            Return the magnitude dictionary only? NOTE: DO NOT SPECIFY IN CONFIGURATION YAMLS
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )
        
        # specify dictionary
        dict_categories_to_magnitude = (
            {
                "cereals": 0.8,
                "fibers": 0.8,
                "other_annual": 0.8,
                "pulses": 0.5,
                "tubers": 0.5,
                "vegetables_and_vines": 0.5,
            }
            if not isinstance(dict_categories_to_magnitude, dict)
            else dict_categories_to_magnitude
        )

        if return_dict_magnitude:
            return dict_categories_to_magnitude


        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        # COMBINES SEVERAL COMPONENTS - NO TILL + REDUCTIONS IN RESIDUE REMOVAL AND BURNING
        
        # 1. increase no till
        df_out = tba.transformation_agrc_increase_no_till(
            df_input,
            dict_categories_to_magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_afolu = self.model_afolu,
            strategy_id = strat,
        )

        # 2. reduce burning and removals
        df_out = tbg.transformation_general(
            df_out,
            self.model_attributes,
            {
                self.model_afolu.modvar_agrc_frac_residues_burned: {
                    "bounds": (0.0, 1.0),
                    "magnitude": magnitude_burned,
                    "magnitude_type": "final_value",
                    "vec_ramp": vec_implementation_ramp
                },

                self.model_afolu.modvar_agrc_frac_residues_removed: {
                    "bounds": (0.0, 1.0),
                    "magnitude": magnitude_removed,
                    "magnitude_type": "final_value_ceiling",
                    "vec_ramp": vec_implementation_ramp
                },
            },
            field_region = self.key_region,
            strategy_id = strat,
        )
        
        return df_out



    def _trfunc_agrc_improve_crop_residue_management(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude_burned: float = 0.0,
        magnitude_removed: float = 0.95,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Improve Crop Management" AGRC transformer on input DataFrame df_input. 
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude_burned : float
            Target fraction of residues that are burned
        magnitude_removed : float
            Maximum fraction of residues that are removed
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # set the magnitude in case of none
        magnitude_burned = (
            0.0 
            if not isinstance(magnitude_burned, float) 
            else magnitude_burned
        )
        magnitude_removed = (
            0.0 
            if not isinstance(magnitude_removed, float) 
            else magnitude_removed
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

       
        df_out = tba.transformation_agrc_improve_crop_residue_management(
            df_input,
            magnitude_burned, # stop burning crops
            magnitude_removed, #remove 95%
            vec_implementation_ramp,
            self.model_attributes,
            model_afolu = self.model_afolu,
            field_region = self.key_region,
            strategy_id = strat,
        )

        return df_out



    def _trfunc_agrc_improve_rice_management(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.45,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Improve Rice Management" AGRC transformer on input DataFrame df_input. 
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Minimum target fraction of rice production under improved management.
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # set the magnitude in case of none
        magnitude = self.bounded_real_magnitude(magnitude, 0.45)

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )
        
        df_out = tba.transformation_agrc_improve_rice_management(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            model_afolu = self.model_afolu,
            field_region = self.key_region,
            strategy_id = strat,
        )

        return df_out


    
    def _trfunc_agrc_increase_crop_productivity(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: Union[float, Dict[str, float]] = 0.2,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Increase Crop Productivity" AGRC transformer on input DataFrame df_input. 
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : Union[float, Dict[str, float]]
            Magnitude of productivity increase to apply to crops (e.g., a 20% increase is entered as 0.2); can be specified as one of the following
            * float: apply a single scalar increase to productivity for all crops
            * dict: specify crop productivity increases individually, with each key being a crop and the associated value being the productivity increase
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # set the magnitude in case of none
        magnitude = (
            0.2 
            if not (isinstance(magnitude, float) | isinstance(magnitude, dict)) 
            else magnitude
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        
        df_out = tba.transformation_agrc_increase_crop_productivity(
            df_input,
            magnitude, # can be specified as dictionary to affect different crops differently 
            vec_implementation_ramp,
            self.model_attributes,
            model_afolu = self.model_afolu,
            field_region = self.key_region,
            strategy_id = strat,
        )

        return df_out



    def _trfunc_agrc_reduce_supply_chain_losses(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.3,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Reduce Supply Chain Losses" AGRC transformer on input DataFrame df_input. 
        
        Parameters
        ----------        
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Magnitude of reduction in supply chain losses. Specified as a fraction (e.g., a 30% reduction is specified as 0.3)
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # set the magnitude in case of none
        magnitude = self.bounded_real_magnitude(magnitude, 0.3)

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        
        df_out = tba.transformation_agrc_reduce_supply_chain_losses(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            model_afolu = self.model_afolu,
            field_region = self.key_region,
            strategy_id = strat,
        )

        return df_out



    def _trfunc_agrc_target_residue_management(self,
        df_input: Union[pd.DataFrame, None] = None,
        dict_categories_to_magnitude: Union[Dict[str, float], None] = None,
        include_conservation_agriculture: bool = True,
        magnitude_burned: float = 0.0,
        magnitude_removed: float = 0.5,
        return_dict_magnitude: bool = False,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Target Residue Management" AGRC transformer on input DataFrame df_input. Can be used to:

            * increase or change residue streams to livestock feed
            * increase or change residue streams to energy systems
            * implement conservation agriculture (specify )
            
        NOTE: Sets a new floor for F_MG (as described in in V4 Equation 2.25 (2019R)) to reduce losses of soil organic carbon through no-till in cropland + reduces removals and burning of crop residues, increasing residue covers on fields.
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        dict_categories_to_magnitude : Union[Dict[str, float], None]
            Conservation agriculture is practically applied to only select crop types. Use the dictionary to map SISEPUEDE crop categories to target implementation magnitudes.
            * If None, maps to the following dictionary:

                {
                    "cereals": 0.8,
                    "fibers": 0.8,
                    "other_annual": 0.8,
                    "pulses": 0.5,
                    "tubers": 0.5,
                    "vegetables_and_vines": 0.5,
                }

        include_conservation_agriculture : bool
            If True, will implement no-till agriculture if residues left on field are >= 30% and less than NEED LOWER BOUND.
        magnitude_burned : float
            Target fraction of residues that are burned
        magnitude_removed : float
            Maximum fraction of residues that are removed
        return_pathways : bool
            Return the magnitude dictionary only? NOTE: DO NOT SPECIFY IN CONFIGURATION YAMLS
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )
        
        # specify dictionary
        dict_categories_to_magnitude = (
            {
                "cereals": 0.8,
                "fibers": 0.8,
                "other_annual": 0.8,
                "pulses": 0.5,
                "tubers": 0.5,
                "vegetables_and_vines": 0.5,
            }
            if not isinstance(dict_categories_to_magnitude, dict)
            else dict_categories_to_magnitude
        )

        if return_dict_magnitude:
            return dict_categories_to_magnitude


        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        # COMBINES SEVERAL COMPONENTS - NO TILL + REDUCTIONS IN RESIDUE REMOVAL AND BURNING
        
        # 1. increase no till
        if include_conservation_agriculture:

            print("note in _trfunc_agrc_target_residue_management: conservation ag not fully implemented. Depends on residue management as well.")
            df_out = tba.transformation_agrc_increase_no_till(
                df_input,
                dict_categories_to_magnitude,
                vec_implementation_ramp,
                self.model_attributes,
                field_region = self.key_region,
                model_afolu = self.model_afolu,
                strategy_id = strat,
            )
        """
        # 2. reduce burning and removals
        df_out = tbg.transformation_general(
            df_out,
            self.model_attributes,
            {
                self.model_afolu.modvar_agrc_frac_residues_burned: {
                    "bounds": (0.0, 1.0),
                    "magnitude": magnitude_burned,
                    "magnitude_type": "final_value",
                    "vec_ramp": vec_implementation_ramp
                },

                self.model_afolu.modvar_agrc_frac_residues_removed: {
                    "bounds": (0.0, 1.0),
                    "magnitude": magnitude_removed,
                    "magnitude_type": "final_value_ceiling",
                    "vec_ramp": vec_implementation_ramp
                },
            },
            field_region = self.key_region,
            strategy_id = strat,
        )
        """
        return df_out


    
    ###########################################
    #    FRST (LNDU) TRANSFORMER FUNCTIONS    #
    ###########################################

    def _trfunc_frst_increase_removals_deadwood(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.5,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Adjust Exports" ENFU transformer on input DataFrame df_input (decrease by 20%). Allows for increases in exports (positive magnitude) or decreases (negative magnitude).

        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Magnitude of decrease in exports--e.g., a 20% decrease is entered as 0.8. If using the default value of `magnitude_type == "scalar"`, this magnitude will scale the final time value downward by this factor. 
            NOTE: If magnitude_type changes, then the behavior of the transformation will change.
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        # get the model variable and set a target
        modvar = self.model_afolu.modvar_frst_bcl_frac_deadwood_removed
        df_out = tbg.transformation_general(
            df_input,
            self.model_attributes,
            {
                modvar: {
                    "bounds": (0.0, 1.0),
                    "magnitude": magnitude,
                    "magnitude_type": "final_value",
                    "vec_ramp": vec_implementation_ramp
                }
            },
            field_region = self.key_region,
            strategy_id = strat,
        )
        
        return df_out

    

    def _trfunc_frst_increase_biomass_growth_rates(self,
        cats_frst: Union[List[str], None] = None,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.05,
        return_cats_forest: bool = False,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Adjust Exports" ENFU transformer on input DataFrame df_input (decrease by 20%). Allows for increases in exports (positive magnitude) or decreases (negative magnitude). This transformation is best used to represent planting new types of trees, not increasing net sequestration through deadwood removals or shifts to soil carbon. Increases growth rates for secondary, primary and young secondary forest as well as the initial value of primary forest stock (in target time periods; does not affect storage in original forests), which is used to estimate NPP curves for newly planted forests. 

        Parameters
        ----------
        cats_frst : Union[List[str], None]
            Categories to apply to. Default (None) is to apply only to secondary forests. 
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Magnitude of decrease in exports--e.g., a 20% decrease is entered as 0.8. If using the default value of `magnitude_type == "scalar"`, this magnitude will scale the final time value downward by this factor. 
            NOTE: If magnitude_type changes, then the behavior of the transformation will change.
        magnitude_type : str
            Type of magnitude, as specified in `transformers.lib.general.transformations_general`. See `?transformers.lib.general.transformations_general` for more information on the specification of magnitude_type for general transformer values. 
        return_cats_forest : bool  
            Return the categories of forest used?
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        df_out = tba.transformation_frst_change_sequestration_profile(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            cats_frst = cats_frst,
            model_afolu = self.model_afolu,
            field_region = self.key_region,
            return_cats_forest = return_cats_forest,
            strategy_id = strat,
        )
        
        return df_out
    


    def _trfunc_lndu_bound_class(self,
        delim_key: str = "|",
        df_input: Union[pd.DataFrame, None] = None,
        dict_directional_categories_to_magnitude: Union[Dict[Union[str, Tuple[str]], Union[float, int]], None] = None,
        return_dict_dcm_only: bool = False,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Bound Land Use Class" transformation. This transformation can be used to represent the addition of protected areas through the use of a minimum bound OR the prevention of additional growth through the maxium bound. 
            
        Parameters
        ----------
        delim_key : str
            Delimiter to use in dict_directional_categories_to_magnitude keys to specify tuple elements
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        dict_directional_categories_to_magnitude : Union[Dict[Tuple[str],  Union[float, int]], None]
            Dictionary mapping classes and direction, as an ordered tuple OR order `delim_key`-delimited string, to the magnitude, in variable units (e.g., ha), of the land use class bound. 
            As an example, the dictionary should take the following form:
                {
                    ("pastures", "max"): 500000,
                    ("forests_primary", "min"): 1400000,
                }
            OR
                {
                    "pastures"|"max": 500000,
                    "forests_primary|min": 1400000,
                }

            (where delim_key == "|")

            * NOTE:
                * direction:    "max" - an upper bound for the area of the land use class
                                "min" - a lower bound for the area of the land use class
            * If None, no default is applied
        return_dict_dcm_only : bool
            Set to try to only return the dict_directional_categories_to_magnitude
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        if not isinstance(dict_directional_categories_to_magnitude, dict):
            out = {} if return_dict_dcm_only else df_input
            return out
        

        attr_lndu = self.model_attributes.get_attribute_table(
            self.model_attributes.subsec_name_lndu,
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        # COMBINES SEVERAL COMPONENTS - NO TILL + REDUCTIONS IN RESIDUE REMOVAL AND BURNING

        dict_max = {}
        dict_min = {}

        modvar_max = self.model_attributes.get_variable(self.model_afolu.modvar_lndu_constraint_area_max, )
        modvar_min = self.model_attributes.get_variable(self.model_afolu.modvar_lndu_constraint_area_min, )

        dict_dcm = {}
        df_out = df_input.copy()

        for k, v in dict_directional_categories_to_magnitude.items():

            # verify validity
            if isinstance(k, str):
                k = tuple(k.split(delim_key, ))

            skip = not isinstance(k, tuple)
            skip |= (len(k) != 2) if not skip else skip
            skip |= (k[0] not in attr_lndu.key_values) if not skip else skip
            skip |= (k[1] not in ["min", "max"]) if not skip else skip
            skip |= (not sf.isnumber(v)) if not skip else skip
            skip |= ((v < 0) & (v != self.model_afolu.flag_ignore_constraint)) if not skip else skip

            if skip: continue

            # get the variable and apply
            modvar = modvar_max if (k[1] == "max") else modvar_min

            df_out = tbg.transformation_general(
                df_out,
                self.model_attributes,
                {
                    modvar.name: {
                        "categories": [k[0]],
                        "magnitude": v,
                        "magnitude_type": "final_value",
                        "vec_ramp": vec_implementation_ramp
                    },
                },
                field_region = self.key_region,
                strategy_id = strat,
            )

            dict_dcm.update({k: v})
        
        out = dict_dcm if return_dict_dcm_only else df_out

        return out
    


    def _trfunc_lndu_increase_pasture_productivity(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: Union[float, Dict[str, float]] = 0.2,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Increase Pasture Productivity" LNDU transformer on input DataFrame df_input, which increases dry matter production in pastures. 
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : Union[float, Dict[str, float]]
            Magnitude of productivity increase to apply to pasture yields (e.g., a 20% increase is entered as 0.2). Note that pasture yields are bounded from above by the Maximum Pasture Dry Matter Yield Factor.
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # set the magnitude in case of none
        magnitude = (
            0.2 
            if not sf.isnumber(magnitude)
            else magnitude
        )
        magnitude = 1 + magnitude

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        ##  GET MODEL VARIABLES AND APPLY GENERAL TRANSFORMATION

        modvar_ub = self.model_afolu.modvar_lndu_yf_pasture_sup
        modvar_yf = self.model_afolu.modvar_lndu_yf_pasture_avg

        df_out = tbg.transformation_general(
            df_input,
            self.model_attributes,
            {
                modvar_yf: {
                    "bounds": (0.0, np.inf),
                    "magnitude": magnitude,
                    "magnitude_type": "baseline_scalar",
                    "vec_ramp": vec_implementation_ramp
                }
            },
            field_region = self.key_region,
            strategy_id = strat,
        )

        # clip, don't need to group by region
        df_out[modvar_yf.fields[0]] = np.clip(
            df_out[modvar_yf.fields[0]].to_numpy(),
            0.0,
            df_out[modvar_ub.fields[0]].to_numpy(),
        )

        return df_out


    
    def _trfunc_lndu_increase_reforestation(self,
        df_input: Union[pd.DataFrame, None] = None,
        cats_inflow_restriction: Union[List[str], None] = ["croplands", "other"],
        magnitude: float = 0.2,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Increase Reforestation" FRST transformer on input DataFrame df_input. 
        
        Parameters
        ----------
        cats_inflow_restriction : Union[List[str], None]
            LNDU categories to allow to transition into secondary forest; don't specify categories that cannot be reforested 
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Fractional increase in secondary forest area to specify; for example, a 10% increase in secondary forests is specified as 0.1
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )
        
        # set the magnitude in case of none
        magnitude = self.bounded_real_magnitude(
            magnitude, 
            0.2, 
            bounds = (0.0, np.inf),
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        df_out = tba.transformation_frst_increase_reforestation(
            df_input, 
            magnitude, # double forests INDIA
            vec_implementation_ramp,
            self.model_attributes,
            cats_inflow_restriction = cats_inflow_restriction, # SET FOR INDIA--NEED A BETTER WAY TO DETERMINE
            field_region = self.key_region,
            model_afolu = self.model_afolu,
            strategy_id = strat,
        )

        return df_out



    def _trfunc_lndu_stop_deforestation(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.99999,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Stop Deforestation" FRST transformer on input DataFrame df_input. 
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Magnitude of final primary forest transition probability into itself; higher magnitudes indicate less deforestation.
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # set the magnitude in case of none
        magnitude = self.bounded_real_magnitude(magnitude, 0.99999)

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        global dfi
        dfi = df_input.copy()
        """
        ##  BEGIN modify ramp to be a binary/start in another year HEREHERE - TEMP  ##
        vec_ramp = np.array(
            [float(int(x > 0)) for x in vec_implementation_ramp]
        )
        w = np.where(vec_ramp == 1)[0][0]
        vec_ramp = np.array(
            [
                float(sf.vec_bounds((x - (w - 1))/5, (0, 1))) # start in 2040
                for x in range(len(vec_implementation_ramp))
            ]
        )
        ##  END ##
        """;

        df_out = tba.transformation_frst_reduce_deforestation(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_afolu = self.model_afolu,
            strategy_id = strat,
        )
        
        return df_out



    ####################################
    #    LNDU TRANSFORMER FUNCTIONS    #
    ####################################

    def _trfunc_lndu_stop_land_use_class_loss(self,
        cat_lndu: Union[str, None] = None,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.99999,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Stop loss of land use class" transformation; reduces transitions out of a land use class. Default class is wetlands.
        
        Parameters
        ----------
        cat_lndu : Union[str, None]
            Land use category to preserve. Default is 'wetlands'.
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Magnitude of final primary forest transition probability into itself; higher magnitudes indicate less deforestation.
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        attr_lndu = self.model_attributes.get_attribute_table(
            self.model_attributes.subsec_name_lndu,
        )

        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # set the magnitude in case of none
        magnitude = self.bounded_real_magnitude(magnitude, 0.99999)

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        # check land use class
        cat_lndu = (
            self.model_afolu.cat_lndu_wetl
            if cat_lndu not in attr_lndu.key_values
            else cat_lndu
        )


        df_out = tba.transformation_lndu_preserve_lndu_class(
            df_input,
            cat_lndu,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_afolu = self.model_afolu,
            strategy_id = strat,
        )
        
        return df_out
    


    def _trfunc_lndu_expand_silvopasture(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.1,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Increase the use of silvopasture by shifting pastures to secondary forest. 
            
        NOTE: This transformer relies on modifying transition matrices, which can compound some minor numerical errors in the crude implementation taken here. Final area prevalences may not reflect get_matrix_column_scalarget_matrix_column_scalarprecise shifts.
        
        Parameters
        ---------- 
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : 
            Magnitude of increase in fraction of pastures subject to silvopasture
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # set the magnitude in case of none
        magnitude = self.bounded_real_magnitude(magnitude, 0.1)

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )
        

        df_out = tba.transformation_lndu_increase_silvopasture(
            df_input,
            magnitude, # CHANGEDFORINDIA - ORIG 0.1
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_afolu = self.model_afolu,
            strategy_id = strat,
        )
        
        return df_out
    
    

    def _trfunc_lndu_expand_sustainable_grazing(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.95,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Expand Sustainable Grazing" LNDU transformer on input DataFrame df_input. 
            
        NOTE: Sets a new floor for F_MG (as described in in V4 Equation 2.25 (2019R)) through improved grassland management (grasslands).
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Fraction of pastures subject to improved pasture management. This value acts as a floor, so that if the existing value is greater than is specified by the transformation, the existing value will be maintained. 
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ram : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )
        
        # set the magnitude in case of none
        magnitude = self.bounded_real_magnitude(magnitude, 0.95)

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        
        df_out = tbg.transformation_general(
            df_input,
            self.model_attributes,
            {
                self.model_afolu.modvar_lndu_frac_pastures_improved: {
                    "bounds": (0.0, 1.0),
                    "magnitude": magnitude,
                    "magnitude_type": "final_value_floor",
                    "vec_ramp": vec_implementation_ramp
                }
            },
            field_region = self.key_region,
            strategy_id = strat,
        )
        
        return df_out



    def _trfunc_lndu_integrated_transitions(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude_deforestation: Union[float, None] = None,
        magnitude_silvopasture: Union[float, None] = None,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Increase the use of silvopasture by shifting pastures to secondary forest AND reduce deforestation. Sets orderering of these transformations for bundles.
            
        NOTE: This transformer relies on modifying transition matrices, which can compound some minor numerical errors in the crude implementation taken here. Final area prevalences may not reflect precise shifts.
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude_deforestation : float
            Magnitude to apply to deforestation (transition probability from primary forest into self). If None, uses default.
        magnitude_silvopasture : float
            Magnitude passed to silvopasture transformation. If None, uses silvopasture magnitude default. 
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        # silvopasture must come first
        df_out = self._trfunc_lndu_expand_silvopasture(
            df_input,
            magnitude = magnitude_silvopasture,
            strat = strat,
            vec_implementation_ramp = vec_implementation_ramp,
        )
        # then deforestation
        df_out = self._trfunc_lndu_stop_deforestation(
            df_out,
            magnitude = magnitude_deforestation,
            strat = strat,
            vec_implementation_ramp = vec_implementation_ramp,
        )
        
        return df_out


    
    def _trfunc_lndu_reallocate_land(self,
        df_input: Union[pd.DataFrame, None] = None,
        force: bool = False,
        magnitude: Union[float, None] = 0.5,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement land use reallocation factor as a ramp.
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        force : bool
            If the baseline includes LURF > 0, then this transformer will not work by default to avoid double-implementation. Set force = True to force the transformer to further modify the LURF
        magnitude : float
            Land use reallocation factor value with implementation ramp vector
        strat : int
            Optional strategy index to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """

        # check input dataframe
        df_out = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # set the magnitude in case of none
        magnitude = self.bounded_real_magnitude(magnitude, 0.5)
    
        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        # if baseline lurf is explicit, assume this is explicit as well
        if self.baseline_with_lurf is None:
            return df_out
        
        # if baseline includes LURF, don't modify unless forced to do so
        if (not self.baseline_with_lurf) | force:
            df_out = tbg.transformation_general(
                df_out,
                self.model_attributes,
                {
                    self.model_afolu.modvar_lndu_reallocation_factor: {
                        "bounds": (0.0, 1),
                        "magnitude": magnitude,
                        "magnitude_type": "final_value",
                        "vec_ramp": vec_implementation_ramp
                    }
                },
                field_region = self.key_region,
                strategy_id = strat,
            )

        return df_out


        

    ####################################
    #    LSMM TRANSFORMER FUNCTIONS    #
    ####################################

    def _trfunc_lsmm_improve_manure_management_cattle_pigs(self,
        df_input: Union[pd.DataFrame, None] = None,
        dict_lsmm_pathways: Union[dict, None] = None,
        return_pathways: bool = False,
        strat: Union[int, None] = None,
        vec_cats_lvst: Union[List[str], None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Improve Livestock Manure Management for Cattle and Pigs" transformer on the input DataFrame.
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        dict_lsmm_pathways : 
            Dictionary allocating treatment to LSMM categories as fractional targets (must sum to <= 1). If None, defaults to

            dict_lsmm_pathways = {
                "anaerobic_digester": 0.59375, # 0.625*0.95,
                "composting": 0.11875, # 0.125*0.95,
                "daily_spread": 0.2375, # 0.25*0.95,
            }

        return_pathways : bool
            Return the pathways dictionary only? NOTE: DO NOT SPECIFY IN CONFIGURATION YAMLS
        strat : int
            Optional strategy value to specify for the transformation
        vec_cats_lvst : Union[List[str], None]
            LVST categories receiving treatment in this transformation. Default (if None) is

            [
                "cattle_dairy",
                "cattle_nondairy",
                "pigs"
            ]

        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        # allocation across manure management options
        frac_managed = 0.95
        dict_lsmm_pathways = (
            {
                "anaerobic_digester": 0.625*frac_managed,
                "composting": 0.125*frac_managed,
                "daily_spread": 0.25*frac_managed,
                #"solid_storage": 0.125*frac_managed
            }
            if not isinstance(dict_lsmm_pathways, dict)
            else self.model_attributes.get_valid_categories_dict(
                dict_lsmm_pathways,
                self.model_attributes.subsec_name_lsmm,
            )
        )

        if return_pathways:
            return dict_lsmm_pathways
        
        
        # get categories to apply management paradigm to
        vec_lvst_cats = (
            [
                "cattle_dairy",
                "cattle_nondairy",
                "pigs",
            ]
            if not sf.islistlike(vec_cats_lvst)
            else self.model_attributes.get_valid_categories(
                list(vec_cats_lvst),
                self.model_attributes.subsec_name_lvst
            )
        )

        # 
        df_out = tba.transformation_lsmm_improve_manure_management(
            df_input,
            dict_lsmm_pathways,
            vec_implementation_ramp,
            self.model_attributes,
            categories_lvst = vec_lvst_cats,
            field_region = self.key_region,
            model_afolu = self.model_afolu,
            strategy_id = strat,
        )

        return df_out



    def _trfunc_lsmm_improve_manure_management_other(self,
        df_input: Union[pd.DataFrame, None] = None,
        dict_lsmm_pathways: Union[dict, None] = None,
        return_pathways: bool = False,
        strat: Union[int, None] = None,
        vec_cats_lvst: Union[List[str], None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Improve Livestock Manure Management for Other Animals" LSMM transformer on the input DataFrame.
        
        Parameters
        ----------  
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        dict_lsmm_pathways : Union[dict, None]
            Dictionary allocating treatment to LSMM categories as fractional targets (must sum to <= 1). If None, defaults to

            dict_lsmm_pathways = {
                "anaerobic_digester": 0.475, # 0.5*0.95,
                "composting": 0.2375, # 0.25*0.95,
                "dry_lot": 0.11875, # 0.125*0.95,
                "daily_spread": 0.11875, # 0.125*0.95,
            }

        return_pathways : bool
            Return the pathways dictionary only? NOTE: DO NOT SPECIFY IN CONFIGURATION YAMLS
        strat : int
            Optional strategy value to specify for the transformation
        vec_cats_lvst : Union[List[str], None]
            LVST categories receiving treatment in this transformation. Default (if None) is
            [
                "buffalo",
                "goats",
                "horses",
                "mules",
                "sheep",
            ]

        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        # allocation across manure management options
        frac_managed = 0.95
        dict_lsmm_pathways = (
            {
                "anaerobic_digester": 0.50*frac_managed,
                "composting": 0.25*frac_managed,
                "dry_lot": 0.125*frac_managed,
                "daily_spread": 0.125*frac_managed,
            }
            if not isinstance(dict_lsmm_pathways, dict)
            else self.model_attributes.get_valid_categories_dict(
                dict_lsmm_pathways,
                self.model_attributes.subsec_name_lsmm,
            )
        )

        if return_pathways:
            return dict_lsmm_pathways
        
        
        # get categories to apply management paradigm to
        vec_lvst_cats = (
            [
                "buffalo",
                "goats",
                "horses",
                "mules",
                "sheep",
            ]
            if not sf.islistlike(vec_cats_lvst)
            else self.model_attributes.get_valid_categories(
                list(vec_cats_lvst),
                self.model_attributes.subsec_name_lvst
            )
        )



        df_out = tba.transformation_lsmm_improve_manure_management(
            df_input,
            dict_lsmm_pathways,
            vec_implementation_ramp,
            self.model_attributes,
            categories_lvst = vec_lvst_cats,
            field_region = self.key_region,
            model_afolu = self.model_afolu,
            strategy_id = strat,
        )

        return df_out
    


    def _trfunc_lsmm_improve_manure_management_poultry(self,
        df_input: Union[pd.DataFrame, None] = None,
        dict_lsmm_pathways: Union[dict, None] = None,
        return_pathways: bool = False,
        strat: Union[int, None] = None,
        vec_cats_lvst: Union[List[str], None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Improve Livestock Manure Management for Poultry" LSMM transformer on the input DataFrame.
        
        Parameters
        ----------   
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        dict_lsmm_pathways : Union[dict, None]
            Dictionary allocating treatment to LSMM categories as fractional targets (must sum to <= 1). If None, defaults to
            dict_lsmm_pathways = {
                "anaerobic_digester": 0.475, # 0.5*0.95,
                "poultry_manure": 0.475, # 0.5*0.95,
            }

        return_pathways : bool
            Return the pathways dictionary only? NOTE: DO NOT SPECIFY IN CONFIGURATION YAMLS
        strat : int
            Optional strategy value to specify for the transformation
        vec_cats_lvst : Union[List[str], None]
            LVST categories receiving treatment in this transformation. Default (if None) is
            [
                "chickens",
            ]

        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        # allocation across manure management options
        frac_managed = 0.95
        dict_lsmm_pathways = (
            {
                "anaerobic_digester": 0.50*frac_managed,
                "poultry_manure": 0.5*frac_managed,
            }
            if not isinstance(dict_lsmm_pathways, dict)
            else self.model_attributes.get_valid_categories_dict(
                dict_lsmm_pathways,
                self.model_attributes.subsec_name_lsmm,
            )
        )
        
        if return_pathways:
            return dict_lsmm_pathways
        

        # get categories to apply management paradigm to
        vec_lvst_cats = (
            [
                "chickens"
            ]
            if not sf.islistlike(vec_cats_lvst)
            else self.model_attributes.get_valid_categories(
                list(vec_cats_lvst),
                self.model_attributes.subsec_name_lvst
            )
        )
        

        df_out = tba.transformation_lsmm_improve_manure_management(
            df_input,
            dict_lsmm_pathways,
            vec_implementation_ramp,
            self.model_attributes,
            categories_lvst = vec_lvst_cats,
            field_region = self.key_region,
            model_afolu = self.model_afolu,
            strategy_id = strat,
        )

        return df_out



    def _trfunc_lsmm_increase_biogas_capture(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: Union[float, None] = 0.9,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Increase Biogas Capture at Anaerobic Decomposition Facilities" transformer on the input DataFrame.
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : 
            Target minimum fraction of biogas that is captured atanerobic decomposition facilities.
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # set the magnitude in case of none
        magnitude = self.bounded_real_magnitude(magnitude, 0.9)

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )
            
        # update the biogas recovery factor
        df_out = tbg.transformation_general(
            df_input,
            self.model_attributes,
            {
                self.model_afolu.modvar_lsmm_rf_biogas: {
                    "bounds": (0.0, 1),
                    "magnitude": magnitude,
                    "magnitude_type": "final_value_floor",
                    "vec_ramp": vec_implementation_ramp
                }
            },
            field_region = self.key_region,
            strategy_id = strat,
        )

        return df_out



    ####################################
    #    LVST TRANSFORMER FUNCTIONS    #
    ####################################

    def _trfunc_lvst_decrease_exports(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: Union[float, None] = 0.5,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Decrease Exports" LVST transformer on input DataFrame df_input (reduce by 50%)
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float 
            Fractional reduction in exports applied directly to time periods (reaches 100% implementation when ramp reaches 1)
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # set the magnitude in case of none
        magnitude = self.bounded_real_magnitude(magnitude, 0.5)

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        df_out = tbg.transformation_general(
            df_input,
            self.model_attributes,
            {
                self.model_afolu.modvar_lvst_equivalent_exports: {
                    "bounds": (0.0, np.inf),
                    "magnitude": magnitude,
                    "magnitude_type": "baseline_scalar",
                    "vec_ramp": vec_implementation_ramp
                },
            },
            field_region = self.key_region,
            strategy_id = strat,
        )
        
        return df_out



    def _trfunc_lvst_increase_productivity(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: Union[float, None] = 0.3,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Increase Livestock Productivity" LVST transformer on 
            input DataFrame df_input. 
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Fractional increase in productivity applied to carrying capcity for livestock
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # set the magnitude in case of none
        magnitude = self.bounded_real_magnitude(magnitude, 0.3)

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        
        df_out = tba.transformation_lvst_increase_productivity(
            df_input,
            magnitude, # CHANGEDFORINDIA 0.2
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_afolu = self.model_afolu,
            strategy_id = strat,
        )
        
        return df_out



    def _trfunc_lvst_reduce_enteric_fermentation(self,
        df_input: Union[pd.DataFrame, None] = None,
        dict_lvst_reductions: Union[dict, None] = None,
        return_reductions_dict: bool = False,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Reduce Enteric Fermentation" LVST transformer on input DataFrame df_input. 
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        dict_lvst_reductions : Union[dict, None]
            Dictionary allocating mapping livestock categories to associated reductions in enteric fermentation. If None, defaults to

            {
                "buffalo": 0.4,
                "cattle_dairy": 0.4,
                "cattle_nondairy": 0.4,
                "goats": 0.56,
                "sheep": 0.56
            }

        return_reductions_dict : bool
            Return the dict_lvst_reductions dictionary only? NOTE: DO NOT SPECIFY IN CONFIGURATION YAMLS
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        dict_lvst_reductions = (
            {
                "buffalo": 0.4, # CHANGEDFORINDIA 0.4
                "cattle_dairy": 0.4, # CHANGEDFORINDIA 0.4
                "cattle_nondairy": 0.4, # CHANGEDFORINDIA 0.4
                "goats": 0.56,
                "sheep": 0.56
            }
            if not isinstance(dict_lvst_reductions, dict)
            else dict_lvst_reductions

        )

        if return_reductions_dict:
            return dict_lvst_reductions
        

        
        df_out = tba.transformation_lvst_reduce_enteric_fermentation(
            df_input,
            dict_lvst_reductions,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_afolu = self.model_afolu,
            strategy_id = strat,
        )
        
        return df_out



    def _trfunc_lvst_shift_dietary_bounds(self,
        df_input: Union[pd.DataFrame, None] = None,
        dict_lvst_shifts: Union[dict, None] = None,
        return_lvst_shifts_dict: bool = False,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Reduce Enteric Fermentation" LVST transformer on input DataFrame df_input. 
        
        *IMPORTANT*: For each defined livestock type, maximum and/or minimum fractions from each feed type can be specifed. Note that, for a given livestock class, minimum fractions by type cannot sum to greater than 1, while maximum fractions by type cannot sum to less than 1. Dietary fractions are solved for using the livestock dietary estimator (LDE).
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        dict_lvst_shifts : Union[dict, None]
            Dictionary allocating mapping livestock categories to dietary bounds. Takes the following form:

            {
                cat_lvst_i: {
                    type_feed_j: (min, max),
                    ...
                    ...
                },
                ...
            }

            where `min` and `max` can be None if *no change* is applied. 

            If no dictionary is provided, defaults to the following:
                DEFAULT MISSING

        return_lvst_shifts_dict : bool
            Return the dict_lvst_shifts dictionary only? NOTE: DO NOT SPECIFY IN CONFIGURATION YAMLS
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        print("Note: Transformer TFR:LVST:SHIFT_DIETARY_BOUNDS not yet implemented.")
        return df_input
        """
        dict_lvst_reductions = (
            {
                "buffalo": 0.4, # CHANGEDFORINDIA 0.4
                "cattle_dairy": 0.4, # CHANGEDFORINDIA 0.4
                "cattle_nondairy": 0.4, # CHANGEDFORINDIA 0.4
                "goats": 0.56,
                "sheep": 0.56
            }
            if not isinstance(dict_lvst_reductions, dict)
            else dict_lvst_reductions

        )

        if return_reductions_dict:
            return dict_lvst_reductions
        

        
        df_out = tba.transformation_lvst_reduce_enteric_fermentation(
            df_input,
            dict_lvst_reductions,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_afolu = self.model_afolu,
            strategy_id = strat,
        )
        """
        
        return df_out



    ####################################
    #    SOIL TRANSFORMER FUNCTIONS    #
    ####################################

    def _trfunc_soil_reduce_excess_fertilizer(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: Union[float, None] = 0.2,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Reduce Excess Fertilizer" SOIL transformer on input DataFrame df_input. 
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : 
            fractional reduction in fertilier N to achieve in
            accordane with vec_implementation_ramp
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # set the magnitude in case of none
        magnitude = self.bounded_real_magnitude(magnitude, 0.2)

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        
        df_out = tba.transformation_soil_reduce_excess_fertilizer(
            df_input,
            {
                "fertilizer_n": magnitude,
            },
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_afolu = self.model_afolu,
            strategy_id = strat,
        )
        
        return df_out
    


    def _trfunc_soil_reduce_excess_lime(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: Union[float, None] = 0.2,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Reduce Excess Liming" SOIL transformer on input DataFrame df_input. 
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : 
            fractional reduction in lime application to achieve in
            accordane with vec_implementation_ramp
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # set the magnitude in case of none
        magnitude = self.bounded_real_magnitude(magnitude, 0.2)

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        
        df_out = tba.transformation_soil_reduce_excess_fertilizer(
            df_input,
            {
                "lime": magnitude,
            },
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_afolu = self.model_afolu,
            strategy_id = strat,
        )
        
        return df_out
    



    ####################################################
    ###                                              ###
    ###    CIRCULAR ECONOMY TRANSFORMER FUNCTIONS    ###
    ###                                              ###
    ####################################################

    ####################################
    #    TRWW TRANSFORMER FUNCTIONS    #
    ####################################
    
    def _trfunc_trww_increase_biogas_capture(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.85,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Increase Biogas Capture at Wastewater Treatment Plants" 
            TRWW transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : 
            final magnitude of biogas capture at TRWW facilties.
            NOTE: If specified as a float, the same value applies to both 
                landfill and biogas. Specify as a dictionary to specifiy 
                different capture fractions by TRWW technology, e.g., 
                
                magnitude = {
                    "treated_advanced_anaerobic": 0.85, 
                    "treated_secondary_anaerobic": 0.5
                }
                
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        df_out = tbc.transformation_trww_increase_gas_capture(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_circecon = self.model_circular_economy,
            strategy_id = strat
        )

        return df_out


    
    def _trfunc_trww_increase_septic_compliance(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.9,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Increase Compliance" TRWW transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : 
            final magnitude of compliance at septic tanks that are
            installed
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        df_out = tbc.transformation_trww_increase_septic_compliance(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_circecon = self.model_circular_economy,
            strategy_id = strat
        )

        return df_out

    
    
    ####################################
    #    WALI TRANSFORMER FUNCTIONS    #
    ####################################

    def _trfunc_wali_improve_sanitation_industrial(self,
        df_input: Union[pd.DataFrame, None] = None,
        dict_magnitude: Union[Dict[str, float], None] = None,
        return_pathways: bool = False,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Improve Industrial Sanitation" WALI transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        dict_magnitude : Union[Dict[str, float], None]
            Target allocation, across TRWW (Wastewater Treatment) categories (categories are keys), of treatment as total fraction. 
            * E.g., to acheive 80% of treatment from advanced anaerobic and 10% from scondary aerobic by the final time period, the following dictionary would be specified:
            
            dict_magnitude = {
                "treated_advanced_anaerobic": 0.8,
                "treated_secondary_anaerobic": 0.1
            }

            If None, defaults to:

            {
                "treated_advanced_anaerobic": 0.8,
                "treated_secondary_aerobic": 0.1,
                "treated_secondary_anaerobic": 0.1,
            }

        return_pathways : bool
            Return the pathways dictionary only? NOTE: DO NOT SPECIFY IN CONFIGURATION YAMLS
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        ##  CHECK DICTIONARY

        if not isinstance(dict_magnitude, dict):
            dict_magnitude = {
                "treated_advanced_anaerobic": 0.8,
                "treated_secondary_aerobic": 0.1,
                "treated_secondary_anaerobic": 0.1,
            }
        
        dict_magnitude = self.model_attributes.get_valid_categories_dict(
            dict_magnitude,
            self.model_attributes.subsec_name_trww,
        )

        if return_pathways:
            return dict_magnitude
        

        # get categories and dictionary to specify parameters (move to config eventually)
        df_out = tbc.transformation_wali_improve_sanitation(
            df_input,
            "ww_industrial",
            dict_magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_circecon = self.model_circular_economy,
            strategy_id = strat,
        )


        return df_out



    def _trfunc_wali_improve_sanitation_rural(self,
        df_input: Union[pd.DataFrame, None] = None,
        dict_magnitude: Union[Dict[str, float], None] = None,
        return_pathways: bool = False,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Improve Rural Sanitation" WALI transformer on input DataFrame df_input

        Parameters
        ---------- 
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        dict_magnitude : Union[Dict[str, float], None]
            Target allocation, across TRWW (Wastewater Treatment) categories (categories are keys), of treatment as total fraction. 
            * E.g., to acheive 80% of treatment from advanced anaerobic and 10% from scondary aerobic by the final time period, the following dictionary would be specified:

            dict_magnitude = {
                "treated_advanced_anaerobic": 0.8,
                "treated_secondary_anaerobic": 0.1
            }

            If None, defaults to:

            {
                "treated_septic": 1.0,
            }

        return_pathways : bool
            Return the pathways dictionary only? NOTE: DO NOT SPECIFY IN CONFIGURATION YAMLS
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        ##  CHECK DICTIONARY

        if not isinstance(dict_magnitude, dict):
            dict_magnitude = {
                "treated_septic": 1.0, 
            }
        

        dict_magnitude = self.model_attributes.get_valid_categories_dict(
            dict_magnitude,
            self.model_attributes.subsec_name_trww,
        )

        if return_pathways:
            return dict_magnitude


        # get categories and dictionary to specify parameters (move to config eventually)
        df_out = tbc.transformation_wali_improve_sanitation(
            df_input,
            "ww_domestic_rural",
            dict_magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_circecon = self.model_circular_economy,
            strategy_id = strat,
        )


        return df_out



    def _trfunc_wali_improve_sanitation_urban(self,
        df_input: Union[pd.DataFrame, None] = None,
        dict_magnitude: Union[Dict[str, float], None] = None,
        return_pathways: bool = False,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Improve Urban Sanitation" WALI transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        dict_magnitude : Union[Dict[str, float], None]
            Target allocation, across TRWW (Wastewater Treatment) categories (categories are keys), of treatment as total fraction. 
            * E.g., to acheive 80% of treatment from advanced anaerobic and 10% from scondary aerobic by the final time period, the following dictionary would be specified:

            dict_magnitude = {
                "treated_advanced_anaerobic": 0.8,
                "treated_secondary_anaerobic": 0.1
            }

            If None, defaults to:

            {
                "treated_advanced_aerobic": 0.3,
                "treated_advanced_anaerobic": 0.3,
                "treated_secondary_aerobic": 0.2,
                "treated_secondary_anaerobic": 0.2,
            }

        return_pathways : bool
            Return the pathways dictionary only? NOTE: DO NOT SPECIFY IN CONFIGURATION YAMLS
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        ##  CHECK DICTIONARY

        if not isinstance(dict_magnitude, dict):
            dict_magnitude = {
                "treated_advanced_aerobic": 0.3,
                "treated_advanced_anaerobic": 0.3,
                "treated_secondary_aerobic": 0.2,
                "treated_secondary_anaerobic": 0.2,
            }
        
        dict_magnitude = self.model_attributes.get_valid_categories_dict(
            dict_magnitude,
            self.model_attributes.subsec_name_trww,
        )

        if return_pathways:
            return dict_magnitude
        

        # get categories and dictionary to specify parameters (move to config eventually)
        df_out = tbc.transformation_wali_improve_sanitation(
            df_input,
            "ww_domestic_urban",
            dict_magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_circecon = self.model_circular_economy,
            strategy_id = strat,
        )

        return df_out



    ####################################
    #    WASO TRANSFORMER FUNCTIONS    #
    ####################################

    def _trfunc_waso_decrease_food_waste(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.3,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Decrease Municipal Solid Waste" WASO transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : 
            reduction in food waste sent to munipal solid waste
            treatment stream
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        # get categories and dictionary to specify parameters (move to config eventually)
        categories = (
            self.model_attributes
            .get_attribute_table(
                self.model_attributes.subsec_name_waso
            )
            .key_values
        )

        #dict_specify = dict((x, 0.25) for x in categories)
        #dict_specify.update({"food": 0.3})
        dict_specify = {
            "food": min(max(magnitude, 0.0), 1.0),
        }

        df_out = tbc.transformation_waso_decrease_municipal_waste(
            df_input,
            dict_specify,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_circecon = self.model_circular_economy,
            strategy_id = strat
        )

        return df_out
    


    def _trfunc_waso_decrease_mcf_landfills(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = _DEFAULT_VALUE_TRANSFORMER_DECREASE_MCF,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Decrease Methane Correction Factor in Landfills" WASO transformer on input DataFrame df_input. Can be used to represent a shift to semi-aerobic lanfills.
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        dict_magnitude : 
            % Reduction in MCF at landfills. E.g., 0.5 will _reduce_ the methane correction factor by 50%.
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        if not sf.isnumber(magnitude):
            magnitude = 0.5
        
        magnitude = (
            max(min(magnitude, 1.0), 0.0)
            if magnitude >= 0
            else 1 - magnitude
        )

        df_out = tbg.transformation_general(
            df_input,
            self.model_attributes,
            {
                self.model_circular_economy.modvar_waso_mcf_landfills_average: {
                    "bounds": (0, np.inf),
                    "magnitude": magnitude,
                    "magnitude_type": "baseline_scalar",
                    "vec_ramp": vec_implementation_ramp
                }
            },
            field_region = self.key_region,
            strategy_id = strat,
        )

        return df_out



    def _trfunc_waso_increase_anaerobic_treatment_and_composting(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude_biogas: float = 0.475,
        magnitude_compost: float = 0.475,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Increase Anaerobic Treatment and Composting" WASO 
            transformer on input DataFrame df_input. 

        Note that 0 <= magnitude_biogas + magnitude_compost should be <= 1; 
            if they exceed 1, they will be scaled proportionally to sum to 1
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        - magnitude_biogas : proportion of organic solid waste that is treated 
            using anaerobic treatment
        - magnitude_compost : proportion of organic solid waste that is treated 
            using compost
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        df_out = tbc.transformation_waso_increase_anaerobic_treatment_and_composting(
            df_input,
            magnitude_biogas,
            magnitude_compost,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_circecon = self.model_circular_economy,
            strategy_id = strat
        )

        return df_out


    
    def _trfunc_waso_increase_biogas_capture(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: Union[float, Dict[str, float]] = 0.85,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Increase Biogas Capture at Anaerobic Treatment Facilities
            and Landfills" WASO transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : 
            final magnitude of biogas capture at landfill and anaerobic
            digestion facilties.
            NOTE: If specified as a float, the same value applies to both 
                landfill and biogas. Specify as a dictionary to specifiy 
                different capture fractions by WASO technology, e.g., 
                
                magnitude = {
                    "landfill": 0.85, 
                    "biogas": 0.5
                }

        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        df_out = tbc.transformation_waso_increase_gas_capture(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_circecon = self.model_circular_economy,
            strategy_id = strat
        )

        return df_out


    
    def _trfunc_waso_increase_energy_from_biogas(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.85,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Energy from Captured Biogas" WASO transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : 
            final magnitude of energy use from captured biogas. 
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = min(max(magnitude, 0.0), 1.0)

        df_out = tbc.transformation_waso_increase_energy_from_biogas(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_circecon = self.model_circular_economy,
            strategy_id = strat
        )

        return df_out
    


    def _trfunc_waso_increase_energy_from_incineration(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.85,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Energy from Solid Waste Incineration" WASO transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : 
            final magnitude of waste that is incinerated that is
            recovered for energy use
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = min(max(magnitude, 0.0), 1.0)

        df_out = tbc.transformation_waso_increase_energy_from_incineration(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_circecon = self.model_circular_economy,
            strategy_id = strat
        )

        return df_out


    
    def _trfunc_waso_increase_landfilling(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 1.0,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Increase Landfilling" WASO transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            fraction of non-recycled solid waste (including composting 
            and anaerobic digestion) sent to landfills
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = min(max(magnitude, 0.0), 1.0)

        df_out = tbc.transformation_waso_increase_landfilling(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_circecon = self.model_circular_economy,
            strategy_id = strat
        )

        return df_out



    def _trfunc_waso_increase_recycling(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.95,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Increase Recycling" WASO transformer on input DataFrame df_input

        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : 
            magnitude of recylables that are recycled  
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = self.bounded_real_magnitude(magnitude, 0.95, )

        df_out = tbc.transformation_waso_increase_recycling(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_circecon = self.model_circular_economy,
            strategy_id = strat
        )

        return df_out
    



    ##########################################
    ###                                    ###
    ###    ENERGY TRANSFORMER FUNCTIONS    ###
    ###                                    ###
    ##########################################


    ####################################
    #    CCSQ TRANSFORMER FUNCTIONS    #
    ####################################

    def _trfunc_ccsq_increase_air_capture(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: Union[float, int] = 50,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Increase Direct Air Capture" CCSQ transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : 
            final total, in MT, of direct air capture capacity 
            installed at 100% implementation
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        df_strat_cur = tbe.transformation_ccsq_increase_direct_air_capture(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_enercons = self.model_enercons,
            strategy_id = strat
        )

        return df_strat_cur



    ####################################
    #    ENFU TRANSFORMER FUNCTIONS    #
    ####################################

    def _trfunc_enfu_adjust_exports(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: Union[dict, float] = 1.5,
        magnitude_type: str = "baseline_scalar",
        return_magnitude: bool = False,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Adjust Exports" ENFU transformer on input DataFrame df_input (decrease by 20%). Allows for increases in exports (> 1) or decreases (< 1).

        Parameters
        ----------
        cats_enfu : Union[List[str], None]
            Optional list of ENFU categories to apply to.
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Magnitude of decrease in exports--e.g., a 20% decrease is entered as 0.8. If using the default value of `magnitude_type == "scalar"`, this magnitude will scale the final time value downward by this factor. If entered as a dictionary, keys are fuels and values are magnitudes to apply.
            NOTE: If magnitude_type changes, then the behavior of the transformation will change.
        magnitude_type : str
            Type of magnitude, as specified in `transformers.lib.general.transformations_general`. See `?transformers.lib.general.transformations_general` for more information on the specification of magnitude_type for general transformer values. 
        return_magnitude : bool
            Return the magnitude dictionary only? NOTE: DO NOT SPECIFY IN CONFIGURATION YAMLS
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        df_out = tbe.transformation_enfu_adjust_exports(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            self.model_enercons,
            field_region = self.key_region,
            magnitude_type = magnitude_type,
            return_magnitude = return_magnitude,
            strategy_id = strat,
        )
        
        return df_out
    


    def _trfunc_enfu_adjust_prices(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 1.2,
        magnitude_type: str = "baseline_scalar",
        return_magnitude: bool = False,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Adjust Prices" ENFU transformer on input DataFrame df_input (default decreases by 20%). Allows for increases in prices (> 1) or decreases (< 1).

        Parameters
        ----------
        cats_enfu : Union[List[str], None]
            Optional list of ENFU categories to apply to.
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Magnitude of decrease in exports--e.g., a 20% decrease is entered as 0.8. If using the default value of `magnitude_type == "scalar"`, this magnitude will scale the final time value downward by this factor. If entered as a dictionary, keys are fuels and values are magnitudes to apply.
            NOTE: If magnitude_type changes, then the behavior of the transformation will change.
        magnitude_type : str
            Type of magnitude, as specified in `transformers.lib.general.transformations_general`. See `?transformers.lib.general.transformations_general` for more information on the specification of magnitude_type for general transformer values. 
        return_magnitude : bool
            Return the magnitude dictionary only? NOTE: DO NOT SPECIFY IN CONFIGURATION YAMLS
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )
        
        # get output
        out = tbe.transformation_enfu_adjust_prices(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            self.model_enercons,
            field_region = self.key_region,
            magnitude_type = magnitude_type,
            return_magnitude = return_magnitude,
            strategy_id = strat,
        )
        
        return out
    


    ####################################
    #    ENTC TRANSFORMER FUNCTIONS    #
    ####################################
    
    def _trfunc_entc_clean_hydrogen(self,
        categories_source: Union[List[str], None] = None,
        categories_target: Union[List[str], None] = None,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.95,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement "green hydrogen" transformer requirements by forcing at least 95% (or `magnitude`) of hydrogen production to come from electrolysis.
        
        Parameters
        ----------
        categories_source : Union[List[str], None]
            Hydrogen-producing technology categories that are reduced in response to increases in green hydrogen. 
            * If None, defaults to 
                [
                    "fp_hydrogen_gasification", 
                    "fp_hydrogen_reformation",
                    "fp_hydrogen_reformation_ccs"
                ]

        categories_target : Union[List[str], None]
            Hydrogen-producing technology categories that are considered green; they will produce `magnitude` of hydrogen by 100% implementation. 
            * If None, defaults to 
                [
                    "fp_hydrogen_electrolysis"
                ]

        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : 
            Target fraction of hydrogen from clean (categories_source) sources. In general, this is 95% from electrolysis.
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = self.bounded_real_magnitude(magnitude, 0.95, )

        ##  VERIFY CATEGORIES

        categories_source = (
            [
                "fp_hydrogen_gasification", 
                "fp_hydrogen_reformation",
                "fp_hydrogen_reformation_ccs"
            ]
            if not sf.islistlike(categories_source)
            else self.model_attributes.get_valid_categories(
                categories_source,
                self.model_attributes.subsec_name_entc,
            )
        )

        categories_target = (
            ["fp_hydrogen_electrolysis"]
            if not sf.islistlike(categories_target)
            else self.model_attributes.get_valid_categories(
                categories_target,
                self.model_attributes.subsec_name_entc,
            )
        )


        ##  RUN STRATEGY

        df_strat_cur = tbe.transformation_entc_clean_hydrogen(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            self.model_enerprod,
            cats_to_apply = categories_target,
            cats_response = categories_source,
            field_region = self.key_region,
            strategy_id = strat
        )

        return df_strat_cur



    def _trfunc_entc_increase_efficiency_fuel_production(self,
        df_input: Union[pd.DataFrame, None] = None,
        dict_magnitudes: Union[Dict[str, Dict[str, float]], None] = None,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
        **kwargs,
    ) -> pd.DataFrame:
        """Implement "Increase Fuel Production Efficiency" transformer. Restrict to use for technologies that produce only one fuel.

        *IMPORTANT*: This should not be used for fuel production in petroleum refinement, which produces multiple fuels. 

        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        dict_magnitudes : Dict[str, Dict[str, float]]
            Dictionary mapping fuel production technologies to input fuels and associated target efficiencies. Note that the sum of all input fuel input activity ratios cannot be less than 1 (conservation of energy)
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        # check magnitudes
        if not isinstance(dict_magnitudes, dict):
            return df_input

        # filter 
        dict_magnitudes_run = {}
        for k, v in dict_magnitudes.items():
            # check and skip; if not, init a dictionary
            if not isinstance(v, dict): continue
            if k not in dict_magnitudes_run.keys():
                dict_magnitudes_run.update({k: {}, })

            # iterate
            for j, val in v.items():
                if not sf.isnumber(val): continue
                magnitude = max(0, val)
                dict_magnitudes_run[k].update({j: magnitude, })


        ##  VERIFY CATEGORIES

        df_strat_cur = tbe.transformation_entc_increase_efficiency_of_fuel_production(
            df_input,
            dict_magnitudes_run,
            vec_implementation_ramp,
            self.model_enerprod,
            field_region = self.key_region,
            strategy_id = strat,
            **kwargs
        )

        return df_strat_cur



    def _trfunc_entc_least_cost(self,
        acceleration_factor : Union[float, int] = 2.0,
        df_input: Union[pd.DataFrame, None] = None,
        drop_frac_elec_increase_for_msp: bool = True,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Least Cost" ENTC transformer on input DataFrame df_input
        
        Parameters
        ----------
        acceleration_factor : Union[float, int]
            Factor to accelerate implementation ramp, allowing for more time with least cost. Multiplied by implementation ramp, which is then capped.
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        drop_frac_elec_increase_for_msp : bool
            * True:     Get rid of the cap in increased production to satisfy the min_share_of_production?
            * False:    Keep the cap in place. Used in situations where there's a baseline cap that shouldn't be removed.
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        df_strat_cur = tbe.transformation_entc_least_cost_solution(
            df_input,
            vec_implementation_ramp,
            self.model_attributes,
            self.model_enerprod,
            acceleration_factor = acceleration_factor,
            drop_frac_elec_increase_for_msp = drop_frac_elec_increase_for_msp,
            field_region = self.key_region,
            strategy_id = strat,
        )

        return df_strat_cur



    def _trfunc_entc_reduce_transmission_losses(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.06,
        magnitude_type: str = "final_value", # behavior here is a ceiling
        min_loss: Union[float, None] = 0.02,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Reduce Transmission Losses" ENTC transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : 
            magnitude of transmission loss in final time; behavior 
            depends on `magnitude_type`
        magnitude_type : str
            * scalar (if `magnitude_type == "basline_scalar"`)
            * final value (if `magnitude_type == "final_value"`)
            * final value ceiling (if `magnitude_type == "final_value_ceiling"`)
        min_loss : float
            Minimum feasible transmission loss in the system
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        
        df_strat_cur = tbe.transformation_entc_specify_transmission_losses(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            self.model_enerprod,
            field_region = self.key_region,
            magnitude_type = magnitude_type,
            min_loss = min_loss,
            strategy_id = strat,
        )

        return df_strat_cur



    def _trfunc_entc_renewables_target(self,
        df_input: Union[pd.DataFrame, None] = None,
        categories_entc_max_investment_ramp: Union[List[str], None] = None,
        categories_entc_renewable: Union[List[str], None] = None,
        dict_entc_renewable_target_msp: Union[Dict[str, float], None] = {},
        magnitude: float = 0.95,
        scale_non_renewables_to_match_surplus_msp: bool = False,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "renewables target" transformer (shared repeatability), which sets a Minimum Share of Production from renewable energy as a target.
        
        Parameters
        ----------
        categories_entc_max_investment_ramp : Union[List[str], None]
            Categories to cap investments in
        categories_entc_renewable : Union[List[str], None]
            Power plant technologies to consider as renewable energy sources
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        dict_entc_renewable_target_msp : Union[Dict[str, float], None]
            Optional dictionary mapping renewable ENTC categories to MSP fractions. Can be used to ensure some minimum contribution of certain renewables--e.g.,

                        {
                            "pp_hydropower": 0.1,
                            "pp_solar": 0.15
                        }

            will ensure that hydropower is at least 10% of the mix and solar is at least 15%. 
        magnitude : float
            Minimum target fraction of electricity produced from renewable sources by 100% implementation
        scale_non_renewables_to_match_surplus_msp: bool
            if True, will scale MSP from non-renewable sources to match the surplus, where surplus is calculated as 
                surplus = max(MSP_0 - T, 0)
            where R is the original total of all MSPs and T is the total renewable target. If False, MSPs are set to 0 for all non-renewable targets.
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = self.bounded_real_magnitude(magnitude, 0.95)


        # get max investment ramp categories 
        cats_entc_max_investment_ramp = self.get_entc_cats_max_investment_ramp(
            cats_entc_max_investment_ramp = categories_entc_max_investment_ramp,
        )

        # renewable categories
        force_re_techs_from_dict = isinstance(categories_entc_renewable, list)
        categories_entc_renewable = self.get_entc_cats_renewable(
            categories_entc_renewable, 
        )
        
        # dictionary mapping to target minimum shares of production
        dict_entc_renewable_target_msp = self.get_entc_dict_renewable_target_msp(
            cats_renewable = categories_entc_renewable,
            dict_entc_renewable_target_msp = dict_entc_renewable_target_msp,
        )


        # characteristics for MSP ramp 
        (
            dict_entc_renewable_target_cats_max_investment,
            vec_implementation_ramp,
            vec_implementation_ramp_renewable_cap,
            vec_msp_resolution_cap,
        ) = self.get_vectors_for_ramp_and_cap(
            categories_entc_max_investment_ramp = cats_entc_max_investment_ramp,
            vec_implementation_ramp = vec_implementation_ramp,
        )


        # finally, implement target
        df_strat_cur = tbe.transformation_entc_renewable_target(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_enerprod,
            dict_cats_entc_max_investment = dict_entc_renewable_target_cats_max_investment,
            field_region = self.key_region,
            force_re_techs_from_dict = force_re_techs_from_dict,
            magnitude_renewables = dict_entc_renewable_target_msp,
            scale_non_renewables_to_match_surplus_msp = scale_non_renewables_to_match_surplus_msp,
            strategy_id = strat,
        )

        return df_strat_cur



    



    ####################################
    #    FGTV TRANSFORMER FUNCTIONS    #
    ####################################
        
    def _trfunc_fgtv_maximize_flaring(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.8,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Maximize Flaring" FGTV transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Fraction of vented methane that is flared.
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        # verify magnitude
        magnitude = self.bounded_real_magnitude(magnitude, 0.8)

        
        df_strat_cur = tbe.transformation_fgtv_maximize_flaring(
            df_input,
            magnitude, 
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_enercons = self.model_enercons,
            strategy_id = strat
        )

        return df_strat_cur



    def _trfunc_fgtv_minimize_leaks(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.8,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Minimize Leaks" FGTV transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Fraction of leaky sources (pipelines, storage, etc) that are fixed
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        # verify magnitude
        magnitude = self.bounded_real_magnitude(magnitude, 0.8)

        
        df_strat_cur = tbe.transformation_fgtv_reduce_leaks(
            df_input,
            magnitude, 
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_enerprod = self.model_enerprod,
            strategy_id = strat
        )

        return df_strat_cur



    ####################################
    #    INEN TRANSFORMER FUNCTIONS    #
    ####################################

    def _trfunc_inen_fuel_switch_low_and_high_temp(self,
        df_input: Union[pd.DataFrame, None] = None,
        frac_high_given_high: Union[float, dict, None] = None,
        frac_switchable: float = 0.9, 
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Fuel switch low-temp thermal processes to industrial heat pumps" or/and "Fuel switch medium and high-temp thermal processes to hydrogen and electricity" INEN transformations on input DataFrame df_input (note: these must be combined in a new function instead of as a composition due to the electricity shift in high-heat categories)
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        frac_high_given_high : Union[float, dict, None]
            In high heat categories, fraction of heat demand that is high (NOTE: needs to be switched to per industry). 
            * If specified as a float, this is applied to all high heat categories
            * If specified as None, uses the following dictionary as a default:
                (TEMP: from https://www.sciencedirect.com/science/article/pii/S0360544222018175?via%3Dihub#bib34 [see sainz_et_al_2022])

                {
                    "cement": 0.88, # use non-metallic minerals
                    "chemicals": 0.5, 
                    "glass": 0.88, 
                    "lime_and_carbonite": 0.88, 
                    "metals": 0.92,
                    "paper": 0.18, 
                }

        frac_switchable : float
            Fraction of demand that can be switched 
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )
        

        dict_frac_high_given_high_def, cats_inen_low_med_heat = self.get_inen_parameters()

        # calculate some fractions
        if frac_high_given_high is None:
            frac_high_given_high = dict_frac_high_given_high_def
        
        elif sf.isnumber(frac_high_given_high):
            frac_high_given_high = self.bounded_real_magnitude(frac_high_given_high, 0.5)
            frac_high_given_high = dict(
                (k, frac_high_given_high) for k in dict_frac_high_given_high_def.keys()
            )

        # do some checks
        frac_high_given_high = self.model_attributes.get_valid_categories_dict(
            frac_high_given_high,
            self.model_attributes.subsec_name_inen,
        )


        # iterate over each high-heat industrial case
        df_out = df_input.copy()

        for (cat, frac) in frac_high_given_high.items():

            frac_low_given_high = 1.0 - frac
            frac_switchable = self.bounded_real_magnitude(frac_switchable, 0.9)

            frac_inen_low_temp_elec_given_high = frac_switchable*frac_low_given_high
            frac_inen_high_temp_elec_hydg = frac_switchable*frac
            
            # set up fractions 
            frac_shift_hh_elec = frac_inen_low_temp_elec_given_high + frac_inen_high_temp_elec_hydg/2
            frac_shift_hh_elec /= frac_switchable

            frac_shift_hh_hydrogen = frac_inen_high_temp_elec_hydg/2
            frac_shift_hh_hydrogen /= frac_switchable

            # HIGH HEAT CATS ONLY
            # Fuel switch high-temp thermal processes + Fuel switch low-temp thermal processes to industrial heat pumps
            df_out = tbe.transformation_inen_shift_modvars(
                df_out,
                frac_switchable,
                vec_implementation_ramp, 
                self.model_attributes,
                categories = [cat],
                dict_modvar_specs = {
                    self.model_enercons.modvar_inen_frac_en_electricity: frac_shift_hh_elec,
                    self.model_enercons.modvar_inen_frac_en_hydrogen: frac_shift_hh_hydrogen,
                },
                field_region = self.key_region,
                model_enercons = self.model_enercons,
                strategy_id = strat
            )


        # LOW HEAT CATS ONLY
        # + Fuel switch low-temp thermal processes to industrial heat pumps
        df_out = tbe.transformation_inen_shift_modvars(
            df_out,
            frac_switchable,
            vec_implementation_ramp, 
            self.model_attributes,
            categories = cats_inen_low_med_heat,
            dict_modvar_specs = {
                self.model_enercons.modvar_inen_frac_en_electricity: 1.0
            },
            field_region = self.key_region,
            magnitude_relative_to_baseline = True,
            model_enercons = self.model_enercons,
            strategy_id = strat
        )

        return df_out



    def _trfunc_inen_maximize_efficiency_energy(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.3,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Maximize Industrial Energy Efficiency" INEN transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Magnitude of energy efficiency increase (applied to industrial efficiency factor)
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = self.bounded_real_magnitude(magnitude, 0.3)
        
        df_strat_cur = tbe.transformation_inen_maximize_energy_efficiency(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_enercons = self.model_enercons,
            strategy_id = strat
        )

        return df_strat_cur



    def _trfunc_inen_maximize_efficiency_production(self,
        categories: Union[List[str], None] = None,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.4,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Maximize Industrial Production Efficiency" INEN transformer on input DataFrame df_input
        
        Parameters
        ----------
        categories : Union[List[str], None]
            Optional categories to apply to
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Magnitude of energy efficiency increase (applied to industrial production factor)
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = self.bounded_real_magnitude(magnitude, 0.4)
        
        df_strat_cur = tbe.transformation_inen_maximize_production_efficiency(
            df_input,
            magnitude, 
            vec_implementation_ramp,
            self.model_attributes,
            categories = categories,
            field_region = self.key_region,
            model_enercons = self.model_enercons,
            strategy_id = strat
        )

        return df_strat_cur



    ####################################
    #    SCOE TRANSFORMER FUNCTIONS    #
    ####################################

    def _trfunc_scoe_decrease_heat_energy_demand(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.5,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Reduce end-use demand for heat energy by improving building shell" SCOE transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Reduction in heat energy demand, driven by retrofitting and changes in use
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = self.bounded_real_magnitude(magnitude, 0.5)
        
        df_strat_cur = tbe.transformation_scoe_decrease_demand_for_heat_energy(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_enercons = self.model_enercons,
            strategy_id = strat
        )

        return df_strat_cur
    


    def _trfunc_scoe_fuel_switch_heat(self,
        cat_enfu_target: Union[str, None] = None,
        cats_enfu_source : Union[List[str], None] = None,
        cats_scoe_apply: Union[List[str], None] = None,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.95,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Switch to electricity for heat using heat pumps, electric stoves, etc." INEN transformer on input DataFrame df_input
        
        Parameters
        ----------
        cat_enfu_target : Union[str, None]
            Optional specification of target fuel to shift into. If None, defaults to electricity.
        cats_enfu_source : Union[List[str], None]
            Optional specification of source fuel categories to shift out of. If None, defaults to all fuels.
        cats_scoe_apply : Union[List[str], None]
            Optional list of SCOE categories to apply to
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Magntiude of fraction of heat energy that is electrified
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = self.bounded_real_magnitude(magnitude, 0.95)
        
        df_strat_cur = tbe.transformation_scoe_electrify_category_to_target(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            cat_enfu_target = cat_enfu_target,
            cats_enfu_source = cats_enfu_source,
            cats_scoe_apply = cats_scoe_apply,
            field_region = self.key_region,
            model_enercons = self.model_enercons,
            strategy_id = strat
        )

        return df_strat_cur



    def _trfunc_scoe_increase_applicance_efficiency(self,
        df_input: Union[pd.DataFrame, None] = None,
        categories: Union[List[str], None] = None,
        magnitude: Union[Dict[str, float], float] = 0.5,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Increase appliance efficiency" SCOE transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Fractional increase in applieance energy efficiency OR dictionary 
            mapping SCOE category to fractional increase
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = self.bounded_real_magnitude(magnitude, 0.75)

        df_strat_cur = tbe.transformation_scoe_decrease_demand_for_appliance_energy(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            categories = categories,
            field_region = self.key_region,
            model_enercons = self.model_enercons,
            strategy_id = strat
        )

        return df_strat_cur
    


    def _trfunc_scoe_increase_heat_efficiency(self,
        df_input: Union[pd.DataFrame, None] = None,
        dict_cats_to_magnitude: Union[dict, float] = 0.2,
        return_dict_cats_to_magnitude: bool = False,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Increase efficiency of SCOE Heat technologies" SCOE transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        dict_cats_to_magnitude : Union[dict, float]
            Dictionary mapping fuel categories (ENFU) to scalar increase in.
                * float:    apply this to all fuel categories (except for eletricity)
                * dict:     apply the specification to select categories
        return_dict_cats_to_magnitude : bool
            Return only the dictionary that is used?
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        # implement the transformation
        df_out = tbe.transformation_scoe_increase_energy_efficiency_heat(
            df_input,
            dict_cats_to_magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_enercons = self.model_enercons,
            return_dict_cats_to_magnitude = return_dict_cats_to_magnitude,
            strategy_id = strat,
        )

        return df_out
    

    


    ####################################
    #    TRDE TRANSFORMER FUNCTIONS    #
    ####################################

    def _trfunc_trde_reduce_demand(self,
        df_input: pd.DataFrame = None,
        magnitude: float = 0.25,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Reduce Demand" TRDE transformer on input DataFrame
            df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitud e: float
            Fractional reduction in transportation demand applied to all transportation categories.
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = self.bounded_real_magnitude(magnitude, 0.25)

        df_out = tbe.transformation_trde_reduce_demand(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_enercons = self.model_enercons,
            strategy_id = strat
        )
        
        return df_out

    

    ####################################
    #    TRNS TRANSFORMER FUNCTIONS    #
    ####################################

    def _trfunc_trns_electrify_road_light_duty(self,
        categories: List[str] = ["road_light"],
        dict_fuel_allocation: Union[dict, None] = None,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.7,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Electrify Light-Duty" TRNS transformer on input DataFrame df_input
        
        Parameters
        ----------
        categories : List[str]
            Transportation categories to include; defaults to "road_light"
        dict_fuel_allocation : Union[dict, None]
            Optional dictionary defining fractional allocation of fuels in fuel switch. If undefined, defaults to
                {
                    "fuel_electricity": 1.0
                }
            
            NOTE: keys must be valid TRNS fuels and values in the dictionary 
            must sum to 1.

        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            fraction of light duty vehicles electrified 
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        # bound the magnitude and check categories
        magnitude = self.bounded_real_magnitude(magnitude, 0.7)
        categories = self.model_attributes.get_valid_categories(
            categories,
            self.model_attributes.subsec_name_trns
        )

        # check the specification of the fuel allocation dictionary
        dict_modvar_specs = self.check_trns_fuel_switch_allocation_dict(
            dict_fuel_allocation,
            {
                self.model_enercons.modvar_trns_fuel_fraction_electricity: 1.0
            }
        )


        df_out = tbe.transformation_trns_fuel_shift_to_target(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            categories = categories,
            dict_modvar_specs = dict_modvar_specs,
            field_region = self.key_region,
            magnitude_type = "transfer_scalar",
            model_enercons = self.model_enercons,
            strategy_id = strat
        )
        
        return df_out
    
    
    
    
    def _trfunc_trns_electrify_rail(self,
        categories: List[str] = ["rail_freight", "rail_passenger"],
        dict_fuel_allocation: Union[dict, None] = None,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.25,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Electrify Rail" TRNS transformer on input DataFrame df_input
        
        Parameters
        ----------
        categories : List[str]
            Transportation categories to include; defaults to ["rail_freight", "rail_passenger"]
        dict_fuel_allocation : Union[dict, None]
            Optional dictionary dictionary defining fractional allocation of fuels in fuel switch. If undefined, defaults to
                {
                    "fuel_electricity": 1.0
                }
            
            NOTE: keys must be valid TRNS fuels and values in the dictionary 
            must sum to 1.

        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude: float
            fraction of light duty vehicles electrified 
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )
        
        model_enercons = self.model_enercons

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        # bound the magnitude and check categories
        magnitude = self.bounded_real_magnitude(magnitude, 0.25)
        categories = self.model_attributes.get_valid_categories(
            categories,
            self.model_attributes.subsec_name_trns
        )

        # check the specification of the fuel allocation dictionary
        dict_modvar_specs = self.check_trns_fuel_switch_allocation_dict(
            dict_fuel_allocation,
            {
                self.model_enercons.modvar_trns_fuel_fraction_electricity: 1.0
            }
        )

        df_out = tbe.transformation_trns_fuel_shift_to_target(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            categories = categories,
            dict_modvar_specs = dict_modvar_specs,
            field_region = self.key_region,
            magnitude_type = "transfer_scalar",
            model_enercons = self.model_enercons,
            strategy_id = strat
        )
        
        return df_out
    
    
    
    def _trfunc_trns_fuel_switch_maritime(self,
        categories: List[str] = ["water_borne"],
        dict_allocation_fuels_target: Union[dict, None] = None,
        df_input: Union[pd.DataFrame, None] = None,
        fuels_source: List[str] = ["fuel_diesel", "fuel_gasoline"],
        magnitude: float = 0.7,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Fuel-Swich Maritime" TRNS transformer on input DataFrame df_input. By default, transfers mangitude to hydrogen from gasoline and diesel; e.g., with magnitude = 0.7, then 70% of diesel and gas demand are transfered to fuels in fuels_target. The rest of the fuel demand is then transferred to electricity. 
        
        Parameters
        ----------
        categories : List[str]
            Transportation categories to include; defaults to ["water_borne"]
        dict_allocation_fuels_target : Union[dict, None]
            Optional dictionary allocating target fuels. If None, defaults to
            {
                "fuel_hydrogen": 1.0,
            }

        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        fuels_source : List[str]
            Fuels to transfer out; for F the percentage of TRNS demand met by fuels in fuels source, M*F (M = magtnitude) is transferred to fuels defined in dict_allocation_fuels_target
        magnitude : float
            Fraction of fuels_source (gas and diesel, e.g.) that is shifted to target fuels fuels_target (hydrogen is default, can include ammonia) for categories. Note, remaining is shifted to electricity
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        ##  CHECKS AND INIT

        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )
        
        model_enercons = self.model_enercons

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        # bound the magnitude and check categories
        magnitude = self.bounded_real_magnitude(magnitude, 0.7)
        categories = self.model_attributes.get_valid_categories(
            categories,
            self.model_attributes.subsec_name_trns
        )

        # check the specification of the fuel allocation dictionary
        dict_modvar_specs = self.check_trns_fuel_switch_allocation_dict(
            dict_allocation_fuels_target,
            {
                self.model_enercons.modvar_trns_fuel_fraction_hydrogen: 1.0
            }
        )
        
        # get fuel source modvars
        fuels_source = self.model_attributes.get_valid_categories(
            fuels_source,
            self.model_attributes.subsec_name_enfu
        )
        modvars_source = [
            (
                self.model_enercons
                .dict_trns_fuel_categories_to_fuel_variables
                .get(x)
                .get("fuel_fraction")
            )
            for x in fuels_source
        ]

        
        ##  RUN TRANSFORMATION IN TWO STAGES

        # transfer magnitude (frac) of source fuels to fuels_target
        df_out = tbe.transformation_trns_fuel_shift_to_target(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            categories = categories,
            dict_modvar_specs = dict_modvar_specs,
            field_region = self.key_region,
            modvars_source = modvars_source,
            #[
            #    self.model_enercons.modvar_trns_fuel_fraction_diesel,
            #    self.model_enercons.modvar_trns_fuel_fraction_gasoline
            #],
            magnitude_type = "transfer_scalar",
            model_enercons = self.model_enercons,
            strategy_id = strat
        )

        # transfer remaining diesel + gasoline to electricity
        df_out = tbe.transformation_trns_fuel_shift_to_target(
            df_out,
            1.0,
            vec_implementation_ramp,
            self.model_attributes,
            categories = categories,
            dict_modvar_specs = {
                self.model_enercons.modvar_trns_fuel_fraction_electricity: 1.0
            },
            field_region = self.key_region,
            modvars_source = modvars_source,
            magnitude_type = "transfer_scalar",
            model_enercons = self.model_enercons,
            strategy_id = strat
        )
        
        return df_out
    
    
    
    def _trfunc_trns_fuel_switch_road_medium_duty(self,
        categories: List[str] = [
            "road_heavy_freight", 
            "road_heavy_regional", 
            "public"
        ],
        dict_allocation_fuels_target: Union[dict, None] = None,
        df_input: Union[pd.DataFrame, None] = None,
        fuels_source: List[str] = ["fuel_diesel", "fuel_gasoline"],
        magnitude: float = 0.7,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Fuel-Switch Medium Duty" TRNS transformer on input DataFrame df_input. By default, transfers mangitude to electricity from gasoline and diesel; e.g., with magnitude = 0.7, then 70% of diesel and gas demand are transfered to fuels in fuels_target. The rest of the fuel demand is then transferred to hydrogen. 
        
        Parameters
        ----------
        categories : List[str]
            Transportation categories to include; defaults to 
            [
                "road_heavy_freight", 
                "road_heavy_regional", 
                "public"
            ]
        dict_allocation_fuels_target : Union[dict, None]
            Optional dictionary allocating target fuels. If None, defaults to
            {
                "fuel_electricity": 1.0,
            }

        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        fuels_source : List[str]
            Fuels to transfer out; for F the percentage of TRNS demand met by fuels in fuels source, M*F (M = magtnitude) is transferred to fuels defined in dict_allocation_fuels_target
        magnitude : float
            Fraction of fuels_source (gas and diesel, e.g.) that shifted to target fuels fuels_target (hydrogen is default, can include ammonia). Note, remaining is shifted to electricity
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        ##  CHECKS AND INIT

        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )
        
        model_enercons = self.model_enercons

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        # bound the magnitude and check categories
        magnitude = self.bounded_real_magnitude(magnitude, 0.7)
        categories = self.model_attributes.get_valid_categories(
            categories,
            self.model_attributes.subsec_name_trns
        )

        # check the specification of the fuel allocation dictionary
        dict_modvar_specs = self.check_trns_fuel_switch_allocation_dict(
            dict_allocation_fuels_target,
            {
                self.model_enercons.modvar_trns_fuel_fraction_electricity: 1.0
            }
        )
        
        # get fuel source modvars
        fuels_source = self.model_attributes.get_valid_categories(
            fuels_source,
            self.model_attributes.subsec_name_enfu
        )
        modvars_source = [
            (
                self.model_enercons
                .dict_trns_fuel_categories_to_fuel_variables
                .get(x)
                .get("fuel_fraction")
            )
            for x in fuels_source
        ]


        ##  DO STAGED IMPLEMENTATION

        # transfer 70% of diesel + gasoline to electricity
        df_out = tbe.transformation_trns_fuel_shift_to_target(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            categories = categories,
            dict_modvar_specs = dict_modvar_specs,
            field_region = self.key_region,
            modvars_source = modvars_source,
            #modvars_source = [
            #    self.model_enercons.modvar_trns_fuel_fraction_diesel,
            #    self.model_enercons.modvar_trns_fuel_fraction_gasoline
            #],
            magnitude_type = "transfer_scalar",
            model_enercons = self.model_enercons,
            strategy_id = strat
        )

        # transfer remaining diesel + gasoline to hydrogen
        df_out = tbe.transformation_trns_fuel_shift_to_target(
            df_out,
            1.0,
            vec_implementation_ramp,
            self.model_attributes,
            categories = categories,
            dict_modvar_specs = {
                self.model_enercons.modvar_trns_fuel_fraction_hydrogen: 1.0
            },
            field_region = self.key_region,
            modvars_source = modvars_source,
            magnitude_type = "transfer_scalar",
            model_enercons = self.model_enercons,
            strategy_id = strat
        )
    
        return df_out
    

    
    def _trfunc_trns_increase_efficiency_electric(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.25,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Increase Electric Efficiency" TRNS transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Increase the efficiency of electric vehicales by this proportion
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = self.bounded_real_magnitude(magnitude, 0.25)
        
        df_out = tbe.transformation_trns_increase_energy_efficiency_electric(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_enercons = self.model_enercons,
            strategy_id = strat
        )
        
        return df_out



    def _trfunc_trns_increase_efficiency_non_electric(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.25,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Increase Non-Electric Efficiency" TRNS transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Increase the efficiency of non-electric vehicales by this proportion
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = self.bounded_real_magnitude(magnitude, 0.25)

        df_out = tbe.transformation_trns_increase_energy_efficiency_non_electric(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_enercons = self.model_enercons,
            strategy_id = strat
        )
        
        return df_out



    def _trfunc_trns_increase_occupancy_light_duty(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.25,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Increase Vehicle Occupancy" TRNS transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Increase the occupancy rate of light duty vehicles by this proporiton
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = self.bounded_real_magnitude(magnitude, 0.25)
        
        df_out = tbe.transformation_trns_increase_vehicle_occupancy(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_enercons = self.model_enercons,
            strategy_id = strat
        )
        
        return df_out



    def _trfunc_trns_mode_shift_freight(self,
        categories_out: List[str] = ["aviation", "road_heavy_freight"],
        dict_categories_target: Union[Dict[str, float], None] = None,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.2,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Mode Shift Freight" TRNS transformer on input DataFrame df_input. By Default, transfer 20% of aviation and road heavy freight to rail freight.
        
        Parameters
        ----------
        categories_out : List[str] 
            Categories to shift out of 
        dict_categories_target : Union[Dict[str, float], None]
            Dictionary mapping target categories to proportional allocation of mode mass. If None, defaults to
            {
                "rail_freight": 1.0
            }

        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Magnitude of mode mass to shift out of cats_out
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """

        ##  CHECKS AND INIT

        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        # check magnitude and categories
        magnitude = self.bounded_real_magnitude(magnitude, 0.2)
        categories_out = self.model_attributes.get_valid_categories(
            categories_out,
            self.model_attributes.subsec_name_trns,
        )

        # check the target dictionary
        dict_categories_target_out = self.check_trns_tech_allocation_dict(
            dict_categories_target,
            {
                "rail_freight": 1.0
            }
        )
        
        df_out = tbg.transformation_general(
            df_input,
            self.model_attributes,
            {
                self.model_enercons.modvar_trns_modeshare_freight: {
                    "bounds": (0, 1),
                    "magnitude": magnitude,
                    "magnitude_type": "transfer_value_scalar",
                    "categories_source": categories_out,
                    "categories_target": dict_categories_target_out,
                    "vec_ramp": vec_implementation_ramp
                }
            },
            field_region = self.key_region,
            strategy_id = strat
        )
        
        return df_out



    def _trfunc_trns_mode_shift_public_private(self,
        categories_out: List[str] = ["road_light"],
        dict_categories_target: Union[Dict[str, float], None] = None,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.3,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Mode Shift Passenger Vehicles to Others" TRNS 
            transformer on input DataFrame df_input
        
        Parameters
        ----------
        categories_out : List[str] 
            Categories to shift out of
        dict_categories_target : Union[Dict[str, float], None]
            Dictionary mapping target categories to proportional allocation of mode mass. If None, defaults to
            {
                "human_powered": (1/6),
                "powered_bikes": (2/6),
                "public": 0.5
            }

        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Magnitude of mode mass to shift out of cats_out
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        # check magnitude and categories
        magnitude = self.bounded_real_magnitude(magnitude, 0.3)
        categories_out = self.model_attributes.get_valid_categories(
            categories_out,
            self.model_attributes.subsec_name_trns,
        )

        # check the target dictionary
        dict_categories_target_out = self.check_trns_tech_allocation_dict(
            dict_categories_target,
            {
                "human_powered": (1/6),
                "powered_bikes": (2/6),
                "public": 0.5
            }
        )


        df_out = tbg.transformation_general(
            df_input,
            self.model_attributes,
            {
                self.model_enercons.modvar_trns_modeshare_public_private: {
                    "bounds": (0, 1),
                    "magnitude": magnitude,
                    "magnitude_type": "transfer_value_scalar",
                    "categories_source": categories_out,
                    "categories_target": dict_categories_target_out,
                    "vec_ramp": vec_implementation_ramp
                }
            },
            field_region = self.key_region,
            strategy_id = strat
        )
        
        return df_out
    
    

    def _trfunc_trns_mode_shift_regional(self,
        dict_categories_out: Dict[str, float] = {
            "aviation": 0.1,
            "road_light": 0.2,
        },
        dict_categories_target: Union[Dict[str, float], None] = None,
        df_input: Union[pd.DataFrame, None] = None,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Mode Shift Regional Travel" TRNS transformer on input DataFrame df_input
        
        Parameters
        ----------
        dict_categories_out : Dict[str, float]
            Dictionary mapping categories to shift out of to the magnitude of the outward shift
        dict_categories_target : Union[Dict[str, float], None]
            Dictionary mapping target categories to proportional allocation of mode mass. If None, defaults to
            {
                "road_heavy_regional": 1.0
            }

        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        # check the target dictionary
        dict_categories_target_out = self.check_trns_tech_allocation_dict(
            dict_categories_target,
            {

                "road_heavy_regional": 1.0,
            }
        )
        
        dict_categories_out = self.check_trns_tech_allocation_dict(
            dict_categories_out,
            {
                "aviation": 0.1,
                "road_light": 0.2,
            },
            sum_check = "leq",
        )
        

        ##  APPLY THE TRANSFORMATION(S) ITERATIVELY

        df_out = df_input.copy()

        for (cat, mag) in dict_categories_out.items():
   
            df_out = tbg.transformation_general(
                df_out,
                self.model_attributes,
                {
                    self.model_enercons.modvar_trns_modeshare_regional: {
                        "bounds": (0, 1),
                        "magnitude": mag,
                        "magnitude_type": "transfer_value_scalar",
                        "categories_source": [cat],
                        "categories_target": dict_categories_target_out,
                        "vec_ramp": vec_implementation_ramp
                    }
                },
                field_region = self.key_region,
                strategy_id = strat
            )


        
        return df_out
    



    ########################################
    ###                                  ###
    ###    IPPU TRANSFORMER FUNCTIONS    ###
    ###                                  ###
    ########################################

    def _trfunc_ippu_reduce_cement_clinker(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.5,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Reduce cement clinker" IPPU transformer on input DataFrame df_input. Implements a cap on the fraction of cement that is produced using clinker (magnitude)
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            fraction of cement producd using clinker
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = self.bounded_real_magnitude(magnitude, 0.5)
        
        df_out = tbg.transformation_general(
            df_input,
            self.model_attributes,
            {
                self.model_ippu.modvar_ippu_clinker_fraction_cement: {
                    "bounds": (0, 1),
                    "magnitude": magnitude,
                    "magnitude_type": "final_value_ceiling",
                    "vec_ramp": vec_implementation_ramp
                }
            },
            field_region = self.key_region,
            strategy_id = strat,
        )

        return df_out



    def _trfunc_ippu_reduce_demand(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.3,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Demand Management" IPPU transformer on input DataFrame df_input. Reduces industrial production.
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Fractional reduction in demand in accordance with vec_implementation_ramp
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = self.bounded_real_magnitude(magnitude, 0.3)

        df_out = tbi.transformation_ippu_reduce_demand(
            df_input,
            magnitude,
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_ippu = self.model_ippu,
            strategy_id = strat
        )

        return df_out


    
    def _trfunc_ippu_reduce_hfcs(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.1,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Reduces HFCs" IPPU transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Fractional reduction in HFC emissions in accordance with vec_implementation_ramp
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = self.bounded_real_magnitude(magnitude, 0.1)

        df_out = tbi.transformation_ippu_scale_emission_factor(
            df_input,
            {"hfc": magnitude}, # applies to all HFC emission factors
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_ippu = self.model_ippu,
            strategy_id = strat,
        )        

        return df_out
    


    def _trfunc_ippu_reduce_n2o(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.1,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Reduces N2O" IPPU transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Fractional reduction in IPPU N2O emissions in accordance with vec_implementation_ramp
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = self.bounded_real_magnitude(magnitude, 0.1)

        df_out = tbi.transformation_ippu_scale_emission_factor(
            df_input,
            {
                self.model_ippu.modvar_ippu_ef_n2o_per_gdp_process : magnitude,
                self.model_ippu.modvar_ippu_ef_n2o_per_prod_process : magnitude,
            },
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_ippu = self.model_ippu,
            strategy_id = strat,
        )        

        return df_out


    
    def _trfunc_ippu_reduce_other_fcs(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.1,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Reduces Other FCs" IPPU transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : 
            Fractional reduction in IPPU other FC emissions in accordance with vec_implementation_ramp
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = self.bounded_real_magnitude(magnitude, 0.1)

        df_out = tbi.transformation_ippu_scale_emission_factor(
            df_input,
            {"other_fc": magnitude}, # applies to all Other Fluorinated Compound emission factors
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_ippu = self.model_ippu,
            strategy_id = strat,
        )        

        return df_out



    def _trfunc_ippu_reduce_pfcs(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude: float = 0.1,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, None] = None,
    ) -> pd.DataFrame:
        """Implement the "Reduces Other FCs" IPPU transformer on input DataFrame df_input
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude : float
            Fractional reduction in IPPU other FC emissions in 
            accordance with vec_implementation_ramp
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )

        magnitude = self.bounded_real_magnitude(magnitude, 0.1)

        df_out = tbi.transformation_ippu_scale_emission_factor(
            df_input,
            {"pfc": magnitude}, # applies to all PFC emission factors
            vec_implementation_ramp,
            self.model_attributes,
            field_region = self.key_region,
            model_ippu = self.model_ippu,
            strategy_id = strat,
        )        

        return df_out




    ##################################################
    ###                                            ###
    ###    CROSS-SECTORAL TRANSFORMER FUNCTIONS    ###
    ###                                            ###
    ##################################################

    def _trfunc_pflo_healthier_diets(self,
        df_input: Union[pd.DataFrame, None] = None,
        magnitude_red_meat: float = 0.5,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Healthier Diets" transformer on input DataFrame df_input (affects GNRL and and AGRC [NOTE: AGRC component currently not implemented]).
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        magnitude_red_meat : float
            Final period maximum fraction of per capita red meat consumption relative to baseline (e.g., 0.5 means that people eat 50% as much red meat as they would have without the intervention)
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        df_out = tbg.transformation_general(
            df_input,
            self.model_attributes,
            {
                self.model_socioeconomic.modvar_gnrl_frac_eating_red_meat: {
                    "bounds": (0, 1),
                    "magnitude": magnitude_red_meat,
                    "magnitude_type": "final_value_ceiling",
                    "vec_ramp": vec_implementation_ramp
                },

                # TEMPORARY UNTIL A DEMAND SCALAR CAN BE ADDED IN
                # self.model_afolu.modvar_agrc_elas_crop_demand_income: {
                #    "bounds": (-2, 2),
                #    "categories": ["sugar_cane"],
                #    "magnitude": -0.2,
                #    "magnitude_type": "final_value_ceiling",
                #    "vec_ramp": vec_implementation_ramp
                # },
            },
            field_region = self.key_region,
            strategy_id = strat,
        )

        return df_out



    def _trfunc_pflo_industrial_ccs(self,
        df_input: Union[pd.DataFrame, None] = None,
        dict_magnitude_eff: Union[dict, float, None] = 0.9,
        dict_magnitude_prev: Union[dict, None] = None,
        return_prevalence_dict: bool = False,
        strat: Union[int, None] = None,
        vec_implementation_ramp: Union[np.ndarray, Dict[str, int], None] = None,
    ) -> pd.DataFrame:
        """Implement the "Industrial Point of Capture" transformer on input DataFrame df_input (affects IPPU and INEN).
        
        Parameters
        ----------
        df_input : pd.DataFrame
            Optional data frame containing trajectories to modify
        dict_magnitude_eff : Union[Dict[str, float], float, None]
            Optional float specifying capture efficacy as a final value (e.g., a 90% target efficacy is entered as 0.9)  OR  dictionary mapping individual categories to target efficacies (must be specified for each category). 
            * If None, does not modify
        dict_magnitude_prev : Union[Dict[str, float], None]
            Optional dictionary mapping industrial categories to prevalence of CCS. If None, defaults to 
            
                dict_magnitude_prev = {
                    "cement": 0.8,
                    "chemicals": 0.8,
                    "metals": 0.8,
                    "plastic": 0.8,
                }

        return_prevalence_dict : bool
            Return the prevalence dictionary only? NOTE: DO NOT SPECIFY IN CONFIGURATION YAMLS
        strat : int
            Optional strategy value to specify for the transformation
        vec_implementation_ramp : Union[np.ndarray, Dict[str, int], None]
            Optional vector or dictionary specifying the implementation scalar ramp for the transformation. If None, defaults to a uniform ramp that starts at the time specified in the configuration.
        """
        # check input dataframe
        df_input = (
            self.baseline_inputs
            if not isinstance(df_input, pd.DataFrame) 
            else df_input
        )

        # check implementation ramp
        vec_implementation_ramp = self.check_implementation_ramp(
            vec_implementation_ramp,
            df_input,
        )


        # check effectiveness dictionary
        dict_magnitude_eff = (
            self.model_attributes.get_valid_categories_dict(
                dict_magnitude_eff,
                self.model_attributes.subsec_name_inen,
            )
            if isinstance(dict_magnitude_eff, dict)
            else (
                self.bounded_real_magnitude(dict_magnitude_eff, 0.9)
                if sf.isnumber(dict_magnitude_eff)
                else None
            )
        )

        # check the prevalence dictionary
        dict_magnitude_prev = (
            {
                "cement": 0.8,
                "chemicals": 0.8,
                "metals": 0.8,
                "plastic": 0.8,
            }
            if not isinstance(dict_magnitude_prev, dict)
            else dict_magnitude_prev
        )

        dict_magnitude_prev = self.model_attributes.get_valid_categories_dict(
            dict_magnitude_prev,
            self.model_attributes.subsec_name_inen,
        )

        if return_prevalence_dict:
            return dict_magnitude_prev
        

        # increase prevalence of capture
        df_out = tbs.transformation_mlti_industrial_carbon_capture(
            df_input,
            dict_magnitude_eff,
            dict_magnitude_prev,
            vec_implementation_ramp,
            self.model_attributes,
            model_ippu = self.model_ippu,
            field_region = self.key_region,
            strategy_id = strat,
        )

        return df_out





########################
#    SOME FUNCTIONS    #
########################

def extract_variable_field_group(
    df: pd.DataFrame,
    field_code: str = _FIELD_TRANSFORMER_KERNEL_CODE,
    field_variable: str = "variable",
    field_variable_field: str = "variable_field",
    field_sample_group: str = "sample_group",
    sample_group: Union[int, None] = None,
    seed_variable_field: Union[str, None] = None,
) -> Union[Tuple[pd.DataFrame, pd.DataFrame], None]:
    """Extract a group DataFrame based on transformer/transformation code and 
        variable field. Returns a tuple of DataFrames

        df_group      # DataFrame of rows within group
        df_out_group  # DataFrame of rows outside of group

    Function Arguments
    ------------------
    df : pd.DataFrame
        DataFrame to extract groups from. 

    Keyword Arguments
    -----------------
    field_code : str
        Fiel storing the transformer or transformation code
    """

    # check the seed
    seed_variable_field = (
        df[field_variable_field].iloc[0]
        if not isinstance(seed_variable_field, str)
        else seed_variable_field
    )

    # start filtering 
    ind_filt = df[field_variable_field].isin([seed_variable_field])
    if ind_filt.sum() == 0:
        return None

    # fields to try
    ordering = [field_variable_field, field_code]


    ##  GO BACK AND FORTH BETWEEN FIELDS, EXPANDING UNTIL IT STOPS
    
    size = 0
    i = 1
    
    while ind_filt.sum() != size:

        size = ind_filt.sum()
        
        # get the next field 
        k = i%2
        field = ordering[k]

        space_new = df[ind_filt][field].unique() 
        ind_filt |= df[field].isin(space_new)
        
        i += 1

    # get group and add if specified
    df_in_group = df[ind_filt].reset_index(drop = True, )
    df_out_group = df[~ind_filt].reset_index(drop = True, )
    if sample_group is not None:
        df_in_group[field_sample_group] = sample_group
    
    out = (df_in_group, df_out_group, )

    return out



def is_transformer_kernel(
    obj: Any,
) -> bool:
    """
    Determine if the object is a Transformer
    """
    out = hasattr(obj, "is_transformer_kernel")
    uuid = getattr(obj, "_uuid", None)

    out &= (
        uuid == _MODULE_UUID
        if uuid is not None
        else False
    )

    return out



def is_transformer_kernels(
    obj: Any,
) -> bool:
    """
    Determine if the object is a Transformers
    """
    out = hasattr(obj, "is_transformer_kernels")
    uuid = getattr(obj, "_uuid", None)

    out &= (
        uuid == _MODULE_UUID
        if uuid is not None
        else False
    )

    return out
