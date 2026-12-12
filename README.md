# About

SISEPUEDE (**SI**mulation of **SE**ctoral **P**athways for **U**ncertainty **E**xploration in **DE**carbonization) is a bottom-up integrated emissions modeling framework designed to support long term decarbonization policy planning through the use of policy transformations within an administrative region (such as a country). SISEPUEDE structures sectoral interactions as a directed acyclic graph, allowing efficient estimation of sector-specific scenarios. The internal uncertainty framework supports the evaluation of hundreds of thousands of cases in hours in cloud and high-performance computing environments.

The SISEPUEDE package contains the following components

* A complete, multi-sectoral emissions model stored in the `SISEPUEDEModels` class. The `SISEPUEDEModels` manages 5 separate sectoral models:
    * `AFOLU`
    * `CircularEconomy`
    * `EnergyConsumption`
    * `EnergyProduction`
    * `IPPU`
* Full uncertainty management trajectory perturbation with latin hypercube sampling for exogenous uncertaintyes (Xs) and lever effects (LEs) for all variables.
* Run database and experimental indexing management.
* Accounting of CO2, CH4, N2O, and 34 HFC/PFC/Other fluorinated compounds.

The modeling system is currently paired with the [costs_benefits_ssp](https://github.com/sisepuede-framework/costs_benefits_ssp) package to calculate Costs and Benefits, and the `EnergyProduction` class leverages [Next Energy Modeling system for Optimization (NEMO)](https://github.com/sei-international/NemoMod.jl) for least-cost energy production system optimization.


# Documentation

The documenation for SISEPUEDE can be found on the [SISEPUEDE ReadTheDocs](https://sisepuede.readthedocs.io/latest/).

