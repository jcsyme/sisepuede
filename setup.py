#
#  THINGS TO DO ON SETUP
#

#
# set juliapkg path environment variable here to point to julia json
# install julia 
#

import os, os.path
from setuptools import setup




# read in requirements and install
dir_cur = os.path.dirname(os.path.realpath(__file__))
fp_julia = os.path.join(dir_cur, "julia")
fp_requirements = os.path.join(dir_cur, "requirements.txt")

flag_version = "python_version"

if os.path.isfile(fp_requirements):
    with open(fp_requirements, "r") as fl:
        reqs = fl.readlines()
        
        # get python version
        #py_version = [x.replace(flag_version, "") for x in reqs if flag_version in x]
        #py_version = py_version[0] if (len(py_version) > 0) else None
        reqs = [x for x in reqs if flag_version not in x]


# call setup
setup(
    author = "James Syme",
    author_email = "jsyme@tec.mx",
    description = "SImulation of SEctoral Pathways and Uncertainty Exploration for DEcarbonization is a multi-sector, integrated emission accounting and modeling framework for evalauting decarbonization policies under uncertainty. See https://sisepuede.readthedocs.io/latest for a complete description of the system.",
    include_package_data = True,
    license = "Apache-2.0",
    license_files = ["LICENSE"],
    name = "SISEPUEDE",
    packages = [
        "sisepuede",
        "sisepuede.analysis",
        "sisepuede.calibration",
        "sisepuede.command_line",
        "sisepuede.comparisons",
        "sisepuede.core",
        "sisepuede.data_management",
        "sisepuede.geo",
        "sisepuede.manager",
        "sisepuede.models",
        "sisepuede.models._arrays",
        "sisepuede.pipeline",
        "sisepuede.transformers",
        "sisepuede.transformers.lib",
        "sisepuede.utilities",
        "sisepuede.utilities.data_support",
        "sisepuede.visualization"
    ],
    package_data = {
        "": [
            "attributes/**",
            "docs/**",
            "julia/**",
            "juliapkg.json",
            "ref/**",
            "sisepuede_config.yaml"
        ]
    },
    #python_requires = py_version,
    url = "http://github.com/jcsyme/sisepuede",
    version = "2.0.1",
    zip_safe = False,
)



