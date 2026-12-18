# Copyright (c) Météo France (2017-)
# This software is governed by the CeCILL-C license under French law.
# http://www.cecill.info
"""Define how evaltools is imported."""

import evaltools.utils
import evaltools.scores
import evaltools.timeseries
import evaltools.plotting
import evaltools.tables
import evaltools.quarter
import evaltools.interpolation
import evaltools.fairmode
import evaltools.cen
import evaltools.netcdf
import evaltools.measurement_type_fixed_indicative
from evaltools.dataset import *
from evaltools.evaluator import *
import evaltools.sqlite

__version__ = '2.0.3'


class EvaltoolsError(Exception):
    """Error class for the package."""

    pass
