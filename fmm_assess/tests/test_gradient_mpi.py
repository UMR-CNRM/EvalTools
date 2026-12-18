"""Targeted tests for the nearest-reference-station gradient MPI convention.

The MPI_UT_UB and MPI_UB_RB indicators were changed from a class-mean
reference to the DTL nearest-station convention (DTLprog.pro lines 498-531).
These tests verify that:

(1) For each near-source station, the gradient is computed against the
    *geographically nearest* reference-class station (equirectangular
    distance), not the class-mean of the reference class.
(2) Stations without a finite (lat, lon) are excluded from the reference
    set but still appear in the near-source set if their other quantities
    are finite.
(3) The normalising denominator is the near-source station's own D_long.
(4) The cell scalar is the 90th-percentile (Eq. 5) across near-source
    stations' MPI_s values.
"""
from __future__ import annotations

import math
import numpy as np
import pytest

from fmm_assess.indicators import (
    PerStationResult, _gradient_mpi, percentile_90,
)


def _ps(station, st, at, lat, lon, O_bar, M_bar, D_long=1.0):
    """Helper: build a minimal PerStationResult with only the fields the
    gradient MPI reads (the rest stay at NaN / 0 defaults)."""
    return PerStationResult(
        station=station, station_type=st, area_type=at,
        n_valid_short=1, n_valid_long=1,
        mean_O=float("nan"), mean_M=float("nan"),
        sigma_O=float("nan"), sigma_M=float("nan"),
        R=float("nan"),
        BIAS=float("nan"), RMSE=float("nan"), CRMSE=float("nan"),
        O_bar=O_bar, M_bar=M_bar,
        D_short=float("nan"), D_long=D_long,
        MQI_short=float("nan"), MQI_long=float("nan"),
        TI_B=float("nan"), TI_R=float("nan"), TI_sigma=float("nan"),
        dWS_obs=float("nan"), dWS_mod=float("nan"),
        dWkWe_obs=float("nan"), dWkWe_mod=float("nan"),
        dDN_obs=float("nan"), dDN_mod=float("nan"),
        lat=lat, lon=lon,
    )


def _is_ut(s): return s.station_type == "traffic"    and s.area_type == "urban"
def _is_ub(s): return s.station_type == "background" and s.area_type == "urban"
def _is_rb(s): return s.station_type == "background" and s.area_type == "rural"


class TestNearestRefStation:

    def test_simple_two_ut_one_ub(self):
        """Two UT stations + a single UB station: both UT must pair with
        that single UB (only one reference candidate)."""
        # UT1 at (45.5, 9.1); UT2 at (45.7, 9.3); UB1 at (45.6, 9.2)
        ps = [
            _ps("UT1", "traffic",    "urban", 45.5, 9.1, O_bar=40, M_bar=42),
            _ps("UT2", "traffic",    "urban", 45.7, 9.3, O_bar=50, M_bar=49),
            _ps("UB1", "background", "urban", 45.6, 9.2, O_bar=25, M_bar=26),
        ]
        p90, pairs = _gradient_mpi(ps, params_long=None,
                                   class_near_filter=_is_ut,
                                   class_ref_filter=_is_ub,
                                   name="UT-UB")

        # Expected: each UT paired with UB1, signed per-station values
        # per IDL DTLight (split denominators; D_long_UT1 = D_long_UB1 = 1.0
        # here, so split-D equals single-D in this case):
        # UT1: (42-40)/1 - (26-25)/1 = 2 - 1 = +1.0     (signed)
        # UT2: (49-50)/1 - (26-25)/1 = -1 - 1 = -2.0    (signed)
        codes = {c for c, _ in pairs}
        vals  = dict(pairs)
        assert codes == {"UT1", "UT2"}
        assert math.isclose(vals["UT1"], 1.0)
        assert math.isclose(vals["UT2"], -2.0)
        # p90 is taken over the abs() values, per Mirko's calc_perc.
        expected_p90 = percentile_90([1.0, 2.0])
        assert math.isclose(p90, expected_p90)

    def test_nearest_chosen_not_class_mean(self):
        """Three UB candidates at different distances from a single UT.
        The MPI must use the nearest UB, NOT the class-mean of all UBs."""
        ps = [
            # Near-source: one UT at the equator (simpler distance math)
            _ps("UT1", "traffic",    "urban", 0.0, 0.0, O_bar=60, M_bar=62),
            # Reference UBs at increasing distances. UB_near is closest.
            _ps("UB_near", "background", "urban", 0.0, 0.1,  O_bar=30, M_bar=32),
            _ps("UB_mid",  "background", "urban", 0.0, 1.0,  O_bar=10, M_bar=20),
            _ps("UB_far",  "background", "urban", 0.0, 5.0,  O_bar=5,  M_bar=50),
            # A second UT so the function has ≥ 2 near-source values.
            _ps("UT2", "traffic",    "urban", 0.0, 0.05, O_bar=70, M_bar=72),
        ]
        p90, pairs = _gradient_mpi(ps, params_long=None,
                                   class_near_filter=_is_ut,
                                   class_ref_filter=_is_ub,
                                   name="UT-UB")
        vals = dict(pairs)

        # Both UT stations are nearest to UB_near (0.0, 0.1).
        # UT1: ((62-60) - (32-30))/1 = (2-2)/1 = 0.0
        # UT2: ((72-70) - (32-30))/1 = (2-2)/1 = 0.0
        # If the code wrongly used the class-mean of {30,10,5} = 15 obs
        # and {32,20,50} = 34 mod, we'd get very different values
        # (UT1: (62-60) - (34-15) = 2 - 19 = -17 → MPI = 17.0).
        assert math.isclose(vals["UT1"], 0.0, abs_tol=1e-12)
        assert math.isclose(vals["UT2"], 0.0, abs_tol=1e-12)
        assert math.isclose(p90, 0.0, abs_tol=1e-12)

    def test_each_near_picks_its_own_nearest(self):
        """Two UTs at different locations should pair with *different*
        UBs (each its own nearest)."""
        ps = [
            _ps("UT_left",  "traffic", "urban", 0.0,  0.0, O_bar=50, M_bar=52),
            _ps("UT_right", "traffic", "urban", 0.0, 10.0, O_bar=50, M_bar=55),
            # UB_left close to UT_left; UB_right close to UT_right.
            _ps("UB_left",  "background", "urban", 0.0,  0.1, O_bar=20, M_bar=21),
            _ps("UB_right", "background", "urban", 0.0,  9.9, O_bar=30, M_bar=29),
        ]
        _, pairs = _gradient_mpi(ps, params_long=None,
                                 class_near_filter=_is_ut,
                                 class_ref_filter=_is_ub,
                                 name="UT-UB")
        vals = dict(pairs)
        # UT_left paired with UB_left:
        #   ((52-50) - (21-20))/1 = (2 - 1)/1 = 1.0
        # UT_right paired with UB_right:
        #   ((55-50) - (29-30))/1 = (5 - (-1))/1 = 6.0
        assert math.isclose(vals["UT_left"],  1.0)
        assert math.isclose(vals["UT_right"], 6.0)

    def test_per_station_d_long_used(self):
        """The IDL split-D convention: each station term divides by its
        OWN D_long. Verified by giving the two UT stations DIFFERENT
        D_long and checking the per-station values differ accordingly.

        With identical raw |Δ_mod − Δ_obs| at both UTs but D_long_UT1=2.0
        and D_long_UT2=4.0, the IDL formula

            g_s = (M_s − O_s)/D_s − (M_s' − O_s')/D_s'

        gives different src-terms and the same tgt-term for both UTs:
            UT1: 4/2 − 2/D_ref  = 2 − 2/D_ref
            UT2: 4/4 − 2/D_ref  = 1 − 2/D_ref
        """
        ps = [
            _ps("UT1", "traffic",    "urban", 0.0, 0.0,  O_bar=40, M_bar=44, D_long=2.0),
            _ps("UT2", "traffic",    "urban", 0.0, 0.05, O_bar=40, M_bar=44, D_long=4.0),
            _ps("UB1", "background", "urban", 0.0, 0.1,  O_bar=20, M_bar=22, D_long=1.0),
        ]
        _, pairs = _gradient_mpi(ps, params_long=None,
                                 class_near_filter=_is_ut,
                                 class_ref_filter=_is_ub,
                                 name="UT-UB")
        vals = dict(pairs)
        # Both UTs pair with UB1 (D_ref = 1.0).
        # UT1: (44-40)/2.0 − (22-20)/1.0 = 2 − 2 = 0.0
        # UT2: (44-40)/4.0 − (22-20)/1.0 = 1 − 2 = -1.0
        # Different per-station values prove each src-term uses its OWN D_long.
        assert math.isclose(vals["UT1"], 0.0, abs_tol=1e-12)
        assert math.isclose(vals["UT2"], -1.0, abs_tol=1e-12)

    def test_reference_without_coords_excluded(self):
        """A reference station with NaN lat/lon is excluded from the
        nearest-search but a near-source station with NaN lat/lon is
        skipped (cannot find its nearest)."""
        ps = [
            # Near-source: UT1 has coords, UT2 has NaN coords → skipped.
            _ps("UT1", "traffic",    "urban", 0.0, 0.0,  O_bar=50, M_bar=53),
            _ps("UT2", "traffic",    "urban", float("nan"), float("nan"),
                O_bar=50, M_bar=53),
            # A third UT so we still have ≥ 2 valid near-source entries.
            _ps("UT3", "traffic",    "urban", 0.0, 1.0,  O_bar=50, M_bar=53),
            # Reference: UB1 has coords; UB2 has NaN coords → excluded.
            _ps("UB1", "background", "urban", 0.0, 0.5, O_bar=30, M_bar=30),
            _ps("UB2", "background", "urban", float("nan"), float("nan"),
                O_bar=30, M_bar=30),
        ]
        _, pairs = _gradient_mpi(ps, params_long=None,
                                 class_near_filter=_is_ut,
                                 class_ref_filter=_is_ub,
                                 name="UT-UB")
        codes = {c for c, _ in pairs}
        # UT2 must be absent (no coords); UT1 and UT3 both pair with UB1.
        assert "UT2" not in codes
        assert codes == {"UT1", "UT3"}
        vals = dict(pairs)
        # UT1: ((53-50) - (30-30))/1 = 3.0
        # UT3: ((53-50) - (30-30))/1 = 3.0
        assert math.isclose(vals["UT1"], 3.0)
        assert math.isclose(vals["UT3"], 3.0)

    def test_ub_rb_uses_same_logic(self):
        """The UB-RB gradient uses the same nearest-reference logic with
        UB as near-source and RB as reference."""
        ps = [
            _ps("UB1", "background", "urban", 45.5, 9.0, O_bar=30, M_bar=32),
            _ps("UB2", "background", "urban", 45.6, 9.0, O_bar=28, M_bar=29),
            # Two RBs; UB1 should pair with RB1 (closer), UB2 with RB2.
            _ps("RB1", "background", "rural", 45.4, 9.0, O_bar=10, M_bar=11),
            _ps("RB2", "background", "rural", 45.7, 9.0, O_bar=12, M_bar=12),
        ]
        _, pairs = _gradient_mpi(ps, params_long=None,
                                 class_near_filter=_is_ub,
                                 class_ref_filter=_is_rb,
                                 name="UB-RB")
        vals = dict(pairs)
        # UB1 ↔ RB1: ((32-30)-(11-10))/1 = (2-1)/1 = 1.0
        # UB2 ↔ RB2: ((29-28)-(12-12))/1 = (1-0)/1 = 1.0
        assert math.isclose(vals["UB1"], 1.0)
        assert math.isclose(vals["UB2"], 1.0)
