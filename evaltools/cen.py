# Copyright (c) Météo France (2017-)
# This software is governed by the CeCILL-C license under French law.
# http://www.cecill.info
"""CEN TC/264/WG43 — même paquet de référence, autres coefficients.

Le CEN n'est pas une variante de formule du FAIRMODE : c'est le même moteur
(`fmm_assess`) avec une autre table d'incertitudes (Annexe 1 + Table 6 :
``uncertainty_cen.csv``, incertitude quadratique en α, statut
normatif/informatif). Tout est déjà dans `fairmode` : ce module n'expose que
les mêmes fonctions avec ``definition='cen'``.

>>> import evaltools.cen
>>> ev.cen_indicators()                      # les 20 lignes, coefficients CEN
>>> ev.cen_report(output_file='./no2_cen')
>>> ev.cen_benchmark(target_file='./t', summary_file='./s',
...                  output_indicators='./ind_{model}.txt')

Rien n'est recopié ici : ni formule, ni coefficient. Les fonctions de tracé
sont celles de `fmm_assess.plots`, appelées depuis `evaltools.fairmode`.
"""
from .evaluator import Evaluator
from . import fairmode as _fm

#: Définition de référence utilisée par toutes les fonctions de ce module.
DEFINITION = 'cen'


def _delegate(name, *args, **kwargs):
    kwargs.setdefault('definition', DEFINITION)
    return getattr(_fm, name)(*args, **kwargs)


def cen_inputs(self, availability_ratio=.75, forecast_day=0, **kwargs):
    """Entrées `fmm_assess` avec les coefficients CEN."""
    kwargs['definition'] = DEFINITION
    return _fm.fmm_inputs(self, availability_ratio=availability_ratio,
                          forecast_day=forecast_day, **kwargs)


def cen_indicators(self, availability_ratio=.75, forecast_day=0, **kwargs):
    """Les vingt indicateurs du rapport, coefficients CEN."""
    return _delegate('fmm_indicators', self, availability_ratio=availability_ratio,
                     forecast_day=forecast_day, **kwargs)


def cen_stations(self, availability_ratio=.75, forecast_day=0, **kwargs):
    """Indicateurs par station, coefficients CEN."""
    return _delegate('fmm_stations', self, availability_ratio=availability_ratio,
                     forecast_day=forecast_day, **kwargs)


def cen_report(self, availability_ratio=.75, forecast_day=0, **kwargs):
    """Rapport temporel-spatial (20 lignes) — coefficients CEN."""
    return _delegate('plot_fairmode_summary', self,
                     availability_ratio=availability_ratio,
                     forecast_day=forecast_day, **kwargs)


def cen_target(self, availability_ratio=.75, forecast_day=0, **kwargs):
    """Target court terme (α de la Table 6) — coefficients CEN."""
    return _delegate('plot_target_diagram', self,
                     availability_ratio=availability_ratio,
                     forecast_day=forecast_day, **kwargs)


def cen_scatter(self, availability_ratio=.75, forecast_day=0, **kwargs):
    """Scatter long terme (bande U(Ō), Y90) — coefficients CEN."""
    return _delegate('plot_scatter_diagram', self,
                     availability_ratio=availability_ratio,
                     forecast_day=forecast_day, **kwargs)


def cen_radar(self, availability_ratio=.75, forecast_day=0, **kwargs):
    """Radar 18 axes — coefficients CEN."""
    return _delegate('plot_radar_diagram', self,
                     availability_ratio=availability_ratio,
                     forecast_day=forecast_day, **kwargs)


def cen_taylor(self, availability_ratio=.75, forecast_day=0, **kwargs):
    """Assessment Taylor plot — coefficients CEN."""
    return _delegate('plot_taylor_diagram', self,
                     availability_ratio=availability_ratio,
                     forecast_day=forecast_day, **kwargs)


def cen_bars(self, availability_ratio=.75, forecast_day=0, **kwargs):
    """Bar plot par classe de station — coefficients CEN."""
    return _delegate('plot_bars_diagram', self,
                     availability_ratio=availability_ratio,
                     forecast_day=forecast_day, **kwargs)


def cen_dynamic_evaluation(self, availability_ratio=.75, forecast_day=0,
                           **kwargs):
    """Évaluation dynamique — coefficients CEN."""
    return _delegate('plot_dynamic_evaluation', self,
                     availability_ratio=availability_ratio,
                     forecast_day=forecast_day, **kwargs)


def cen_timeseries(self, station, availability_ratio=.75, forecast_day=0,
                   **kwargs):
    """Série horaire d'une station — coefficients CEN."""
    return _delegate('plot_station_timeseries', self, station,
                     availability_ratio=availability_ratio,
                     forecast_day=forecast_day, **kwargs)


def cen_benchmark(self, **kwargs):
    """Target + rapport + CSV, coefficients CEN."""
    kwargs['definition'] = DEFINITION
    return _fm.fmm_benchmark(self, **kwargs)


for _name in ('cen_inputs', 'cen_indicators', 'cen_stations', 'cen_report',
              'cen_target', 'cen_scatter', 'cen_radar', 'cen_taylor',
              'cen_bars', 'cen_dynamic_evaluation', 'cen_timeseries',
              'cen_benchmark'):
    setattr(Evaluator, _name, globals()[_name])
