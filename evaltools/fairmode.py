# Copyright (c) Météo France (2017-)
# This software is governed by the CeCILL-C license under French law.
# http://www.cecill.info
"""FAIRMODE benchmarking (AAQD 2024/2881) — liaison evaltools <-> `fmm_assess`.

Ce module ne réimplémente **rien** : il branche l'implémentation de référence
du JRC (`fmm_assess`) sur les objets d'evaltools.

    evaltools Evaluator  ->  fmm_inputs  ->  fmm_assess.indicators
                                         ->  fmm_assess.plots

Tout ce qui est publié — incertitudes U(O), coefficients (RV, u_rv, u_phi, β,
α), agrégations horaires / journalières / 8h-max, indicateurs MQI/TI/SI/MPI,
cohérence temporelle, seuils de conformité et les huit figures — vient du
paquet de référence, par construction. Il n'y a donc pas de seconde table de
coefficients, pas de percentile de summary, pas de formule recopiée.

Prérequis : `fmm_assess` importable (`PYTHONPATH` ou installation). Les
fonctions numériques n'en dépendent pas, mais tout le reste oui — message
d'erreur explicite sinon.

Usage minimal
-------------
>>> import evaltools.fairmode
>>> ev.fmm_indicators()                                    # 20 lignes
>>> ev.plot_fairmode_summary(output_file='./no2')          # ts_report
>>> ev.plot_target_diagram(output_file='./no2_target')
>>> ev.fmm_benchmark(target_file='./t', summary_file='./s',
...                  output_indicators='./ind_{model}.txt')

Les deux définitions sont accessibles : ``definition='aaqd'`` (défaut) ou
``definition='cen'``, mêmes fonctions, mêmes figures.

Retiré par rapport à l'ancien module evaltools : summary à huit axes et son
percentile ``perc``, variantes « forecast » (base persistance), radar DeltaTool,
tables de coefficients recopiées et toutes les constantes de paramètres
(``threshold``, ``u95r``, ``alpha``, ``Np``, ``Nnp``, ``LV``...). Aucune de ces
choses n'existe dans `fmm_assess`.
"""
import warnings
from functools import wraps

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import evaltools as evt
from .evaluator import Evaluator


# --------------------------------------------------------------------------- #
# Accès au paquet de référence
# --------------------------------------------------------------------------- #
def _fmm():
    """Importe `fmm_assess` et renvoie les briques utilisées."""
    try:
        from fmm_assess import aggregations, filters, indicators, uncertainty
        from fmm_assess.io_startup import Station
        from fmm_assess.plots import (bars, radar, scatter, scatter_dyneval,
                                      target, taylor, timeseries, ts_report)
    except ImportError as exc:                        # pragma: no cover
        raise evt.EvaltoolsError(
            "evaltools.fairmode branche le paquet de référence JRC "
            "`fmm_assess` : il doit être importable (PYTHONPATH ou "
            "installation). Import en échec : %s" % exc)
    return dict(aggregations=aggregations, filters=filters,
                indicators=indicators,
                uncertainty=uncertainty, Station=Station, bars=bars,
                radar=radar, scatter=scatter, scatter_dyneval=scatter_dyneval,
                target=target, taylor=taylor, timeseries=timeseries,
                ts_report=ts_report)


def _add_method(cls):
    """Ajoute la fonction comme méthode de la classe (patron evaltools)."""
    def decorator(func):
        setattr(cls, func.__name__, func)
        return func
    return decorator


def species_code(species):
    """Clé d'espèce de `fmm_assess` : 'NO2', 'PM25', 'PM10', 'bap'..."""
    return str(species).upper().replace('PM2.5', 'PM25').replace('.', '')


# --------------------------------------------------------------------------- #
# Conversion evaltools -> fmm_assess
# --------------------------------------------------------------------------- #
_STATION_DEFAULTS = dict(station_type='background', area_type='urban',
                         gmt_lag=0, measurement_type='fixed')


def _meta(row, name, default):
    if name not in row.index:
        return default
    value = row[name]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    return value


def _make_station(Station, code, row, measurement_type, species=''):
    """`fmm_assess.io_startup.Station` depuis `Evaluator.stations`."""
    area = str(_meta(row, 'area', _STATION_DEFAULTS['area_type'])).lower()
    if area not in ('urban', 'suburban', 'rural'):
        area = _STATION_DEFAULTS['area_type']
    stype = str(_meta(row, 'station_type', _meta(
        row, 'type', _STATION_DEFAULTS['station_type']))).lower()
    stype = {'industry': 'industrial'}.get(stype, stype)
    if stype not in ('background', 'traffic', 'industrial'):
        stype = _STATION_DEFAULTS['station_type']
    return Station(
        code=str(code),
        name=str(_meta(row, 'name', code)),
        abbreviation=str(_meta(row, 'abbreviation', code)),
        altitude=float(_meta(row, 'altitude', 0.)),
        lon=float(_meta(row, 'lon', np.nan)),
        lat=float(_meta(row, 'lat', np.nan)),
        gmt_lag=int(_meta(row, 'gmt_lag', _STATION_DEFAULTS['gmt_lag'])),
        region=str(_meta(row, 'region', '')),
        station_type=stype,
        area_type=area,
        siting=str(_meta(row, 'siting', '')),
        variables=[species_code(_meta(row, 'species', species))],
        measurement_type=measurement_type,
    )


def _wide_frame(data):
    """DataFrame large (temps x stations) depuis un retour d'evaltools."""
    if isinstance(data, dict):                    # plusieurs modèles
        keys = sorted(data)
        if len(keys) != 1:
            raise evt.EvaltoolsError(
                "Un seul modèle à la fois : %d modèles dans cet objet (%s). "
                "Utilisez un Evaluator par modèle."
                % (len(keys), ', '.join(map(str, keys))))
        data = data[keys[0]]
    df = pd.DataFrame(data).sort_index()
    return df.astype(float)


def _hourly_frames(self, forecast_day):
    """(obs, sim) horaires, index UTC naïf (exigence de `fmm_assess`)."""
    obs = _wide_frame(self.get_obs(forecast_day=forecast_day))
    sim = _wide_frame(self.get_sim(forecast_day=forecast_day))
    if not isinstance(obs.index, pd.DatetimeIndex):
        raise evt.EvaltoolsError(
            "Les séries doivent porter un DatetimeIndex horaire (obtenu : %s)."
            % type(obs.index).__name__)
    if obs.index.tz is not None:
        obs.index = obs.index.tz_convert('UTC').tz_localize(None)
    if sim.index.tz is not None:
        sim.index = sim.index.tz_convert('UTC').tz_localize(None)
    sim = sim.reindex(obs.index)
    return obs, sim


@_add_method(Evaluator)
def fmm_inputs(self, availability_ratio=.75, forecast_day=0,
               definition='aaqd', measurement_type='fixed',
               resolution_short=None, resolution_long=None, stations=None,
               min_data_capture=.75, include_station_types=None,
               include_area_types=None):
    """Entrées de `fmm_assess` construites depuis cet `Evaluator`.

    Paramètres
    ----------
    availability_ratio : float
        Seuil de disponibilité transmis aux scores d'evaltools (0,75).
    forecast_day : int
        Échéance évaluée (0 = analyse).
    definition : {'aaqd', 'cen'}
        Jeu de coefficients de la référence (directive ou CEN TC/264/WG43).
    measurement_type : {'fixed', 'indicative'}
        Catégorie par défaut, si ``Evaluator.stations`` ne porte pas de colonne
        ``measurement_type``.
    resolution_short, resolution_long : str or None
        Forcent la règle d'agrégation ; ``None`` = choix normatif de la
        référence (NO2 horaire, PM10/PM2,5 journalier, O3 8h-max ; long terme
        O3 saisonnier, le reste annuel).
    stations : list or None
        Sous-réseau imposé : court-circuite les filtres de type de station et
        de zone, mais **pas** la règle des 75 % (une station sans données
        appariées reste écartée).
    min_data_capture : float
        Règle des 75 % de la référence : une station est écartée si la fraction
        de pas de temps **appariés** (obs et modèle valides) sur la série
        agrégée est inférieure à ce seuil.
    include_station_types, include_area_types : list or None
        Filtres de métadonnées, mêmes défauts que le yaml de la référence
        (background / traffic / industrial ; urban / suburban / rural).

    Renvoie un dictionnaire : ``per_station``, ``agg``, ``params_short``,
    ``params_long`` (+ les versions par catégorie), séries agrégées, espèce,
    année, définition, et ``stations_used`` / ``stations_dropped``.
    """
    fmm = _fmm()
    species = species_code(self.species)

    obs_h, sim_h = _hourly_frames(self, forecast_day)
    if stations is not None:
        keep = [c for c in stations if c in obs_h.columns]
        obs_h, sim_h = obs_h[keep], sim_h[keep]

    table = getattr(self, 'stations', None)
    if table is None or not hasattr(table, 'index'):
        raise evt.EvaltoolsError(
            "Evaluator.stations est vide : métadonnées de station nécessaires "
            "(lon, lat, area, station_type).")
    if 'measurement_type' in table.columns:
        mtypes = {c: (str(m).lower() if str(m).lower() in ('fixed',
                                                           'indicative')
                      else measurement_type)
                  for c, m in table['measurement_type'].items()}
    else:
        mtypes = {c: measurement_type for c in obs_h.columns}

    # ---- filtre 1 : type de station et type de zone (yaml de la référence)
    stations_dict = {}
    dropped_codes = []
    if stations is None:
        types_ok = [t.lower() for t in (include_station_types or
                                        ('background', 'traffic',
                                         'industrial'))]
        areas_ok = [a.lower() for a in (include_area_types or
                                        ('urban', 'suburban', 'rural'))]
        for code in obs_h.columns:
            if code not in table.index:
                raise evt.EvaltoolsError(
                    "Station %r absente de Evaluator.stations." % code)
            station = _make_station(fmm['Station'], code, table.loc[code],
                                    mtypes.get(code, measurement_type),
                                    species)
            if station.station_type in types_ok and station.area_type in areas_ok:
                stations_dict[code] = station
        if not stations_dict:
            raise evt.EvaltoolsError(
                "Aucune station ne passe les filtres de métadonnées "
                "(types %s, zones %s)." % (types_ok, areas_ok))
        obs_h, sim_h = obs_h[list(stations_dict)], sim_h[list(stations_dict)]
    else:
        for code in obs_h.columns:
            if code not in table.index:
                raise evt.EvaltoolsError(
                    "Station %r absente de Evaluator.stations." % code)
            stations_dict[code] = _make_station(
                fmm['Station'], code, table.loc[code],
                mtypes.get(code, measurement_type), species)

    # ---- agrégation : faite par la référence, sur la série horaire
    obs_s = fmm['aggregations'].aggregate_short(obs_h, species,
                                                resolution_short)
    sim_s = fmm['aggregations'].aggregate_short(sim_h, species,
                                                resolution_short)
    obs_l = fmm['aggregations'].aggregate_long(obs_h, species, resolution_long)
    sim_l = fmm['aggregations'].aggregate_long(sim_h, species, resolution_long)

    # ---- filtre 2 : règle des 75 % sur les séries appariées agrégées.
    # Elle s'applique aussi à un sous-réseau imposé : une station sans données
    # appariées n'est jamais publiée, même demandée explicitement.
    kept = list(stations_dict)
    if True:
        kept = fmm['filters'].stations_meeting_capture(obs_s, sim_s,
                                                       min_data_capture)
        dropped = [c for c in stations_dict if c not in kept]
        dropped_codes = dropped
        if dropped:
            warnings.warn(
                "fmm_inputs : %d station(s) sous %.0f %% de données appariées "
                "écartée(s) : %s" % (len(dropped), 100 * min_data_capture,
                                     ', '.join(dropped[:8])
                                     + (' ...' if len(dropped) > 8 else '')))
        if not kept:
            raise evt.EvaltoolsError(
                "Aucune station n'atteint %.0f %% de données appariées."
                % (100 * min_data_capture))
        obs_h, sim_h = obs_h[kept], sim_h[kept]
        obs_s, sim_s = obs_s[kept], sim_s[kept]
        obs_l, sim_l = obs_l[kept], sim_l[kept]
        stations_dict = {c: stations_dict[c] for c in kept}

    present = sorted({s.measurement_type for s in stations_dict.values()})
    params_short, params_long = {}, {}
    for mtype in present:
        params_short[mtype] = fmm['uncertainty'].load_uncertainty(
            species, 'short', definition, mtype, resolution=resolution_short)
        try:
            params_long[mtype] = fmm['uncertainty'].load_uncertainty(
                species, 'long', definition, mtype, resolution=resolution_long)
        except KeyError:            # polluant sans MQO long terme (CO, SO2...)
            params_long[mtype] = None
    primary = measurement_type if measurement_type in present else present[0]

    per_station = fmm['indicators'].compute_per_station(
        obs_h, sim_h, obs_s, sim_s, obs_l, sim_l, stations_dict,
        params_short, params_long,
        resolution_short in (None, 'hourly'),
    )
    is_hourly = resolution_short in (None, 'hourly')
    agg = fmm['indicators'].aggregate(per_station, params_long[primary],
                                      is_hourly)
    # agrégat par catégorie de mesures : c'est lui que lisent les figures en
    # réseau mixte (valeurs jumelles, marqueurs distincts, « summary_by_type »)
    agg_by_type = {}
    for mtype in present:
        subset = [st for st in per_station if st.measurement_type == mtype]
        if subset:
            agg_by_type[mtype] = fmm['indicators'].aggregate(
                subset, params_long.get(mtype), is_hourly)
    return dict(per_station=per_station, agg=agg, agg_by_type=agg_by_type,
                params_short=params_short[primary],
                params_long=params_long[primary],
                params_short_by_type=params_short,
                params_long_by_type=params_long,
                obs_short=obs_s, sim_short=sim_s, obs_long=obs_l,
                sim_long=sim_l, species=species,
                year=int(pd.Timestamp(obs_h.index[0]).year),
                is_short_hourly=resolution_short in (None, 'hourly'),
                availability_ratio=availability_ratio,
                definition=definition,
                stations_used=list(stations_dict),
                stations_dropped=dropped_codes)


# --------------------------------------------------------------------------- #
# Indicateurs
# --------------------------------------------------------------------------- #
def _rows(agg):
    """Les vingt lignes du rapport temporel-spatial, dans l'ordre publié."""
    rows = [
        ('MQI_short', agg.MQI_short_p90, agg.MQO_short_pass),
        ('TI_B', agg.TI_B_p90, agg.TI_B_pass),
        ('TI_R', agg.TI_R_p90, agg.TI_R_pass),
        ('TI_sigma', agg.TI_sigma_p90, agg.TI_sigma_pass),
        ('MQI_long', agg.MQI_long_p90, agg.MQO_long_pass),
        ('SI_RMSE', agg.SI_RMSE, agg.SI_RMSE_pass),
        ('SI_B', agg.SI_B, agg.SI_B_pass),
        ('SI_R', agg.SI_R, agg.SI_R_pass),
        ('SI_sigma', agg.SI_sigma, agg.SI_sigma_pass),
        ('MPI_UT-UB', agg.MPI_UT_UB, agg.MPI_UT_UB_pass),
        ('MPI_UB-RB', agg.MPI_UB_RB, agg.MPI_UB_RB_pass),
    ]
    for contrast in ('seasonal', 'week', 'day'):
        for station_class in ('industry', 'traffic', 'background'):
            value = agg.MPI_coherence.loc[contrast, station_class]
            value = float(value) if value is not None else float('nan')
            rows.append(('%s (%s)' % (contrast, station_class), value,
                         bool(np.isfinite(value) and abs(value) <= 1.0)))
    return rows


@_add_method(Evaluator)
def fmm_indicators(self, availability_ratio=.75, forecast_day=0,
                   definition='aaqd', **kwargs):
    """Tableau des vingt indicateurs (valeur p90 et conformité)."""
    out = fmm_inputs(self, availability_ratio=availability_ratio,
                     forecast_day=forecast_day, definition=definition,
                     **kwargs)
    return pd.DataFrame(_rows(out['agg']),
                        columns=['indicator', 'value', 'pass']
                        ).set_index('indicator')


def _stations_frame(per_station, agg=None):
    """Tableau par station — mêmes colonnes que `per_station_<run>.csv` du JRC.

    Les valeurs de cohérence et de gradient sont **par station** dans la
    référence : elles viennent des distributions de l'agrégat (chaque station
    n'apparaît que dans la cellule de sa propre classe), pas du tableau 3 × 3.
    ``agg=None`` laisse ces cinq colonnes à NaN, comme le fait le paquet quand
    il écrit un CSV sans agrégat.
    """
    coh = {'seasonal': {}, 'week': {}, 'day': {}}
    ut_ub, ub_rb = {}, {}
    if agg is not None:
        for (contrast, _cls), pairs in getattr(
                agg, 'MPI_coherence_distributions', {}).items():
            table = coh.get(contrast)
            if table is None:
                continue
            for code, value in pairs:
                table[code] = value
        for code, value in getattr(agg, 'MPI_UT_UB_distribution', []):
            ut_ub[code] = value
        for code, value in getattr(agg, 'MPI_UB_RB_distribution', []):
            ub_rb[code] = value

    nan = float('nan')
    rows = []
    for st in per_station:
        rows.append(dict(
            station=st.station, station_type=st.station_type,
            area_type=st.area_type, measurement_type=st.measurement_type,
            n_valid_short=st.n_valid_short, n_valid_long=st.n_valid_long,
            mean_O=st.mean_O, mean_M=st.mean_M,
            sigma_O=st.sigma_O, sigma_M=st.sigma_M, R=st.R,
            BIAS=st.BIAS, RMSE=st.RMSE, CRMSE=st.CRMSE,
            O_bar=st.O_bar, M_bar=st.M_bar,
            D_short=st.D_short, D_long=st.D_long,
            MQI_short=st.MQI_short, MQI_long=st.MQI_long,
            TI_B=st.TI_B, TI_R=st.TI_R, TI_sigma=st.TI_sigma,
            dWS_obs=st.dWS_obs, dWS_mod=st.dWS_mod,
            dWkWe_obs=st.dWkWe_obs, dWkWe_mod=st.dWkWe_mod,
            dDN_obs=st.dDN_obs, dDN_mod=st.dDN_mod,
            coh_seasonal=coh['seasonal'].get(st.station, nan),
            coh_week=coh['week'].get(st.station, nan),
            coh_day=coh['day'].get(st.station, nan),
            MPI_UT_UB=ut_ub.get(st.station, nan),
            MPI_UB_RB=ub_rb.get(st.station, nan),
        ))
    return pd.DataFrame(rows).set_index('station')


@_add_method(Evaluator)
def fmm_stations(self, availability_ratio=.75, forecast_day=0,
                 definition='aaqd', **kwargs):
    """Indicateurs par station (MQI court/long, TI_*, biais, RMSE...)."""
    out = fmm_inputs(self, availability_ratio=availability_ratio,
                     forecast_day=forecast_day, definition=definition,
                     **kwargs)
    return _stations_frame(out['per_station'], out['agg'])


# --------------------------------------------------------------------------- #
# Figures (les huit de la référence, aucun tracé maison)
# --------------------------------------------------------------------------- #
def _fig_ax(fig):
    """evaltools attend (fig, ax) ; `fmm_assess` renvoie une figure."""
    return fig, (fig.axes[0] if getattr(fig, 'axes', None) else None)


def _fmm_plot(func):
    """Sauvegarde « comme le pipeline du JRC » : `bbox_inches='tight'` sans
    marge ajoutée.

    Le décorateur d'evaltools (`plot_func`) enregistre avec
    `pad_inches=1.0` : sur une figure dont le panneau latéral est positionné en
    fractions de figure, cette marge décale la mise en page et le panneau
    chevauche le graphique. Ici, on reproduit exactement
    `fmm_assess.pipeline._save_fig`.
    """
    @wraps(func)
    def wrapper(self, *args, output_file=None, file_formats=('png',),
                annotation=None, dpi=None, **kwargs):
        # evaltools impose `figure.autolayout = True` à l'import de
        # `evaltools.plotting` : matplotlib re-dispose les axes au moment du
        # dessin et le panneau latéral de la référence, positionné en fractions
        # de figure, se retrouve chevauché. La référence ne connaît pas ce
        # réglage, on le neutralise le temps du tracé.
        with plt.rc_context({'figure.autolayout': False,
                             'figure.constrained_layout.use': False}):
            fig, ax = func(self, *args, **kwargs)
        if annotation:
            fig.text(0.01, 0.995, str(annotation), ha='left', va='top',
                     fontsize='small', color='#7A7A7A',
                     transform=fig.transFigure)
        if output_file is not None:
            for ext in file_formats:
                fig.savefig(output_file + '.' + ext, dpi=dpi,
                            bbox_inches='tight')
            plt.close(fig)
        return fig, ax
    return wrapper


@_add_method(Evaluator)
@_fmm_plot
def plot_fairmode_summary(self, availability_ratio=.75, forecast_day=0,
                          title=None, label=None, mtype=None,
                          definition='aaqd', **kwargs):
    """Rapport temporel-spatial (20 lignes) — figure `ts_report` du JRC."""
    fmm = _fmm()
    out = fmm_inputs(self, availability_ratio=availability_ratio,
                     forecast_day=forecast_day, definition=definition, **kwargs)
    fig = fmm['ts_report'].plot_ts_report(out['per_station'], out['agg'],
                                          out['species'], out['year'],
                                          definition, out['agg_by_type'])
    if title:
        fig.suptitle(title)
    return _fig_ax(fig)


@_add_method(Evaluator)
@_fmm_plot
def plot_target_diagram(self, availability_ratio=.75, forecast_day=0,
                        title=None, label=None, color=None, mtype=None,
                        definition='aaqd', output_csv=None, **kwargs):
    """Target court terme — figure `target` du JRC (TI_CRMSE / TI_BIAS)."""
    fmm = _fmm()
    out = fmm_inputs(self, availability_ratio=availability_ratio,
                     forecast_day=forecast_day, definition=definition, **kwargs)
    fig = fmm['target'].plot_target(out['per_station'], out['agg'],
                                    out['species'], out['year'], definition,
                                    out['params_short'],
                                    out['params_short_by_type'])
    if output_csv:
        _stations_frame(out['per_station'],
                        out['agg']).to_csv(output_csv, sep=' ',
                                           na_rep='nan')
    if title:
        fig.suptitle(title)
    return _fig_ax(fig)


@_add_method(Evaluator)
@_fmm_plot
def plot_scatter_diagram(self, availability_ratio=.75, forecast_day=0,
                         title=None, label=None, color=None, mtype=None,
                         definition='aaqd', output_csv=None, **kwargs):
    """Scatter long terme — figure `scatter` du JRC (bande U(Ō), Y90)."""
    fmm = _fmm()
    out = fmm_inputs(self, availability_ratio=availability_ratio,
                     forecast_day=forecast_day, definition=definition, **kwargs)
    if out['params_long'] is None:
        raise evt.EvaltoolsError(
            "Pas de MQO long terme pour %s : utiliser plot_target_diagram."
            % out['species'])
    fig = fmm['scatter'].plot_scatter(out['per_station'], out['agg'],
                                      out['params_long'], out['species'],
                                      out['year'], definition,
                                      out['params_long_by_type'],
                                      out['agg_by_type'])
    if output_csv:
        _stations_frame(out['per_station'],
                        out['agg']).to_csv(output_csv, sep=' ',
                                           na_rep='nan')
    if title:
        fig.suptitle(title)
    return _fig_ax(fig)


@_add_method(Evaluator)
@_fmm_plot
def plot_taylor_diagram(self, availability_ratio=.75, forecast_day=0,
                        title=None, definition='aaqd', **kwargs):
    """Assessment Taylor plot — figure `taylor` du JRC."""
    fmm = _fmm()
    out = fmm_inputs(self, availability_ratio=availability_ratio,
                     forecast_day=forecast_day, definition=definition, **kwargs)
    fig = fmm['taylor'].plot_taylor(out['per_station'], out['agg'],
                                    out['species'], out['year'])
    if title:
        fig.suptitle(title)
    return _fig_ax(fig)


@_add_method(Evaluator)
@_fmm_plot
def plot_radar_diagram(self, availability_ratio=.75, forecast_day=0,
                       title=None, definition='aaqd', **kwargs):
    """Radar 18 axes — figure `radar` du JRC."""
    fmm = _fmm()
    out = fmm_inputs(self, availability_ratio=availability_ratio,
                     forecast_day=forecast_day, definition=definition, **kwargs)
    fig = fmm['radar'].plot_radar(out['per_station'], out['agg'],
                                  out['species'], out['year'], definition,
                                  out['params_short'], out['params_long'],
                                  out['params_short_by_type'],
                                  out['params_long_by_type'],
                                  out['agg_by_type'])
    if title:
        fig.suptitle(title)
    return _fig_ax(fig)


@_add_method(Evaluator)
@_fmm_plot
def plot_bars_diagram(self, availability_ratio=.75, forecast_day=0,
                      title=None, definition='aaqd', **kwargs):
    """Bar plot par classe de station — figure `bars` du JRC."""
    fmm = _fmm()
    out = fmm_inputs(self, availability_ratio=availability_ratio,
                     forecast_day=forecast_day, definition=definition, **kwargs)
    fig = fmm['bars'].plot_bars(out['per_station'], out['species'],
                                out['year'])
    if title:
        fig.suptitle(title)
    return _fig_ax(fig)


@_add_method(Evaluator)
@_fmm_plot
def plot_dynamic_evaluation(self, availability_ratio=.75, forecast_day=0,
                            title=None, definition='aaqd', **kwargs):
    """Évaluation dynamique (hiver−été, semaine−week-end, jour−nuit)."""
    fmm = _fmm()
    out = fmm_inputs(self, availability_ratio=availability_ratio,
                     forecast_day=forecast_day, definition=definition, **kwargs)
    fig = fmm['scatter_dyneval'].plot_scatter_dyneval(
        out['per_station'], out['species'], out['year'],
        out['is_short_hourly'])
    if title:
        fig.suptitle(title)
    return _fig_ax(fig)


@_add_method(Evaluator)
@_fmm_plot
def plot_station_timeseries(self, station, availability_ratio=.75,
                            forecast_day=0, title=None, definition='aaqd',
                            **kwargs):
    """Série horaire observée/modélisée d'une station — `timeseries`."""
    fmm = _fmm()
    # Pas de fmm_inputs ici : la série temporelle ne dépend que de la station,
    # ni des indicateurs ni des coefficients. Appeler fmm_inputs par station
    # coûterait un calcul complet par station (1891 stations = 1891 passes).
    obs_h, sim_h = _hourly_frames(self, forecast_day)
    if station not in obs_h.columns:
        raise evt.EvaltoolsError("Station %r absente des séries." % station)
    annee = int(pd.Timestamp(obs_h.index[0]).year)
    fig = fmm['timeseries'].plot_timeseries(
        str(station), obs_h[station].dropna(), sim_h[station],
        species_code(self.species), annee)
    if title:
        fig.suptitle(title)
    return _fig_ax(fig)


# --------------------------------------------------------------------------- #
# Figures interactives (versions plotly de la référence → HTML)
# --------------------------------------------------------------------------- #
#: kind -> (module, fonction plotly)
_PLOTLY = {
    'target': ('target', 'plot_target_plotly'),
    'scatter': ('scatter', 'plot_scatter_plotly'),
    'ts_report': ('ts_report', 'plot_ts_report_plotly'),
    'taylor': ('taylor', 'plot_taylor_plotly'),
    'radar': ('radar', 'plot_radar_plotly'),
    'dyneval': ('scatter_dyneval', 'plot_scatter_dyneval_plotly'),
    'bars': ('bars', 'plot_bars_plotly'),
    'timeseries': ('timeseries', 'plot_timeseries_plotly'),
}


@_add_method(Evaluator)
def fmm_plotly(self, output_file, kind='target', availability_ratio=.75,
               forecast_day=0, definition='aaqd', station=None, **kwargs):
    """Figure interactive (HTML) de la référence — même contenu que la statique.

    ``kind`` : 'target', 'scatter', 'ts_report', 'taylor', 'radar', 'dyneval',
    'bars' ou 'timeseries' (avec ``station=``). Écrit
    ``output_file + '.html'`` ; lève une erreur explicite si plotly manque.
    """
    fmm = _fmm()
    if kind not in _PLOTLY:
        raise evt.EvaltoolsError(
            "kind=%r inconnu (attendu : %s)" % (kind, ', '.join(_PLOTLY)))
    if kind == 'timeseries':
        if station is None:
            raise evt.EvaltoolsError("kind='timeseries' exige station=...")
        obs_h, sim_h = _hourly_frames(self, forecast_day)
        if station not in obs_h.columns:
            raise evt.EvaltoolsError("Station %r absente des séries."
                                     % station)
        fig = fmm['timeseries'].plot_timeseries_plotly(
            str(station), obs_h[station].dropna(), sim_h[station],
            species_code(self.species), int(pd.Timestamp(obs_h.index[0]).year))
        fig.write_html(output_file + '.html', include_plotlyjs='cdn')
        return fig
    out = fmm_inputs(self, availability_ratio=availability_ratio,
                     forecast_day=forecast_day, definition=definition,
                     **kwargs)
    module, name = _PLOTLY[kind]
    plotly_fn = getattr(fmm[module], name)
    sp, an, year = out['species'], out['agg'], out['year']
    ps, pl = out['params_short'], out['params_long']
    ps_type, pl_type = out['params_short_by_type'], out['params_long_by_type']
    per = out['per_station']

    agg_type = out.get('agg_by_type')
    if kind == 'bars':
        fig = plotly_fn(per, sp, year)
    elif kind == 'dyneval':
        fig = plotly_fn(per, sp, year, out['is_short_hourly'])
    elif kind == 'taylor':
        fig = plotly_fn(per, an, sp, year)
    elif kind == 'scatter':
        if pl is None:
            raise evt.EvaltoolsError(
                "Pas de MQO long terme pour %s : scatter impossible." % sp)
        fig = plotly_fn(per, an, pl, sp, year, definition, pl_type, agg_type)
    elif kind == 'radar':
        fig = plotly_fn(per, an, sp, year, definition, ps, pl, ps_type,
                        pl_type, agg_type)
    elif kind == 'target':
        fig = plotly_fn(per, an, sp, year, definition, ps, ps_type)
    else:                                     # ts_report
        fig = plotly_fn(per, an, sp, year, definition, agg_type)

    try:
        fig.write_html(output_file + '.html', include_plotlyjs='cdn')
    except Exception as exc:                  # plotly absent ou écriture KO
        raise evt.EvaltoolsError(
            "Écriture HTML impossible (%s) : plotly est-il installé ?" % exc)
    return fig


# --------------------------------------------------------------------------- #
# Post-traitement de chaîne
# --------------------------------------------------------------------------- #
@_add_method(Evaluator)
def fmm_benchmark(self, target_file=None, summary_file=None,
                  output_csv=None, output_indicators=None,
                  availability_ratio=.75, forecast_day=0,
                  target_title=None, summary_title=None,
                  definition='aaqd', file_formats=['png'], **kwargs):
    """Target + rapport + CSV des indicateurs, pour une chaîne de production."""
    plot_target_diagram(self, availability_ratio=availability_ratio,
                        forecast_day=forecast_day, title=target_title,
                        definition=definition, file_formats=file_formats,
                        output_file=target_file, **kwargs)
    plot_fairmode_summary(self, availability_ratio=availability_ratio,
                          forecast_day=forecast_day, title=summary_title,
                          definition=definition, file_formats=file_formats,
                          output_file=summary_file, **kwargs)
    if output_csv:
        fmm_stations(self, availability_ratio=availability_ratio,
                     forecast_day=forecast_day, definition=definition
                     ).to_csv(output_csv, sep=' ', na_rep='nan')
    if output_indicators:
        fmm_indicators(self, availability_ratio=availability_ratio,
                       forecast_day=forecast_day,
                       definition=definition).to_csv(
                           output_indicators.format(model=self.model),
                           sep=' ', na_rep='nan')
