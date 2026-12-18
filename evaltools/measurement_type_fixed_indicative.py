# Copyright (c) Météo France (2017-)
# This software is governed by the CeCILL-C license under French law.
# http://www.cecill.info
"""Type de mesures par station (`fixed` / `indicative`) dans un Evaluator.

Le type de mesures est une propriété de la station, pas du script qui l'évalue :
il est ici posé dans ``Evaluator.stations['measurement_type']``, d'où
``evaltools.fairmode`` (et ``cen``) le lit sans rien postuler — y compris après
un ``dump()`` / ``load()``.

    import evaltools.measurement_type_fixed_indicative
    ev.set_measurement_type(indicative=['AT30104', 'ES1525A'])

    # ou depuis un fichier : un code par ligne
    ev.set_measurement_type(indicative='indicative_stations.txt')

    # ou une table complète station -> type
    ev.set_measurement_type(mapping={'AT30104': 'indicative', ...})
"""
import os

import pandas as pd

import evaltools as evt
from .evaluator import Evaluator

#: Valeurs admises par la référence (`fmm_assess`).
VALID_TYPES = ('fixed', 'indicative')


def read_indicative_codes(source):
    """Codes de stations indicatives depuis une liste ou un fichier texte."""
    if source is None:
        return []
    if isinstance(source, str) and os.path.isfile(source):
        with open(source, encoding='utf-8') as fh:
            return [ln.strip() for ln in fh
                    if ln.strip() and not ln.startswith('#')]
    if isinstance(source, str):
        return [c.strip() for c in source.split(',') if c.strip()]
    return [str(c).strip() for c in source]


def read_type_table(path):
    """Table ``station -> measurement_type`` depuis un CSV (``;`` ou ``,``)."""
    table = pd.read_csv(path, sep=None, engine='python')
    col_code = table.columns[0]
    col_type = ('measurement_type' if 'measurement_type' in table.columns
                else table.columns[1])
    return {str(c).strip(): str(t).strip().lower()
            for c, t in zip(table[col_code], table[col_type])}


def set_measurement_type(self, indicative=None, mapping=None, default='fixed'):
    """Pose ``measurement_type`` sur les stations de l'objet.

    Paramètres
    ----------
    indicative : list, str (codes séparés par des virgules) ou chemin de fichier
        Stations déclarées indicatives ; toutes les autres prennent ``default``.
    mapping : dict or None
        Table ``{code: type}`` : prime sur ``indicative``. Les codes absents
        prennent ``default``.
    default : {'fixed', 'indicative'}
        Type des stations non citées (``'fixed'`` par défaut).

    Renvoie une ``Series`` (index = codes de station) et la pose dans
    ``self.observations.stations['measurement_type']``.
    """
    default = str(default).lower()
    if default not in VALID_TYPES:
        raise evt.EvaltoolsError(
            "default=%r invalide (attendu : %s)" % (default, VALID_TYPES))
    codes = list(self.stations.index)

    if mapping is not None:
        values = [str(mapping.get(str(c), default)).strip().lower()
                  for c in codes]
    else:
        wanted = {str(c) for c in read_indicative_codes(indicative)}
        values = ['indicative' if str(c) in wanted else default
                  for c in codes]

    bad = sorted({v for v in values if v not in VALID_TYPES})
    if bad:
        raise evt.EvaltoolsError(
            "Types de mesures invalides %s (attendu : %s)" % (bad, VALID_TYPES))

    series = pd.Series(values, index=codes, name='measurement_type')
    # self.stations est un accesseur : on copie puis on réaffecte
    self.observations.stations = self.observations.stations.copy()
    self.observations.stations['measurement_type'] = series
    return series


set_measurement_type.__doc__ = set_measurement_type.__doc__
Evaluator.set_measurement_type = set_measurement_type
