"""Tests de mesures.py : EAR, MAR, wrap180, distance euclidienne.

Les points sont fabriques a la main pour obtenir les valeurs du rapport
(ouvert ~0,27 / ferme ~0,08 ; MAR ~0,06 ferme / ~0,58 baillement).
"""

from __future__ import annotations

from configuration import Configuration
from detection import Point3D
from mesures import CalculateurMesures


def _points_478() -> list:
    """Construire 478 Point3D nuls (base), a remplir par test."""
    return [Point3D(0.0, 0.0, 0.0) for _ in range(478)]


def _placer(points: list, indices: tuple, coords: tuple) -> None:
    """Positionner 6 points oeil : coords = ((x1,y1), ..., (x6,y6))."""
    for i, (x, y) in zip(indices, coords):
        points[i] = Point3D(float(x), float(y), 0.0)


def test_distance_euclidienne() -> None:
    """distance((0,0),(3,4)) == 5 (brique de base de l'EAR)."""
    calc = CalculateurMesures(Configuration())
    a = Point3D(0.0, 0.0, 0.0)
    b = Point3D(3.0, 4.0, 0.0)
    assert calc.distance_euclidienne(a, b) == 5.0


def test_calculer_ear_ouvert() -> None:
    """Oeil ouvert artificiel : hauteurs 10 et 12 sur largeur 40 -> 0,275."""
    cfg = Configuration()
    calc = CalculateurMesures(cfg)
    points = _points_478()
    # p1..p6 : coins internes (largeur 40), paupieres a 10 et 12 px
    _placer(
        points,
        cfg.indices_oeil_droit,
        ((0, 0), (10, -5), (30, -6), (40, 0), (30, 6), (10, 5)),
    )
    ear = calc.calculer_ear(points, cfg.indices_oeil_droit)
    assert abs(ear - 0.275) < 1e-9


def test_calculer_ear_ferme() -> None:
    """Oeil ferme artificiel : hauteurs 3,2 et 3,2 -> 0,08 (clignement)."""
    cfg = Configuration()
    calc = CalculateurMesures(cfg)
    points = _points_478()
    _placer(
        points,
        cfg.indices_oeil_droit,
        ((0, 0), (10, -1.6), (30, -1.6), (40, 0), (30, 1.6), (10, 1.6)),
    )
    ear = calc.calculer_ear(points, cfg.indices_oeil_droit)
    assert abs(ear - 0.08) < 1e-9


def test_calculer_mar_ferme_et_baillement() -> None:
    """MAR ferme ~0,067 (hauteurs 5/7/8 sur 100) ; baillement ~0,59."""
    cfg = Configuration()
    calc = CalculateurMesures(cfg)
    points = _points_478()
    # Bouche fermee : trois hauteurs internes 5, 7, 8 px / largeur 100 px
    points[82] = Point3D(50.0, 50.0, 0.0)
    points[87] = Point3D(50.0, 55.0, 0.0)
    points[13] = Point3D(60.0, 50.0, 0.0)
    points[14] = Point3D(60.0, 57.0, 0.0)
    points[312] = Point3D(70.0, 50.0, 0.0)
    points[317] = Point3D(70.0, 58.0, 0.0)
    points[78] = Point3D(0.0, 55.0, 0.0)
    points[308] = Point3D(100.0, 55.0, 0.0)
    mar = calc.calculer_mar(points)
    assert abs(mar - 20.0 / 300.0) < 1e-9  # ~0,067 (ferme)
    # Balelement : levres ouvertes (hauteurs 60, 60, 57)
    points[87] = Point3D(50.0, 110.0, 0.0)
    points[14] = Point3D(60.0, 110.0, 0.0)
    points[317] = Point3D(70.0, 107.0, 0.0)
    mar_baille = calc.calculer_mar(points)
    assert abs(mar_baille - 177.0 / 300.0) < 1e-9  # ~0,59


def test_wrap180() -> None:
    """Ramener tout angle dans ]-180, 180] : 190 -> -170, 180 -> -180."""
    assert CalculateurMesures.wrap180(190.0) == -170.0
    assert CalculateurMesures.wrap180(-190.0) == 170.0
    assert CalculateurMesures.wrap180(180.0) == -180.0
    assert CalculateurMesures.wrap180(360.0) == 0.0
    assert CalculateurMesures.wrap180(45.5) == 45.5
