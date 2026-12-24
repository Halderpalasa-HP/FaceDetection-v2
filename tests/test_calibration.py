"""Tests de calibration.py : seuil par mediane, calibration refusee.

La mediane ignore les clignements des 5 s (une moyenne serait tiree vers le
bas, et le seuil avec) ; le controle de validite detecte les yeux mi-clos.
"""

from __future__ import annotations

from configuration import Configuration
from calibration import Calibrateur


def test_seuil_par_mediane() -> None:
    """[0,30 x11 ; 0,10 (clignement)] -> mediane 0,30, seuil 0,70*0,30 = 0,21."""
    config = Configuration()
    calibrateur = Calibrateur(config)
    calibrateur.demarrer()
    # 12 echantillons sur 5,5 s (est_prete exige >= 10 mesures)
    for i in range(12):
        ear = 0.10 if i == 5 else 0.30  # un seul clignement dans l'echantillon
        calibrateur.ajouter_mesure(ear, 5.0, i * 0.5)
    assert calibrateur.est_prete(5.5) is True
    assert calibrateur.finaliser() is True
    assert calibrateur.obtenir_seuil_ear() is not None
    assert abs(calibrateur.obtenir_seuil_ear() - 0.21) < 1e-9
    assert abs(calibrateur.obtenir_pitch_reference() - 5.0) < 1e-9


def test_calibration_refusee() -> None:
    """Médiane anormalement basse (yeux mi-clos) -> refus, seuil a None."""
    config = Configuration()
    calibrateur = Calibrateur(config)
    calibrateur.demarrer()
    # EAR mediochres (0,03 - 0,04) : sous le plancher de 0,05
    for i in range(12):
        ear = 0.03 if i % 2 == 0 else 0.04
        calibrateur.ajouter_mesure(ear, 0.0, i * 0.5)
    assert calibrateur.est_prete(5.5) is True
    assert calibrateur.finaliser() is False
    assert calibrateur.obtenir_seuil_ear() is None
