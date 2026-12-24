"""Tests de analyseur_temporel.py : EMA, duree, PERCLOS, longue, baillement.

Tout travaille en secondes (jamais en nombre d'images) : la fenetre PERCLOS
(60 s) et les chronometres sont injectes avec des horodatages fabriques.
"""

from __future__ import annotations

from configuration import Configuration
from analyseur_temporel import AnalyseurTemporel


def test_ema_lissage() -> None:
    """EMA alpha=0,4 : 0,220 puis 0,4*0,09 + 0,6*0,22 = 0,168."""
    config = Configuration()  # alpha_ema = 0,4 par defaut
    analyseur = AnalyseurTemporel(config)
    i1 = analyseur.mettre_a_jour(0.0, 0.22, 0.05, 0.20)
    assert analyseur.ear_lisse == 0.22
    assert i1.ferme is False  # 0,22 > seuil 0,20
    i2 = analyseur.mettre_a_jour(0.033, 0.09, 0.05, 0.20)
    assert abs(analyseur.ear_lisse - 0.168) < 1e-9
    assert i2.ferme is True  # 0,168 < seuil 0,20


def test_duree_fermeture_continue() -> None:
    """Fermeture de 0 a 2 s -> duree 2 s ; reouverture -> retour a 0."""
    config = Configuration(alpha_ema=1.0)  # sans lissage : seuil applique tel quel
    analyseur = AnalyseurTemporel(config)
    duree = 0.0
    for t in (0.0, 0.5, 1.0, 1.5, 2.0):
        indicateur = analyseur.mettre_a_jour(t, 0.05, 0.05, 0.20)
        duree = indicateur.duree
    assert abs(duree - 2.0) < 1e-9
    indicateur = analyseur.mettre_a_jour(2.5, 0.30, 0.05, 0.20)
    assert indicateur.ferme is False
    assert indicateur.duree == 0.0


def test_perclos_fenetre_60s() -> None:
    """PERCLOS = 270 / 1800 = 0,15 : 3 images fermees sur 20 a 30 FPS."""
    config = Configuration(alpha_ema=1.0)
    analyseur = AnalyseurTemporel(config)
    indicateur = None
    for i in range(1800):  # 60 s a 30 images/s
        t = i / 30.0
        ear = 0.05 if i % 20 < 3 else 0.30
        indicateur = analyseur.mettre_a_jour(t, ear, 0.05, 0.20)
    assert indicateur is not None
    assert abs(indicateur.perclos - 0.15) < 1e-9


def test_fermeture_longue_comptee() -> None:
    """Clignement 0,3 s ignore ; fermeture 0,6 s comptee comme longue."""
    config = Configuration(alpha_ema=1.0)
    analyseur = AnalyseurTemporel(config)
    # Clignement court (0,3 s) : pas comptee
    analyseur.mettre_a_jour(0.0, 0.05, 0.05, 0.20)
    indicateur = analyseur.mettre_a_jour(0.3, 0.30, 0.05, 0.20)
    assert indicateur.longues == 0
    # Fermeture longue (0,6 s, dans [0,5 ; 1,5[) : comptee une fois
    analyseur.mettre_a_jour(1.0, 0.05, 0.05, 0.20)
    indicateur = analyseur.mettre_a_jour(1.6, 0.30, 0.05, 0.20)
    assert indicateur.longues == 1


def test_baillement_comptable() -> None:
    """Ouverture de bouche 1,3 s >= 1,2 s -> comptee ; 0,5 s -> filtree."""
    config = Configuration(alpha_ema=1.0)
    analyseur = AnalyseurTemporel(config)
    # Parole bruiteuse : 0,5 s de MAR haut -> pas un baillement
    analyseur.mettre_a_jour(0.0, 0.30, 0.50, 0.20)
    indicateur = analyseur.mettre_a_jour(0.5, 0.30, 0.05, 0.20)
    assert indicateur.baillements == 0
    # Vrai baillement : 1,3 s de MAR haut (seuil 0,35)
    analyseur.mettre_a_jour(2.0, 0.30, 0.50, 0.20)
    indicateur = analyseur.mettre_a_jour(3.3, 0.30, 0.05, 0.20)
    assert indicateur.baillements == 1
