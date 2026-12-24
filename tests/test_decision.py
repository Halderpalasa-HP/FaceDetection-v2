"""Tests de decision.py : regles ordonnees par gravite (ENDORMI > SOMNOLENT > EVEILLE).

La methode decider() est pure : meme entree -> meme sortie. Les indicateurs
sont fabriques directement (aucune camera, aucun analyseur requis).
"""

from __future__ import annotations

from analyseur_temporel import Indicateurs
from configuration import Configuration
from decision import DecideurEtat, Etat


def _indicateurs(
    duree: float = 0.0, perclos: float = 0.0, longues: int = 0, baillements: int = 0
) -> Indicateurs:
    """Construire des indicateurs pour la decision (fabrication directe)."""
    return Indicateurs(
        ferme=duree > 0.0,
        duree=duree,
        perclos=perclos,
        longues=longues,
        baillements=baillements,
    )


def test_endormi_par_duree() -> None:
    """Fermeture >= 1,5 s -> ENDORMI (regle la plus grave)."""
    decideur = DecideurEtat(Configuration())
    etat = decideur.decider(_indicateurs(duree=1.6), ecart_tangage=0.0)
    assert etat is Etat.ENDORMI


def test_endormi_par_chute_de_tete() -> None:
    """Duree >= 0,8 s ET |ecart_tangage| > 20 deg -> ENDORMI."""
    decideur = DecideurEtat(Configuration())
    etat = decideur.decider(_indicateurs(duree=0.9), ecart_tangage=25.0)
    assert etat is Etat.ENDORMI
    # Sous les deux seuils simultanement -> pas endormi
    etat = decideur.decider(_indicateurs(duree=0.9), ecart_tangage=10.0)
    assert etat is not Etat.ENDORMI


def test_somnolent_par_signaux_repetes() -> None:
    """PERCLOS >= 0,15 OU >= 3 longues OU >= 2 baillements -> SOMNOLENT."""
    decideur = DecideurEtat(Configuration())
    assert decideur.decider(_indicateurs(perclos=0.15), 0.0) is Etat.SOMNOLENT
    assert decideur.decider(_indicateurs(longues=3), 0.0) is Etat.SOMNOLENT
    assert decideur.decider(_indicateurs(baillements=2), 0.0) is Etat.SOMNOLENT


def test_eveille_signaux_faibles() -> None:
    """Sous tous les seuils (mais signaux non nuls) -> EVEILLE."""
    decideur = DecideurEtat(Configuration())
    etat = decideur.decider(
        _indicateurs(duree=0.1, perclos=0.10, longues=1, baillements=1), 5.0
    )
    assert etat is Etat.EVEILLE


def test_priorite_regle_grave() -> None:
    """ENDORMI l'emporte strictement : aucun signal faible ne le compense."""
    decideur = DecideurEtat(Configuration())
    etat = decideur.decider(
        _indicateurs(duree=1.6, perclos=0.90, longues=10, baillements=8),
        ecart_tangage=40.0,
    )
    assert etat is Etat.ENDORMI
