"""Contrat de donnees entre la logique metier et le rendu (interface).

APPORT : regrouper tout ce que le tableau de bord doit dessiner dans une seule
dataclass. Sans lui : import circulaire entre tableau_de_bord.py et
cartes_donnees.py, ou une signature dessiner() a 9 parametres illisible a l'oral.

Ce module ne dessine rien : il ne fait que decrire l'etat a afficher.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

from analyseur_temporel import Indicateurs
from decision import Etat
from mesures import Mesures

Couleur = Tuple[int, int, int]


@dataclass
class ContexteAffichage:
    """Tout ce qui doit etre dessine par le tableau de bord.

    RÔLE : transporteur unique logique -> rendu.
    POURQUOI : un seul objet a passer a dessiner() ; les cartes et le masque
    lisent leurs champs sans dependre de la logique metier ni de l'etat interne
    de l'application.
    """

    etat: Etat
    mesures: Optional[Mesures] = None
    indicateurs: Optional[Indicateurs] = None
    seuil_ear: Optional[float] = None
    fps: float = 0.0
    phase_alerte: str = "INACTIF"
    verrouillage_visage: bool = False
    progression_calibration: float = 0.0
    message_info: str = ""
    points_px: Optional[list] = None  # liste de Point3D en pixels (pour le masque)
    couleur_etat: Couleur = (110, 220, 120)

    @property
    def libelle_etat(self) -> str:
        """Libelle court de l'etat (ASCII pour OpenCV putText)."""
        return self.etat.libelle
