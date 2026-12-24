"""Decision de l'etat du conducteur (regles ordonnees par gravite).

APPORT : c'est le bloc que le professeur questionne le plus. Une classe dediee,
sans etat interne, donne une methode `decider()` pure : meme entree -> meme sortie,
donc testable et demontrable au tableau.

Regles (dans l'ordre de gravite) :
  ENDORMI      : duree >= 1.5 s, OU (duree >= 0.8 s ET |ecart_tangage| > 20 deg)
  SOMNOLENT    : perclos >= 0.15, OU >= 3 fermetures longues, OU >= 2 baillements
  SINON        : EVEILLE
"""

from __future__ import annotations

from enum import Enum

from analyseur_temporel import Indicateurs
from configuration import Configuration


class Etat(Enum):
    """Les cinq etats possibles du conducteur.

    RÔLE : source unique de verite pour les etats.
    POURQUOI : une faute de frappe sur "ENDORMI" ne provoque plus de silence
    d'alerte : l'editeur signale la valeur inconnue.
    """

    CALIBRATION = "CALIBRATION"
    EVEILLE = "EVEILLE"
    SOMNOLENT = "SOMNOLENT"
    ENDORMI = "ENDORMI"
    VISAGE_PERDU = "VISAGE_PERDU"

    @property
    def libelle(self) -> str:
        """Texte d'affichage francais accentue (l'identifiant reste ASCII).

        RÔLE : traduire l'enum en libelle ecran.
        ENTREE : self. SORTIE : str accentue.
        POURQUOI : putText OpenCV n'accepte que l'ASCII ; le libelle accentue
        est reserve a l'interface riche et aux messages.
        """
        return {
            Etat.CALIBRATION: "CALIBRATION",
            Etat.EVEILLE: "EVEILLE",
            Etat.SOMNOLENT: "SOMNOLENT",
            Etat.ENDORMI: "ENDORMI",
            Etat.VISAGE_PERDU: "VISAGE PERDU",
        }[self]


class DecideurEtat:
    """Appliquer les regles de decision a partir des indicateurs.

    RÔLE : transformer (Indicateurs, ecart_tangage) en Etat.
    POURQUOI : methode `decider()` pure et sans etat interne.
    """

    def __init__(self, configuration: Configuration) -> None:
        """Stocker la configuration (seuils de decision)."""
        self.configuration = configuration

    def decider(self, indicateurs: Indicateurs, ecart_tangage: float) -> Etat:
        """Decider de l'etat a partir des indicateurs et de l'ecart de tangage.

        RÔLE : appliquer les regles dans l'ordre de gravite.
        ENTREE : indicateurs (Indicateurs), ecart_tangage (float, degres).
        SORTIE : Etat.
        POURQUOI : une seule methode pure, testable sans camera ni modele.
        """
        if self._est_endormi(indicateurs, ecart_tangage):
            return Etat.ENDORMI
        if self._est_somnolent(indicateurs):
            return Etat.SOMNOLENT
        return Etat.EVEILLE

    # ------------------------------------------------------------------
    def _est_endormi(self, indicateurs: Indicateurs, ecart_tangage: float) -> bool:
        """Regle la plus grave : fermeture prolongee ou accompagnee d'une chute.

        RÔLE : Vrai si duree >= t_endormi, OU (duree >= t_min_fermeture_tete
        ET |ecart_tangage| > seuil_ecart_tangage).
        ENTREE : indicateurs, ecart_tangage. SORTIE : bool.
        POURQUOI : isole la regle la plus grave pour l'expliquer seule a l'oral
        et la tester isolement.
        """
        cfg = self.configuration
        if indicateurs.duree >= cfg.t_endormi:
            return True
        return (
            indicateurs.duree >= cfg.t_min_fermeture_tete
            and abs(ecart_tangage) > cfg.seuil_ecart_tangage
        )

    def _est_somnolent(self, indicateurs: Indicateurs) -> bool:
        """Regle de fatigue moyenne : signaux repetes ou PERCLOS eleve.

        RÔLE : Vrai si perclos >= seuil_perclos, OU >= 3 fermetures longues,
        OU >= 2 baillements.
        ENTREE : indicateurs. SORTIE : bool.
        POURQUOI : regroupe les trois signaux de fatigue "moyenne" ; appele
        seulement si le conducteur n'est pas endormi.
        """
        cfg = self.configuration
        return (
            indicateurs.perclos >= cfg.seuil_perclos
            or indicateurs.longues >= 3
            or indicateurs.baillements >= 2
        )
