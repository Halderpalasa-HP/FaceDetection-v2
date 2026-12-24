"""Calibration en 5 secondes : seuil EAR et tangage de reference.

APPORT : un seuil universel ne peut pas fonctionner (morphologies tres
differentes). On mesure pendant 5 s les yeux ouverts, puis on definit
    seuil_ear = ratio_seuil_ear * mediane(EAR)   (0.70 par defaut)
    pitch_ref = mediane(tangage)

La mediane (et non la moyenne) ignore les clignements presents dans l'echantillon.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from configuration import Configuration


class Calibrateur:
    """Collecte les (EAR, pitch) puis produit le seuil et le tangage de reference.

    RÔLE : rendre l'etape de calibration explicite, testable et rejouable.
    POURQUOI : afficher a l'oral qu'on rejette une calibration faussee (yeux mi-clos)
    plutot que de produire des alertes absurdes avec un seuil faux.
    """

    def __init__(self, configuration: Configuration) -> None:
        """Initialiser les historiques vides et les resultats a None."""
        self.configuration = configuration
        self.historique_ear: List[float] = []
        self.historique_pitch: List[float] = []
        self.t_debut: Optional[float] = None
        self.t_derniere: Optional[float] = None
        self.seuil_ear: Optional[float] = None
        self.pitch_reference: Optional[float] = None

    def demarrer(self) -> None:
        """Vider les historiques et reinitialiser les resultats.

        RÔLE : remettre le calibrateur a l'etat initial.
        ENTREE : self. SORTIE : None.
        POURQUOI : permet de recommencer une calibration ratee sans relancer le
        programme (utile apres un echec de validite).
        """
        self.historique_ear.clear()
        self.historique_pitch.clear()
        self.t_debut = None
        self.t_derniere = None
        self.seuil_ear = None
        self.pitch_reference = None

    def ajouter_mesure(self, ear: float, pitch: float, t: float) -> None:
        """Enregistrer une mesure (uniquement avec un visage visible).

        RÔLE : pousser (EAR, tangage) dans les historiques et memoriser le temps.
        ENTREE : ear (float), pitch (float, degres), t (float, secondes).
        SORTIE : None.
        POURQUOI : les images sans visage ne doivent pas entrer dans la mediane :
        elles faussent le seuil vers le bas et provoqueraient des alertes en rafale.
        """
        if self.t_debut is None:
            self.t_debut = t
        self.t_derniere = t
        self.historique_ear.append(float(ear))
        self.historique_pitch.append(float(pitch))

    def est_prete(self, t_maintenant: float) -> bool:
        """Indiquer si la calibration peut etre finalisee.

        RÔLE : Vrai si duree_ecoulee >= duree_calibration ET echantillons suffisants.
        ENTREE : t_maintenant (float, secondes). SORTIE : bool.
        POURQUOI : separe "on collecte" de "on calcule" ; evite une calibration
        sur trois images ratees.
        """
        if self.t_debut is None:
            return False
        duree = t_maintenant - self.t_debut
        return duree >= self.configuration.duree_calibration and len(
            self.historique_ear
        ) >= 10

    def finaliser(self) -> bool:
        """Calculer le seuil EAR et le tangage de reference.

        RÔLE : seuil = ratio * mediane(EAR) ; pitch_ref = mediane(pitch).
        ENTREE : self. SORTIE : bool (Vrai si calibration valide).
        POURQUOI : la mediane ignore les clignements ; le controle de validite
        (mediane >= plancher) detecte les yeux mi-clos ou les lunettes reﬂéchissantes.
        """
        if not self.historique_ear:
            return False
        mediane_ear = float(np.median(self.historique_ear))
        if mediane_ear < self.configuration.seuil_ear_min_calibration:
            # Calibration invalide : yeux probablement mi-clos ou mal vus
            self.seuil_ear = None
            self.pitch_reference = None
            return False
        self.seuil_ear = self.configuration.ratio_seuil_ear * mediane_ear
        self.pitch_reference = float(np.median(self.historique_pitch))
        return True

    def obtenir_seuil_ear(self) -> Optional[float]:
        """Retourner le seuil EAR (None tant que non calibre).

        RÔLE : accesseur du seuil final.
        ENTREE : self. SORTIE : float ou None.
        POURQUOI : le reste du code ne connait que le seuil, pas les historiques bruts.
        """
        return self.seuil_ear

    def obtenir_pitch_reference(self) -> float:
        """Retourner le tangage de reference (0.0 si non calibre).

        RÔLE : accesseur du pitch de reference.
        ENTREE : self. SORTIE : float en degres.
        POURQUOI : sert a calculer l'ecart de tangage sans exposer le detail.
        """
        return self.pitch_reference if self.pitch_reference is not None else 0.0
