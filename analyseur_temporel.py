"""Analyse temporelle : lissage EMA, PERCLOS, fermetures longues, baillements.

APPORT : une image ne dit rien sur la somnolence ; c'est la DUREE et la
REPETITION qui comptent. C'est le seul endroit ou le temps entre en jeu.

Indicateurs produits :
  - ear_lisse   : moyenne mobile exponentielle (alpha = 0.4)
  - ferme       : EAR lisse < seuil, en continu
  - duree       : duree (s) de la fermeture courante
  - perclos     : proportion du temps "oeil ferme" sur les dernieres 60 s
  - longues     : nombre de fermetures de 0.5 a 1.5 s sur les 60 dernieres s
  - baillements : nombre de bouches ouvertes >= 1.2 s sur 300 s
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

from configuration import Configuration


@dataclass
class Indicateurs:
    """Les cinq indicateurs temporels d'une image.

    RÔLE : sortie du bloc 7 (analyse), entree du bloc 8 (decision).
    POURQUOI : separer "ce qui est mesure" de "ce qui est decide" — la decision
    ne recalcule jamais rien.
    """

    ferme: bool
    duree: float
    perclos: float
    longues: int
    baillements: int


class AnalyseurTemporel:
    """Transforme la suite de mesures en indicateurs temporels.

    RÔLE : suivre les fenetres glissantes et les chronometres de fermeture.
    POURQUOI : centraliser le calcul du temps (EMA, PERCLOS, durees) dans une
    classe unique, testable sans camera.
    """

    def __init__(self, configuration: Configuration) -> None:
        """Initialiser l'EMA, les fenetres glissantes et les chronometres."""
        self.configuration = configuration
        self.ear_lisse: Optional[float] = None
        # (t, ferme) pour le PERCLOS
        self.historique_perclos: Deque[Tuple[float, bool]] = deque()
        # (t_debut, t_fin) des fermetures longues (fenetre PERCLOS)
        self.historique_longues: Deque[Tuple[float, float]] = deque()
        self.t_debut_fermeture: Optional[float] = None
        # (t_debut, t_fin) des baillements (fenetre 300 s)
        self.historique_baillements: Deque[Tuple[float, float]] = deque()
        self.t_debut_bouche: Optional[float] = None

    def reinitialiser(self) -> None:
        """Vider EMA, files glissantes et chronometres.

        RÔLE : remettre l'analyseur a l'etat initial.
        POURQUOI : necessaire a chaque (re)demarrage ; sinon une ancienne
        fermeture en cours survivrait et fausserait la premiere seconde.
        """
        self.ear_lisse = None
        self.historique_perclos.clear()
        self.historique_longues.clear()
        self.historique_baillements.clear()
        self.t_debut_fermeture = None
        self.t_debut_bouche = None

    def mettre_a_jour(
        self, t: float, ear: float, mar: float, seuil_ear: float
    ) -> Indicateurs:
        """Mettre a jour tous les indicateurs pour une image.

        RÔLE : enchaîner lissage, PERCLOS, duree, fermetures longues, baillements.
        ENTREE : t (s), ear (brut), mar (brut), seuil_ear (calibre).
        SORTIE : dataclass Indicateurs.
        POURQUOI : une seule methode appelee une fois par image apres calibration.
        """
        self.ear_lisse = self._lisser_ear(ear)
        ferme = self.ear_lisse < seuil_ear
        self._maj_perclos(t, ferme)
        duree = self._maj_fermeture(t, ferme)
        longues = self._maj_fermeture_longue(t)
        baillements = self._maj_baillements(t, mar)
        return Indicateurs(
            ferme=ferme,
            duree=duree,
            perclos=self._perclos(),
            longues=longues,
            baillements=baillements,
        )

    # ------------------------------------------------------------------
    def _lisser_ear(self, ear: float) -> float:
        """Lissage exponentiel : s_t = alpha*x_t + (1-alpha)*s_{t-1}.

        RÔLE : amortir le bruit du capteur et des points.
        ENTREE : ear brut. SORTIE : EAR lisse.
        POURQUOI : EMA a une seule valeur memorisee (contrairement a une moyenne
        mobile) et reagit vite tout en supprimant les micro-ﬂuctuations.
        """
        a = self.configuration.alpha_ema
        if self.ear_lisse is None:
            return float(ear)
        return a * float(ear) + (1.0 - a) * self.ear_lisse

    # ------------------------------------------------------------------
    def _maj_perclos(self, t: float, ferme: bool) -> None:
        """Ajouter (t, ferme) et purger ce qui a plus de fenetre_perclos secondes.

        RÔLE : maintenir la fenetre glissante du PERCLOS.
        ENTREE : t (s), ferme (bool). SORTIE : None.
        POURQUOI : PERCLOS = pourcentage de temps "oeil ferme" sur 60 s ; le deque
        garantit un cout constant par image.
        """
        self.historique_perclos.append((t, ferme))
        limite = t - self.configuration.fenetre_perclos
        while self.historique_perclos and self.historique_perclos[0][0] < limite:
            self.historique_perclos.popleft()

    def _perclos(self) -> float:
        """Proportion d'images "fermees" dans la fenetre.

        RÔLE : compter les True / total.
        SORTIE : float dans [0, 1].
        POURQUOI : indicateur de somnolence le plus etudie dans la litterature.
        """
        if not self.historique_perclos:
            return 0.0
        nb_ferme = sum(1 for _, f in self.historique_perclos if f)
        return nb_ferme / float(len(self.historique_perclos))

    # ------------------------------------------------------------------
    def _maj_fermeture(self, t: float, ferme: bool) -> float:
        """Chronometrer la fermeture courante.

        RÔLE : demarrer le chronometre a la fermeture, l'arreter a la reouverture.
        ENTREE : t (s), ferme (bool). SORTIE : duree courante en secondes.
        POURQUOI : c'est cette duree qui decide de l'ENDORMI (>= 1.5 s). A la
        reouverture, une fermeture de 0.5 a 1.5 s est enregistree comme "longue".
        """
        if ferme:
            if self.t_debut_fermeture is None:
                self.t_debut_fermeture = t
            return t - self.t_debut_fermeture
        # oeuil ouvert : on clot la fenetre si une fermeture etait en cours
        if self.t_debut_fermeture is not None:
            duree = t - self.t_debut_fermeture
            if (
                self.configuration.t_fermeture_longue
                <= duree
                < self.configuration.t_endormi
            ):
                # Fermeture longue (0.5 a 1.5 s) : signe de fatigue, pas encore
                # un endormissement (qui releve de DecideurEtat).
                self.historique_longues.append((self.t_debut_fermeture, t))
            self.t_debut_fermeture = None
        return 0.0

    def _maj_fermeture_longue(self, t: float) -> int:
        """Purger les fermetures longues perimees et retourner le compteur.

        RÔLE : maintenir la fenetre glissante des fermetures longues.
        ENTREE : t (s). SORTIE : nombre de fermetures longues dans la fenetre.
        POURQUOI : l'enregistrement est fait une seule fois (a la reouverture,
        dans _maj_fermeture) ; ici on ne fait que purger les anciennes.
        """
        limite = t - self.configuration.fenetre_perclos
        while self.historique_longues and self.historique_longues[0][0] < limite:
            self.historique_longues.popleft()
        return len(self.historique_longues)

    # ------------------------------------------------------------------
    def _maj_baillements(self, t: float, mar: float) -> int:
        """Chronometrer les ouvertures de bouche pour detecter les baillements.

        RÔLE : demarrer le chronometre si MAR > seuil_mar ; a la fermeture,
        compter un baillement si la duree >= t_baillement ; purger 300 s.
        ENTREE : t (s), mar (brut). SORTIE : nombre de baillements recents.
        POURQUOI : une parole ou un sourire ne tient pas 1.2 s : le seuil de duree
        ﬁltre les faux baillements ; la fenetre de 300 s est celle de la litterature.
        """
        if mar > self.configuration.seuil_mar:
            if self.t_debut_bouche is None:
                self.t_debut_bouche = t
            return self._compter_baillements(t)
        if self.t_debut_bouche is not None:
            duree = t - self.t_debut_bouche
            if duree >= self.configuration.t_baillement:
                self.historique_baillements.append((self.t_debut_bouche, t))
            self.t_debut_bouche = None
        return self._compter_baillements(t)

    def _compter_baillements(self, t: float) -> int:
        """Purger la fenetre de baillements et retourner le compteur."""
        limite = t - self.configuration.fenetre_baillements
        while self.historique_baillements and self.historique_baillements[0][0] < limite:
            self.historique_baillements.popleft()
        return len(self.historique_baillements)
