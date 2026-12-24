"""Cartes de donnees du panneau droit : etat, mesures, courbe EAR, alerte, FPS.

APPORT : transformer les nombres en instrument de mesure lisible. La courbe EAR
avec sa ligne de seuil rend tangible, a l'oral, le lissage EMA et l'hysteresis :
le professeur voit l'EAR chuter avant que l'etat ne change, puis le seuil franchi.

Chaque carte est une methode privee : le fichier reste sous 200 lignes et une
carte se corrige sans toucher aux autres. La signature dessiner(image, zone,
contexte) complete la forme abregee du plan (zone + contexte) : OpenCV dessine
dans une image, il faut donc la passer.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Tuple

import cv2
import numpy as np

from configuration import Configuration
from interface.contexte_affichage import ContexteAffichage

Zone = Tuple[int, int, int, int]

# Hauteurs des 5 cartes (doivent tenir dans la hauteur du panneau)
HAUTEURS_CARTES: Tuple[int, ...] = (88, 168, 168, 84, 64)
ESPACEMENT_CARTE = 8

# Echelle de la courbe EAR (0 -> 0,45 couvre ferme 0,08 et ouvert 0,27)
EAR_MAX_COURBE = 0.45
DUREE_COURBE = 10.0  # secondes affichees


def _fmt(valeur: float, decimales: int = 2) -> str:
    """Formater un flottant avec virgule decimal (affichage francais)."""
    return f"{valeur:.{decimales}f}".replace(".", ",")


class CartesDonnees:
    """Dessiner les cinq cartes du panneau droit du tableau de bord.

    RÔLE : rendre lisibles etat, mesures, courbe EAR, phase d'alerte et cadence.
    POURQUOI : le masque montre ce que le modele voit, les cartes montrent ce
    que le systeme en deduit - c'est la preuve scientifique du rendu.
    """

    def __init__(self, configuration: Configuration) -> None:
        """Initialiser l'historique d'affichage de la courbe EAR (fenetre 10 s)."""
        self.configuration = configuration
        # (t, ear) pour la courbe - separe de l'historique PERCLOS (bloc 7)
        self.historique_ear: Deque[Tuple[float, float]] = deque()

    # ------------------------------------------------------------------
    def ajouter_ear(self, t: float, ear: float) -> None:
        """Pousser un point dans la courbe et purger ce qui a plus de 10 s.

        RÔLE : maintenir la fenetre glissante d'affichage de l'EAR.
        ENTREE : t (s), ear (brut). SORTIE : None.
        POURQUOI : l'historique d'affichage est separe de l'analyse temporelle
        (PERCLOS) : changer la fenetre de la courbe ne touche pas a la decision.
        """
        self.historique_ear.append((t, ear))
        limite = t - DUREE_COURBE
        while self.historique_ear and self.historique_ear[0][0] < limite:
            self.historique_ear.popleft()

    # ------------------------------------------------------------------
    def dessiner(self, image: np.ndarray, zone: Zone, contexte: ContexteAffichage) -> None:
        """Enchainer les cinq cartes avec un espacement regulier.

        RÔLE : fond du panneau, emprise de chaque carte, puis les 5 dessinateurs.
        ENTREE : image (canvas modifie en place), zone (x, y, l, h) du panneau,
        contexte (tout ce qu'il faut afficher).
        SORTIE : None.
        POURQUOI : point d'entree unique du panneau ; l'ordre des cartes suit la
        logique du rapport (etat -> mesures -> temps -> alerte -> FPS).
        """
        couleurs = self.configuration.couleurs
        cv2.rectangle(
            image, (zone[0], zone[1]), (zone[0] + zone[2], zone[1] + zone[3]),
            couleurs["panneau"], -1,
        )
        zones = self._distribuer_zones(zone)
        for carte in zones:
            cv2.rectangle(
                image, (carte[0], carte[1]), (carte[0] + carte[2], carte[1] + carte[3]),
                couleurs["carte"], -1,
            )
            cv2.rectangle(
                image, (carte[0], carte[1]), (carte[0] + carte[2], carte[1] + carte[3]),
                couleurs["bord"], 1,
            )
        self._dessiner_carte_etat(zones[0], image, contexte)
        self._dessiner_carte_mesures(zones[1], image, contexte)
        self._dessiner_carte_analyse(zones[2], image, contexte)
        self._dessiner_carte_alerte(zones[3], image, contexte)
        self._dessiner_carte_fps(zones[4], image, contexte)

    # ------------------------------------------------------------------
    @staticmethod
    def _distribuer_zones(zone: Zone) -> List[Zone]:
        """Decouper la bande du panneau en 5 emprises regulieres.

        RÔLE : empiler HAUTEURS_CARTES avec ESPACEMENT_CARTE depuis le haut.
        ENTREE : zone (x, y, l, h). SORTIE : liste de 5 zones (x, y, l, h).
        POURQUOI : la geometrie est calculee une fois ici ; les cartes ne
        connaissent que leur propre emprise (pas de coordonnees magiques).
        """
        x, y, largeur, _h = zone
        zones: List[Zone] = []
        curseur = y
        for hauteur in HAUTEURS_CARTES:
            zones.append((x, curseur, largeur, hauteur))
            curseur += hauteur + ESPACEMENT_CARTE
        return zones

    # ------------------------------------------------------------------
    def _dessiner_carte_etat(
        self, zone: Zone, image: np.ndarray, contexte: ContexteAffichage
    ) -> None:
        """Carte "ETAT DU CONDUCTEUR" : grand libelle colore + barre d'etat.

        RÔLE : titre ascii, libelle de l'etat en grand corps, barre de couleur.
        ENTREE : zone, image, contexte. SORTIE : None.
        POURQUOI : l'information la plus importante doit etre lisible a 2 m :
        grand corps, couleur d'etat, libelle en majuscules.
        """
        x, y, l, h = zone
        couleurs = self.configuration.couleurs
        cv2.putText(
            image, "ETAT DU CONDUCTEUR", (x + 12, y + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, couleurs["texte_dim"], 1, cv2.LINE_AA,
        )
        libelle = contexte.libelle_etat
        echelle = 0.85
        (taille, _hauteur), _ = cv2.getTextSize(
            libelle, cv2.FONT_HERSHEY_SIMPLEX, echelle, 2
        )
        if taille > l - 24:
            echelle = max(0.4, echelle * (l - 24) / taille)
        cv2.putText(
            image, libelle, (x + 12, y + 54),
            cv2.FONT_HERSHEY_SIMPLEX, echelle, contexte.couleur_etat, 2, cv2.LINE_AA,
        )
        self._barre_progression(
            image, x + 12, y + h - 16, l - 24, 8, 1.0, contexte.couleur_etat
        )

    # ------------------------------------------------------------------
    def _dessiner_carte_mesures(
        self, zone: Zone, image: np.ndarray, contexte: ContexteAffichage
    ) -> None:
        """Carte "MESURES" : EAR (+seuil), MAR, PERCLOS, duree, tangage.

        RÔLE : 5 lignes libelle + valeur + barre, ligne de seuil sur l'EAR.
        ENTREE : zone, image, contexte. SORTIE : None.
        POURQUOI : montre les donnees brutes derriere la decision : le
        professeur voit l'EAR chuter avant que l'etat ne change.
        """
        x, y, l, _h = zone
        couleurs = self.configuration.couleurs
        cv2.putText(
            image, "MESURES", (x + 12, y + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, couleurs["texte_dim"], 1, cv2.LINE_AA,
        )
        texte = couleurs["texte"]
        ligne = y + 44
        ecart = 26
        mesures = contexte.mesures
        if mesures is None:
            cv2.putText(
                image, "EN ATTENTE DE VISAGE", (x + 12, ligne + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, couleurs["texte_dim"], 1, cv2.LINE_AA,
            )
            return
        indic = contexte.indicateurs
        duree = indic.duree if indic else 0.0
        perclos = indic.perclos if indic else 0.0
        # (libelle, ratio 0->1 pour la barre, valeur affichee, couleur de barre)
        lignes = [
            ("EAR", mesures.ear / EAR_MAX_COURBE, _fmt(mesures.ear, 3),
             contexte.couleur_etat),
            ("MAR", mesures.mar / 0.70, _fmt(mesures.mar, 3), couleurs["accent"]),
            ("PERCLOS", perclos, _fmt(perclos, 3),
             couleurs["SOMNOLENT"] if perclos >= self.configuration.seuil_perclos
             else couleurs["EVEILLE"]),
            ("DUREE FERMETURE", min(duree / 2.0, 1.0), _fmt(duree, 2) + " s",
             couleurs["ENDORMI"] if duree >= self.configuration.t_endormi
             else couleurs["texte_dim"]),
            ("TANGAGE", abs(mesures.tangage) / 45.0,
             f"{mesures.tangage:+.1f}".replace(".", ",") + " deg",
             couleurs["accent"]),
        ]
        barre_l = l - 96
        for libelle, ratio, valeur, couleur in lignes:
            cv2.putText(
                image, libelle, (x + 12, ligne + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, texte, 1, cv2.LINE_AA,
            )
            cv2.putText(
                image, valeur, (x + l - 84, ligne + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, texte, 1, cv2.LINE_AA,
            )
            self._barre_progression(
                image, x + 12, ligne + 10, barre_l, 6,
                max(0.0, min(1.0, ratio)), couleur,
            )
            if libelle == "EAR" and contexte.seuil_ear is not None:
                # Ligne verticale de seuil sur la barre EAR (hysteresis)
                x_seuil = x + 12 + int(
                    barre_l * min(1.0, contexte.seuil_ear / EAR_MAX_COURBE)
                )
                cv2.line(
                    image, (x_seuil, ligne + 7), (x_seuil, ligne + 19),
                    texte, 1, cv2.LINE_AA,
                )
            ligne += ecart

    # ------------------------------------------------------------------
    def _dessiner_carte_analyse(
        self, zone: Zone, image: np.ndarray, contexte: ContexteAffichage
    ) -> None:
        """Carte "ANALYSE TEMPORELLE" : courbe EAR 10 s + ligne de seuil.

        RÔLE : polyline de l'EAR + droite horizontale pointillee du seuil.
        ENTREE : zone, image, contexte. SORTIE : None.
        POURQUOI : seule representation temporelle du panneau ; rend visibles le
        lissage, la duree de fermeture et l'hysteresis - coeur de la
        demonstration du bloc 7.
        """
        x, y, l, h = zone
        couleurs = self.configuration.couleurs
        cv2.putText(
            image, "ANALYSE TEMPORELLE (EAR / 10 s)", (x + 12, y + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, couleurs["texte_dim"], 1, cv2.LINE_AA,
        )
        gx, gy = x + 12, y + 32
        gl, gh = l - 24, h - 44
        cv2.rectangle(image, (gx, gy), (gx + gl, gy + gh), couleurs["fond"], -1)
        cv2.rectangle(image, (gx, gy), (gx + gl, gy + gh), couleurs["bord"], 1)
        if not self.historique_ear:
            return
        t_max = self.historique_ear[-1][0]
        t_min = t_max - DUREE_COURBE

        def vers_px(t: float, ear: float) -> Tuple[int, int]:
            """Projeter (t, ear) dans l'emprise du graphique."""
            ratio_t = 0.0 if t_max <= t_min else (t - t_min) / (t_max - t_min)
            ratio_ear = max(
                0.0, min(1.0, (ear - 0.0) / (EAR_MAX_COURBE - 0.0))
            )
            px = gx + 1 + int(ratio_t * (gl - 3))
            py = gy + gh - 2 - int(ratio_ear * (gh - 4))
            return px, py

        # Ligne de seuil (pointillee horizontale)
        if contexte.seuil_ear is not None:
            _px, py_seuil = vers_px(t_min, contexte.seuil_ear)
            for px in range(gx, gx + gl, 8):
                cv2.line(
                    image, (px, py_seuil), (min(px + 4, gx + gl), py_seuil),
                    couleurs["texte"], 1, cv2.LINE_AA,
                )
        # Courbe de l'EAR
        points = [vers_px(t, ear) for t, ear in self.historique_ear]
        if len(points) >= 2:
            cv2.polylines(
                image, [np.array(points, dtype=np.int32)], False,
                couleurs["accent"], 2, cv2.LINE_AA,
            )
        cv2.circle(image, points[-1], 3, couleurs["accent"], -1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    def _dessiner_carte_alerte(
        self, zone: Zone, image: np.ndarray, contexte: ContexteAffichage
    ) -> None:
        """Carte "ALERTE" : phase de la sequence (SONNERIE / PAUSE / VOIX).

        RÔLE : afficher la phase courante avec la couleur associee.
        ENTREE : zone, image, contexte. SORTIE : None.
        POURQUOI : prouve que la sequence en trois temps existe bien et
        s'interrompt - matiere directe pour l'explication orale du bloc 9.
        """
        x, y, l, _h = zone
        couleurs = self.configuration.couleurs
        cv2.putText(
            image, "ALERTE", (x + 12, y + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, couleurs["texte_dim"], 1, cv2.LINE_AA,
        )
        phase = contexte.phase_alerte
        couleur_phase = {
            "SONNERIE": couleurs["alerte"],
            "PAUSE": couleurs["accent"],
            "VOIX": couleurs["SOMNOLENT"],
        }.get(phase, couleurs["texte_dim"])
        cv2.putText(
            image, phase, (x + 12, y + 56),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, couleur_phase, 2, cv2.LINE_AA,
        )
        if phase == "PAUSE":
            cv2.putText(
                image, "pause 1 s", (x + l - 96, y + 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, couleurs["texte"], 1, cv2.LINE_AA,
            )

    # ------------------------------------------------------------------
    def _dessiner_carte_fps(
        self, zone: Zone, image: np.ndarray, contexte: ContexteAffichage
    ) -> None:
        """Carte "CADENCE" : FPS instantane lisse (contrainte >= 15 FPS).

        RÔLE : grand nombre + mention "images/s", vert >= 15, orange >= 8, rouge.
        ENTREE : zone, image, contexte. SORTIE : None.
        POURQUOI : verifie la contrainte temps reel en conditions reelles,
        devant le professeur.
        """
        x, y, l, _h = zone
        couleurs = self.configuration.couleurs
        cv2.putText(
            image, "CADENCE", (x + 12, y + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, couleurs["texte_dim"], 1, cv2.LINE_AA,
        )
        couleur = (
            couleurs["EVEILLE"] if contexte.fps >= 15.0
            else couleurs["SOMNOLENT"] if contexte.fps >= 8.0
            else couleurs["ENDORMI"]
        )
        cv2.putText(
            image, f"{contexte.fps:.0f}", (x + 12, y + 54),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, couleur, 2, cv2.LINE_AA,
        )
        cv2.putText(
            image, "images/s", (x + 76, y + 54),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, couleurs["texte_dim"], 1, cv2.LINE_AA,
        )

    # ------------------------------------------------------------------
    def _barre_progression(
        self,
        image: np.ndarray,
        x: int,
        y: int,
        l: int,
        h: int,
        ratio: float,
        couleur: Tuple[int, int, int],
    ) -> None:
        """Dessiner une barre de progression fine (fond + remplissage).

        RÔLE : fond gris fonce puis remplissage colore clampé dans [0, 1].
        ENTREE : image, geometrie, ratio (0->1), couleur BGR. SORTIE : None.
        POURQUOI : sous-element graphique partage par toutes les mesures ;
        une seule implementation a regler pour toutes les barres.
        """
        couleurs = self.configuration.couleurs
        ratio = max(0.0, min(1.0, ratio))
        cv2.rectangle(image, (x, y), (x + l, y + h), couleurs["fond"], -1)
        largeur = int(l * ratio)
        if largeur > 0:
            cv2.rectangle(image, (x, y), (x + largeur, y + h), couleur, -1)
        cv2.rectangle(image, (x, y), (x + l, y + h), couleurs["bord"], 1)
