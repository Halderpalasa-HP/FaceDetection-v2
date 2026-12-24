"""Tableau de bord : composition video + masque + cartes + barre de controles.

APPORT : un seul point d'entree pour l'affichage - l'application appelle
dessiner(frame, contexte) et recoit un canvas 1280x720 pret pour cv2.imshow.
Le compositionnement reste au-dessus des cartes et du masque, jamais en dessous.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from configuration import Configuration
from interface.barre_controles import BarreControles
from interface.cartes_donnees import CartesDonnees
from interface.contexte_affichage import ContexteAffichage
from interface.masque_visage import MasqueVisage

Zone = Tuple[int, int, int, int]


class TableauDeBord:
    """Composer le canvas du tableau de bord et router les clics.

    RÔLE : fond, video a gauche (avec masque et badges), cartes a droite,
    barre de controles en bas ; deleguer le clic a BarreControles.
    POURQUOI : un seul endroit connait la geometrie globale ; l'application
    ignore ou se trouvent video, panneau et barre.
    """

    def __init__(self, configuration: Configuration) -> None:
        """Construire masque, cartes et controles avec la meme configuration.

        POURQUOI : injection de dependance unique - meme palette, memes
        dimensions partout ; le canvas n'est alloue qu'a initialiser().
        """
        self.configuration = configuration
        self.masque = MasqueVisage(configuration)
        self.cartes = CartesDonnees(configuration)
        self.controles = BarreControles(configuration)
        self.canvas: Optional[np.ndarray] = None
        # emprise de la video (x, y, l, h) dans le canvas
        self.rectangle_video: Optional[Zone] = None
        # etat camera pilote par l'application (reflete sur les boutons)
        self.camera_active: bool = False
        self._zone_video: Zone = (0, 0, 0, 0)
        self._zone_panneau: Zone = (0, 0, 0, 0)
        self._zone_barre: Zone = (0, 0, 0, 0)

    # ------------------------------------------------------------------
    def initialiser(self) -> None:
        """Allouer le canvas 1280x720 et calculer les emprises (video, panneau, barre).

        RÔLE : fond quasi noir bleuté + trois rectangles de layout deduits de la
        configuration (marge, hauteur_barre, largeur_canvas).
        ENTREE : self. SORTIE : None.
        POURQUOI : les dimensions sont calculees une fois a partir de la
        configuration : pas de coordonnees magiques recopiees.
        """
        cfg = self.configuration
        marge = cfg.marge
        self.canvas = np.full(
            (cfg.hauteur_canvas, cfg.largeur_canvas, 3), cfg.couleurs["fond"], dtype=np.uint8
        )
        self._zone_barre = (
            marge,
            cfg.hauteur_canvas - cfg.hauteur_barre,
            cfg.largeur_canvas - 2 * marge,
            cfg.hauteur_barre - marge,
        )
        hauteur_utile = self._zone_barre[1] - marge
        largeur_panneau = 380
        largeur_video = cfg.largeur_canvas - 3 * marge - largeur_panneau
        self._zone_video = (marge, marge, largeur_video, hauteur_utile)
        self._zone_panneau = (
            marge + largeur_video + marge, marge, largeur_panneau, hauteur_utile,
        )
        self.rectangle_video = self._zone_video

    # ------------------------------------------------------------------
    def dessiner(self, frame: Optional[np.ndarray], contexte: ContexteAffichage) -> np.ndarray:
        """Assembler le canvas : video (masquee), cartes, barre, badges.

        RÔLE : effacer le fond, coller la video redimensionnee, appliquer le
        masque, les cartes, la barre, le badge et les messages d'etat.
        ENTREE : frame (BGR, ou None si camera fermee), contexte.
        SORTIE : ndarray BGR pret pour cv2.imshow.
        POURQUOI : methode appelee une fois par image ; retourne l'image a
        afficher sans effet de bord sur la video d'origine.
        """
        if self.canvas is None:
            self.initialiser()
        assert self.canvas is not None
        cfg = self.configuration
        canvas = self.canvas.copy()
        canvas[:] = cfg.couleurs["fond"]

        if frame is not None:
            image = frame.copy()
            if contexte.points_px:
                self.masque.dessiner(
                    image,
                    contexte.points_px,
                    contexte.couleur_etat,
                    self.controles.maillage,
                    self.controles.guides,
                )
            self._coller_video(canvas, image)
            self._dessiner_badge_visage(canvas, contexte.verrouillage_visage)
            self._dessiner_retour_video(canvas, contexte)
        else:
            self._dessiner_video_arretee(canvas)

        self.cartes.dessiner(canvas, self._zone_panneau, contexte)
        self.controles.dessiner(canvas, self._zone_barre, self.camera_active)
        return canvas

    # ------------------------------------------------------------------
    def gerer_clic(self, x: int, y: int) -> Optional[str]:
        """Rediriger le clic vers la barre de controles (seule zone interactive).

        RÔLE : delegate a BarreControles.gerer_clic ; None partout ailleurs.
        ENTREE : x, y (coordonnees du clic). SORTIE : "demarrer" / "arret" / None.
        POURQUOI : le compositionnement connait la geometrie de la barre ; c'est
        le bon endroit pour router l'evenement souris.
        """
        return self.controles.gerer_clic(x, y)

    # ------------------------------------------------------------------
    def _coller_video(self, canvas: np.ndarray, frame: np.ndarray) -> None:
        """Redimensionner en conservant le rapport d'aspect et centrer dans la zone.

        RÔLE : echelle = min(zl/fl, zh/fh), puis collage au centre (bandes
        noires eventuelles).
        ENTREE : canvas, frame. SORTIE : None (canvas modifie).
        POURQUOI : le rapport 4:3 de la camera ne correspond pas a la zone :
        deformer le visage falsifierait la lecture du masque.
        """
        x, y, l, h = self._zone_video
        fh, fw = frame.shape[:2]
        if fw <= 0 or fh <= 0:
            return
        echelle = min(l / fw, h / fh)
        nw, nh = max(1, int(fw * echelle)), max(1, int(fh * echelle))
        interpolation = cv2.INTER_AREA if echelle < 1.0 else cv2.INTER_LINEAR
        redimensionnee = cv2.resize(frame, (nw, nh), interpolation=interpolation)
        ox = x + (l - nw) // 2
        oy = y + (h - nh) // 2
        canvas[oy:oy + nh, ox:ox + nw] = redimensionnee
        cv2.rectangle(canvas, (x, y), (x + l, y + h), self.configuration.couleurs["bord"], 1)

    # ------------------------------------------------------------------
    def _dessiner_badge_visage(self, canvas: np.ndarray, verrouille: bool) -> None:
        """Badge "VISAGE VERROUILLE" (point vert) ou "RECHERCHE..." (gris).

        RÔLE : pastille + libelle ascii en haut a gauche de la zone video.
        ENTREE : canvas (modifie en place), verrouille (bool - visage vu a
        cette image). SORTIE : None.
        POURQUOI : reponse immediate a la question "est-ce que le systeme me
        voit ?" - indispensable quand on teste les limites (lunettes, contre-jour).
        """
        couleurs = self.configuration.couleurs
        x, y, _l, _h = self._zone_video
        libelle = "VISAGE VERROUILLE" if verrouille else "RECHERCHE..."
        couleur = couleurs["EVEILLE"] if verrouille else couleurs["VISAGE_PERDU"]
        (tw, th), _ = cv2.getTextSize(libelle, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        bx, by = x + 10, y + 10
        cv2.rectangle(
            canvas, (bx, by), (bx + tw + 34, by + th + 14), couleurs["panneau"], -1
        )
        cv2.rectangle(
            canvas, (bx, by), (bx + tw + 34, by + th + 14), couleurs["bord"], 1
        )
        cv2.circle(canvas, (bx + 14, by + (th + 14) // 2), 5, couleur, -1, cv2.LINE_AA)
        cv2.putText(
            canvas, libelle, (bx + 26, by + th + 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, couleur, 1, cv2.LINE_AA,
        )

    # ------------------------------------------------------------------
    def _dessiner_retour_video(
        self, canvas: np.ndarray, contexte: ContexteAffichage
    ) -> None:
        """Afficher message informatif et progression de calibration sous la video.

        RÔLE : bandeau de texte en bas de la zone video + barre de progression
        pendant les 5 s de calibration.
        ENTREE : canvas (modifie en place), contexte (message_info,
        progression_calibration, etat). SORTIE : None.
        POURQUOI : guide l'utilisateur (calibration en cours, visage perdu)
        sans occuper le panneau des mesures.
        """
        couleurs = self.configuration.couleurs
        x, y, l, h = self._zone_video
        if contexte.message_info:
            (tw, _th), _ = cv2.getTextSize(
                contexte.message_info, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
            )
            bx = x + (l - tw) // 2 - 12
            by = y + h - 46
            cv2.rectangle(
                canvas, (bx, by), (bx + tw + 24, by + 28), couleurs["panneau"], -1
            )
            cv2.putText(
                canvas, contexte.message_info, (x + (l - tw) // 2, by + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, couleurs["texte"], 1, cv2.LINE_AA,
            )
        if contexte.etat.name == "CALIBRATION":
            # Barre de progression des 5 s, en bas de la zone video
            bl = l - 40
            bx, by = x + 20, y + h - 16
            cv2.rectangle(canvas, (bx, by), (bx + bl, by + 6), couleurs["fond"], -1)
            ratio = max(0.0, min(1.0, contexte.progression_calibration))
            rempli = int(bl * ratio)
            if rempli > 0:
                cv2.rectangle(
                    canvas, (bx, by), (bx + rempli, by + 6),
                    couleurs["CALIBRATION"], -1,
                )
            cv2.rectangle(canvas, (bx, by), (bx + bl, by + 6), couleurs["bord"], 1)

    # ------------------------------------------------------------------
    def _dessiner_video_arretee(self, canvas: np.ndarray) -> None:
        """Afficher un placeholder dans la zone video quand la camera est fermee.

        RÔLE : fond du panneau video + texte "Cliquez sur DEMARRER".
        ENTREE : canvas (modifie en place). SORTIE : None.
        POURQUOI : montre proprement le "avant demarrage" sans image noire
        muette : l'utilisateur sait quoi faire.
        """
        couleurs = self.configuration.couleurs
        x, y, l, h = self._zone_video
        cv2.rectangle(canvas, (x, y), (x + l, y + h), couleurs["panneau"], -1)
        cv2.rectangle(canvas, (x, y), (x + l, y + h), couleurs["bord"], 1)
        message = "Camera fermee - cliquez sur DEMARRER"
        (tw, th), _ = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.putText(
            canvas, message,
            (x + (l - tw) // 2, y + (h + th) // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, couleurs["texte_dim"], 2, cv2.LINE_AA,
        )
