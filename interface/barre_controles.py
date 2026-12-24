"""Barre de controles interactive : interrupteurs, boutons, clic souris.

APPORT : OpenCV ne fournit pas de widgets - la classe implemente les
interrupteurs et boutons "a la main" (dessin + rectangle cliquable memorise).
Centraliser la geometrie evite les coordonnees magiques dispersees : la souris
ne fait que comparer des positions.

Comme pour les cartes, la forme dessiner(zone, ...) du plan est completee par
l'image (OpenCV dessine dans un ndarray) : dessiner(image, zone, camera_active).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from configuration import Configuration

Zone = Tuple[int, int, int, int]


class BarreControles:
    """Dessiner la barre inferieure et traduire un clic en intention metier.

    RÔLE : 3 interrupteurs (MAILLAGE / GUIDES / VALEURS), 2 boutons
    (DEMARRER / ARRETER), mention de confidentialite, et gerer_clic().
    POURQUOI : sans controles, le systeme demarrait toujours avec la camera :
    impossible de montrer proprement le "avant / apres" demarrage, et aucun
    moyen de desactiver le maillage si la cadence chute.
    """

    def __init__(self, configuration: Configuration) -> None:
        """Initialiser les interrupteurs actifs et les rectangles cliquables.

        POURQUOI : maillage/guides/valeurs demeurent ON par defaut (affichage
        complet pour la demonstration) ; les rectangles sont vides tant que le
        premier dessin n'a pas calcule leur geometrie.
        """
        self.configuration = configuration
        self.maillage: bool = True
        self.guides: bool = True
        self.valeurs: bool = True
        self.rectangle_demarrer: Optional[Zone] = None
        self.rectangle_arret: Optional[Zone] = None
        # zones des interrupteurs : nom -> rectangle (pour le test de clic)
        self._zones_interrupteurs: Dict[str, Zone] = {}

    # ------------------------------------------------------------------
    def dessiner(self, image: np.ndarray, zone: Zone, camera_active: bool) -> None:
        """Dessiner les 3 interrupteurs, les 2 boutons et la mention de confidentialite.

        RÔLE : fond de barre, interrupteurs a gauche, boutons a droite, mention
        au centre ; memoriser les rectangles cliquables.
        ENTREE : image (modifiee en place), zone (x, y, l, h) de la barre,
        camera_active (bool, etat de la camera pour le bouton DEMARRER ;
        ARRETER reste actif car il quitte l'application).
        SORTIE : None.
        POURQUOI : les rectangles sont calcules a chaque affichage puis stockes :
        le clic n'a qu'a comparer des coordonnees.
        """
        couleurs = self.configuration.couleurs
        x, y, l, h = zone
        cv2.rectangle(image, (x, y), (x + l, y + h), couleurs["panneau"], -1)
        cv2.rectangle(image, (x, y), (x + l, y + h), couleurs["bord"], 1)

        # Interrupteurs a gauche
        curseur = x + 16
        centre_y = y + h // 2
        for nom, libelle, actif in (
            ("maillage", "MAILLAGE", self.maillage),
            ("guides", "GUIDES", self.guides),
            ("valeurs", "VALEURS", self.valeurs),
        ):
            self._dessiner_interrupteur(image, curseur, centre_y, libelle, actif)
            (lx, ly, lw, lh) = self._zones_interrupteurs[nom]
            # zone etendue : libelle + rail
            self._zones_interrupteurs[nom] = (lx, ly, lw + 4, lh)
            curseur = lx + lw + 24

        # Mention de confidentialite au centre
        mention = "Vidéo traitée localement, jamais enregistrée"
        (mw, mh), _ = cv2.getTextSize(mention, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        mx = x + (l - mw) // 2
        cv2.putText(
            image, mention, (mx, centre_y + 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, couleurs["texte_dim"], 1, cv2.LINE_AA,
        )

        # Boutons a droite : DEMARRER en retrait si la camera tourne deja ;
        # ARRETER est toujours actif (plan : c'est une sortie de l'application)
        hauteur_bouton = h - 24
        largeur_bouton = 120
        bx = x + l - 2 * largeur_bouton - 24
        by = y + 12
        self.rectangle_demarrer = (bx, by, largeur_bouton, hauteur_bouton)
        self._dessiner_bouton(
            image, self.rectangle_demarrer, "DEMARRER",
            actif=not camera_active, couleur=couleurs["EVEILLE"],
        )
        bx2 = bx + largeur_bouton + 12
        self.rectangle_arret = (bx2, by, largeur_bouton, hauteur_bouton)
        self._dessiner_bouton(
            image, self.rectangle_arret, "ARRETER",
            actif=True, couleur=couleurs["ENDORMI"],
        )

    # ------------------------------------------------------------------
    def gerer_clic(self, x: int, y: int) -> Optional[str]:
        """Tester chaque zone ; basculer un interrupteur ou renvoyer une action.

        RÔLE : retourner "demarrer" / "arret" pour les boutons, basculer
        maillage/guides/valeurs pour les interrupteurs, None si hors zones.
        "arret" = demander la fermeture de l'application (plan).
        ENTREE : x, y (coordonnees du clic). SORTIE : str ou None.
        POURQUOI : traduit l'evenement souris en intention metier ; l'application
        n'a jamais a connaitre la geometrie des boutons.
        """
        for nom in ("maillage", "guides", "valeurs"):
            zone = self._zones_interrupteurs.get(nom)
            if zone and self._contient(zone, x, y):
                setattr(self, nom, not getattr(self, nom))
                return None
        if self.rectangle_demarrer and self._contient(self.rectangle_demarrer, x, y):
            return "demarrer"
        if self.rectangle_arret and self._contient(self.rectangle_arret, x, y):
            return "arret"
        return None

    # ------------------------------------------------------------------
    @staticmethod
    def _contient(zone: Zone, x: int, y: int) -> bool:
        """Verifier qu'un point (x, y) est dans un rectangle (x, y, l, h)."""
        zx, zy, zl, zh = zone
        return zx <= x <= zx + zl and zy <= y <= zy + zh

    # ------------------------------------------------------------------
    def _dessiner_interrupteur(
        self, image: np.ndarray, x: int, y: int, libelle: str, actif: bool
    ) -> None:
        """Dessiner un interrupteur (rail + pastille) avec libelle en majuscules.

        RÔLE : texte du libelle, rail arrondi simule, pastille a gauche/droite
        selon l'etat ; memoriser la zone cliquable.
        ENTREE : image, position, libelle, etat booleen. SORTIE : None.
        POURQUOI : OpenCV n'a pas de widgets : l'aspect "clinique" se construit
        a la main, une methode = un style coherent.
        """
        couleurs = self.configuration.couleurs
        (tw, th), _ = cv2.getTextSize(libelle, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.putText(
            image, libelle, (x, y + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42,
            couleurs["texte"] if actif else couleurs["texte_dim"], 1, cv2.LINE_AA,
        )
        rail_x = x + tw + 10
        rail_l, rail_h = 34, 16
        rail_y = y - rail_h // 2 + 2
        couleur_rail = couleurs["accent"] if actif else couleurs["bord"]
        cv2.rectangle(
            image, (rail_x, rail_y), (rail_x + rail_l, rail_y + rail_h),
            couleur_rail, -1,
        )
        cv2.rectangle(
            image, (rail_x, rail_y), (rail_x + rail_l, rail_y + rail_h),
            couleurs["bord"], 1,
        )
        pastille_x = rail_x + rail_l - 14 if actif else rail_x + 2
        cv2.circle(
            image, (pastille_x + 5, rail_y + rail_h // 2), 5,
            couleurs["texte"], -1, cv2.LINE_AA,
        )
        self._zones_interrupteurs[libelle.lower()] = (
            x - 2, y - 14, (rail_x + rail_l) - x + 4, 28,
        )

    # ------------------------------------------------------------------
    def _dessiner_bouton(
        self,
        image: np.ndarray,
        rect: Zone,
        libelle: str,
        actif: bool,
        couleur: Tuple[int, int, int],
    ) -> None:
        """Dessiner un bouton plein si actif, en retrait (grise) sinon.

        RÔLE : fond couleur (ou gris fonce si inactif), contour, libelle centre.
        ENTREE : image, rectangle (x, y, l, h), libelle, etat, couleur BGR.
        SORTIE : None.
        POURQUOI : l'etat visuel de DEMARRER/ARRETER doit refleter l'etat de la
        camera pour eviter les clics inutiles.
        """
        couleurs = self.configuration.couleurs
        x, y, l, h = rect
        fond = couleur if actif else couleurs["bord"]
        cv2.rectangle(image, (x, y), (x + l, y + h), fond, -1)
        cv2.rectangle(image, (x, y), (x + l, y + h), couleurs["texte"], 1)
        (tw, th), _ = cv2.getTextSize(libelle, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(
            image, libelle, (x + (l - tw) // 2, y + (h + th) // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            couleurs["fond"] if actif else couleurs["texte_dim"], 1, cv2.LINE_AA,
        )
