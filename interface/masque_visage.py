"""Masque de visage clinique : maillage translucide, elements colores, guides.

APPORT : superposer sur la video ce que le modele a reellement detecte. C'est la
preuve visible du suivi a l'oral et l'outil de debogage numero un : on voit
immediatement si le maillage decroche. Aucune analyse du nombre d'or - le masque
est uniquement un affichage de suivi.

Connexions du maillage : import avec repli (choix 8 du plan).
  1. mediapipe.python.solutions.face_mesh_connections (mediapipe 0.10.x)
  2. mediapipe.tasks.python.vision.drawing_styles._FaceLandmarksConnections
     (mediapipe 1.1.x, API Tasks - cas installe ici)
  3. table minimale embarquee (ovale + yeux) si les deux echouent
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import cv2
import numpy as np

from configuration import Configuration
from detection import Point3D

Paire = Tuple[int, int]

# --- Repli 1 : API ancienne (mediapipe 0.10.x) -------------------------------
try:
    from mediapipe.python.solutions.face_mesh_connections import (  # type: ignore
        FACEMESH_FACE_OVAL as _OVALE,
        FACEMESH_LEFT_EYEBROW as _SOURCIL_GAUCHE,
        FACEMESH_LEFT_EYE as _OEIL_GAUCHE,
        FACEMESH_LEFT_IRIS as _IRIS_GAUCHE,
        FACEMESH_LIPS as _LEVRES,
        FACEMESH_NOSE as _NEZ,
        FACEMESH_RIGHT_EYEBROW as _SOURCIL_DROIT,
        FACEMESH_RIGHT_EYE as _OEIL_DROIT,
        FACEMESH_RIGHT_IRIS as _IRIS_DROIT,
        FACEMESH_TESSELATION as _TESSELATION,
    )

    def _vers_paires(connexions) -> List[Paire]:
        """Convertir des Connection(start, end) en liste de couples d'indices."""
        return [(c.start, c.end) for c in connexions]

except ImportError:
    # --- Repli 2 : API Tasks (mediapipe 1.1.x, installe dans ce projet) ------
    try:
        from mediapipe.tasks.python.vision.drawing_styles import (  # type: ignore
            _FaceLandmarksConnections as _C,
        )

        _OVALE = _C.FACE_LANDMARKS_FACE_OVAL
        _SOURCIL_GAUCHE = _C.FACE_LANDMARKS_LEFT_EYEBROW
        _OEIL_GAUCHE = _C.FACE_LANDMARKS_LEFT_EYE
        _IRIS_GAUCHE = _C.FACE_LANDMARKS_LEFT_IRIS
        _LEVRES = _C.FACE_LANDMARKS_LIPS
        _NEZ = _C.FACE_LANDMARKS_NOSE
        _SOURCIL_DROIT = _C.FACE_LANDMARKS_RIGHT_EYEBROW
        _OEIL_DROIT = _C.FACE_LANDMARKS_RIGHT_EYE
        _IRIS_DROIT = _C.FACE_LANDMARKS_RIGHT_IRIS
        _TESSELATION = _C.FACE_LANDMARKS_TESSELATION

        def _vers_paires(connexions) -> List[Paire]:
            """Convertir des Connection(start, end) en liste de couples d'indices."""
            return [(c.start, c.end) for c in connexions]

    except ImportError:
        # --- Repli 3 : table minimale (ovale + yeux), aucun module externe ----
        _OVALE = [
            (10, 338), (338, 297), (297, 332), (332, 284), (284, 251),
            (251, 389), (389, 356), (356, 454), (454, 323), (323, 361),
            (361, 288), (288, 397), (397, 365), (365, 379), (379, 378),
            (378, 400), (400, 377), (377, 152), (152, 148), (148, 176),
            (176, 149), (149, 150), (150, 136), (136, 172), (172, 58),
            (58, 132), (132, 93), (93, 234), (234, 127), (127, 162),
            (162, 21), (21, 54), (54, 103), (103, 67), (67, 109), (109, 10),
        ]
        _OEIL_DROIT = [
            (33, 7), (7, 163), (163, 144), (144, 145), (145, 153),
            (153, 154), (154, 155), (155, 133), (133, 173), (173, 157),
            (157, 158), (158, 159), (159, 160), (160, 161), (161, 246), (246, 33),
        ]
        _OEIL_GAUCHE = [
            (263, 249), (249, 390), (390, 373), (373, 374), (374, 380),
            (380, 381), (381, 382), (382, 362), (362, 398), (398, 384),
            (384, 385), (385, 386), (386, 387), (387, 388), (388, 466), (466, 263),
        ]
        _SOURCIL_DROIT = [(336, 296), (296, 334), (334, 293), (293, 300)]
        _SOURCIL_GAUCHE = [(70, 63), (63, 105), (105, 66), (66, 107)]
        _LEVRES = [
            (61, 146), (146, 91), (91, 181), (181, 84), (84, 17), (17, 314),
            (314, 405), (405, 321), (321, 375), (375, 291), (291, 409),
            (409, 270), (270, 269), (269, 267), (267, 0), (0, 37), (37, 39),
            (39, 40), (40, 185), (185, 61), (78, 95), (95, 88), (88, 178),
            (178, 87), (87, 14), (14, 317), (317, 402), (402, 318), (318, 324),
            (324, 308), (308, 415), (415, 310), (310, 311), (311, 312),
            (312, 13), (13, 82), (82, 81), (81, 80), (80, 191), (191, 78),
        ]
        _NEZ = [(1, 2), (2, 98), (98, 327), (203, 206), (206, 207),
                (207, 187), (187, 47), (122, 188), (188, 174)]
        _IRIS_DROIT = [(474, 475), (475, 476), (476, 477), (477, 474),
                       (473, 474), (473, 475), (473, 477)]
        _IRIS_GAUCHE = [(469, 470), (470, 471), (471, 472), (472, 469),
                        (468, 469), (468, 470), (468, 472)]
        _TESSELATION: List[Paire] = []

        def _vers_paires(connexions) -> List[Paire]:
            """Accepter aussi des couples deja construits (table minimale)."""
            paires: List[Paire] = []
            for c in connexions:
                if hasattr(c, "start"):
                    paires.append((c.start, c.end))
                else:
                    paires.append((c[0], c[1]))
            return paires


# Couleurs d'elements (BGR) : distinctes par element, hors palette metier
COULEUR_OVALE: Tuple[int, int, int] = (232, 186, 74)
COULEUR_SOURCILS: Tuple[int, int, int] = (180, 140, 255)
COULEUR_IRIS: Tuple[int, int, int] = (230, 200, 80)
COULEUR_LEVRES: Tuple[int, int, int] = (140, 100, 220)
COULEUR_NEZ: Tuple[int, int, int] = (210, 190, 120)


class MasqueVisage:
    """Superposer maillage, elements colores, reperes d'angle et guides.

    RÔLE : annoter l'image video avec ce que le modele voit (478 points).
    POURQUOI : le masque est la demonstration centrale a l'oral et l'outil de
    debogage n°1 (on voit immediatement si le suivi decroche). Il ne fait que
    dessiner : aucune mesure, aucune decision.
    """

    def __init__(self, configuration: Configuration) -> None:
        """Construire les tables de liaisons a partir des connexions importees.

        ENTREE : configuration (utilisee pour la palette de couleurs).
        SORTIE : instance avec les 7 tables de liaisons pretes.
        POURQUOI : les tables sont figees une seule fois ; dessiner() ne fait
        que les parcourir, sans reinterpretation par image.
        """
        self.configuration = configuration
        self.liaisons_maillage: List[Paire] = _vers_paires(_TESSELATION)
        self.liaisons_ovale: List[Paire] = _vers_paires(_OVALE)
        self.liaisons_sourcils: List[Paire] = (
            _vers_paires(_SOURCIL_DROIT) + _vers_paires(_SOURCIL_GAUCHE)
        )
        self.liaisons_yeux: List[Paire] = (
            _vers_paires(_OEIL_DROIT) + _vers_paires(_OEIL_GAUCHE)
        )
        self.liaisons_iris: List[Paire] = (
            _vers_paires(_IRIS_DROIT) + _vers_paires(_IRIS_GAUCHE)
        )
        self.liaisons_levres: List[Paire] = _vers_paires(_LEVRES)
        self.liaisons_nez: List[Paire] = _vers_paires(_NEZ)

    # ------------------------------------------------------------------
    def dessiner(
        self,
        frame: np.ndarray,
        points_px: Sequence[Point3D],
        couleur_etat: Tuple[int, int, int],
        maillage: bool,
        guides: bool,
    ) -> None:
        """Orchestrer tous les calques sur l'image (maillage sous les contours).

        RÔLE : maillage translucide, puis elements nets, yeux colores par l'etat,
        reperes d'angle, puis guides en croix.
        ENTREE : frame (modifiee en place), points_px (478 points en pixels),
        couleur_etat (BGR), maillage/guides (interrupteurs de la barre).
        SORTIE : None (image modifiee).
        POURQUOI : une seule porte d'entree pour l'annotation ; l'ordre des
        calques est maitrise : le maillage translucide reste sous les contours
        nets pour ne jamais masquer le visage.
        """
        if len(points_px) < 478:
            return
        if maillage:
            self._tracer_maillage_translucide(frame, points_px)
        epaisseur = max(1, round(min(frame.shape[:2]) / 320))
        self._tracer_liaisons(
            frame, self.liaisons_ovale, points_px, COULEUR_OVALE, epaisseur
        )
        self._tracer_liaisons(
            frame, self.liaisons_sourcils, points_px, COULEUR_SOURCILS, epaisseur
        )
        self._tracer_liaisons(
            frame, self.liaisons_yeux, points_px, couleur_etat, epaisseur + 1
        )
        self._tracer_liaisons(
            frame, self.liaisons_iris, points_px, COULEUR_IRIS, epaisseur
        )
        self._tracer_liaisons(
            frame, self.liaisons_levres, points_px, COULEUR_LEVRES, epaisseur
        )
        self._tracer_liaisons(
            frame, self.liaisons_nez, points_px, COULEUR_NEZ, epaisseur
        )
        self._tracer_reperes_angle(frame, points_px)
        if guides:
            self._tracer_guides_centres(frame)

    # ------------------------------------------------------------------
    def _tracer_liaisons(
        self,
        image: np.ndarray,
        liaisons: Sequence[Paire],
        points_px: Sequence[Point3D],
        couleur: Tuple[int, int, int],
        epaisseur: int,
    ) -> None:
        """Tracer des segments pour chaque paire d'indices (sous-element partage).

        RÔLE : iterer sur (a, b) et appeler cv2.line avec antialiasing.
        ENTREE : image, liste de couples d'indices, points, couleur, epaisseur.
        SORTIE : None (image modifiee).
        POURQUOI : evite de dupliquer la boucle de trace pour les 7 tables de
        liaisons (maillage, ovale, yeux, sourcils, levres, nez, iris).
        """
        hauteur, largeur = image.shape[:2]
        for a, b in liaisons:
            if a >= len(points_px) or b >= len(points_px):
                continue
            pa, pb = points_px[a], points_px[b]
            pt_a = (int(round(pa.x)), int(round(pa.y)))
            pt_b = (int(round(pb.x)), int(round(pb.y)))
            if not (
                0 <= pt_a[0] < largeur and 0 <= pt_a[1] < hauteur
            ) and not (0 <= pt_b[0] < largeur and 0 <= pt_b[1] < hauteur):
                continue
            cv2.line(image, pt_a, pt_b, couleur, epaisseur, cv2.LINE_AA)

    # ------------------------------------------------------------------
    def _tracer_maillage_translucide(
        self, frame: np.ndarray, points_px: Sequence[Point3D]
    ) -> None:
        """Tracer le maillage sur une copie puis fusion alpha sur le frame.

        RÔLE : FACEMESH_TESSELATION sur calque dedie, cv2.addWeighted(0.35/0.65).
        ENTREE : frame (modifiee en place), points_px. SORTIE : None.
        POURQUOI : la transparence montre le maillage sans masquer le visage :
        on voit le suivi et le visage en meme temps (fusion alpha du plan).
        """
        if not self.liaisons_maillage:
            return
        calque = frame.copy()
        self._tracer_liaisons(
            calque,
            self.liaisons_maillage,
            points_px,
            self.configuration.couleur_pour_etat("maillage"),
            1,
        )
        cv2.addWeighted(calque, 0.35, frame, 0.65, 0.0, dst=frame)

    # ------------------------------------------------------------------
    def _tracer_guides_centres(self, frame: np.ndarray) -> None:
        """Dessiner croix horizontale/verticale et cercle centrees sur l'image.

        RÔLE : deux droites mediatrices + un cercle au centre du frame.
        ENTREE : frame (modifiee en place). SORTIE : None.
        POURQUOI : guides d'alignment : aident l'utilisateur a se positionner et
        donnent l'allure "moniteur de geometrie" de la capture de reference.
        """
        hauteur, largeur = frame.shape[:2]
        cx, cy = largeur // 2, hauteur // 2
        couleur = self.configuration.couleur_pour_etat("texte_dim")
        cv2.line(frame, (cx, 0), (cx, hauteur), couleur, 1, cv2.LINE_AA)
        cv2.line(frame, (0, cy), (largeur, cy), couleur, 1, cv2.LINE_AA)
        rayon = max(24, min(largeur, hauteur) // 12)
        cv2.circle(frame, (cx, cy), rayon, couleur, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    def _tracer_reperes_angle(
        self, frame: np.ndarray, points_px: Sequence[Point3D]
    ) -> None:
        """Dessiner 4 equerres d'angle autour de l'emprise du visage.

        RÔLE : min/max des points + marge, puis 4 coins en L.
        ENTREE : frame, points_px. SORTIE : None.
        POURQUOI : repere visuel du verrouillage du visage, repris de
        l'interface clinique de reference (badge "VISAGE VERROUILLE").
        """
        xs = [p.x for p in points_px]
        ys = [p.y for p in points_px]
        x_min, x_max = int(min(xs)), int(max(xs))
        y_min, y_max = int(min(ys)), int(max(ys))
        marge = max(8, (x_max - x_min) // 8)
        x_min, y_min = x_min - marge, y_min - marge
        x_max, y_max = x_max + marge, y_max + marge
        longueur = max(14, (x_max - x_min) // 6)
        couleur = self.configuration.couleur_pour_etat("accent")
        epaisseur = max(2, round(min(frame.shape[:2]) / 320))
        coins = [
            ((x_min, y_min), (1, 1)),
            ((x_max, y_min), (-1, 1)),
            ((x_min, y_max), (1, -1)),
            ((x_max, y_max), (-1, -1)),
        ]
        for (x, y), (sx, sy) in coins:
            cv2.line(frame, (x, y), (x + sx * longueur, y), couleur, epaisseur, cv2.LINE_AA)
            cv2.line(frame, (x, y), (x, y + sy * longueur), couleur, epaisseur, cv2.LINE_AA)
