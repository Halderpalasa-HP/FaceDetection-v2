"""Calculs geometriques du visage : EAR, MAR et pose de la tete (PnP).

APPORT : transformation des 478 points normalises en cinq mesures exploitables.
EAR et MAR sont des rapports hauteur/largeur : invariants a la distance caméra.
La pose (tangage/lacet/roulis) vient de cv2.solvePnP + cv2.Rodrigues.

Formules (rapport, Annexe B) :
  EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)   ouvert ~0.27, ferme ~0.08
  MAR = (h1 + h2 + h3) / (3 * largeur)              ferme ~0.06, baille ~0.58
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from configuration import Configuration
from detection import Point3D


@dataclass
class Mesures:
    """Les cinq mesures geometriques d'une image.

    RÔLE : transporteur entre le calculateur (bloc 5) et l'analyseur/le decideur.
    POURQUOI : contrat nomme et type plutot qu'un tuple positionnel incomprehensible.
    """

    ear: float
    mar: float
    tangage: float  # pitch, degres
    lacet: float  # yaw, degres
    roulis: float  # roll, degres


class CalculateurMesures:
    """Convertit les points normalises en EAR, MAR et angles de la tete.

    RÔLE : toute la geometrie du projet au meme endroit.
    POURQUOI : formules verifiables et testables sans camera (les tests injectent
    des points connus et comparent aux valeurs du rapport).
    """

    def __init__(self, configuration: Configuration) -> None:
        """Stocker la configuration (largeur/hauteur utiles pour PnP)."""
        self.configuration = configuration
        self._derniers_angles: Optional[Tuple[float, float, float]] = None

    # ------------------------------------------------------------------
    @staticmethod
    def distance_euclidienne(a: Point3D, b: Point3D) -> float:
        """Distance entre deux points (pixels).

        RÔLE : sqrt((ax-bx)^2 + (ay-by)^2) via math.hypot.
        ENTREE : deux Point3D. SORTIE : float >= 0.
        POURQUOI : brique de base de l'EAR et du MAR ; centralisee pour etre
        testee une seule fois et relue a l'oral.
        """
        return math.hypot(a.x - b.x, a.y - b.y)

    # ------------------------------------------------------------------
    def calculer_ear(
        self, points_px: Sequence[Point3D], indices_oeil: Sequence[int]
    ) -> float:
        """Eye Aspect Ratio d'un oeil a partir de ses six points (pixels).

        RÔLE : EAR = (d(p2,p6) + d(p3,p5)) / (2 * d(p1,p4)).
        ENTREE : points_px (6 Point3D dans l'image), indices_oeil (6 indices).
        SORTIE : float (0.27 ouvert, 0.08 ferme).
        POURQUOI : rapport hauteur/largeur donc invariant a la distance caméra ;
        c'est l'indicateur principal de fermeture des yeux.
        """
        p1, p2, p3, p4, p5, p6 = (points_px[i] for i in indices_oeil)
        h1 = self.distance_euclidienne(p2, p6)
        h2 = self.distance_euclidienne(p3, p5)
        largeur = self.distance_euclidienne(p1, p4)
        if largeur <= 1e-6:
            return 0.0
        return (h1 + h2) / (2.0 * largeur)

    # ------------------------------------------------------------------
    def calculer_mar(self, points_px: Sequence[Point3D]) -> float:
        """Mouth Aspect Ratio (baillement).

        RÔLE : MAR = (h1 + h2 + h3) / (3 * largeur), hauteurs internes des levres.
        ENTREE : points_px (478 Point3D). SORTIE : float (0.06 ferme, 0.58 baille).
        POURQUOI : detecte les baillements que l'EAR seul ne voit pas ; meme
        philosophie de rapport (invariant a la distance).
        """
        h = self.configuration.indices_mar_hauteurs
        # Hauteurs internes des levres : distance verticale entre les deux points
        # de chaque paire (levre superieure, levre inferieure).
        hm1 = abs(points_px[h[0][0]].y - points_px[h[0][1]].y)
        hm2 = abs(points_px[h[1][0]].y - points_px[h[1][1]].y)
        hm3 = abs(points_px[h[2][0]].y - points_px[h[2][1]].y)
        largeur = self.distance_euclidienne(
            points_px[self.configuration.indices_mar_largeur[0]],
            points_px[self.configuration.indices_mar_largeur[1]],
        )
        if largeur <= 1e-6:
            return 0.0
        return (hm1 + hm2 + hm3) / (3.0 * largeur)

    # ------------------------------------------------------------------
    @staticmethod
    def wrap180(angle: float) -> float:
        """Ramener un angle dans [-180, 180[.

        RÔLE : ((a + 180) mod 360) - 180.
        ENTREE : angle en degres. SORTIE : degres dans [-180, 180[.
        POURQUOI : le tangage PnP saute entre ~0 et ~180 selon la convention du
        modele ; sans ce re-echelonnement, l'ecart de tangage serait absurde.
        """
        return ((angle + 180.0) % 360.0) - 180.0

    # ------------------------------------------------------------------
    def calculer_angles_tete(
        self, points_px: Sequence[Point3D], largeur: int, hauteur: int
    ) -> Optional[Tuple[float, float, float]]:
        """Pose de la tete par Perspective-n-Point (6 points).

        RÔLE : cv2.solvePnP(points 3D modele <-> 2D image) puis cv2.Rodrigues
        pour passer du vecteur de rotation aux angles d'Euler (tangage, lacet, roulis).
        ENTREE : points_px, largeur et hauteur de l'image (pour la matrice camera K).
        SORTIE : (tangage, lacet, roulis) en degres, ou None si PnP echoue.
        POURQUOI : detecte la tete qui tombe (signe majeur d'endormissement). Le
        None est un garde-fou : une detection ratee ne doit pas faire sauter une
        alerte en cours, on conserve alors le dernier tangage valide.
        """
        indices = self.configuration.indices_pose
        # MODELE_3D_POSE est aligne POSITIONNELLEMENT sur INDICES_POSE
        # (6 entrees, pas 478) : on parcourt par rang, pas par indice de point.
        obj = np.array(
            [self.configuration.modele_3d_pose[k] for k in range(len(indices))],
            dtype=np.float64,
        )
        img = np.array(
            [(points_px[i].x * largeur, points_px[i].y * hauteur) for i in indices],
            dtype=np.float64,
        )
        f = float(max(largeur, hauteur))
        k = np.array(
            [[f, 0.0, largeur / 2.0], [0.0, f, hauteur / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        ok, rvec, _tvec = cv2.solvePnP(
            obj, img, k, np.zeros((4, 1), dtype=np.float64),
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return None
        rmat, _jac = cv2.Rodrigues(rvec)
        # Decomposition de la matrice de rotation en angles d'Euler (ZYX)
        sy = math.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
        if sy > 1e-6:
            tangage = math.atan2(rmat[2, 1], rmat[2, 2])
            lacet = math.atan2(-rmat[2, 0], sy)
            roulis = math.atan2(rmat[1, 0], rmat[0, 0])
        else:
            # Gimbal lock : tangage = +-90 degres
            tangage = math.atan2(-rmat[1, 2], rmat[1, 1])
            lacet = math.atan2(-rmat[2, 0], sy)
            roulis = 0.0
        return (
            self.wrap180(math.degrees(tangage)),
            self.wrap180(math.degrees(lacet)),
            self.wrap180(math.degrees(roulis)),
        )

    # ------------------------------------------------------------------
    def mesurer(
        self, points_norm: Sequence[Point3D], largeur: int, hauteur: int
    ) -> Mesures:
        """Assembler les cinq mesures d'une image (façade unique).

        RÔLE : convertir les points normalises en pixels, moyenner les deux yeux,
        calculer MAR et la pose.
        ENTREE : points_norm (478 Point3D), largeur et hauteur de l'image.
        SORTIE : dataclass Mesures.
        POURQUOI : la boucle principale appelle une seule methode et recoit une
        dataclass complete ; pas de reassemblage de cinq valeurs a chaque image.
        """
        points_px = [Point3D(p.x * largeur, p.y * hauteur, p.z) for p in points_norm]
        ear_droit = self.calculer_ear(points_px, self.configuration.indices_oeil_droit)
        ear_gauche = self.calculer_ear(points_px, self.configuration.indices_oeil_gauche)
        ear = (ear_droit + ear_gauche) / 2.0
        mar = self.calculer_mar(points_px)
        angles = self.calculer_angles_tete(points_px, largeur, hauteur)
        if angles is None:
            # Conserve la derniere pose connue : pas de saut parasite
            angles = self._derniers_angles or (0.0, 0.0, 0.0)
        self._derniers_angles = angles
        return Mesures(ear=ear, mar=mar, tangage=angles[0], lacet=angles[1], roulis=angles[2])
