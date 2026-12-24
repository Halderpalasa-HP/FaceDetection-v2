"""Configuration centrale du système de detection de somnolence au volant.

APPORT : point d'entree unique des reglages (seuils, chemins, couleurs, dimensions).
Aucun nombre magique n'est disperse ailleurs : chaque module recoit la configuration
et lit ses parametres ici. C'est aussi ce qui rend le systeme reproductible en test
(une configuration simulee suffit a injecter des cas limites).

Ce module ne depend d'aucun autre module du projet : il est le plus bas de la chaine
d'importation et ne peut donc pas creer de circularite.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

Couleur = Tuple[int, int, int]

# ---------------------------------------------------------------------------
# Indices MediaPipe Face Landmarker (478 points, convention 0..477)
# Voir documentation officielle : https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
# ---------------------------------------------------------------------------
INDICES_OEIL_DROIT: Tuple[int, ...] = (33, 160, 158, 133, 153, 144)
INDICES_OEIL_GAUCHE: Tuple[int, ...] = (362, 385, 387, 263, 373, 380)

# MAR : trois hauteurs internes des levres / largeur de la bouche
INDICES_MAR_HAUTEURS: Tuple[Tuple[int, int], ...] = ((82, 87), (13, 14), (312, 317))
INDICES_MAR_LARGEUR: Tuple[int, int] = (78, 308)

# Repositionnement de la tete (6 points 3D/2D) : nez, menton, sourcil, yeux, coins de bouche
INDICES_POSE: Tuple[int, ...] = (1, 152, 33, 263, 61, 291)

# Modele 3D generique de la tete (mm), aligne sur INDICES_POSE.
# Voir Annexe B du rapport : "calculer_angles_tete".
MODELE_3D_POSE: Tuple[Tuple[float, float, float], ...] = (
    (0.0, 0.0, 0.0),  # 1  nez (origine)
    (0.0, -120.0, 0.0),  # 152 menton
    (-40.0, 35.0, 0.0),  # 33  sourcil droit
    (40.0, 35.0, 0.0),  # 263 sourcil gauche
    (-60.0, -30.0, 0.0),  # 61  coin bouche droit
    (60.0, -30.0, 0.0),  # 291 coin bouche gauche
)

# URL officielle du modele (lisible : telecharge au premier lancement par l'application)
URL_MODELE: str = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# Chemins par defaut (relatifs au dossier racine du projet)
CHEMIN_MODELE: str = os.path.join("modeles", "face_landmarker.task")
CHEMIN_SONNERIE: str = os.path.join("assets", "sonnerie.wav")
CHEMIN_MESSAGE: str = os.path.join("assets", "message.wav")


@dataclass
class Configuration:
    """Tous les reglages reglables du systeme.

    RÔLE : centraliser chemins, parametres de detection, seuils, durees, couleurs
    et dimensions d'interface. Fournit `valider()` pour verifier les fichiers avant
    d'ouvrir la camera, et `couleur_pour_etat()` pour la palette BGR.

    POURQUOI : une seule source de verite pour les seuils. Modifier le seuil PERCLOS
    ou la duree d'endormissement se fait ici, pas dans la logique de decision. En
    test, on injecte une configuration sur mesure sans toucher au reste du code.
    """

    # --- chemins et peripheriques -------------------------------------
    chemin_modele: str = CHEMIN_MODELE
    chemin_sonnerie: str = CHEMIN_SONNERIE
    chemin_message: str = CHEMIN_MESSAGE
    index_camera: int = 0
    largeur_camera: int = 640
    hauteur_camera: int = 480

    # --- detection / landmarks ---------------------------------------
    confiance_detection: float = 0.5
    confiance_presence: float = 0.5
    confiance_suivi: float = 0.5
    nombre_visages: int = 1

    # --- calibration --------------------------------------------------
    duree_calibration: float = 5.0
    ratio_seuil_ear: float = 0.70
    seuil_ear_min_calibration: float = 0.05

    # --- mesures / seuils de decision ---------------------------------
    seuil_mar: float = 0.35
    t_endormi: float = 1.5
    t_min_fermeture_tete: float = 0.8
    seuil_ecart_tangage: float = 20.0
    t_fermeture_longue: float = 0.5
    fenetre_perclos: float = 60.0
    seuil_perclos: float = 0.15
    t_baillement: float = 1.2
    fenetre_baillements: float = 300.0
    t_visage_perdu: float = 3.0
    alpha_ema: float = 0.4

    # --- alertes ------------------------------------------------------
    pause_apres_sonnerie: float = 1.0
    delai_entre_alertes: float = 10.0
    delai_entre_bips: float = 60.0
    volume_sonnerie: float = 0.8

    # --- interface ----------------------------------------------------
    largeur_canvas: int = 1280
    hauteur_canvas: int = 720
    hauteur_barre: int = 64
    marge: int = 12

    # --- palette (BGR pour OpenCV) ------------------------------------
    couleurs: Dict[str, Couleur] = field(
        default_factory=lambda: {
            "fond": (18, 18, 24),
            "panneau": (28, 30, 38),
            "carte": (34, 37, 46),
            "bord": (70, 74, 86),
            "texte": (214, 218, 226),
            "texte_dim": (150, 155, 165),
            "accent": (232, 186, 74),  # turquoise / cyan (BGR)
            "EVEILLE": (110, 220, 120),
            "SOMNOLENT": (80, 170, 240),
            "ENDORMI": (70, 70, 235),
            "CALIBRATION": (200, 170, 90),
            "VISAGE_PERDU": (140, 140, 150),
            "maillage": (200, 180, 90),
            "oeil": (120, 230, 130),
            "alerte": (70, 70, 235),
        }
    )

    # --- geometrie (reprise du rapport, Annexe B) ---------------------
    indices_oeil_droit: Tuple[int, ...] = INDICES_OEIL_DROIT
    indices_oeil_gauche: Tuple[int, ...] = INDICES_OEIL_GAUCHE
    indices_mar_hauteurs: Tuple[Tuple[int, int], ...] = INDICES_MAR_HAUTEURS
    indices_mar_largeur: Tuple[int, int] = INDICES_MAR_LARGEUR
    indices_pose: Tuple[int, ...] = INDICES_POSE
    modele_3d_pose: Tuple[Tuple[float, float, float], ...] = MODELE_3D_POSE

    # ------------------------------------------------------------------
    def valider(self) -> List[str]:
        """Verifier la coherence des reglages et l'existence des fichiers requis.

        RÔLE : retourner la liste des problemes bloquants (vide si tout est bon).
        ENTREE : self (aucun argument).
        SORTIE : list[str] de messages en francais.
        POURQUOI : detecter AVANT l'ouverture de la camera tout fichier manquant
        (modele, WAVs) et toute incoherence de seuils, pour afficher un message
        clair plutot qu'une exception obscure au milieu de la boucle video.
        """
        problemes: List[str] = []

        if not os.path.isfile(self.chemin_modele):
            problemes.append(
                f"Modele introuvable : '{self.chemin_modele}'. "
                f"Telecharge-le depuis : {URL_MODELE}"
            )
        if not os.path.isfile(self.chemin_sonnerie):
            problemes.append(
                f"Sonnerie absente : '{self.chemin_sonnerie}'. "
                "Lance d'abord 'python generer_sons.py'."
            )
        if not os.path.isfile(self.chemin_message):
            problemes.append(
                f"Message vocal absent : '{self.chemin_message}'. "
                "Lance d'abord 'python generer_sons.py'."
            )

        if self.duree_calibration <= 0:
            problemes.append("duree_calibration doit etre strictement positive.")
        if not 0.0 < self.ratio_seuil_ear <= 1.0:
            problemes.append("ratio_seuil_ear doit etre dans ]0, 1] (ex. 0.70).")
        if not 0.0 < self.alpha_ema <= 1.0:
            problemes.append("alpha_ema doit etre dans ]0, 1] (ex. 0.4).")
        if self.t_endormi < self.t_min_fermeture_tete:
            problemes.append(
                "t_endormi (1.5) doit etre superieur ou egal a "
                "t_min_fermeture_tete (0.8)."
            )
        if self.fenetre_perclos <= 0:
            problemes.append("fenetre_perclos doit etre strictement positive.")
        if self.largeur_canvas <= 0 or self.hauteur_canvas <= 0:
            problemes.append("Dimensions du canvas invalides.")

        return problemes

    def couleur_pour_etat(self, nom: str) -> Couleur:
        """Retourner la couleur BGR associee a un etat ou a un element graphique.

        RÔLE : lire dans la palette `couleurs` la teinte BGR demandee.
        ENTREE : nom (str) — cle de la palette ("EVEILLE", "ENDORMI", "accent"...).
        SORTIE : tuple[int, int, int] BGR. Couleur d'accent si inconnue.
        POURQUOI : une seule table de couleurs partagee par le masque, les cartes
        et la barre d'etat ; changer la palette se fait en un seul endroit, et
        l'interface OpenCV attend du BGR (pas du RGB).
        """
        return self.couleurs.get(nom, self.couleurs["accent"])
