"""Detection du visage et de ses 478 points via MediaPipe (API Tasks).

APPORT : Face Landmarker de MediaPipe = BlazeFace (localisation) + FaceMesh-V2
(regression des 478 points 3D). Ce module est la seule "boite noire" du projet :
tout le reste travaille sur des Point3D, jamais sur l'API MediaPipe.

MediaPipe 1.1.x : l'API Tasks est dans `mediapipe.tasks.python.vision`. Les
connexions du maillage sont fournies par FaceLandmarksConnections (liste
d'objets Connection(start, end)), et le resultat expose face_landmarks, une
liste de listes de NormalizedLandmark (x, y en [0,1], z profondeur).
"""

from __future__ import annotations

import os
from typing import List, NamedTuple, Optional

# Journalisations internes TensorFlow/MediaPipe (oneDNN, XNNPACK, W0000, abseil)
# : silencieuses, elles sont inoffensives mais polluent la console. Ces variables
# doivent etre posees AVANT l'import de mediapipe (chargement des bibliotheques).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "2")

import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision

from configuration import Configuration, URL_MODELE


class Point3D(NamedTuple):
    """Un point de repere du visage.

    RÔLE : remplacer les objets opaques NormalizedLandmark de MediaPipe par un
    type clair, immuable et leger.
    POURQUOI : a l'oral, "un point, c'est trois flottants" ; et le NamedTuple se
    convertit directement en tuple pour NumPy et OpenCV.
    """

    x: float
    y: float
    z: float


class DetecteurVisage:
    """Charge une fois le modele .task et produit les 478 points a chaque image.

    RÔLE : encapsuler l'inférence MediaPipe (mode VIDEO, 1 visage).
    POURQUOI : isoler le seul composant dependent d'un modele externe. Si MediaPipe
    change d'API, une seule classe est a adapter ; le reste du code est inchange.
    """

    def __init__(self, configuration: Configuration) -> None:
        """Initialiser le detecteur avec la configuration (chemin, confiances).

        ENTREE : configuration (Configuration).
        SORTIE : instance prête, mais le modele n'est charge qu'à initialiser().
        POURQUOI : la construction ne doit jamais echouer ; le chargement du
        modele (qui peut manquer) est explicite et testable via initialiser().
        """
        self.configuration = configuration
        self.detecteur: Optional[vision.FaceLandmarker] = None
        self.initialise: bool = False

    def initialiser(self) -> None:
        """Charger face_landmarker.task en mode VIDEO (une seule fois).

        RÔLE : construire vision.FaceLandmarker avec num_faces=1 et les confiances.
        ENTREE : self.
        SORTIE : None ; leve RuntimeError avec un message clair si le modele manque.
        POURQUOI : le chargement doit se faire avant la boucle video (cout lourd) et
        echouer tot, avec un message en francais, plutot qu'au milieu d'une image.
        """
        if self.initialise:
            return
        if not os.path.isfile(self.configuration.chemin_modele):
            raise RuntimeError(
                "Modele introuvable : '{}'. Telecharge-le depuis {}".format(
                    self.configuration.chemin_modele, URL_MODELE
                )
            )
        base = mp.tasks.BaseOptions(
            model_asset_path=self.configuration.chemin_modele,
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        )
        options = vision.FaceLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=self.configuration.nombre_visages,
            min_face_detection_confidence=self.configuration.confiance_detection,
            min_face_presence_confidence=self.configuration.confiance_presence,
            min_tracking_confidence=self.configuration.confiance_suivi,
        )
        self.detecteur = vision.FaceLandmarker.create_from_options(options)
        self.initialise = True

    def detecter(self, image_rgb: np.ndarray, horodatage_ms: int) -> Optional[List[Point3D]]:
        """Detecter le visage et retourner ses 478 points (ou None si absent).

        RÔLE : emballer l'image dans mp.Image, appeler detect_for_video, convertir.
        ENTREE : image_rgb (np.ndarray HxWx3, canaux RGB), horodatage_ms (int, croissant).
        SORTIE : liste de 478 Point3D si un visage est vu, sinon None.
        POURQUOI : seule porte d'entree de l'inférence. Retourner None (et non une
        liste vide) rend "pas de visage" explicite dans la boucle principale.
        L'horodatage doit etre strictement croissant (contrainte du mode VIDEO).
        """
        if not self.initialise or self.detecteur is None:
            self.initialiser()
        image_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        resultat = self.detecteur.detect_for_video(image_mp, int(horodatage_ms))
        if not resultat.face_landmarks:
            return None
        points = resultat.face_landmarks[0]
        return [Point3D(float(p.x), float(p.y), float(p.z)) for p in points]

    def fermer(self) -> None:
        """Libérer le graphe TFLite et les delegues XNNPACK.

        RÔLE : appeler detecteur.close() et marquer le detecteur comme non initialise.
        ENTREE : self. SORTIE : None.
        POURQUOI : sans cette liberation, la memoire du modele reste allouee et un
        redemarrage immediate peut echouer ; indispensable a un arret propre.
        """
        if self.detecteur is not None:
            self.detecteur.close()
            self.detecteur = None
        self.initialise = False
