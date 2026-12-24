"""Acquisition video via la webcam (cv2.VideoCapture).

APPORT : isoler le materiel. La boucle principale appelle lire_image() et recoit
un couple (succes, image). Si la camera est introuvable, le message vient d'ici,
en francais. Ce module est le seul a manipuler cv2.VideoCapture.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from configuration import Configuration


class AcquisitionVideo:
    """Piloter la webcam : ouverture, lecture image par image, liberation.

    RÔLE : cacher cv2.VideoCapture derriere une API simple et testable.
    POURQUOI : la boucle ne doit verifier ni indices de camera ni etats d'ouverture ;
    elle appelle lire_image() et recoit un couple explicite.
    """

    def __init__(self, configuration: Configuration) -> None:
        """Stocker la configuration (index, resolution). La camera n'est pas ouverte."""
        self.configuration = configuration
        self.capture: Optional[cv2.VideoCapture] = None
        self.ouvert: bool = False

    def ouvrir(self) -> bool:
        """Ouvrir la camera et fixer la resolution souhaitee.

        RÔLE : creer cv2.VideoCapture(index_camera) et demander la resolution.
        ENTREE : self. SORTIE : bool (Vrai si ouverte).
        POURQUOI : point unique ou le materiel peut etre absent ; un echec ici
        produit un message clair plutot qu'une exception obscure au milieu de la boucle.
        """
        self.capture = cv2.VideoCapture(self.configuration.index_camera)
        if not self.capture.isOpened():
            self.ouvert = False
            return False
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.configuration.largeur_camera)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.configuration.hauteur_camera)
        self.ouvert = True
        return True

    def lire_image(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Lire une image BGR de la camera.

        RÔLE : appeler capture.read() et proteger l'echec.
        ENTREE : self. SORTIE : couple (succes, image BGR ou None).
        POURQUOI : la boucle ne teste jamais cap.read() elle-meme : logique metier
        sans OpenCV ; un succes faux signale une camera qui a lache.
        """
        if not self.ouvert or self.capture is None:
            return False, None
        succes, image = self.capture.read()
        if not succes or image is None:
            return False, None
        return True, image

    def fermer(self) -> None:
        """Liberer la camera (capture.release()).

        RÔLE : fermer proprement le flux video.
        ENTREE : self. SORTIE : None.
        POURQUOI : sans elle, la camera reste verrouillee pour la prochaine
        execution (bug classique sous Windows).
        """
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.ouvert = False

    def est_ouverte(self) -> bool:
        """Indiquer si la camera est active.

        RÔLE : accesseur de l'etat d'ouverture.
        ENTREE : self. SORTIE : bool.
        POURQUOI : permet a la barre de controles d'afficher DEMARRER ou ARRETER
        selon l'etat, sans exposer l'objet capture.
        """
        return self.ouvert
