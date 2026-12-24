"""Gestion des alertes sonores (pygame.mixer, en thread).

APPORT : c'est la seule partie du systeme qui tourne EN PARALLELE de la boucle
video. Isoler la concurrence (thread, threading.Event, drapeau anti-double-
declenchement) dans une classe evite les bugs classiques : image figee, sons
empiles, alerte qui continue apres le reveil.

Sequence (ENDORMI) : SONNERIE -> pause exactement 1 s -> MESSAGE VOCAL.
Bip (SOMNOLENT) : sonnerie seule, au plus une fois par minute.
"""

from __future__ import annotations

import os
import threading
import time
from enum import Enum
from typing import Optional

# Masquer la banniere "Hello from the pygame community" au premier import.
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from configuration import Configuration


class Phase(Enum):
    """Phase courante de l'alerte (pour la carte ALERTE de l'interface).

    RÔLE : rendre la sequence visible a l'ecran.
    POURQUOI : prouve, a l'oral, que la pause de 1 s existe bien entre son et voix.
    """

    INACTIF = "INACTIF"
    SONNERIE = "SONNERIE"
    PAUSE = "PAUSE"
    VOIX = "VOIX"


class GestionnaireAlerte:
    """Orchestrer pygame.mixer : sequence complete, bip, arret immediat.

    RÔLE : jouer les WAV dans un thread, couper net au reveil, limiter la frequence.
    POURQUOI : la boucle video ne doit jamais bloquer sur un son ; et une alerte
    qui continue apres le reveil est inacceptable en securite.
    """

    def __init__(self, configuration: Configuration) -> None:
        """Initialiser les evenements, la phase et les horodatages.

        POURQUOI : les Event sont crees ici (et non dans initialiser) pour que la
        classe soit utilisable meme sans mixer (tests, environnement muet).
        """
        self.configuration = configuration
        self.evenement_arret = threading.Event()
        self.evenement_actif = threading.Event()
        self.phase: Phase = Phase.INACTIF
        self.dernier_declenchement: Optional[float] = None
        self.dernier_bip: Optional[float] = None
        self.son: Optional[object] = None
        self.voix: Optional[object] = None
        self._mixer_ok: bool = False
        self._thread: Optional[threading.Thread] = None

    def initialiser(self) -> None:
        """Initialiser pygame.mixer et charger les deux WAV.

        RÔLE : pygame.mixer.init(), charger sonnerie.wav et message.wav.
        ENTREE : self. SORTIE : None (desactive proprement si pas de carte son).
        POURQUOI : un portable sans haut-parleur ne doit pas faire planter le
        systeme : alertes desactivees, avertissement affiche.
        """
        if not os.path.isfile(self.configuration.chemin_sonnerie):
            print(
                f"[alerte] Sonnerie absente : {self.configuration.chemin_sonnerie}. "
                "Alertes desactivees. Lance 'python generer_sons.py'."
            )
            self._mixer_ok = False
            return
        try:
            import pygame

            pygame.mixer.init()
            pygame.mixer.music.load(self.configuration.chemin_sonnerie)
            self.son = pygame.mixer.Sound(self.configuration.chemin_sonnerie)
            if os.path.isfile(self.configuration.chemin_message):
                self.voix = pygame.mixer.Sound(self.configuration.chemin_message)
            self._mixer_ok = True
        except Exception as exc:
            print(f"[alerte] Mixer indisponible ({exc}). Alertes desactivees.")
            self._mixer_ok = False

    def declencher_alerte_complete(self) -> None:
        """Lancer la sequence SONNERIE -> 1 s -> VOIX dans un thread.

        RÔLE : si inactif et si delai_entre_alertes ecoules, activer le drapeau
        et lancer _executer_sequence dans un thread daemon.
        ENTREE : self. SORTIE : None.
        POURQUOI : le drapeau empeche deux sequences simultanees ; le delai de
        10 s empeche la repetition en boucle intolerable.
        """
        if not self._mixer_ok:
            return
        if self.evenement_actif.is_set():
            return
        maintenant = time.monotonic()
        if (
            self.dernier_declenchement is not None
            and maintenant - self.dernier_declenchement < self.configuration.delai_entre_alertes
        ):
            return
        self.evenement_actif.set()
        self.evenement_arret.clear()
        self._thread = threading.Thread(
            target=self._executer_sequence, daemon=True, name="alerte-sequence"
        )
        self._thread.start()

    def declencher_bip(self) -> None:
        """Jouer la sonnerie seule (bip SOMNOLENT), au plus une fois par minute.

        RÔLE : jouer le son court sans message vocal, avec limite de frequence.
        ENTREE : self. SORTIE : None.
        POURQUOI : reponse SOMNOLENT : informer sans la lourdeur du message vocal.
        """
        if not self._mixer_ok or self.evenement_actif.is_set():
            return
        maintenant = time.monotonic()
        if (
            self.dernier_bip is not None
            and maintenant - self.dernier_bip < self.configuration.delai_entre_bips
        ):
            return
        self.dernier_bip = maintenant
        self.son.play()

    def arreter(self) -> None:
        """Couper immediatement la sequence en cours.

        RÔLE : poser evenement_arret, couper le mixeur, passer a INACTIF.
        ENTREE : self. SORTIE : None.
        POURQUOI : exigence "s'arrete immediatement des que les yeux se rouvrent".
        Event.wait(duree) est une pause INTERRUPTIBLE.
        """
        self.evenement_arret.set()
        if self._mixer_ok:
            try:
                import pygame

                pygame.mixer.stop()
            except Exception:
                pass
        self.phase = Phase.INACTIF
        self.evenement_actif.clear()

    def obtenir_phase(self) -> str:
        """Retourner la phase courante pour l'interface (INACTIF/SONNERIE/PAUSE/VOIX).

        RÔLE : accesseur de la phase.
        ENTREE : self. SORTIE : str.
        POURQUOI : rend la sequence visible a l'ecran ; matteriele directe pour
        l'explication orale du bloc 9.
        """
        return self.phase.value

    # ------------------------------------------------------------------
    def _executer_sequence(self) -> None:
        """Executer la sequence dans le thread : son, pause 1 s, voix.

        RÔLE : phase SONNERIE, puis wait(longueur_son + 1.0) [PAUSE], puis VOIX.
        ENTREE : self. SORTIE : None (thread).
        POURQUOI : le finally garantit que le drapeau est toujours libere, meme si
        un son manque : jamais d'alerte "gelee".
        """
        try:
            self.phase = Phase.SONNERIE
            self.son.play()
            duree_son = self.son.get_length()
            # Pause INTERRUPTIBLE duree_son + 1 s : la 1 s exacte commence des la
            # fin de la sonnerie (pas en plus). Si l'oeil se rouvre pendant, on sort.
            if self.evenement_arret.wait(duree_son + self.configuration.pause_apres_sonnerie):
                return
            if self.voix is not None:
                self.phase = Phase.VOIX
                self.voix.play()
                if self.evenement_arret.wait(self.voix.get_length()):
                    return
        finally:
            if self._mixer_ok:
                try:
                    import pygame

                    pygame.mixer.stop()
                except Exception:
                    pass
            self.phase = Phase.INACTIF
            self.dernier_declenchement = time.monotonic()
            self.evenement_actif.clear()
