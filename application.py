"""Cblage de tous les modules : cinematique d'etat, boucle principale, nettoyage.

APPORT : cerveau de coordination, pas de calcul. Ce module ne contient aucune
formule (EAR, PERCLOS...) ni aucun dessin : uniquement l'ordre des operations.
C'est le fichier qu'on parcourt a l'oral pour raconter le trajet complet de la
donnee, image par image.

Cinematique : attente (clic DEMARRER) -> calibration 5 s -> suivi
(EVEILLE / SOMNOLENT / ENDORMI / VISAGE PERDU) -> arret (Q, croix, ARRETER).
Vigilances du plan : horodatage ms strictement croissant (perf_counter), aucune
mesure envoyee a l'analyseur avant la fin de la calibration, nettoyage garanti
par try/finally (camera, detecteur, mixeur, fenetres).
"""

from __future__ import annotations

import time
from typing import Optional

import cv2

from acquisition import AcquisitionVideo
from alerte import GestionnaireAlerte, Phase
from analyseur_temporel import AnalyseurTemporel, Indicateurs
from calibration import Calibrateur
from configuration import Configuration
from decision import DecideurEtat, Etat
from detection import DetecteurVisage, Point3D
from interface.contexte_affichage import ContexteAffichage
from interface.tableau_de_bord import TableauDeBord
from mesures import CalculateurMesures, Mesures


class Application:
    """Construire, cibler et faire tourner le systeme complet image par image.

    RÔLE : coordination uniquement (initialiser, boucler, router, nettoyer).
    POURQUOI : l'oral suit ce fichier pour raconter le trajet de la donnee ;
    il reste court parce que chaque calcul vit dans son propre module.
    """

    NOM_FENETRE: str = "Detection de somnolence au volant"

    def __init__(self, configuration: Configuration) -> None:
        """Construire tous les modules partenaires avec la meme configuration.

        ENTREE : configuration (Configuration). SORTIE : instance prete, rien
        d'ouvert (ni camera, ni modele, ni fenetre).
        POURQUOI : injection de dependance - l'oral et les tests peuvent fournir
        une configuration sur mesure sans toucher au code.
        """
        self.configuration = configuration
        self.acquisition = AcquisitionVideo(configuration)
        self.detecteur = DetecteurVisage(configuration)
        self.calculateur = CalculateurMesures(configuration)
        self.calibrateur = Calibrateur(configuration)
        self.analyseur = AnalyseurTemporel(configuration)
        self.decideur = DecideurEtat(configuration)
        self.alerte = GestionnaireAlerte(configuration)
        self.tableau = TableauDeBord(configuration)
        self.etat: Etat = Etat.EVEILLE
        self.t0: float = 0.0
        self.t_precedent: float = 0.0
        self.fps: float = 0.0
        self.dernier_visage: float = 0.0
        # demande d'arret par le bouton ARRETER (plan : sortie d'application,
        # au meme titre que la touche Q et la croix de la fenetre)
        self._arret_demande: bool = False
        # affichage : dernieres valeurs connues (conservation pendant les
        # pertes transitoires de visage et hors camera)
        self._dernieres_mesures: Optional[Mesures] = None
        self._derniers_indicateurs: Optional[Indicateurs] = None
        self._dernier_ms: int = -1
        self._message_temporel: str = ""
        self._fin_message_temporel: float = 0.0

    # ------------------------------------------------------------------
    def demarrer(self) -> None:
        """Valider, initialiser, boucler, puis toujours nettoyer (try/finally).

        RÔLE : point d'entree unique appele par main.py.
        ENTREE : self. SORTIE : None.
        POURQUOI : une seule methode publique ; le finally libere camera et
        fenetres meme en cas d'exception (arret propre exige).
        """
        problemes = self.configuration.valider()
        for probleme in problemes:
            print(f"[configuration] {probleme}")
        if any("Modele introuvable" in p for p in problemes):
            return
        self.t0 = time.perf_counter()
        try:
            if self._initialiser_modules():
                self._boucle_principale()
        except KeyboardInterrupt:
            print("\n[application] Interruption (Ctrl+C) - arret propre en cours...")
        finally:
            self._nettoyer()

    # ------------------------------------------------------------------
    def _initialiser_modules(self) -> bool:
        """Charger le modele, initialiser alerte et tableau, brancher la souris.

        RÔLE : FaceLandmarker (une fois), pygame.mixer, canvas + fenetre OpenCV,
        callback souris (DEMARRER / ARRETER / interrupteurs).
        ENTREE : self. SORTIE : bool (False si le modele est introuvable).
        POURQUOI : isole les etapes qui peuvent echouer (modele absent, pas de
        carte son) au meme endroit, avec des messages clairs en francais.
        """
        try:
            self.detecteur.initialiser()
        except RuntimeError as exc:
            print(f"[application] {exc}")
            return False
        self.alerte.initialiser()
        self.tableau.initialiser()
        cv2.namedWindow(self.NOM_FENETRE, cv2.WINDOW_NORMAL)

        def sur_clic(event: int, x: int, y: int, _flags: int, _param: object) -> None:
            """Traduire un clic souris en demarrage camera ou demande d'arret."""
            if event != cv2.EVENT_LBUTTONDOWN:
                return
            action = self.tableau.gerer_clic(x, y)
            if action == "demarrer" and not self.acquisition.est_ouverte():
                if self.acquisition.ouvrir():
                    # (Re)demarrage : calibration obligatoire, analyse remise a zero
                    self.calibrateur.demarrer()
                    self.analyseur.reinitialiser()
                    self.tableau.cartes.historique_ear.clear()
                    self.dernier_visage = time.perf_counter() - self.t0
                    self.etat = Etat.CALIBRATION
                    print("[application] Camera ouverte - calibration 5 s.")
            elif action == "arret":
                # Plan : ARRETER est une sortie de l'application (comme Q et la
                # croix) ; le nettoyage (camera, fenetres) suit dans _nettoyer().
                self._arret_demande = True
                self.alerte.arreter()
                print("[application] Arret demande (bouton ARRETER).")

        cv2.setMouseCallback(self.NOM_FENETRE, sur_clic)
        return True

    # ------------------------------------------------------------------
    def _boucle_principale(self) -> None:
        """Tant que la fenetre est ouverte : lire, traiter, alertes, dessiner, afficher.

        RÔLE : coeur du programme, volontairement lineaire et court : chaque
        ligne correspond a un bloc du rapport - c'est le fil de l'explication
        orale. Fermeture par touche Q, croix de la fenetre ou bouton ARRETER.
        ENTREE : self. SORTIE : None.
        POURQUOI : aucun calcul ici ; l'ordre des operations est lisible en 30 s.
        """
        while True:
            touche = cv2.waitKey(1) & 0xFF
            if touche in (ord("q"), ord("Q")):
                break
            if self._arret_demande:
                break
            # La croix est traitee pendant waitKey : tester la visibilite APRES
            # waitKey et AVANT imshow, qui recreerait la fenetre (piege OpenCV).
            try:
                if cv2.getWindowProperty(self.NOM_FENETRE, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break

            t = time.perf_counter() - self.t0
            dt = t - self.t_precedent
            self.t_precedent = t
            if dt > 1e-6:
                instant = 1.0 / dt
                self.fps = instant if self.fps <= 0.0 else 0.9 * self.fps + 0.1 * instant

            frame: Optional[object] = None
            if self.acquisition.est_ouverte():
                succes, image = self.acquisition.lire_image()
                if succes and image is not None:
                    frame = image
                else:
                    print("[application] Flux video interrompu - camera fermee.")
                    self.alerte.arreter()
                    self.acquisition.fermer()

            if frame is not None:
                contexte = self._traiter_image(frame, t)
                self._gerer_alertes(self.etat)
            else:
                contexte = ContexteAffichage(
                    etat=self.etat,
                    mesures=self._dernieres_mesures,
                    indicateurs=self._derniers_indicateurs,
                    seuil_ear=self.calibrateur.seuil_ear,
                    fps=self.fps,
                    phase_alerte=self.alerte.obtenir_phase(),
                    verrouillage_visage=False,
                    couleur_etat=self.configuration.couleur_pour_etat(self.etat.name),
                )

            self.tableau.camera_active = self.acquisition.est_ouverte()
            canvas = self.tableau.dessiner(frame, contexte)  # type: ignore[arg-type]
            cv2.imshow(self.NOM_FENETRE, canvas)

    # ------------------------------------------------------------------
    def _traiter_image(self, frame, t: float) -> ContexteAffichage:
        """Detecter, mesurer, calibrer ou analyser, decider ; construire le contexte.

        RÔLE : une image -> un contexte complet (blocs 3, 5, 6, 7, 8 du rapport).
        ENTREE : frame (BGR), t (s depuis le demarrage).
        SORTIE : ContexteAffichage (transporteur unique vers le rendu).
        POURQUOI : separer "calculer" de "dessiner" permet de tester le pipeline
        sans aucune fenetre. Avant la fin des 5 s, les mesures sont calculees
        pour l'affichage mais JAMAIS envoyees a l'analyseur (vigilance plan).
        """
        cfg = self.configuration
        hauteur, largeur = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Horodatage ms strictement croissant (contrainte du mode VIDEO) :
        # derive de perf_counter, jamais de la date du systeme.
        ms = int(t * 1000.0)
        if ms <= self._dernier_ms:
            ms = self._dernier_ms + 1
        self._dernier_ms = ms

        points = self.detecteur.detecter(rgb, ms)
        message = ""
        progression = 0.0
        verrouille = points is not None

        if points is None:
            if t - self.dernier_visage >= cfg.t_visage_perdu:
                self.etat = Etat.VISAGE_PERDU
                message = "Visage non detecte - replacez-vous devant la camera"
        else:
            self.dernier_visage = t
            mesures = self.calculateur.mesurer(points, largeur, hauteur)
            self._dernieres_mesures = mesures

            if self.calibrateur.seuil_ear is None:
                # --- Bloc 6 : calibration en cours (aucune mesure vers l'analyseur)
                self.etat = Etat.CALIBRATION
                self.calibrateur.ajouter_mesure(mesures.ear, mesures.tangage, t)
                debut = (
                    self.calibrateur.t_debut
                    if self.calibrateur.t_debut is not None
                    else t
                )
                progression = min(1.0, (t - debut) / cfg.duree_calibration)
                message = "Calibration : yeux ouverts, regard vers la route"
                if self.calibrateur.est_prete(t):
                    if self.calibrateur.finaliser():
                        self.analyseur.reinitialiser()
                        self._annoncer(
                            t,
                            "Calibration validee - seuil EAR = "
                            + str(round(self.calibrateur.seuil_ear, 3)).replace(".", ","),
                        )
                    else:
                        # Yeux mi-clos : on recommence les 5 s (plan, etape 6)
                        self.calibrateur.demarrer()
                        self._annoncer(t, "Calibration refusee : yeux mi-clos ? On recommence")
            else:
                # --- Blocs 7 + 8 : analyse temporelle puis decision
                indicateurs = self.analyseur.mettre_a_jour(
                    t, mesures.ear, mesures.mar, self.calibrateur.seuil_ear
                )
                self._derniers_indicateurs = indicateurs
                delta_pitch = CalculateurMesures.wrap180(
                    mesures.tangage - self.calibrateur.obtenir_pitch_reference()
                )
                self.etat = self.decideur.decider(indicateurs, delta_pitch)
                self.tableau.cartes.ajouter_ear(t, mesures.ear)

        if not message and t < self._fin_message_temporel:
            message = self._message_temporel

        points_px = None
        if points is not None:
            points_px = [
                Point3D(p.x * largeur, p.y * hauteur, p.z) for p in points
            ]

        return ContexteAffichage(
            etat=self.etat,
            mesures=self._dernieres_mesures,
            indicateurs=self._derniers_indicateurs,
            seuil_ear=self.calibrateur.seuil_ear,
            fps=self.fps,
            phase_alerte=self.alerte.obtenir_phase(),
            verrouillage_visage=verrouille,
            progression_calibration=progression,
            message_info=message,
            points_px=points_px,
            couleur_etat=cfg.couleur_pour_etat(self.etat.name),
        )

    # ------------------------------------------------------------------
    def _gerer_alertes(self, etat: Etat) -> None:
        """Router l'etat vers le comportement sonore (bloc 9).

        RÔLE : ENDORMI -> sequence complete ; SOMNOLENT -> bip ; sinon -> arret
        immediat (seulement si une sequence est en cours).
        ENTREE : etat (Etat). SORTIE : None.
        POURQUOI : le routage au meme endroit garantit qu'aucun etat n'oublie
        son comportement sonore ; l'arret conditionnel evite de perturber
        inutilement le thread a chaque image.
        """
        if etat is Etat.ENDORMI:
            self.alerte.declencher_alerte_complete()
        elif etat is Etat.SOMNOLENT:
            self.alerte.declencher_bip()
        elif self.alerte.phase is not Phase.INACTIF or self.alerte.evenement_actif.is_set():
            self.alerte.arreter()

    # ------------------------------------------------------------------
    def _nettoyer(self) -> None:
        """Fermer camera, detecteur, mixeur et fenetres OpenCV (toujours appelee).

        RÔLE : alerte coupee, mixer.quit(), detecteur.close(), release(),
        destroyAllWindows(). ENTREE : self. SORTIE : None.
        POURQUOI : arret propre exige - un release() oublie laisse la camera
        verrouillee pour la prochaine execution (bug classique sous Windows).
        """
        self.alerte.arreter()
        try:
            import pygame

            if pygame.mixer.get_init() is not None:
                pygame.mixer.quit()
        except Exception:
            pass
        self.detecteur.fermer()
        self.acquisition.fermer()
        cv2.destroyAllWindows()
        print("[application] Ressources liberees (camera, detecteur, mixeur, fenetres).")

    # ------------------------------------------------------------------
    def _annoncer(self, t: float, texte: str) -> None:
        """Afficher un message transitoire (4 s) dans le bandeau video + console.

        RÔLE : memoriser (texte, echeance) pour l'affichage, imprimer aussi.
        ENTREE : t (s), texte. SORTIE : None.
        POURQUOI : le resultat de calibration doit etre visible a l'ecran et
        trace en console, sans etre ecrase par le message suivant.
        """
        self._message_temporel = texte
        self._fin_message_temporel = t + 4.0
        print(f"[application] {texte}")
