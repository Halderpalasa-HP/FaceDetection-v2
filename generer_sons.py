"""Generation des fichiers sonores : sonnerie synthetique et message vocal.

APPORT : le rapport impose une sequence precise (son -> 1 s -> voix) jouable hors
ligne. Generer les WAV a l'installation, une seule fois, evite de dependre a chaque
alerte de la voix du systeme ou d'Internet.

Sonnerie : sinusoide amortie 880 Hz + harmonique 1760 Hz, 1.2 s, normalisee a 80 %.
Message : phrase prononcee par pyttsx3 (voix francaise), sauvegardee en WAV.
"""

from __future__ import annotations

import math
import os
import struct
import wave

from configuration import Configuration


class GenerateurSons:
    """Synthetiser la sonnerie et le message vocal, sans regenerer l'existant.

    RÔLE : produire assets/sonnerie.wav et assets/message.wav.
    POURQUOI : script separe du programme principal ; l'application ne charge que
    des fichiers. Idempotent : ne regenere pas un fichier deja present.
    """

    def __init__(self, configuration: Configuration) -> None:
        """Stocker la configuration (chemins, volume, duree)."""
        self.configuration = configuration

    def generer_sonnerie(self, chemin: str) -> None:
        """Synthetiser une sonnerie (cloche) en WAV 16 bits mono 44100 Hz.

        RÔLE : echantillonner s(t) = exp(-t/tau) * [sin(2*pi*f*t) + 0.5*sin(2*pi*2f*t)].
        ENTREE : chemin (str) du fichier WAV a ecrire.
        SORTIE : fichier WAV cree sur disque.
        POURQUOI : cloche synthetisee sans binaire fourni : reproductible,
        explicable par une formule, modifiable en un seul endroit.
        """
        freq = 880.0  # Hz
        duree = 1.2  # s
        fs = 44100  # Hz
        tau = 0.35  # constante d'amortissement (s)
        n = int(duree * fs)
        echantillons = []
        for i in range(n):
            t = i / fs
            amorti = math.exp(-t / tau)
            valeur = amorti * (
                math.sin(2.0 * math.pi * freq * t)
                + 0.5 * math.sin(2.0 * math.pi * 2.0 * freq * t)
            )
            echantillons.append(valeur)
        max_abs = max(abs(v) for v in echantillons) or 1.0
        facteur = self.configuration.volume_sonnerie * 32767.0 / max_abs
        with wave.open(chemin, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(fs)
            w.writeframes(
                b"".join(
                    struct.pack("<h", int(max(-32767, min(32767, v * facteur))))
                    for v in echantillons
                )
            )

    def generer_message(self, chemin: str) -> bool:
        """Generer le message vocal francais via pyttsx3.

        RÔLE : prononcer la phrase d'avertissement et l'ecrire en WAV.
        ENTREE : chemin (str). SORTIE : bool (Vrai si genere, Faux si voix absente).
        POURQUOI : une seule generation a l'installation ; ensuite la lecture est
        un simple Sound.play(), instantanee et hors ligne.
        """
        phrase = (
            "Attention. Il est deconseille de dormir au volant. "
            "Prenez une pause des que possible."
        )
        try:
            import pyttsx3

            moteur = pyttsx3.init()
            voix_fr = None
            for voix in moteur.getProperty("voices"):
                if "fr" in (voix.id or "").lower() or "french" in (voix.name or "").lower():
                    voix_fr = voix
                    break
            if voix_fr is not None:
                moteur.setProperty("voice", voix_fr.id)
            moteur.setProperty("rate", 150)
            moteur.save_to_file(phrase, chemin)
            moteur.runAndWait()
            return os.path.isfile(chemin)
        except Exception:
            return False

    def verifier_ou_generer(self) -> None:
        """Creer le dossier assets et ne generer que les fichiers manquants.

        RÔLE : verifier l'existence des deux WAV, les creer si absents.
        ENTREE : self. SORTIE : None (imprime un avertissement si voix absente).
        POURQUOI : rend l'installation idempotente (re-executable sans ecraser) et
        transforme une configuration vocale defaillante en avertissement lisible.
        """
        os.makedirs(os.path.dirname(self.configuration.chemin_sonnerie), exist_ok=True)
        if not os.path.isfile(self.configuration.chemin_sonnerie):
            self.generer_sonnerie(self.configuration.chemin_sonnerie)
            print(f"[generer_sons] Sonnerie creee : {self.configuration.chemin_sonnerie}")
        if not os.path.isfile(self.configuration.chemin_message):
            ok = self.generer_message(self.configuration.chemin_message)
            if ok:
                print(f"[generer_sons] Message cree : {self.configuration.chemin_message}")
            else:
                print(
                    "[generer_sons] AVERTISSEMENT : voix francaise indisponible. "
                    "Le message vocal n'a pas pu etre genere ; la sonnerie reste jouable."
                )


if __name__ == "__main__":
    gen = GenerateurSons(Configuration())
    gen.verifier_ou_generer()
    print("Generation terminee.")
