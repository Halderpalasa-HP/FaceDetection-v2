"""Point d'entree du systeme de detection de somnolence au volant.

RÔLE : construire un Configuration, en faire un Application, appeler demarrer().
Rien d'autre - toute la logique vit dans des modules nommes, ce qui permet de
lire le point d'entree en 10 secondes (exigence du plan de conception).
Ctrl+C est intercepte ici (meme pendant le chargement de MediaPipe/TensorFlow)
pour garantir un arret sans trace Python et sans camera verrouillee.
"""

from __future__ import annotations


def principale() -> None:
    """Construire la configuration et lancer l'application (nettoyage inclus)."""
    try:
        from application import Application
        from configuration import Configuration

        configuration = Configuration()
        application = Application(configuration)
        application.demarrer()
        print("[main] Fin de l'application.")
    except KeyboardInterrupt:
        print("\n[main] Interruption (Ctrl+C) - arret propre de l'application.")


if __name__ == "__main__":
    principale()
