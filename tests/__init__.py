"""Tests unitaires des blocs purs : mesures, analyse, calibration, decision.

Ni camera ni modele MediaPipe : les tests injectent des points et des
chronometres fabriques. C'est ce qui permet de valider les blocs 5 a 8 en
quelques secondes, et de repondre au professeur qui demande "et si je change
le seuil ?" en modifiant la configuration du test.

Lancement : python -m pytest tests/ -v
"""
