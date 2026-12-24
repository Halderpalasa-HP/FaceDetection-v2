"""Package interface : rendu clinique dessine avec OpenCV (aucune GUI externe).

Exports publics consommes par application.py. contexte_affichage reste le contrat
entre la logique metier et le rendu (pas d'import circulaire).
"""

from interface.barre_controles import BarreControles
from interface.cartes_donnees import CartesDonnees
from interface.contexte_affichage import ContexteAffichage
from interface.masque_visage import MasqueVisage
from interface.tableau_de_bord import TableauDeBord

__all__ = [
    "BarreControles",
    "CartesDonnees",
    "ContexteAffichage",
    "MasqueVisage",
    "TableauDeBord",
]
