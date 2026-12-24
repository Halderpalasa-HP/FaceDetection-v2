# Détection de somnolence au volant

Application de bureau (OpenCV + MediaPipe) qui surveille le visage du conducteur en
temps réel, mesure l'ouverture des yeux (EAR), l'ouverture de la bouche (MAR) et
l'inclinaison de la tête (pitch), puis déclenche des alertes sonores et visuelles
lorsqu'une somnolence est détectée. 100 % local : aucune image n'est envoyée sur
Internet, aucun compte, aucune télémétrie.

## Prérequis

- Windows, macOS ou Linux avec une webcam
- Python 3.10 ou supérieur (testé sous Python 3.12)
- ~500 Mo d'espace disque (modèle MediaPipe + dépendances)

## Installation

```bash
# 1. Créer et activer un environnement virtuel
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate    # macOS / Linux

# 2. Installer les dépendances
pip install -r requirements.txt
```

### Modèle de détection du visage

Le modèle `modeles/face_landmarker.task` (≈ 3,7 Mo) est fourni avec le projet.
S'il est manquant, téléchargez-le gratuitement chez Google et placez-le dans le
dossier `modeles/` :

- https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

Sans ce fichier, le programme s'arrête au démarrage avec un message explicite.

### Sons d'alerte (fichiers WAV)

Les fichiers `assets/message.wav` et `assets/sonnerie.wav` sont générés
manuellement (synthèse vocale). Pour les régénérer :

```bash
python generer_sons.py
```

## Lancement

```bash
python main.py
```

## Utilisation

1. Cliquez sur **DEMARRER** dans la barre de contrôle (bas de l'écran) pour
   ouvrir la webcam. Le bouton **ARRETER** quitte l'application : la caméra et
   les fenêtres sont libérées automatiquement.
2. Pendant les **5 premières secondes**, restez attentif : yeux ouverts, regard
   vers la route. L'application calibre votre comportement de référence.
   Une barre de progression suit l'avancement.
3. Une fois la calibration terminée, le suivi démarre. L'état courant s'affiche
   en haut à gauche de la vidéo (visage verrouillé / recherche) et dans la carte
   d'état du panneau de droite.
4. Trois interrupteurs pilotent l'affichage : **MAILLAGE** (points du visage),
   **GUIDES** (repères centraux et équerres d'angle), **VALEURS** (EAR / MAR /
   pitch en surimpression).
5. Pour quitter : touche **Q**, la croix de la fenêtre ou le bouton
   **ARRETER** — dans les trois cas, la caméra est libérée proprement.

### Niveaux d'alerte

- **Alerte visuelle** : carte d'alerte + message dans le bandeau.
- **Alerte sonore** : bips répétés dès la phase « vigilance ».
- **Alerte vocale** : message synthétisé dès la phase « somnolence ».

Les seuils (EAR, MAR, pitch, durées, volumes) sont réglables dans
`configuration.py`.

## Dépannage

| Symptôme | Cause probable | Solution |
| --- | --- | --- |
| « Modele de detection introuvable » | Fichier `.task` absent | Placer le modèle dans `modeles/` (voir plus haut) |
| Écran noir dans la zone vidéo | Webcam occupée par une autre application | Fermez les autres applications utilisant la caméra |
| Visage jamais détecté | Éclairage insuffisant ou visage trop loin | Mieux éclairer, occuper environ un tiers de l'image |
| Sons muets | Pilote audio ou volume système | Vérifier le volume et l'installation de pygame |
| « python » introuvable dans le terminal | Environnement virtuel non activé | Réactiver avec `venv\Scripts\activate` |
| La touche **Q** ne réagit pas | Fenêtre sans focus clavier | Cliquer une fois sur la fenêtre vidéo, puis appuyer sur Q (ou utiliser la croix / **ARRETER**) |
| Journaux techniques en console (oneDNN, XNNPACK…) | Journaux internes TensorFlow / MediaPipe / pygame | Inoffensifs — le programme les masque automatiquement |

## Tests

```bash
python -m pytest tests/ -v
```

17 tests unitaires couvrent les mesures faciales (EAR, MAR, yaw/pitch/roll),
la calibration, l'analyseur temporel et la machine de décision. Aucune webcam
ni modèle n'est requis pour les tests.

## Architecture (aide-mémoire pour l'oral)

Chaque bloc logique est isolé dans un fichier dédié :

| Bloc | Fichier | Rôle |
| --- | --- | --- |
| Configuration | `configuration.py` | Seuils, palette, indices de points, validation |
| Acquisition vidéo | `acquisition.py` | Webcam OpenCV (ouverture/lecture/fermeture) |
| Détection du visage | `detection.py` | Landmarker MediaPipe (478 points + blendshapes) |
| Masque du visage | `interface/masque_visage.py` | Maillage translucide superposé à la vidéo |
| Mesures faciales | `mesures.py` | EAR, MAR, angles de tête (yaw, pitch, roll) |
| Calibration | `calibration.py` | Profil de référence sur 5 s |
| Analyseur temporel | `analyseur_temporel.py` | Fenêtre glissante, courbe EAR, tendances |
| Décision | `decision.py` | Machine à états : normal → veille → vigilance → somnolence |
| Alertes | `alerte.py` | Son (pygame) + voix (pyttsx3) |
| Interface | `interface/tableau_de_bord.py` | Composition OpenCV : vidéo + panneau + barre |
| Cartes de données | `interface/cartes_donnees.py` | État, mesures, analyse, alerte, cadence |
| Barre de contrôle | `interface/barre_controles.py` | Boutons et interrupteurs cliquables |
| Intégration | `application.py` | Boucle principale, routage, nettoyage |
| Point d'entrée | `main.py` | `principale()` |

## Confidentialité

Tout le traitement (image, landmarks, mesures, décisions) s'exécute sur votre
machine. Aucune donnée n'est enregistrée sur disque ni transmise sur un réseau.
