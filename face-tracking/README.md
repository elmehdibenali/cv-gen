# Sujet 3 : Face Detection and Tracking in Video

Pipeline OpenCV (CPU) en 4 phases, implémenté dans `face_tracker.py` :

| Phase | Implémentation |
|---|---|
| 1. Prétraitement | Égalisation d'histogramme de la luminance (YCrCb) sur chaque frame (`preprocess`) |
| 2. Extraction | Détection par Haar Cascade (`--detector haar`) ou DNN SSD ResNet-10 (`--detector dnn`) |
| 3. Apprentissage | Un tracker KCF ou CSRT initialisé par visage détecté (`--tracker`) |
| 4. Inférence | Suivi image par image, ID par visage, trajectoire dessinée et exportée en CSV |

La détection est relancée toutes les `--detect-every` frames : les détections sont associées aux
trackers par IoU (ré-initialisation anti-dérive), les nouveaux visages créent un tracker, et les
trackers sans détection pendant plusieurs cycles sont supprimés.

## Utilisation
```bash
pip install -r requirements.txt
python download_dnn_model.py                 # uniquement pour --detector dnn
python face_tracker.py video.mp4 -o out.mp4 --detector dnn --tracker CSRT
python face_tracker.py 0 --show              # webcam
```
Sorties : vidéo annotée (`out.mp4`) et `trajectories.csv` (`face_id, frame, cx, cy`).

## Données
YouTube Faces Dataset (vidéos) ; CelebA est un jeu d'images fixes, utile surtout pour évaluer le
détecteur. KCF est plus rapide, CSRT plus précis.
