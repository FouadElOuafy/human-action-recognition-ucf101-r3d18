# 🎬 Reconnaissance d'actions humaines avec UCF101 et R3D-18 (Transfer Learning)

**Sujet 4** — Module *Vision par ordinateur et apprentissage profond*
**Auteur :** Fouad El Ouafy

![Python](https://img.shields.io/badge/Python-3.13-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.11-red) ![Dataset](https://img.shields.io/badge/Dataset-UCF101-green)

---

## 📌 Sommaire
1. [Objectif](#-objectif) · 2. [Dataset](#-dataset-ucf101) · 3. [Prétraitement](#️-prétraitement) · 4. [Découpage sans fuite de données](#-découpage-sans-fuite-de-données) · 5. [Modèle R3D-18](#-modèle-r3d-18-et-transfer-learning) · 6. [Entraînement](#-entraînement) · 7. [Résultats](#-résultats-sur-le-test) · 8. [Démonstration](#-démonstration-de-prédiction) · 9. [Analyse et limites](#-analyse-et-limites) · 10. [Structure](#-structure-du-dépôt) · 11. [Exécution](#️-exécution) · 12. [Références](#-références)

## 🎯 Objectif
Implémenter un système de **reconnaissance d'actions humaines** (classification vidéo) par **Transfer Learning** : un réseau convolutif 3D, **R3D-18 préentraîné sur Kinetics-400**, est adapté à 10 classes d'actions d'UCF101.

```
VIDÉO → 16 FRAMES → PRÉTRAITEMENT (112×112, normalisation) → R3D-18 (convolutions 3D) → CLASSE DE L'ACTION + CONFIANCE
```

## 🖼️ Dataset UCF101
13 320 vidéos YouTube, 101 classes d'actions, organisées en **25 groupes** (les clips d'un même groupe proviennent de la même vidéo d'origine). Source : [UCF101](https://www.crcv.ucf.edu/research/data-sets/ucf101/) ; version Kaggle utilisée : `pevogam/ucf101` (13 320 fichiers `.avi`).

**Sous-ensemble utilisé : 10 classes** (configurable) — 1 410 vidéos disponibles, plafonnées à 100 par classe :

| Classe | Vidéos disponibles | Classe | Vidéos disponibles |
|---|---|---|---|
| HorseRiding | 164 | GolfSwing | 139 |
| Drumming | 161 | Biking | 134 |
| PlayingGuitar | 160 | Basketball | 134 |
| Bowling | 155 | Fencing | 111 |
| Diving | 150 | PushUps | 102 |

Métadonnées mesurées sur ces 1 410 vidéos (aucune non ouvrable) : résolution unique **320×240**, FPS moyen 27,5, **183 frames en moyenne** (min 29, max 641), durée moyenne 6,7 s (min 1,1 s, max 21,4 s).

![Vidéos par classe](images/01_videos_par_classe.png)
![Métadonnées](images/02_metadonnees_videos.png)
![Exemples de vidéos](images/03_exemples_videos.png)

## ⚙️ Prétraitement
Pour chaque vidéo : lecture avec OpenCV → **16 frames régulièrement réparties** (`linspace`) → conversion **RGB** → redimensionnement **112×112** → normalisation avec la moyenne/écart-type de **Kinetics-400** → tenseur `(3, 16, 112, 112)` (format `(N, C, T, H, W)` de R3D-18). Les vidéos invalides (illisibles, corrompues, < 16 frames) sont **exclues et signalées**, jamais remplacées : ici, **aucune vidéo n'a été exclue**. Augmentation légère à l'entraînement uniquement : retournement horizontal aléatoire.

## 🔒 Découpage sans fuite de données
Découpage **par groupes UCF101** (70 / 15 / 15), effectué **avant** l'extraction des frames : un groupe n'appartient qu'à **une seule** partition (vérifié par `assert`). Chaque classe est plafonnée à 70 / 15 / 15 vidéos.

| Partition | Vidéos | Par classe | Groupes UCF101 |
|---|---|---|---|
| Entraînement | 700 | 70 | 1, 2, 3, 4, 5, 8, 9, 12, 14, 15, 16, 18, 21, 22, 23, 24, 25 |
| Validation | 150 | 15 | 6, 7, 11, 19 |
| Test | 150 | 15 | 10, 13, 17, 20 |

![Répartition](images/04_repartition_train_val_test.png)

## 🧠 Modèle R3D-18 et Transfer Learning
**R3D-18** : ResNet 3D à 18 couches (convolutions largeur × hauteur × temps), préentraîné sur Kinetics-400. **33 171 402 paramètres** au total.

| Bloc | Paramètres |
|---|---|
| stem | 28 352 |
| layer1 | 442 880 |
| layer2 | 1 557 760 |
| layer3 | 6 228 480 |
| layer4 | 24 908 800 |
| fc (nouvelle tête : Dropout 0.3 + Linear 512→10) | 5 130 |

**Deux phases :** (1) seule la nouvelle couche est entraînée (**5 130** paramètres) ; (2) fine-tuning partiel de `layer4` + tête (**24 913 930** paramètres), avec un learning rate plus faible.

## 🏋️ Entraînement
| Paramètre | Valeur |
|---|---|
| Matériel | Kaggle — Tesla T4 (15,5 Go) |
| Logiciels | Python 3.13, PyTorch 2.11 (CUDA 13.0), Torchvision 0.26, OpenCV 4.14 |
| Optimiseur / perte | Adam / CrossEntropyLoss |
| Learning rate | 1e-3 (phase 1) puis 1e-4 (phase 2), ReduceLROnPlateau |
| Batch / précision | 4 / Mixed Precision (AMP) |
| Époques | 4 (tête) + 8 maximum (fine-tuning), Early Stopping (patience 3) |
| Sélection du modèle | meilleure **Validation Accuracy** (le test n'est jamais utilisé) |

Les 12 époques ont été exécutées en **1,67 min** ; meilleure époque : **11**. Historique complet : [`results/training_history.csv`](results/training_history.csv).

| Époque | Phase | Train loss | Train acc | Val loss | Val acc |
|---|---|---|---|---|---|
| 1 | 1 | 0.9359 | 0.8157 | 0.3051 | 0.9933 |
| 2 | 1 | 0.1659 | 0.9971 | 0.1751 | 0.9800 |
| 3 | 1 | 0.0829 | 0.9957 | 0.1148 | 0.9933 |
| 4 | 1 | 0.0487 | 1.0000 | 0.0895 | 1.0000 |
| 5 | 2 | 0.1864 | 0.9400 | 0.0255 | 1.0000 |
| 8 | 2 | 0.0787 | 0.9829 | 0.0076 | 1.0000 |
| **11** | 2 | 0.0368 | 0.9971 | 0.0074 | **1.0000** |
| 12 | 2 | 0.0343 | 0.9886 | 0.0112 | 1.0000 |

![Courbes d'entraînement](images/05_courbes_entrainement.png)

## 🏆 Résultats sur le test
**150 vidéos de test** (10 classes × 15) provenant de **groupes jamais vus** pendant l'entraînement.

| Accuracy | Precision macro | Recall macro | F1 macro | Top-5 Accuracy |
|---|---|---|---|---|
| **1.0000** | **1.0000** | **1.0000** | **1.0000** | 1.0000 |

**150/150 vidéos correctement classées**, aucune confusion ; confiance moyenne sur les prédictions : 0,984 (une seule prédiction avec une confiance < 0,6, correcte). Rapport par classe : [`results/classification_report.csv`](results/classification_report.csv).

![Matrice de confusion](images/06_matrice_confusion.png)
![Exemples correctement classés](images/07_exemples_correctement_classes.png)

## 🎥 Démonstration de prédiction
La fonction `predict_action(video_path)` applique **exactement le même prétraitement** que l'entraînement. Testée sur 4 vidéos du **jeu de test** :

| Vidéo | Classe réelle | Classe prédite | Confiance |
|---|---|---|---|
| v_Biking_g20_c05.avi | Biking | Biking | 1.000 |
| v_Basketball_g13_c04.avi | Basketball | Basketball | 0.992 |
| v_Drumming_g17_c02.avi | Drumming | Drumming | 0.999 |
| v_Drumming_g10_c03.avi | Drumming | Drumming | 0.981 |

![Prédiction 1](images/08_demo_prediction_1.png)
![Prédiction 2](images/09_demo_prediction_2.png)
![Prédiction 3](images/10_demo_prediction_3.png)
![Prédiction 4](images/11_demo_prediction_4.png)

## 🧾 Analyse et limites
- **Les résultats sont cohérents et valides sur le plan méthodologique** : groupes disjoints entre partitions (vérifié), test jamais utilisé pour la sélection, aucune vidéo invalide, classes parfaitement équilibrées, courbes d'apprentissage normales (la validation est même plus basse en perte que l'entraînement, car l'entraînement utilise Dropout et augmentation).
- **Le score de 100 % indique surtout que ce sous-ensemble est facile**, pas que le problème est résolu : (1) 10 classes très différentes visuellement (scènes très distinctes : piscine, salle de basket, piste de bowling…) ; (2) R3D-18 est préentraîné sur Kinetics-400, qui contient des actions proches de ces classes (guitare, pompes, bowling, plongeon…) ; (3) la validation atteint déjà 99,3 % après **une seule** époque avec la seule couche finale entraînée. Les benchmarks sont **saturés** : ils ne permettent plus de distinguer de petites améliorations.
- **Avertissement affiché par le notebook** (« début possible d'overfitting ») : la perte de validation de la dernière époque (0,0112) dépasse de plus de 10 % son minimum (0,0074), mais ces valeurs sont minuscules et l'accuracy de validation reste à 100 % : l'alerte n'a ici pas de portée pratique.
- **Top-5 Accuracy** : avec seulement 10 classes, elle est peu informative (la bonne classe est parmi 5 sur 10).
- **Limites :** 10 classes sur 101 ; seulement 15 vidéos de test par classe et 4 groupes de test ; **une seule exécution** (une graine) ; les clips d'un même groupe viennent d'une même vidéo longue (le test porte donc sur 4 « sources » par classe) ; 16 frames à 112×112. **Ces résultats ne se généralisent pas** à l'ensemble des 101 classes ni à des vidéos hors UCF101.
- **Pistes pour une évaluation plus exigeante :** davantage de classes (jusqu'aux 101), classes visuellement proches (ex. `BoxingPunchingBag` / `BoxingSpeedBag`, `FrontCrawl` / `BreastStroke`), validation croisée par groupes (25 plis), plusieurs graines, comparaison avec CNN + LSTM ou un Video Transformer.

## 📁 Structure du dépôt
```
.
├── Human_Action_Recognition_UCF101_R3D18.ipynb   # notebook exécuté
├── requirements.txt
├── images/    # 11 figures extraites du notebook
├── results/   # training_history.csv, classification_report.csv, project_summary.json, split_info.json
├── models/    # y placer best_r3d18_model.pth (≈ 130 Mo, non versionné)
└── README.md
```
> Le modèle `best_r3d18_model.pth` (≈ 130 Mo) dépasse la limite de 100 Mo par fichier de GitHub : il est exclu par le `.gitignore` et se récupère dans la sortie Kaggle (*Save Version* → onglet *Output*).

## ▶️ Exécution
### Sur Kaggle (recommandé)
1. File → Import Notebook.
2. *Session options* : **GPU T4 x2**, **Internet : On** (poids R3D-18 et dataset).
3. Dataset : *Add Input* → **UCF101** (vidéos `.avi`), ou laisser le notebook télécharger `pevogam/ucf101` (≈ 7 Go) via `KAGGLE_DATASET_HANDLE`.
4. Lancer la première cellule seule, puis **Run All** (≈ 2 min d'entraînement + téléchargement et prétraitement).

### En local (VS Code)
```bash
python -m venv venv
venv\Scripts\activate          # Windows (Mac/Linux : source venv/bin/activate)
pip install -r requirements.txt
```
Renseigner `DATASET_PATH` avec le dossier contenant les vidéos UCF101, puis **Run All** (GPU recommandé).

## 📚 Références
1. Soomro, Zamir & Shah (2012). *UCF101: A Dataset of 101 Human Actions Classes From Videos in The Wild.* arXiv:1212.0402
2. Tran et al. (2018). *A Closer Look at Spatiotemporal Convolutions for Action Recognition.* CVPR. arXiv:1711.11248
3. Kay et al. (2017). *The Kinetics Human Action Video Dataset.* arXiv:1705.06950
4. He, Zhang, Ren & Sun (2016). *Deep Residual Learning for Image Recognition.* CVPR. arXiv:1512.03385
5. Documentation Torchvision R3D-18 : https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.video.r3d_18.html
