# Reconnaissance d’objets COIL-100

Projet reproductible de classification des 100 objets COIL-100 avec PyTorch. Le dépôt inclut les scripts de préparation et téléchargement du dataset, neuf familles d’architectures, entraînement générique, métriques, Optuna, Grad-CAM, application Streamlit, tests, CI et conteneur. Les images et checkpoints ne sont pas versionnés; voir [DATASET_NOTICE.md](DATASET_NOTICE.md).

## État des expériences

Le Custom CNN a été entraîné sur Colab pendant 23 époques avec arrêt anticipé : 99,92 % sur la validation à l’époque 16, puis 99,75 % d’accuracy et 100 % top-5 sur le test réservé (1 197/1 200 correctes). Les autres architectures n’ont pas encore été entraînées; aucune comparaison globale n’est donc disponible. Les métriques et figures réelles sont dans `reports/metrics/` et `reports/figures/`. Les poids ImageNet nécessitent un accès réseau au premier chargement.

## Environnement et exécution

Python 3.11+ est recommandé. Sur cette machine, Python 3.11 est installé; le GPU CUDA n’est pas disponible. L’installation PyTorch peut nécessiter l’accès réseau.

```bash
python3.11 -m venv .venv
# On a CPU-only machine, select CPU wheels first; on a CUDA host install the
# matching PyTorch build from pytorch.org/get-started/locally/ instead.
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e . --no-deps
# If the included images are absent, fetch the official Columbia archive first.
.venv/bin/python scripts/download_dataset.py
.venv/bin/python scripts/prepare_dataset.py
.venv/bin/python scripts/analyze_dataset.py
.venv/bin/python scripts/train.py --model custom_cnn
```

`train_all.py --mode quick|standard|full` exécute les modèles sélectionnés dans `configs/training.yaml`. Le mode quick limite les lots par époque. `evaluate.py --model custom_cnn --checkpoint checkpoints/custom_cnn/best.pt` est à lancer une seule fois le modèle choisi sur le test. `optimize.py` ne consulte que validation. `generate_report.py` construit les tableaux depuis les fichiers JSON de métriques test.

## Protocole expérimental

Le test utilise, pour chaque objet, les angles 0°, 30°,…, 330° (1 200 images). `train_pool.csv` contient les 6 000 images restantes. Les 12 angles 5°, 35°,…, 335° sont réservés à la validation (1 200 images); `train.csv` contient alors les 4 800 images effectivement présentées au modèle. Les angles et fichiers des trois partitions sont disjoints. Ce choix permet un test rigoureux sur des vues régulières jamais vues; il ne mesure pas la généralisation à des objets hors COIL-100.

Les transformations d’augmentation sont appliquées uniquement au jeu d’entraînement. Les normalisations et la taille d’image sont configurées au chargement. Seeds, arrêt anticipé et meilleur checkpoint selon la validation sont pris en charge. Les résultats test ne doivent servir qu’au rapport final, jamais au choix d’architecture ou d’hyperparamètres.

## Architecture

```text
coil100-object-recognition/
├── configs/             # paramètres YAML
├── coil-100/            # images du dataset fourni
├── data/splits/         # manifestes CSV générés
├── src/{data,models,training,evaluation,optimization,explainability,utils}/
├── scripts/             # préparation, EDA, entraînement, évaluation, rapport
├── notebooks/           # analyse exploratoire et expériences reproductibles
├── app/                 # démonstrateur Streamlit
├── reports/{figures,metrics}/
└── tests/                # vérification du protocole et des sorties
```

## Application et qualité

```bash
.venv/bin/streamlit run app/streamlit_app.py
docker compose up --build
.venv/bin/pytest -q
.venv/bin/ruff check src scripts app tests
```

L’application utilise les checkpoints locaux et affiche les cinq meilleures classes; Grad-CAM est disponible via `src.explainability.gradcam` pour les analyses notebook. Les images inconnues des 100 classes restent susceptibles d’obtenir un score de confiance élevé.

## Entraîner gratuitement sur Google Colab

Un notebook Colab et une archive qui contient le code ainsi que le dataset sont prêts : `notebooks/07_cloud_training_colab.ipynb` et `coil100_cloud_bundle.zip` (environ 125 MiB). Téléverse l’archive dans `Mon Drive/coil100/`, puis ouvre le notebook dans Colab, choisis un accélérateur GPU et exécute les cellules. Les checkpoints sont écrits dans Drive et le notebook reprend depuis le dernier checkpoint après une interruption. Pour regénérer l’archive :

```bash
PYTHONPATH=. .venv/bin/python scripts/package_cloud.py
```

Le GPU gratuit Colab est soumis à disponibilité; Google indique que les limites varient et que les sessions gratuites peuvent durer jusqu’à 12 heures. [FAQ officielle de Colab](https://research.google.com/colaboratory/faq.html). Kaggle Notebooks peut servir d’alternative, mais son accès gratuit au GPU peut mettre en attente quand la demande est forte. [Documentation Kaggle](https://www.kaggle.com/docs/notebooks).

## Références

- S. A. Nene, S. K. Nayar, H. Murase, [*Columbia Object Image Library (COIL-100)*, CUCS-006-96](https://cave.cs.columbia.edu/Statics/publications/pdfs/Nene_TR96_2.pdf).
- A. Krizhevsky, I. Sutskever, G. Hinton, [*ImageNet Classification with Deep Convolutional Neural Networks*](https://doi.org/10.1145/3065386).
- K. Simonyan, A. Zisserman, [*Very Deep Convolutional Networks for Large-Scale Image Recognition*](https://arxiv.org/abs/1409.1556).
- K. He et al., [*Deep Residual Learning for Image Recognition*](https://arxiv.org/abs/1512.03385).
- G. Huang et al., [*Densely Connected Convolutional Networks*](https://arxiv.org/abs/1608.06993).
- A. Howard et al., [*Searching for MobileNetV3*](https://arxiv.org/abs/1905.02244).
- M. Tan, Q. Le, [*EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*](https://arxiv.org/abs/1905.11946).
- R. R. Selvaraju et al., [*Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*](https://arxiv.org/abs/1610.02391).
