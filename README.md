# Classification Fashion-MNIST avec PyTorch et Streamlit

Ce projet entraîne un réseau de neurones convolutif avec **PyTorch** sur le
dataset **Fashion-MNIST**, sauvegarde le meilleur modèle, puis l'expose dans
une interface **Streamlit**. L'entraînement comme l'inférence peuvent être
exécutés avec Docker.

Dataset de référence : [Zalando Research — Fashion-MNIST sur Kaggle](https://www.kaggle.com/datasets/zalando-research/fashionmnist).
Il contient 60 000 images d'entraînement et 10 000 images de test en niveaux de
gris. Kaggle fournit notamment une conversion CSV ; ce projet charge les mêmes
données dans leur format original avec `torchvision.datasets.FashionMNIST`, ce
qui évite d'exiger un compte ou une clé API Kaggle.

## Fonctionnalités

- téléchargement automatique des 60 000 images d'entraînement et 10 000 images
  de test Fashion-MNIST ;
- séparation reproductible entraînement/validation (90 % / 10 %) ;
- CNN à deux blocs convolutifs, BatchNorm, pooling et dropout ;
- sauvegarde du meilleur modèle selon l'accuracy de validation ;
- évaluation finale sur le jeu de test et historique JSON ;
- import d'image ou prise de photo dans Streamlit ;
- affichage de la classe prédite, de sa confiance et du top 3 ;
- détourage et inversion automatique des images sur fond clair ;
- simplification en silhouette et prédiction multi-échelle pour réduire l'écart
  entre les photos produit et les images 28 × 28 du dataset ;
- image Docker unique pour l'entraînement et l'application.

Les dix classes sont : T-shirt/haut, pantalon, pull, robe, manteau, sandale,
chemise, basket, sac et bottine.

## Modèle fourni

Le checkpoint `artifacts/fashion_mnist_cnn.pt` est déjà entraîné et directement
utilisable par l'application. L'entraînement de référence sur cinq époques a
obtenu **91,22 % d'accuracy en validation** et **90,74 % sur le jeu de test**.
Ces valeurs sont également consignées dans `artifacts/history.json`.

## Démarrage rapide avec Docker

Docker est le seul prérequis. À la racine du projet :

```bash
docker compose --profile training run --rm train
docker compose up --build app
```

La première commande télécharge Fashion-MNIST, entraîne le réseau pendant dix
époques sur CPU et crée `artifacts/fashion_mnist_cnn.pt`. Elle crée également
`artifacts/history.json` avec les métriques. La seconde commande ouvre
l'application sur [http://localhost:8501](http://localhost:8501).

Pour arrêter l'application :

```bash
docker compose down
```

Le dossier `artifacts` est monté dans les deux conteneurs : le service
`train` y écrit les poids et le service `app` les lit. Le dossier `data`, qui
contient le dataset téléchargé, est également conservé entre deux entraînements.

### Ajuster l'entraînement Docker

La commande du service peut être remplacée, par exemple pour trois époques :

```bash
docker compose --profile training run --rm train \
  python train.py --epochs 3 --batch-size 128 --device cpu \
  --data-dir /app/data --output /app/artifacts/fashion_mnist_cnn.pt
```

Sur une machine équipée de CUDA, l'entraînement local (`--device auto`) est
préférable : l'image Docker fournie utilise volontairement PyTorch CPU afin de
rester portable.

## Exécution locale

Python 3.11 ou 3.12 est recommandé.

```bash
python -m venv .venv
```

Sous PowerShell :

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
python train.py --epochs 10
streamlit run app.py
```

Sous macOS ou Linux, l'activation se fait avec
`source .venv/bin/activate`. Le script choisit automatiquement CUDA lorsqu'il
est disponible. Les paramètres sont consultables avec `python train.py --help`.

## Tests

Après l'installation des dépendances de développement :

```bash
pytest
```

Les tests vérifient la dimension de sortie du CNN, le recadrage des grandes
marges, les images transparentes, le chargement d'un checkpoint et la cohérence
des probabilités.

## Structure

```text
.
├── app.py                         # interface Streamlit
├── train.py                       # point d'entrée de l'entraînement
├── src/fashion_mnist/
│   ├── model.py                   # architecture du CNN et classes
│   ├── train.py                   # pipeline PyTorch
│   └── inference.py               # prétraitement et prédiction
├── tests/                         # tests unitaires
├── artifacts/                     # modèle et métriques générés
├── Dockerfile
└── compose.yaml
```

## Format du modèle

Le checkpoint contient le `state_dict`, les noms des classes, les statistiques
de normalisation, l'époque retenue et son accuracy de validation. L'application
peut donc reconstruire exactement le modèle sans dépendre du script
d'entraînement. Le chemin peut être remplacé avec la variable d'environnement
`MODEL_PATH`.

## Limites

Fashion-MNIST est constitué de petites silhouettes en niveaux de gris, et non de
photographies. Une photo réelle, encombrée ou contenant plusieurs vêtements peut
donc être mal classée même si le score Softmax est élevé. Pour un résultat plus
fiable, utilisez un seul vêtement centré, avec un fond uni et un fort contraste.
