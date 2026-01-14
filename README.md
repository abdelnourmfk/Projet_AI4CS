# Autoencodeur pour la détection d'anomalies dans des logs

Petit projet didactique qui entraîne un autoencodeur dense sur des commandes de logs synthétiques et détecte les anomalies par l'erreur de reconstruction.

## ✨ Présentation rapide
- **Vectorisation** : représentation one-hot par commande (vocabulaire).
- **Modèle** : autoencodeur dense (ex. Dense(64) → Dense(32) → Dense(64) → Dense(input_dim)).
- **Seuil** : calculé comme le 95e centile des MSE sur les données d'entraînement.
- **Comportement** : jetons inconnus marqués comme anomalie ; anomalies détectées si MSE > seuil.
- **UI** : interface Streamlit pour tester des fichiers, visualiser les MSE, et charger des fichiers de modèle/vocab/seuil en session.

---

## 🚀 Démarrage rapide (Windows PowerShell)
1. Créer et activer l'environnement virtuel
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Installer les dépendances
```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

3. Lancer les tests
```powershell
python -m pytest -q
```

4. Entraîner un modèle simple (sauvegarde dans `models/`)
```powershell
python -m src.train --out-dir models --epochs 20
```

5. Détecter des anomalies dans un fichier (une commande par ligne)
```powershell
# exemple de fichier
Set-Content -Path sample_logs.txt -Value "cmd0`ncmd1`ncmd_bad"

# lancer la détection
python -m src.detect models/autoencoder.keras models/vocab.json models/threshold.npy sample_logs.txt
```

6. Lancer l'interface Streamlit
```powershell
streamlit run src/streamlit_app.py
```

---

## 🧰 Scripts utiles
- PowerShell
```powershell
& .\scripts\run-streamlit.ps1    # lance l'UI (port 8502 par défaut)
& .\scripts\run-streamlit.ps1 -Port 8600    # optionnel : changer le port
```
- Bash / macOS
```bash
./scripts/run-streamlit.sh 8502
```
- Windows batch
```bat
scripts\run-streamlit.bat 8502
```

---

## 🐳 Docker
Construire et exécuter l'image (mappe le port 8502 par défaut)
```powershell
docker build -t autoencoder-ui:local .
docker run -p 8502:8502 autoencoder-ui:local
```

---

## ✅ Fonctionnalités UI (actuelles)
- Chargement optionnel en session des fichiers **modèle** (`.keras`), **vocabulaire** (`.json`) et **seuil** (`.npy`). Les fichiers uploadés remplacent les valeurs par défaut pour la session.
- Option **Auto-run** pour relancer automatiquement la détection à chaque changement d'entrée.
- Visualisations : histogramme des MSE avec marqueurs de seuils et boxplot.
- Tableau des résultats coloré (rouge = anomalie, vert = OK).

---

## 📂 Organisation du projet et rôle des fichiers
Voici un résumé des fichiers et dossiers présents dans le dépôt et leur rôle.

**Racine du dépôt**
- `Dockerfile` : instructions pour construire l'image Docker de l'UI.
- `requirements.txt` : dépendances Python du projet.
- `pytest.ini` : configuration de pytest.
- `sample_logs.txt` : exemple de fichier de logs (une commande par ligne).

**Dossier `data/`**
- `normal_logs.txt` : exemples de commandes considérées normales pour l'entraînement.
- `injected_anomalies.txt` : exemples de commandes étiquetées comme anormales pour tests.

**Dossier `models/`**
- `autoencoder.keras` : modèle Keras entraîné (fichier binaire sauvegardé).
- `vocab.json` : dictionnaire mapping commande → index (utilisé pour vectoriser).
- `threshold.npy` : valeur numérique du seuil (MSE) utilisée pour décider si un échantillon est anormal.

**Dossier `scripts/`**
- `run-streamlit.ps1`, `run-streamlit.sh`, `run-streamlit.bat` : scripts pour lancer l'UI sur différentes plateformes.

**Dossier `src/` (logique applicative)**
- `__init__.py` : module package init.
- `vectorize.py` : fonctions pour construire le vocabulaire et convertir les lignes de logs en vecteurs (one-hot ou encodings).
- `autoencoder.py` : définition du modèle d'autoencodeur (construction, compilation, éventuellement fonctions utilitaires liées au modèle).
- `train.py` : script d'entraînement : charge les données, entraîne l'autoencodeur, calcule le seuil (95e centile des MSE) et sauvegarde `models/autoencoder.keras`, `models/vocab.json`, `models/threshold.npy`.
- `detect.py` : script CLI pour charger modèle + vocab + threshold et détecter anomalies dans un fichier d'entrée.
- `streamlit_app.py` : application Streamlit pour charger des fichiers, exécuter la détection et afficher les visualisations et résultats.
- `utils.py` : fonctions utilitaires partagées (affichage, calculs de MSE, helpers de parsing, etc.).

**Dossier `tests/`**
- `test_vectorize.py` / `test_vectorize_fast.py` : tests unitaires pour la vectorisation et le vocabulaire.
- `test_autoencoder.py` : tests pour le modèle (forme des sorties, perte, etc.).
- `test_detect.py` / `test_detect_cache.py` : tests pour la détection (résultats, cache, gestion d'erreurs).
- `test_end_to_end.py` : scénario end-to-end entraînement → détection.
- `test_streamlit_app.py` / `test_streamlit_uploads.py` : tests liés à l'UI Streamlit (comportement des uploads, rendu des éléments).

---

## 💡 Conseils et bonnes pratiques
- Pour une installation légère : utilisez `tensorflow-cpu` si vous n'avez pas de GPU.
- Vous pouvez améliorer la robustesse en ajoutant explicitement un jeton `UNK` pour les tokens inconnus au moment de la vectorisation.
- Les hyperparamètres (taille des couches, batch size, epochs) se règlent dans `src/train.py`.

---

## 🧪 CI
Un workflow GitHub Actions est prévu (`.github/workflows/ci.yml`) : il installe les dépendances et exécute les tests sur push et PR.

---

## 🙋 Contribution & Licence
- Contributions bienvenues via issues et PRs.
- Aucune licence explicite dans le dépôt (ajoutez un `LICENSE` si vous souhaitez en fixer une).

---

Si vous voulez, je peux :
- Traduire aussi les commentaires et docstrings dans le code en français ✅
- Ajouter des exemples d'utilisation plus détaillés ou des notebooks ✅
- Ajouter un fichier `CONTRIBUTING.md` et `LICENSE` ✅

> Dites-moi ce que vous préférez : je peux appliquer les changements directement au dépôt ou vous fournir les modifications à valider.

