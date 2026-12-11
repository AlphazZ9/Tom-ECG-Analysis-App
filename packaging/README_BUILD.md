# Applications autonomes (Windows / macOS)

Les collègues n'ont pas besoin d'installer Python : GitHub Actions fabrique
une application prête à lancer pour chaque système, à partir de
`packaging/ecg.spec` (PyInstaller) et du workflow
`.github/workflows/build-apps.yml`.

| Fichier téléchargé                    | Pour qui                              |
|---------------------------------------|---------------------------------------|
| `Tom-ECG-Analysis-Windows.zip`        | PC Windows 10 / 11 (64 bits)          |
| `Tom-ECG-Analysis-macOS-arm64.zip`    | Mac Apple Silicon (M1, M2, M3, M4...) |
| `Tom-ECG-Analysis-macOS-x86_64.zip`   | Mac Intel (avant fin 2020)            |

Sur Mac : menu Pomme > « À propos de ce Mac ». « Puce Apple M... » = arm64,
« Processeur Intel » = x86_64.

## Publier une nouvelle version

### Avant de publier

1. Le numéro de version est changé dans `ecg/__init__.py`, `setup.py`,
   `packaging/ecg.spec` (et ce fichier), et cette PR est **fusionnée**.
   Dans la même PR, `python -m tools.changelog --collect --version 6.2.5`
   a regroupé les fichiers de `changelog.d/` dans `CHANGELOG.md`, sous le
   titre de la version (et les a supprimés).
2. Sur <https://github.com/AlphazZ9/Tom-ECG-Analysis-App/commits/sync-local-work>,
   le commit le plus récent est bien cette fusion.

Le build vérifie de lui-même que le tag (`v6.2.5`) correspond à la version
écrite dans le code (tâche « Check the version ») : un tag posé sur un ancien
commit échoue en quelques secondes, sans rien publier. Il suffit alors de
supprimer la Release et le tag (voir plus bas), puis de recommencer.

### Méthode 1 : depuis le site GitHub (le plus simple)

1. Onglet **Releases** > **Draft a new release**.
2. **Choose a tag** : taper `v6.2.5`, puis **Create new tag: v6.2.5 on
   publish**.
3. **Target** : `sync-local-work`.
4. **Generate release notes**, puis **Publish release**.

Le workflow « Build apps » démarre (onglet **Actions**) et, environ
10 minutes plus tard, attache les trois zips à la Release.

### Méthode 1 bis : tag en ligne de commande

Depuis le dossier du projet, une fois le travail committé et poussé :

```bash
git tag v6.2.5          # numéro de version au format vX.Y.Z
git push origin v6.2.5
```

Le workflow « Build apps » démarre tout seul (onglet **Actions** du dépôt
GitHub). Comptez 10 à 20 minutes. À la fin, une **Release** `v6.2.5` est
créée dans l'onglet **Releases**, avec les trois zips attachés et des notes
de version générées automatiquement (modifiables ensuite sur GitHub).

Si une des trois plateformes échoue, les zips ne sont pas attachés : corriger,
puis supprimer la Release et le tag (sur GitHub : la Release > **Delete**,
puis onglet **Tags** > le tag > **Delete**), ou en ligne de commande supprimer et recréer le tag (`git tag -d v6.2.5`,
`git push origin :refs/tags/v6.2.5`, puis recommencer), ou choisir un
nouveau numéro.

### Méthode 2 : à la main (sans Release, pour tester)

Sur GitHub : onglet **Actions** > « Build apps » > **Run workflow** >
choisir la branche > **Run workflow**. Le bouton **Run workflow**
n'apparaît que lorsque `.github/workflows/build-apps.yml` est présent sur la
branche par défaut (`sync-local-work`) : fusionnez d'abord la PR qui
l'ajoute. Les zips apparaissent en bas de la
page du run, rubrique **Artifacts** (il faut être connecté à GitHub pour
les télécharger ; ils sont conservés 30 jours). Aucune Release n'est créée.

## Où les utilisateurs téléchargent

<https://github.com/AlphazZ9/Tom-ECG-Analysis-App/releases/latest>

Prendre le zip correspondant à son système dans la rubrique **Assets**.

## Installer et lancer

### Windows

1. Clic droit sur le zip > **Extraire tout...** (ne pas lancer depuis
   l'intérieur du zip).
2. Ouvrir le dossier `Tom ECG Analysis` et double-cliquer sur
   `Tom ECG Analysis.exe`. Le dossier `_internal` doit rester à côté de
   l'exe : déplacer le dossier entier, pas l'exe seul. Pour un raccourci :
   clic droit sur l'exe > **Afficher d'autres options** > **Envoyer vers** >
   **Bureau (créer un raccourci)**.
3. **Premier lancement** : l'application n'est pas signée, Windows
   SmartScreen affiche « Windows a protégé votre ordinateur ». Cliquer sur
   **Informations complémentaires**, puis **Exécuter quand même**. Cela n'est
   demandé qu'une fois. Un antivirus d'entreprise peut aussi la bloquer ou
   la mettre en quarantaine : voir avec le service informatique.

### macOS

1. Double-cliquer sur le zip : `Tom ECG Analysis.app` apparaît. Le glisser
   dans **Applications**.
2. **Premier lancement** : l'application n'est ni signée par un développeur
   Apple ni notarisée, macOS refuse donc de l'ouvrir par double-clic.
   - **Clic droit** (ou Ctrl + clic) sur l'app > **Ouvrir** > **Ouvrir**.
   - Sur macOS 15 (Sequoia) et plus récent, si ce bouton n'apparaît pas :
     essayer d'ouvrir l'app une fois, puis **Réglages Système** >
     **Confidentialité et sécurité**, descendre jusqu'au message sur
     « Tom ECG Analysis » > **Ouvrir quand même**, et confirmer avec le mot
     de passe du Mac.
   - Si macOS dit que l'app « est endommagée et ne peut pas être ouverte »
     (fréquent sur les Mac Apple Silicon pour une app téléchargée), ouvrir
     **Terminal** et taper :

     ```bash
     xattr -cr "/Applications/Tom ECG Analysis.app"
     ```

     puis relancer l'app normalement.
3. Le premier démarrage prend plus de temps (10 à 30 s) : macOS vérifie
   tous les fichiers. Les suivants sont plus rapides.

## Dépannage

### Vérifier l'application : `--self-test`

L'application sait se tester elle-même : bibliothèques, une détection de pics
sur un ECG synthétique, les processus de calcul parallèle et la fenêtre
principale (ouverte puis refermée). Chaque étape est notée OK ou FAIL avec
l'erreur ; rien n'est modifié. Le build GitHub lance ce test sur chacune des
trois applications avant de les publier.

- Windows (PowerShell, dans le dossier extrait) :

  ```powershell
  & ".\Tom ECG Analysis.exe" --self-test --report "$env:USERPROFILE\Desktop\self_test.txt"
  ```

  puis ouvrir `self_test.txt` sur le Bureau (l'exe n'a pas de console).
- macOS (Terminal) :

  ```bash
  "/Applications/Tom ECG Analysis.app/Contents/MacOS/Tom ECG Analysis" --self-test
  ```

Sans `--report`, le rapport va dans le dossier des journaux
(`%LOCALAPPDATA%\TomECG\Logs\self_test.txt`,
`~/Library/Logs/TomECG/self_test.txt`). Si le test passe mais que
l'application ne s'ouvre pas par double-clic, c'est le poste (antivirus,
droits) qui la bloque, pas l'application.

### Windows : « Failed to load Python DLL … python312.dll — Le module spécifié est introuvable »

Ce message vient du lanceur, avant que Python démarre : Windows ne trouve pas
`_internal\python312.dll` ou une DLL qu'elle charge. Le zip publié les
contient toutes (`python312.dll`, environ 6,9 Mo, et les DLL Visual C++ :
`VCRUNTIME140.dll`, `VCRUNTIME140_1.dll`, `MSVCP140.dll`, `ucrtbase.dll`,
`api-ms-win-*.dll`). Dans l'ordre :

1. **Le dossier est-il complet ?** `_internal\python312.dll` doit exister et
   faire environ 6,9 Mo. Sinon : supprimer le dossier, clic droit sur le
   zip > **Propriétés** > cocher **Débloquer** > **OK**, puis clic droit >
   **Extraire tout...**. Ne pas lancer l'exe depuis l'intérieur du zip, et
   déplacer le dossier entier, jamais l'exe seul.
2. **Un antivirus a-t-il retiré une DLL ?** Sécurité Windows > Protection
   contre les virus et menaces > **Historique de protection**. Un antivirus
   d'entreprise peut aussi mettre des fichiers en quarantaine sans prévenir :
   voir avec le service informatique.
3. **Version de Windows.** L'application demande Windows 10 ou 11 en
   64 bits (Python 3.12, qu'elle embarque, ne fonctionne pas sous Windows 7). Paramètres >
   Système > **Informations** : « Type du système » doit indiquer
   « Système d'exploitation 64 bits, processeur x64 ». Sur un PC à
   processeur ARM, Windows 11 est nécessaire (Windows 10 ARM ne lance pas les
   applications x64).
4. **Chemin.** Un dossier synchronisé (OneDrive « fichiers à la demande »)
   peut ne pas avoir téléchargé les DLL : extraire dans un dossier local, par
   exemple `C:\TomECG`.

Si rien de cela ne règle le problème, le lanceur en un clic
(`Lancer ECG.bat`) fait tourner la même application avec son propre Python,
installé au premier lancement (voir le README).

## Taille

- Windows : environ **230 Mo** une fois extrait, environ **100 Mo** pour le
  zip (mesuré sur un build local Windows, novembre 2026).
- macOS : du même ordre (non mesuré ici).

La taille vient surtout de NumPy, SciPy, scikit-learn, Matplotlib, pandas et
Tcl/Tk, embarqués dans l'application.

## Où sont les données de l'utilisateur

Comme avec la version Python, l'application range ses réglages, sessions,
base de données et modèle ML dans le dossier personnel (`~/.ecg_*`, soit
`C:\Users\<nom>\.ecg_*` sous Windows). Mettre à jour l'application (nouveau
zip) ne touche pas à ces fichiers.

## État des tests

- **Windows** : build testé localement (Python 3.12, PyInstaller 6.22) :
  l'application s'ouvre, un seul processus au repos, et les processus de
  calcul parallèle (délinéation des longs enregistrements) démarrent
  correctement depuis l'exe, sans relancer l'application en boucle.
- **Chaque build** (Windows, macOS arm64, macOS Intel) est lancé par le
  workflow avec `--self-test` (voir *Dépannage*) : une application qui ne
  démarre pas, à qui il manque une bibliothèque ou une DLL, fait échouer le
  build au lieu d'être publiée. Le workflow tourne aussi sur les pull
  requests qui touchent au packaging, au point d'entrée ou aux dépendances.
- **Suite de tests** : Windows, macOS (Apple Silicon) et Linux à chaque pull
  request (`.github/workflows/tests.yml`).
- **macOS (arm64 et Intel)** : le self-test couvre le démarrage ; reste à
  vérifier sur un vrai Mac à la première version : chargement d'un fichier,
  export Excel, et une longue analyse (calcul parallèle).
- Le Mac Intel est construit sur l'image GitHub `macos-15-intel` (l'image
  `macos-13` a été retirée par GitHub). L'app demande **macOS 14 (Sonoma)
  ou plus récent** (`LSMinimumSystemVersion` du spec) : sur ces images,
  numpy/scipy sont installés en version « Accelerate », qui exige macOS 14.
  Sur un Mac plus ancien, utilisez le lanceur `Lancer ECG.command`.

## Construire en local (développeurs)

```bash
python -m pip install -r requirements.txt pyinstaller
pyinstaller --noconfirm packaging/ecg.spec
```

Résultat dans `dist/` (`dist/Tom ECG Analysis/` sous Windows,
`dist/Tom ECG Analysis.app` sous macOS). `build/` et `dist/` sont ignorés
par git.

Icône : le chat rouge « narquois ». Les sources sont
`packaging/icon/icon.svg` (dessin complet, à partir de 64 px) et
`packaging/icon/icon-small.svg` (traits épais, 16 à 48 px). Après une
modification, régénérer tous les fichiers avec `python tools/build_icons.py`
(nécessite `pip install resvg-py pillow`) : `packaging/icon.ico`,
`packaging/icon.icns` (pris automatiquement par le spec) et
`ecg/ui/assets/` (icône de la fenêtre et de la barre des tâches).
