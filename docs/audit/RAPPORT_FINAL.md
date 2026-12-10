# Rapport final — audit et amélioration de Tom ECG Analysis

Période : 6 au 10 décembre 2026. Base : tag `v6.2.5` (branche `sync-local-work`).
Version préparée : **6.2.6**, non taguée. Branches dans l'ordre de fusion :
`feature/p1-5-self-test` → `feature/p3-2-breathing-exports` →
`feature/p2-hygiene-docs` → `feature/release-prep`. Les lots Lot 0 à P1-7 sont
déjà fusionnés dans `sync-local-work` (PR #42 à #48).

Ce rapport ne cite que des résultats obtenus en exécutant réellement les
commandes indiquées. Ce qui n'a pas pu être exécuté est dit comme tel
(section 8).

---

## 1. Résumé de l'état initial (v6.2.5)

- Application de bureau Python 3.12 / CustomTkinter d'analyse d'ECG de souris :
  détection des pics R (plusieurs détecteurs, dont un modèle appris), HRV
  temporelle, fréquentielle et non linéaire, intervalles PR/QRS/QT, époques,
  autonome, événements, arythmies, respiration (expérimentale), comparaison
  de segments, groupes, exports Excel / Prism / PDF / ZIP.
- ~63 700 lignes dans `ecg/` ; 1931 tests collectés ; lanceurs Windows
  (`Lancer ECG.bat`) et macOS (`Lancer ECG.command`) qui installent Python et
  les bibliothèques via uv ; applications PyInstaller construites par la CI
  sur tag.
- Pas de filet de non-régression des résultats scientifiques (aucun test ne
  comparait les résultats de l'application complète à une référence).
- CI : tests Windows et Linux sur PR ; rien sur macOS alors que deux des trois
  applications distribuées sont pour macOS ; aucune analyse statique en CI.
- Ruff (règles F, E9) : 232 erreurs (180 imports inutilisés, 25
  redéfinitions, 14 variables mortes, 12 noms indéfinis — ces derniers dus au
  `globals().update` de `theme.py`).
- Pas de CHANGELOG, de guide de dépannage, de doc des dépendances ni de
  procédure de désinstallation.

## 2. Problèmes identifiés

Classés par gravité (détails dans `docs/audit/PHASE3_CONCEPTION.md`).

| Gravité | Problème |
|---|---|
| Critique | Un fichier avec des échantillons manquants (NaN / inf) ne donnait **aucun pic** (P0-1) |
| Majeur | Détection entre ~250 et ~400 bpm : pics sur le bruit entre battements (14 % des RR < ½ médiane locale sur un enregistrement réel à 300 bpm) (P1-7, trouvé pendant la calibration) |
| Majeur | Erreurs inattendues avalées par des `except` silencieux, sans journal (P1-1, P1-3) |
| Majeur | Score de qualité du signal dépendant de la fréquence cardiaque (P1-2) |
| Majeur | « Analyze » ne calculait pas tous les modules ; l'utilisateur devait les lancer un par un (P1-6) |
| Majeur | Aucun test sur macOS ; aucune vérification que l'application construite démarre (P1-4, P1-5) |
| Mineur | Respiration absente des exports (P3-2) |
| Mineur | Graphiques vides muets sur l'étape manquante ; nom de fichier et note « Detectors agree » coupés à 1280 px (P2-1, P2-2) |
| Mineur | Règle de calcul incohérente entre vues (certaines se calculent seules, d'autres non, sans indication) (P2-3) |
| Mineur | `theme.py` en `globals().update` (illisible pour l'analyse statique), 232 erreurs ruff, prototype Qt mort dans l'arbre (P2-4, P2-5) |
| Mineur | PyWavelets utilisé (détecteur en ondelettes) mais non déclaré dans les dépendances |
| Mineur | Lanceur macOS : un Python avec Tk ≥ 9 casse CustomTkinter sans message clair (P2-7) |

## 3. Améliorations réalisées

| Lot | Contenu | PR / branche |
|---|---|---|
| Lot 0 | Golden master de l'application réelle (3 enregistrements synthétiques, tolérance relative 1e-6), test de fumée de tous les onglets, référence de performance | #42 |
| P0-1 | Trous NaN → zones de bruit automatiques, exclues de RR, HRV et respiration | #43 |
| P1-1 / P1-3 | Fichier `ecg.log`, gestionnaires d'erreurs inattendues, plus d'`except` qui masque un résultat | #44, #45 |
| P1-2 | Score de qualité indépendant de la FC (corrélation × battements non manqués × (1 − 2 × extra)) | #46 |
| P1-6 | **Analyze all** calcule tous les modules ; un second clic l'arrête | #47 |
| P1-7 | Seuil de détection rapporté à la proéminence du battement type sous ~450 bpm | #48 |
| P1-4 / P1-5 | `--self-test` (bibliothèques, détection, processus, fenêtre) exécuté sur chaque application construite ; tests sur macOS en CI | `feature/p1-5-self-test` |
| P3-2 | Respiration dans les exports (feuille Excel, lignes Metrics/Prism, rapport texte, figure ZIP, case Include), marquée expérimentale | `feature/p3-2-breathing-exports` |
| P2-1 à P2-7 | États vides, textes tronqués, règle de calcul unique, `theme.py` statique, ruff en CI, archive du prototype Qt, CHANGELOG, guides de dépannage, désinstallation, script de captures, contrôle Tk du lanceur macOS | `feature/p2-hygiene-docs` |
| Phases 5–7 | Doc des dépendances, PyWavelets déclaré et épinglé, version 6.2.6 ; correction d'un ralentissement d'Analyze all introduit par P2-3 ; golden qui dit où il bloque ; test de chronométrage fiabilisé ; ce rapport | `feature/release-prep` |

Résultats scientifiques modifiés, tous mesurés, documentés et validés par
toi avant fusion : P0-1 (fichiers à trous), P1-2 (score de qualité,
indicateur seulement), P1-7 (pics sous ~450 bpm). Aucun autre lot ne change
de résultat : le golden master est identique avant/après chacun.

## 4. Modifications apportées à l'architecture

Aucune refonte. Changements ciblés :

- `ecg/logging_setup.py` (journal), `ecg/selftest.py` (auto-test),
  `ecg/__main__.py` (`--self-test`, `--report`).
- `AnalyzeAllPipeline` : enchaînement des modules sur la boucle Tk, annulable.
- `FreshnessService.one_basis()` : la base de fraîcheur est calculée une fois
  par tick de l'interface (500 ms) au lieu d'une fois par lecture.
- `CanvasSlot.prerequisite` : texte d'état vide fourni par l'application
  (première étape manquante).
- `ContextStripMixin` : état (● ◆ ○ ◐) à côté de chaque bouton de calcul.
- `theme.py` : affectations explicites ; `ruff.toml` (F, E9).
- `tools/golden_snapshot.py`, `tools/perf_baseline.py`, `tools/screenshots.py`.
- `prototypes/qt_view` → `docs/archive/qt_view/`.

## 5. Améliorations UX/UI

- Un graphique vide dit d'abord ce qui manque : « Open a recording to
  start », puis « Find the R peaks first », puis son propre bouton ; 34
  messages « Click Analyze » → « Analyze all ».
- Nom de fichier coupé au milieu (mesure en pixels), nom complet au survol ;
  tient à 1280 × 800 (test de mise en page réel).
- Note « Detectors agree » renvoyée à la ligne au lieu d'être coupée.
- Une seule règle de calcul : les vues rapides (Epochs, Autonomic, Sliding
  sans LF/HF) se calculent à l'affichage (« Compute automatically », activé
  par défaut) ; chaque bouton de calcul montre l'état de son résultat.
- Analyze all en un clic, arrêtable.
- Erreurs visibles et journalisées (**⋯ → Open log folder**).

## 6. Optimisations de performances

`tools/perf_baseline.py --minutes 30` (30 min à 600 bpm, 18 017 pics), même
machine, exécutions entrelacées :

| | Analyze all | dont Intervals |
|---|---|---|
| Base `sync-local-work` (P1-6 + P1-7) | 58,8 – 60,6 s | 39,6 – 42,7 s |
| Branche avant correction | 61,5 – 66,9 s | 43,3 – 48,2 s |
| Même branche, étiquettes d'état coupées (diagnostic) | 59,4 – 60,7 s | 41,5 – 42,8 s |
| **Branche finale** | **57,9 – 58,1 s** | **40,3 – 40,6 s** |

Le ralentissement (~10 %) venait des étiquettes d'état de P2-3, qui
recalculaient la base de fraîcheur à chaque lecture deux fois par seconde. Il
est corrigé sans changer aucun état affiché. Les temps de Lot 0 (56,4 s) et
de P1-6 (53,3 s) ont été mesurés sur un autre worker et ne se comparent pas
directement à ceux-ci.

## 7. Résultats des tests réellement exécutés

Linux (Python 3.12, bibliothèques livrées `packaging/constraints.txt`, Xvfb).

| Vérification | Avant (v6.2.5) | Après (HEAD `feature/release-prep`) |
|---|---|---|
| Suite complète (même venv, même machine) | 1931 tests : 1850 passés, 81 ignorés, 0 échec (7 min) | 2033 tests : 1947 passés, 86 ignorés, 0 échec (9 min 45) |
| Golden master (3 enregistrements × 3 tests) | inexistant | 9/9 |
| Ruff F, E9 | 232 erreurs | 0 |
| Couverture `ecg` (suite complète, avant les derniers correctifs) | non mesurée | 76 % (33 377 instructions) |
| Liens et ancres Markdown (12 documents) | — | 0 cassé |
| Imports tiers vs dépendances déclarées | `pywt` non déclaré | tous déclarés |
| Environnement propre (venv neuf, install depuis requirements + constraints, hors dépôt) : `python -m ecg --self-test` | — | PASSED |
| Build PyInstaller dans l'environnement propre, `--self-test` de l'exécutable gelé, HOME vide | — | PASSED (293 Mo, `pywt` et `customtkinter` inclus) |
| CI `tests.yml`, run 48533432984 sur `feature/release-prep` : ruff | — | succès |
| — Windows, bibliothèques livrées | — | 1950 passés, 83 ignorés, 0 échec |
| — Linux, bibliothèques livrées | — | 1950 passés, 83 ignorés, 0 échec |
| — Linux, bibliothèques les plus récentes | — | 1949 passés, 82 ignorés, 2 xfail (écarts golden attendus), 0 échec |
| — **macOS (Apple Silicon), bibliothèques livrées** | aucun job | **1949 passés, 84 ignorés, 0 échec** — premier passage vert |

Modules les moins couverts : `dialogs.py` 12 %, `navigation_controller.py`
17 %, `app_async.py` 28 %, `plot_controller.py` 36 %.

**CI macOS : de « annulée sans trace » à verte.** Les deux premiers passages
s'arrêtaient à 42 % et étaient annulés à 30 min sans sortie. En mode verbeux
avec vidage des piles, la cause est apparue : sous Tk aqua, `update()` sur une
fenêtre racine de test **masquée** (`withdraw()`) ne rend jamais la main, dans
le code C de Tk, hors d'atteinte du timeout par signal. L'application ne masque
jamais sa fenêtre principale : ce sont les tests. Corrections (tests et CI
uniquement) : sur macOS, `tests/conftest.py` neutralise `withdraw()` pour la
suite (vérifié sous Linux en forçant le même correctif : 1891 passés, 0 échec) ;
pytest-timeout en mode `thread` (300 s) sur macOS, qui arrête un test bloqué
en C avec ses piles au lieu d'un job vide. Le test des colonnes Poincaré
demande un écran de 1540 px ; celui du runner macOS fait 1024 px : il y est
ignoré avec cette raison affichée (vérifié sur un Xvfb 1024 × 768).

Un test de chronométrage préexistant (`test_fast_dfa::test_faster`) échouait
environ 1 fois sur 3. Il compare maintenant le meilleur de 3 exécutions (même
critère, 6/6 vert ensuite).

## 8. Problèmes non résolus et limitations

1. **macOS, ce que la CI ne couvre pas** : la suite passe sur macOS Apple
   Silicon, mais avec des fenêtres de test visibles et un écran de 1024 px ;
   le test des colonnes Poincaré n'y tourne pas. Aucun essai sur macOS Intel.
2. **Lanceur macOS et contrôle Tk ≥ 9** testés seulement avec des `uv` /
   `python` simulés, pas sur un Mac.
3. **Applications construites (`build-apps.yml`)** : ne se lance que sur PR ou
   tag ; le self-test des trois applications (Windows, macOS ARM, macOS Intel)
   n'a tourné que sous Linux ici.
4. **Captures du guide** obsolètes depuis P2 ; à refaire avec
   `tools/screenshots.py` sur un de tes enregistrements.
5. **Respiration** : expérimentale ; sur l'enregistrement synthétique, 41
   respirations détectées pour un générateur réglé à 2,5 Hz, écart non
   expliqué.
6. Couverture faible des dialogues et de la navigation (tests manuels
   nécessaires).
7. Pyright : 912 erreurs, non en CI (inchangé).

**Décisions qui te reviennent :**
- format de la feuille *Breathing (experimental)* et son inclusion dans le PDF (P3-2) ;
- ouvrir les PR dans l'ordre de la section 9, puis pousser le tag `v6.2.6` ;
- refaire les captures sur ton enregistrement.

## 9. Structure finale du projet

```
Lancer ECG.bat / Lancer ECG.command   lanceurs (uv, Python 3.12)
ecg/            application (core/, io/, ui/, experimental/, selftest.py, logging_setup.py)
tests/          ~2030 tests (core/, io/, ui/, golden/, experimental/)
tools/          golden_snapshot, perf_baseline, screenshots, breath_bench, quality_calibration, build_icons
packaging/      ecg.spec (PyInstaller), constraints.txt (versions livrées), icônes, README_BUILD.md
docs/           USER_GUIDE, METHODS/METHODES, DEVELOPMENT, DEPENDENCIES,
                TROUBLESHOOTING/DEPANNAGE, GLOSSAIRE_VARIABLES, screenshots/, archive/, audit/
.github/workflows/  tests.yml (ruff, Windows, macOS, Linux ×2), build-apps.yml
README.md / README.fr.md / CHANGELOG.md / requirements.txt / setup.py / ruff.toml
```

Ordre des PR vers `sync-local-work` :
`feature/p1-5-self-test` → `feature/p3-2-breathing-exports` →
`feature/p2-hygiene-docs` → `feature/release-prep`.

## 10. Procédure d'installation et de lancement

- **Utilisateur, application prête** : télécharger le ZIP de la page Releases
  (Windows, macOS Apple Silicon, macOS Intel), décompresser, lancer
  *Tom ECG Analysis*. Premier lancement macOS : clic droit → Ouvrir
  (Gatekeeper, voir `docs/DEPANNAGE.md`).
- **Utilisateur, depuis les sources** : double-clic sur `Lancer ECG.bat`
  (Windows) ou `Lancer ECG.command` (macOS) ; le premier lancement installe
  Python 3.12 et les bibliothèques (quelques minutes), les suivants sont
  immédiats.
- **Vérifier une installation** : `Tom ECG Analysis --self-test` (ou
  `python -m ecg --self-test`) ; code de sortie 0 et `SELF-TEST PASSED`.
- **Développeur** : `pip install -r requirements.txt -c packaging/constraints.txt`
  puis `python -m ecg` ; tests `python -m pytest` (Xvfb sous Linux).
- **Désinstaller** : section *Désinstaller* de `README.fr.md`.
- **Publier** : pousser le tag `v6.2.6` ; `build-apps.yml` construit, auto-teste
  et publie les trois applications (`packaging/README_BUILD.md`).

## 11. État de préparation à la livraison

| Critère | État |
|---|---|
| Résultats scientifiques sous contrôle (golden, changements validés) | ✔ |
| Suite complète verte sous Linux | ✔ (section 7) |
| Windows (CI) | ✔ |
| macOS (CI) | ✔ depuis le run 48533432984 (Apple Silicon) |
| Application gelée qui démarre et calcule (Linux, env propre) | ✔ |
| Dépendances déclarées, épinglées, documentées | ✔ |
| Version cohérente (6.2.6 dans le code, la spec, les README, le CHANGELOG) | ✔, tag à pousser |
| Documentation (README, guide, méthodes, dev, dépendances, dépannage, changelog) | ✔, captures à refaire |
| Décisions en attente (P3-2, captures) | ✘ |

**Statut : EN COURS DE VALIDATION.**

Pour passer à **PRÊT POUR BÊTA** : self-test des applications construites par
`build-apps.yml` sur les trois plateformes (il tourne à l'ouverture des PR),
lanceur macOS essayé une fois sur ton Mac, décision sur le format P3-2.
