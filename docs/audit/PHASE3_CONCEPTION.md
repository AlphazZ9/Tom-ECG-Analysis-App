# Phase 3 — Conception (à valider avant toute implémentation)

Base : `sync-local-work` @ v6.2.5. Décisions utilisateur : 1 recommandé, 2a,
3 ajouter, 4 à définir précisément, 5 archiver, 6 refactor opportuniste (UI d'abord).

Principe commun : chaque lot = une PR vers `sync-local-work`, précédée de ses
tests ; les résultats scientifiques ne changent que là où c'est l'objet du lot
(et c'est alors mesuré et documenté).

---

## Lot 0 — Filet de sécurité (avant tout le reste)

**0.1 Golden master** — `tests/golden/`
- 3 enregistrements de référence générés de façon déterministe (graine fixe) :
  synthétique propre 600 bpm (120 s), synthétique bruité avec 2 artefacts,
  `bench.mat` tronqué à 5 min si sa licence permet de le versionner, sinon un
  3ᵉ synthétique à 350 bpm.
- `tools/golden_snapshot.py` exécute le pipeline *core* sans UI (détection →
  `analyse_core` → epochs → autonome → intervalles → arythmies → respiration)
  et écrit un JSON : nb de pics, RR moyen/SD, HRV temporel et fréquentiel,
  intervalles PR/QRS/QT médians, nb d'événements par type, nb de respirations.
- `tests/golden/test_golden.py` compare à `tests/golden/*.json` avec tolérance
  relative 1e-6 (exact sauf bruit flottant). Toute variation = test rouge ; on
  la régénère seulement volontairement (`--update`), le diff JSON est versionné
  dans la PR → traçabilité de chaque changement de résultat.

**0.2 Smoke test des onglets** — `tests/ui/test_tabs_smoke.py`
- charge un synthétique, Analyze, ouvre chaque onglet via `app.tabs`, vérifie
  qu'aucune exception Tk n'est levée et que les états vides ont un texte.

**0.3 Référence de performance** — `tools/perf_baseline.py` (temps par module,
non bloquant en CI, imprimé dans la PR).

---

## P0-1 — Trous NaN → zones de bruit automatiques (décision 1)

Constat : un NaN rend tout le signal NaN après `normalize`, 0 pic, message vert.

Nouveau module `ecg/core/gaps.py` (pur numpy, testable seul) :
```
find_gaps(x, fs, min_s=0.0) -> list[(i0, i1)]          # runs de NaN/±inf
fill_for_filtering(x, gaps) -> np.ndarray               # interpolation linéaire
gap_regions(gaps, fs, margin_s) -> list[dict]           # {t_start,t_end,note,auto}
```
Flux dans `signal_controller.load_raw_only` :
1. `find_gaps` sur le signal brut. Aucun trou → chemin actuel inchangé (golden
   identique).
2. Si trous : signal rempli **uniquement** pour filtrer/détecter ; la
   normalisation se fait sur les échantillons valides.
3. Chaque trou + marge (= demi-longueur du plus long filtre, ~50 ms) devient une
   zone de bruit `{t_start, t_end, note: "Missing samples", auto: True}` dans
   `analysis.noise_regions`.
4. Les pics tombant dans une zone auto sont supprimés ; `noise_breaks()` exclut
   déjà les RR qui chevauchent → **aucune valeur interpolée n'entre dans les
   résultats** (HRV, intervalles, respiration — `respiration` ignore déjà le bruit).
5. Statut orange : « 2 gaps (1.0 s missing) marked as noise ». Signal 100 % NaN
   → erreur rouge explicite, pas d'analyse.
6. Les zones `auto` sont affichées comme les autres mais avec une teinte
   distincte ; on peut les supprimer à la main (traçable, undo existant).
   Sauvegardées en session avec le flag `auto`.

À vérifier pendant l'implémentation : base de temps des zones quand une fenêtre
d'analyse/crop est active (les zones sont en temps absolu du fichier aujourd'hui ;
je le confirmerai par un test).

Risque de régression : faible (chemin sans NaN inchangé, prouvé par le golden).

---

## P1-1 — Journal et erreurs non masquées

`ecg/logging_setup.py` :
- `RotatingFileHandler` 5 × 1 Mo ; dossier : macOS `~/Library/Logs/TomECG`,
  Windows `%LOCALAPPDATA%\TomECG\Logs`, Linux `~/.local/state/tomecg/logs`.
- Niveau INFO fichier, WARNING console ; en-tête : version, OS, Python, Tk.
- `sys.excepthook`, `threading.excepthook`, `Tk.report_callback_exception` →
  log complet + boîte « Une erreur inattendue s'est produite — détails dans le
  journal » (une fois par minute max pour ne pas spammer).
- Menu ⋯ : « Open log folder ».
- Appelé en tout premier dans `ecg/__main__.main()`.

**P1-3 except silencieux** : les 22 `except …: pass` sont revus un par un ;
chacun devient soit `log.debug(..., exc_info=True)` (cas attendus, ex. widget
détruit), soit un message visible (cas `metric_table.py:296` « RR mean »
abandonné). Liste et décision par cas dans la PR.

---

## P1-2 — Nouveau score de qualité (décision 4, définition précise)

Défaut actuel : `ratio = n_battements / (durée × 500 bpm)` pénalise toute FC ≠
500 bpm (324 bpm → 64 % « fair » sur un bon signal).

**Définition proposée** (indépendante de la fréquence cardiaque) :

Sur la fenêtre d'analyse de durée *D*, zones de bruit/trous de durée totale *N* :

| Terme | Définition | Rôle |
|---|---|---|
| Couverture *C* | `(D − N) / D` | part analysable |
| Morphologie *M* | médiane de `beat_corr` (Pearson de chaque battement avec le gabarit), bornée [0, 1] | forme stable |
| Complétude *K* | `1 − T_manq / (D − N)` où `T_manq = Σ (RR − m)` sur les RR > 1,6 × *m*, *m* = médiane glissante de 15 RR, RR hors zones de bruit | battements manqués |
| Extras *E* | part des RR < 0,5 × *m* | faux positifs |

**Score = round(100 × M × K × (1 − E))**, affiché avec la couverture à part :
« Signal quality 92 % · 97 % analysable ». La couverture n'entre pas dans le
score : un tracé excellent avec une zone de bruit marquée reste « bon » ;
l'utilisateur voit séparément ce qui a été exclu.

Avant Analyze (pas de `beat_corr`) : *M* calculé directement sur ≤ 300
battements répartis (gabarit médian, ±40 ms) — même formule, plus de fallback
basé sur le CV du RR (qui pénalisait l'arythmie sinusale physiologique).

Seuils : « good » ≥ 80, « fair » ≥ 50 — **à calibrer** : je mesurerai le score
sur des synthétiques 300/450/600/700 bpm, à 3 niveaux de bruit et avec 1 %, 5 %
de battements manqués, plus `bench.mat`, et je joindrai le tableau à la PR. Les
seuils finaux te seront soumis avant merge.

Le score n'est qu'un indicateur affiché et exporté (« Signal quality N % ») ;
il ne modifie aucun calcul. L'export ajoute « Analysable N % ». Documenté dans
METHODS + CHANGELOG.

**Implémenté (PR P1-2), deux écarts issus de la calibration, à valider :**
*M* = **moyenne** (et non médiane) des r — quand le détecteur prend une bosse
de bruit entre chaque battement (cas trouvé à 300 bpm), la médiane tombait
au hasard à 0,25 ou 0,99 ; et **(1 − 2E)** au lieu de (1 − E) — un pic en
trop fausse deux RR ; avec (1 − E), 14 % de faux pics restaient « good ».
*M* est toujours calculé sur ≤ 300 battements des pics actuels (aussi après
Analyze), donc le score ne saute plus au clic Analyze. Pas de CHANGELOG dans
le dépôt (prévu en P2) : documenté dans METHODS / METHODES / GLOSSAIRE /
USER_GUIDE.

---

## P1-6 — « Analyze all » calcule vraiment tout (décision 2a)

Chaîne en arrière-plan, après le *core* actuel (ordre vérifié par le golden
master : Events calculé avant Intervals est marqué « out of date » dès que les
intervalles sont mesurés) :

| Étape | Fonction existante | Temps (30 min, bench.mat) |
|---|---|---|
| Core (détection + HRV) | `_run_analysis` | 3,1 s |
| Time course | `_recompute_time_mode` | 4,2 s |
| Autonomic | `_compute_autonomic` | ~0,3 s (à remesurer) |
| Morphology & intervals | `_run_intervals` | 18,8 s |
| Events (après Intervals : la classification utilise les PR) | `run_arrhythmia_analysis` | 1,7 s |
| Breathing (expérimental) | `_run_breathing` | à mesurer |

Conception :
- Nouveau `ecg/ui/pipeline.py` : `AnalyzeAllPipeline(steps)` séquentiel, chaque
  étape = callable qui démarre le job existant et rappelle `next()` dans son
  `_done`. Pas de nouveau thread pool : on réutilise les workers existants
  (`run_busy` / `_worker`), donc mêmes garde-fous de fraîcheur (`_basis_moved`).
- Barre de statut : « Analyze all — 3/6 Events… » ; bouton Cancel (arrêt entre
  deux étapes, résultats déjà faits conservés et marqués à jour).
- Une étape en échec n'arrête pas la chaîne : elle est signalée (orange + log),
  le bilan final liste « 5/6 done, Breathing failed (see log) ».
- Un réglage dans Settings « Analyze all includes: ☑ Intervals ☑ Breathing »
  pour qui veut un Analyze rapide (défaut : tout coché, conformément à 2a).
- Les boutons individuels de chaque onglet restent (recalcul local).

Risque : moyen (enchaînement asynchrone). Tests : chaîne complète sur
synthétique, annulation au milieu, étape qui lève, changement de fichier pendant
la chaîne (résultat jeté).

**Implémenté (PR P1-6).** Le bouton d'annulation est le bouton « Analyze all »
lui-même, qui affiche « Stop » pendant la chaîne (pas de nouveau bouton dans
l'en-tête). Une étape déjà à jour pour ces pics est sautée. Pendant la chaîne,
Events et Epochs ne changent plus d'onglet (l'utilisateur reste où il est) ;
lancés seuls depuis leur onglet, inchangés. Rolling (Sliding) et Event-locked
ne font pas partie de la chaîne (paramètres propres à chaque étude). Mesure
30 min à 600 bpm : 53,3 s pour toute la chaîne en un clic (core 9,8 ; epochs
0,5 ; autonomic 0,2 ; intervals 36,7 ; events 2,1 ; breathing 2,2), contre
56,4 s étape par étape au Lot 0.

---

## P1-7 — Détection sous ~450 bpm (trouvé pendant la calibration P1-2)

Cause : le seuil = fraction × médiane des proéminences de **tous** les
candidats. Sous ~450 bpm la recherche trouve une bosse de bruit dans la
plupart des RR ; ces candidats sont majoritaires, la médiane tombe au niveau
du bruit (300 bpm : 0,28 contre ~11,6 pour les R) et le bruit passe le seuil.

Correctif (`detection.py`, `_dominant_candidates` / `_beat_reference`) : la
référence est la médiane de la population des battements — candidats les plus
grands à ± 200 ms, puis tous ceux d'au moins la moitié de leur médiane. Seuil
et fenêtres de 30 s inchangés. Au-dessus de ~450 bpm c'est la même médiane
qu'avant.

Mesures (seuil 0,5) : synthétiques 250–400 bpm × 3 bruits → nombre exact
(avant 1,2–2,7× trop) ; 450–800 bpm identiques ; 1932M.mat (300 bpm)
32 994 → 27 844 pics, RR courts 13,7 → 0,1 %, RR longs 0,7 → 0 % ; 247
Baseline .smr (327 bpm) 1 785 → 1 641, RR courts 4,8 → 0,1 %, longs 4,0 → 0 % ;
Stim BNST 1146 F et les 4 golden : pics identiques. Score qualité : 1932M
56 → 95, 247 Baseline 64 → 98. Coût : `_local_reference_proms` 0,61 → 0,80 s
sur 40 000 candidats (une fois par jeu de candidats, mis en cache).

**Change des résultats scientifiques (pics) sous ~450 bpm : à valider.**

---

## P1-4 / P1-5 — CI macOS et `--self-test`

**Implémenté (PR P1-4/P1-5).**
- `ecg/selftest.py` + `python -m ecg --self-test [--report PATH]` (aussi l'exe
  et l'app macOS) : bibliothèques, détection sur un ECG synthétique 600 bpm
  (±2 %), deux processus `spawn` (relancent l'exécutable gelé), fenêtre
  principale ouverte puis fermée. Code 0/1, rapport OK/FAIL par étape (dans
  le dossier des journaux par défaut : l'exe Windows n'a pas de console).
- `build-apps.yml` : self-test sur les trois builds (Windows via
  `Start-Process`, macOS avec chien de garde de 5 min) ; le workflow tourne
  aussi sur les PR qui touchent au packaging / point d'entrée / dépendances.
- `tests.yml` : job `macos-15` (image `macos-14` retirée par GitHub) ;
  `pytest-timeout` (dépendance de test seulement, `PYTEST_TIMEOUT=600`) sur
  tous les jobs.
- README_BUILD : section Dépannage (self-test, erreur « Failed to load Python
  DLL … python312.dll » signalée sur un PC Windows : le zip 6.2.5 contient bien
  la DLL et les runtimes VC++ ; causes côté poste — extraction incomplète,
  antivirus, Windows 7 / ARM, OneDrive). Le self-test ne peut pas attraper
  cette erreur sur le poste de l'utilisateur (elle survient avant Python), il
  garantit que le build publié démarre.
- Vérifié localement : build PyInstaller Linux, `--self-test` OK en 7 s
  (frozen=True, workers spawn compris).

---

## P3-2 — Respiration dans les exports (décision 3)

- Excel : feuille « Breathing (experimental) » — en-tête d'avertissement, réglages
  (bande, blank, k, subtract), puis une ligne par respiration (t, intervalle,
  amplitude, doute/bruit) et un résumé (fréquence médiane, CV, n exclus).
- Rapport : section « Breathing — experimental » avec le résumé et le tracé ;
  absente si la respiration n'a pas été calculée.
- `metric_table` : module `breathing` avec statut, pour que le Group et le
  rapport le voient (lignes marquées *experimental*).
- Via `export.py build_and_write` existant ; tests sur la présence/absence de la
  feuille et le contenu.

**Implémenté (PR P3-2), format à valider.** `ecg/io/breathing_export.py` construit
une seule fois ce qui sort (réglages, résumé, une ligne par respiration — les
colonnes du CSV de l'onglet, partagées) ; lu par :
- Excel : feuille « Breathing (experimental) » (avertissement, État, Réglages,
  Résumé valeur/unité, puis le tableau par respiration) et une ligne « Breathing »
  sur la Cover ;
- `metric_table` : lignes `breathing.*` (module `breathing`, Note
  « experimental… », état de l'onglet Breathing) → feuille Metrics, Prism ;
- rapport texte : bloc « BREATHING — EXPERIMENTAL [état] » ;
- ZIP : figure `10_breathing_experimental` (la vue de l'onglet telle qu'affichée) ;
- onglet Report : la ligne Breathing a sa case Include (cochée par défaut si
  trouvée sur les pics actuels ; décochée, « Breathing (experimental) (…) » dans
  « left out »).
Pas dans le PDF d'une page (pas de place sans refaire sa mise en page) : à
décider. L'export ne change aucun calcul de respiration.


---

## Hygiène et refactor (décisions 5 et 6)

- `prototypes/qt_view` → `docs/archive/qt_view/` + README de 3 lignes
  (pourquoi archivé, date, dernier commit actif).
- Refactor opportuniste UI d'abord : uniquement les fonctions touchées par les
  lots ci-dessus (`load_raw_only`, `update_signal_quality`, `_run_analysis`,
  fonctions d'export respiration), découpées en sous-fonctions nommées sans
  changement de comportement, golden + smoke verts avant/après. Pas de grande
  refonte de `_build_compare_segments` etc. dans ce cycle.
- `theme.py` : constantes statiques à la place de `globals().update`.
- ruff (règles F, E9) en CI, imports inutilisés retirés par lot.

**Fait (PR P2-x).** Archive `docs/archive/qt_view/` ; `theme.py` sans
`globals().update` (affectations explicites, test des noms) ; `ruff.toml`
(F, E9), 191 corrections automatiques + variables mortes retirées à la main,
job « Lint (ruff) » en CI ; `CHANGELOG.md` ; `docs/TROUBLESHOOTING.md` /
`docs/DEPANNAGE.md` (journal, auto-test, Gatekeeper, Tcl/Tk, trous, réglages) ;
section Désinstaller des deux README ; `tools/screenshots.py` (reprend les
captures du guide depuis la vraie application ; un test vérifie que sa liste
couvre celles du guide). Pyright : 912 erreurs avant comme après sur `ecg` (le
gain attendu de `theme.py` est nul, pyright n'est pas en CI).

**P2-1 / P2-2 / P2-3 (PR P2-x).** États vides : un graphique vide dit
d'abord ce qui manque (« Open a recording to start », « Find the R peaks
first »), puis son propre bouton ; 34 messages « Click Analyze » → « Analyze
all ». Pastille fichier : police UI, coupure au milieu mesurée en pixels,
nom complet au survol, largeur gardée à 1280 px (la zone de progression cède
d'abord) ; note « Detectors agree » renvoyée à la ligne ; test de mise en page
réel à 1280 × 800. Règle de calcul : Epochs (0,5 s), Autonomic (0,2 s) et
Sliding sans LF/HF calculés à l'affichage si manquants ou périmés
(« Compute automatically », activé par défaut, remplace « Auto-run after
analysis » ; jamais pendant Analyze all ni avant le core) ; chaque bouton de
calcul est suivi de l'état de ce qu'il calcule (● ◆ ○ ◐). Compare segments
n'a pas de suivi de fraîcheur : son bouton n'a pas d'état. Aucun résultat
changé (golden identique).

---

## Ordre et livrables

| # | PR | Contenu | Validation demandée |
|---|---|---|---|
| 1 | Lot 0 | golden, smoke, perf | — |
| 2 | P0-1 | trous NaN | base de temps des zones |
| 3 | P1-1/P1-3 | journal, except | liste des except modifiés |
| 4 | P1-2 | score qualité | **seuils finaux** |
| 5 | P1-6 | Analyze all | — |
| 5b | P1-7 | détection sous ~450 bpm | **pics changés sous 450 bpm** |
| 6 | P1-4/P1-5 | CI macOS + `--self-test` | — |
| 7 | P3-2 | respiration exports | format de la feuille |
| 8 | P2-x | états vides, textes tronqués, theme, hygiène, archive, docs | — |

Phases 5–7 : chaque PR montre golden avant/après, suite complète, couverture ;
CHANGELOG et USER_GUIDE mis à jour dans la PR concernée ; rapport final en 12
sections à la fin.
