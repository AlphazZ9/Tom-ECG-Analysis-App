# Journal des corrections de fiabilité

Une entrée par correction de la phase 3 : ce qui change, et le tableau avant / après.

Pour chaque correction :

1. corriger un seul problème ;
2. lancer `python -m tools.reliability_benchmark --compare` et coller son tableau ici ;
3. relancer les deux enregistrements réels (`--recording FICHIER --channel BIP`) et noter ce qui change ;
4. signaler à part tout changement des RR, de la VRC ou de la classification des événements ;
5. retirer la marque « échec attendu » du test corrigé (`tests/reliability/test_known_defects.py`) ;
6. lancer `--update`, et `python tools/golden_snapshot.py --update` si la référence de l'app change.

Ordre validé : C1, C3, C2, C4, C5, C6. Tolérance validée : ± 5 ms, avec ± 10 ms à côté.
Borne basse de LF : 0,4 Hz, vérifiée dans l'article ; seule la référence citée est à corriger (I4).

## État initial (2026-12-24, commit cadb0c5)

Signaux synthétiques : voir [FIABILITE_REFERENCE.md](FIABILITE_REFERENCE.md).

Enregistrements réels entiers, voie BIP, 2 000 Hz, réglages par défaut. Il n'y a pas d'annotation : ces
valeurs sont une photographie, pas un score.

| Fichier | Méthode | Pics | FC (bpm) | SDNN (ms) | RMSSD (ms) | LF (ms²) | HF (ms²) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DMX | Auto, Filtering OFF | 11196 | 423,5 | 12,12 | 2,58 | 3,23 | 1,07 |
| DMX | SG, Filtering OFF | 11117 | 420,6 | 17,02 | 17,12 | 117,05 | 58,23 |
| DMX | Wavelet, Filtering OFF | 11196 | 423,5 | 12,12 | 2,46 | 3,20 | 0,91 |
| DMX | Envelope, Filtering OFF | 11194 | 423,5 | 12,26 | 3,68 | 5,99 | 2,48 |
| DMX | Auto, Filtering ON | 11315 | 427,4 | 15,40 | 10,02 | 23,74 | 32,86 |
| DMX | SG, Filtering ON | 10809 | 408,9 | 32,44 | 41,62 | 825,45 | 311,54 |
| DMX | Wavelet, Filtering ON | 11195 | 423,5 | 12,21 | 3,36 | 4,44 | 1,57 |
| DMX | Envelope, Filtering ON | 11055 | 418,2 | 20,62 | 23,51 | 223,60 | 102,35 |
| NA | Auto, Filtering OFF | 23867 | 425,1 | 30,42 | 9,67 | 75,34 | 6,22 |
| NA | SG, Filtering OFF | 23384 | 416,6 | 69,63 | 78,92 | 1197,93 | 117,13 |
| NA | Wavelet, Filtering OFF | 23791 | 423,8 | 30,19 | 10,36 | 80,71 | 9,75 |
| NA | Envelope, Filtering OFF | 23744 | 423,0 | 30,94 | 14,24 | 164,73 | 39,99 |
| NA | Auto, Filtering ON | 23922 | 425,5 | 42,64 | 42,16 | 3964,62 | 98,71 |
| NA | SG, Filtering ON | 21297 | 379,5 | 162,84 | 171,36 | 19982,13 | 579,53 |
| NA | Wavelet, Filtering ON | 23627 | 420,9 | 44,68 | 38,59 | 5917,17 | 140,28 |
| NA | Envelope, Filtering ON | 21899 | 390,1 | 63,01 | 75,52 | 12570,78 | 890,78 |

## C1 : fréquence d'échantillonnage reprise du fichier précédent (2026-12-24)

**Avant :** un .mat sans fréquence prenait celle du fichier ouvert juste avant, ou 2000 Hz par défaut, avec
une simple note orange. L'analyse allait au bout.

**Après :** le champ est vidé à chaque nouveau fichier. Si le fichier ne donne pas sa fréquence, une
fenêtre la demande, et rien n'est calculé sans réponse. Elle affiche la durée d'enregistrement obtenue,
pour vérifier. Les exports portent la ligne « Sampling rate source » quand la fréquence ne vient pas du
fichier. Une ancienne session de ce type est restaurée avec un avertissement, et Detect Peaks redemande
la fréquence.

Mesure dans l'app : un fichier à 1000 Hz, puis un .mat enregistré à 2000 Hz qui ne le dit pas (60 s
synthétiques, méthode Auto).

| | fs utilisée | FC (bpm) | SDNN (ms) | RMSSD (ms) | LF (ms²) | HF (ms²) |
| --- | --- | --- | --- | --- | --- | --- |
| Valeurs vraies | 2000 | 500,3 | 3,04 | 4,33 | 2,22 | 4,92 |
| Avant | 1000 | 250,2 | 6,09 | 8,68 | 19,20 | 6,93 |
| Après (2000 entré dans la fenêtre) | 2000 | 500,3 | 3,05 | 4,34 | 2,23 | 4,93 |

**Ce qui change dans les RR, la VRC et les événements :** seulement les fichiers sans fréquence. Pour les
autres, `--compare` ne signale aucun changement sur les signaux
synthétiques, et les enregistrements entiers DMX et NA (.smr) redonnent exactement les valeurs de l'état
initial avec les huit réglages.
Aucun seuil ni paramètre scientifique n'est modifié. Test : `tests/ui/test_sampling_rate.py`.

## C3 : battements manqués comptés dans la VRC (2026-12-24)

**Avant :** un battement manqué par la détection laissait un intervalle double, compté comme une vraie
pause dans la FC et la VRC, même avec la correction d'artefacts.

**Après :** cet intervalle est écarté de la FC et de toute la VRC, sans être comblé. Il est reconnu par les
critères que Review artifacts utilisait déjà pour proposer un battement, sans nouveau seuil : au moins
1,6 fois la médiane locale et proche d'un multiple entier (1 à 4 battements), **et** une onde R d'au moins
40 % de la hauteur médiane à ± 15 ms de la place attendue. Sans cette onde, l'intervalle est gardé : c'est
une vraie pause ou une bradycardie. Une proposition refusée dans Review artifacts est gardée aussi.

Signaux synthétiques (`--compare`). Série exacte, sans battement manqué : FC 500,2 bpm,
SDNN 4,57, RMSSD 6,93 ms, LF 4,26, HF 12,27 ms².

| Partie | Cas | Mesure | Avant | Après |
| --- | --- | --- | --- | --- |
| hrv | missed_0.05% | sdnn_ms | 5,158 | 4,566 |
| hrv | missed_0.05% | rmssd_ms | 7,695 | 6,937 |
| hrv | missed_0.05% | lf_ms2 | 8,738 | 4,287 |
| hrv | missed_0.05% | hf_ms2 | 15,503 | 12,273 |
| hrv | missed_0.05% | lf_hf | 0,564 | 0,349 |
| hrv | missed_0.1% | sdnn_ms | 6,030 | 4,565 |
| hrv | missed_0.1% | rmssd_ms | 8,922 | 6,933 |
| hrv | missed_0.1% | lf_ms2 | 16,344 | 4,289 |
| hrv | missed_0.1% | hf_ms2 | 21,369 | 12,232 |
| hrv | missed_0.1% | lf_hf | 0,765 | 0,351 |
| hrv | missed_0.5% | sdnn_ms | 9,736 | 4,568 |
| hrv | missed_0.5% | rmssd_ms | 13,963 | 6,943 |
| hrv | missed_0.5% | lf_ms2 | 57,916 | 4,551 |
| hrv | missed_0.5% | hf_ms2 | 51,577 | 12,223 |
| hrv | missed_0.5% | lf_hf | 1,123 | 0,372 |
| hrv | missed_0.5%_corrected | sdnn_ms | 9,736 | 4,568 |
| hrv | missed_0.5%_corrected | rmssd_ms | 13,963 | 6,943 |
| hrv | missed_0.5%_corrected | lf_ms2 | 57,916 | 4,551 |
| hrv | missed_0.5%_corrected | hf_ms2 | 51,577 | 12,223 |
| hrv | missed_0.5%_corrected | lf_hf | 1,123 | 0,372 |
| hrv | missed_1% | hr_bpm | 495,157 | 500,253 |
| hrv | missed_1% | sdnn_ms | 13,298 | 4,560 |
| hrv | missed_1% | rmssd_ms | 18,782 | 6,925 |
| hrv | missed_1% | lf_ms2 | 122,197 | 4,915 |
| hrv | missed_1% | hf_ms2 | 97,198 | 12,044 |
| hrv | missed_1% | lf_hf | 1,257 | 0,408 |

Enregistrements réels entiers, voie BIP (avant → après). Les réglages absents du tableau (DMX avec Auto,
Filtering ON ou OFF, et avec Wavelet, Filtering OFF) n'ont aucun intervalle écarté et ne changent pas.

| Fichier | Méthode | Intervalles écartés | FC (bpm) | SDNN (ms) | RMSSD (ms) | LF (ms²) | HF (ms²) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DMX | SG, Filtering OFF | 79 | 420,6 → 423,5 | 17,02 → 12,17 | 17,12 → 2,50 | 117,05 → 3,20 | 58,23 → 0,93 |
| DMX | Envelope, Filtering OFF | 2 | 423,5 → 423,5 | 12,26 → 12,12 | 3,68 → 2,55 | 5,99 → 3,22 | 2,48 → 1,04 |
| DMX | SG, Filtering ON | 361 | 408,9 → 424,3 | 32,44 → 12,40 | 41,62 → 4,04 | 825,45 → — | 311,54 → — |
| DMX | Wavelet, Filtering ON | 1 | 423,5 → 423,5 | 12,21 → 12,14 | 3,36 → 2,82 | 4,44 → 3,16 | 1,57 → 0,88 |
| DMX | Envelope, Filtering ON | 139 | 418,2 → 423,6 | 20,62 → 12,26 | 23,51 → 3,89 | 223,60 → 3,78 | 102,35 → 3,00 |
| NA | Auto, Filtering OFF | 9 | 425,1 → 425,1 | 30,42 → 30,42 | 9,67 → 9,58 | 75,34 → 75,36 | 6,22 → 5,83 |
| NA | SG, Filtering OFF | 316 | 416,6 → 423,6 | 69,63 → 62,35 | 78,92 → 72,89 | 1197,93 → 350,58 | 117,13 → 4,00 |
| NA | Wavelet, Filtering OFF | 8 | 423,8 → 423,9 | 30,19 → 30,14 | 10,36 → 9,91 | 80,71 → 77,61 | 9,75 → 7,99 |
| NA | Envelope, Filtering OFF | 38 | 423,0 → 423,7 | 30,94 → 30,16 | 14,24 → 9,97 | 164,73 → 92,35 | 39,99 → 11,15 |
| NA | Auto, Filtering ON | 15 | 425,5 → 425,8 | 42,64 → 42,29 | 42,16 → 41,45 | 3964,62 → 4242,62 | 98,71 → 91,31 |
| NA | SG, Filtering ON | 1087 | 379,5 → 405,5 | 162,84 → 127,52 | 171,36 → 128,23 | 19982,13 → — | 579,53 → — |
| NA | Wavelet, Filtering ON | 28 | 420,9 → 422,2 | 44,68 → 41,91 | 38,59 → 34,46 | 5917,17 → 6193,53 | 140,28 → 99,53 |
| NA | Envelope, Filtering ON | 1667 | 390,1 → 421,7 | 63,01 → 46,28 | 75,52 → 49,15 | 12570,78 → — | 890,78 → — |

« — » : plus de 5 % du temps est écarté, donc LF et HF ne sont plus donnés (règle existante de l'app). La
détection perd trop de battements avec ces réglages : c'est C2 et C5, pas encore corrigés.

NA, Auto, Filtering OFF : les 9 intervalles écartés, regardés un par un, sont tous dans l'artefact de
stimulation. Les pauses réelles à 2400, 2401 et 2418 s restent dans les résultats.

**Ce qui change dans les RR, la VRC et les événements :**

- la FC et la VRC des enregistrements où la détection manque des battements ; la FC aussi, pas seulement
  la VRC, car le même intervalle faussait la FC moyenne et minimale ;
- supprimer à la main un vrai battement écarte désormais l'intervalle qu'il laisse ;
- la liste des RR est inchangée (l'intervalle y reste, marqué comme écarté), et la classification des
  événements aussi ;
- une ancienne session concernée est signalée comme périmée à l'ouverture : relancer Analyze.

Tests : `tests/core/test_missed_beat_breaks.py`, `tests/ui/test_freshness.py`,
`tests/reliability/test_known_defects.py` (marque C3 retirée).

### Douze enregistrements du disque (2026-12-24)

Lus en lecture seule, entiers, huit expériences, Filtering OFF. RMSSD en ms, avant → après ; entre
parenthèses, le nombre d'intervalles écartés.

| Expérience, fichier | Auto | SG | Wavelet | Envelope |
| --- | --- | --- | --- | --- |
| N°2, Data 2 | 3,83 → 3,74 (3) | 6,72 → 2,11 (35) | 2,88 → 2,69 (1) | 5,11 → 3,88 (11) |
| N°4, 1148 F | 2,18 (0) | 7,74 → 7,27 (6) | 1,91 (0) | 4,43 → 2,07 (14) |
| N°4, 1150 F | 1,62 (0) | 245,89 → 231,09 (3002) | 1,62 (0) | 2,30 → 1,62 (3) |
| N°5, 1722M | 8,07 (0) | 8,51 → 6,28 (8) | 8,20 → 8,15 (1) | 13,29 → 8,08 (12) |
| N°5, 1727F | 2,83 (0) | 1,87 → 1,55 (1) | 1,30 (0) | 3,44 → 1,86 (6) |
| N°6, 2343M | 4,80 (0) | 11,25 → 5,82 (27) | 4,60 (0) | 9,71 → 4,80 (20) |
| N°6, 2347F | 1,69 (0) | 3,69 → 1,69 (13) | 1,69 (0) | 5,29 → 1,69 (15) |
| N°9, 1935F | 5,71 (0) | 4,56 (0) | 5,56 (0) | 7,00 → 5,71 (5) |
| N°10, 208 BNST | 1,81 (0) | 1,75 (0) | 1,74 (0) | 3,05 → 1,81 (4) |
| N°12, 246 | 4,19 (0) | 4,26 → 3,50 (2) | 4,23 (0) | 6,66 → 4,16 (12) |
| N°14, 298M CeA | 8,16 (0) | 2,19 → 1,39 (2) | 5,32 → 5,18 (1) | 9,59 → 7,62 (24) |
| N°15, 17 NA | 7,73 (0) | 7,57 (0) | 7,68 (0) | 7,77 (0) |

- Auto : 3 intervalles écartés en tout, dans des passages stimulés ou bruités de Data 2.
- Envelope : après correction, RMSSD rejoint Auto à 0,04 ms près dans 8 fichiers sur 12.
- 1150 F avec SG : la moitié des battements manque (518 bpm). C'est C5 ; C3 ne peut pas le rattraper.
- 17 NA : la vraie pause à 3024 s est gardée. 2343M, 5274 s : un petit complexe de forme différente, sous le
  seuil de 40 %, n'est pas pris pour un battement manqué ; son intervalle reste compté.

**Nouveau constat, hors C3 :** pendant la stimulation électrique, des artefacts de stimulation sont comptés
comme des battements par les méthodes testées. FC sur 10 s, Auto : 1935F, 285 bpm avant et 377 au début de
la stimulation (266 avec la correction d'artefacts) ; 1722M, 228 avant et 342 (292 avec la correction), alors
que les ondes R visibles restent espacées d'environ 0,26 s, soit 230 bpm. Pas corrigé ici.

## Option : artefacts de stimulation comptés comme battements (2026-12-24)

Constat fait sur les enregistrements du disque, hors de l'audit. Tom a choisi une option, **désactivée par
défaut** : tant qu'elle l'est, aucun résultat ne change.

**Règle :** un pic est retiré s'il est à moins de 1,5 ms d'une impulsion d'un canal STIM du fichier **et** si ses
alentours (± 12 ms, sans les ± 2 ms de l'impulsion) ont une corrélation inférieure à 0,7 avec le battement
médian. Nouveaux paramètres, validés par Tom ; de 0,6 à 0,8, 87 à 92 pics sont retirés avec Auto.

Option désactivée → activée, C3 comprise, Filtering OFF. « FC stim » : 10 s à partir de la première impulsion.
Les combinaisons absentes du tableau n'ont aucun pic retiré.

| Fichier | Méthode | Pics retirés | FC avant stim | FC stim | RMSSD (ms) | LF (ms²) |
| --- | --- | --- | --- | --- | --- | --- |
| N°9, 1935F | Auto | 17 | 286 | 378 → 291 | 5,71 → 4,48 | 7,89 → 5,42 |
| N°9, 1935F | SG | 2 | 286 | 297 → 291 | 4,56 → 4,48 | 5,63 → 5,42 |
| N°9, 1935F | Wavelet | 14 | 286 | 360 → 291 | 5,56 → 4,48 | 7,61 → 5,42 |
| N°9, 1935F | Envelope | 17 | 286 | 378 → 291 | 5,71 → 4,48 | 7,89 → 5,42 |
| N°6, 2343M | Auto | 4 | 268 | 295 → 271 | 4,80 → 4,37 | 5,35 → 4,66 |
| N°6, 2343M | SG | 4 | 268 | 270 → 270 | 5,82 → 5,59 | 12,68 → 5,66 |
| N°6, 2343M | Wavelet | 4 | 268 | 295 → 271 | 4,60 → 4,15 | 4,89 → 4,20 |
| N°6, 2343M | Envelope | 4 | 268 | 295 → 271 | 4,80 → 4,37 | 5,35 → 4,66 |
| N°2, Data 2 | Auto | 34 | 483 | 505 → 379 | 3,74 → 2,75 | 2,15 → 1,41 |
| N°2, Data 2 | SG | 2 | 483 | 381 → 388 | 2,11 → 2,07 | 1,20 → 0,87 |
| N°2, Data 2 | Wavelet | 6 | 483 | 395 → 369 | 2,69 → 2,02 | 1,84 → 0,96 |
| N°2, Data 2 | Envelope | 32 | 483 | 497 → 379 | 3,88 → 2,87 | 2,40 → 1,82 |
| N°4, 1148 F | Auto | 6 | 472 | 478 → 471 | 2,18 → 2,01 | 0,94 → 0,76 |
| N°4, 1148 F | SG | 7 | 472 | 473 → 473 | 7,27 → 7,27 | 3,23 → 3,26 |
| N°4, 1148 F | Wavelet | 1 | 472 | 472 → 472 | 1,91 → 1,91 | 0,91 → 0,91 |
| N°4, 1148 F | Envelope | 6 | 472 | 478 → 471 | 2,07 → 1,89 | 1,10 → 0,91 |
| N°5, 1722M | Auto | 24 | 227 | 370 → 227 | 8,07 → 4,95 | 9,60 → 6,73 |
| N°5, 1722M | SG | 33 | 228 | 423 → 227 | 6,28 → 4,15 | 6,62 → 4,65 |
| N°5, 1722M | Wavelet | 22 | 227 | 362 → 227 | 8,15 → 4,95 | 9,61 → 6,73 |
| N°5, 1722M | Envelope | 24 | 227 | 370 → 227 | 8,08 → 4,95 | 9,62 → 6,75 |
| N°5, 1727F | Auto | 3 | 416 | 426 → 414 | 2,83 → 2,58 | 1,55 → 1,28 |
| N°5, 1727F | SG | 3 | 416 | 414 → 414 | 1,55 → 1,53 | 0,47 → 0,47 |
| N°5, 1727F | Envelope | 3 | 416 | 426 → 414 | 1,86 → 1,45 | 0,63 → 0,35 |
| N°14, 298M CeA | Auto | 1 | 400 | 408 → 408 | 8,16 → 8,14 | 10,26 → 10,19 |

- **Filtering ON :** la règle y retirait de vrais battements (1722M, Auto : FC de stimulation 446 → 165 bpm, pour
  228 avant). Elle n'y est donc pas appliquée, et l'export le dit.
- **Data 2 :** cas le moins sûr. Des artefacts y cachent de vrais battements ; les intervalles qui restent
  doubles sont écartés par C3.
- **Fichiers sans canal STIM (.mat) :** la règle ne peut rien faire, et l'app le dit.

Tests : `tests/core/test_stim_artifacts.py`.
