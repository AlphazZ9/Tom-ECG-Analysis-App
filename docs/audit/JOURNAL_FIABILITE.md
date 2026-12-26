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

## C2 : Filtering ON déplace les pics (2026-12-24)

**Cause :** après le passe-bande, le signal passait par `ecg_clean` de NeuroKit, fait pour l'ECG humain. Sa
méthode par défaut lisse sur 20 ms, plus qu'un QRS de souris (~10 ms) : les pics passent d'une onde à l'autre
et le vote de polarité peut retourner le tracé. Les quatre autres méthodes, essayées avec Auto sur les 5
premières minutes de 12 fichiers, dégradent aussi RMSSD sur une partie d'entre eux.

**Correction, choisie par Tom :** *Signal cleaning* vaut *none* par défaut ; les cinq méthodes restent au
choix, signalées comme faites pour l'humain. Filtering OFF ne change pas. Une session détectée avec Filtering
ON garde le nettoyage qu'elle a utilisé.

Enregistrements entiers, C3 comprise. « OFF » sert de comparaison, pas de vérité. « Écartés » : intervalles de
battements manqués, Filtering ON avant → après.

| Fichier | Méthode | Pics OFF | Pics ON | Écartés | FC OFF | FC ON | RMSSD OFF | RMSSD ON |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 15 - STIM OPTO DMX | Auto | 11196 | 11315 → 11196 | 0 → 0 | 424 | 427 → 424 | 2,58 | 10,02 → 2,45 |
| 15 - STIM OPTO DMX | SG | 11117 | 10809 → 11196 | 361 → 0 | 424 | 424 → 424 | 2,50 | 4,04 → 2,51 |
| 15 - STIM OPTO DMX | Wavelet | 11196 | 11195 → 11196 | 1 → 0 | 424 | 424 → 424 | 2,46 | 2,82 → 2,47 |
| 15 - STIM OPTO DMX | Envelope | 11194 | 11055 → 11162 | 139 → 34 | 424 | 424 → 423 | 2,55 | 3,89 → 2,46 |
| 15 - STIM OPTO NA | Auto | 23867 | 23922 → 23875 | 15 → 12 | 425 | 426 → 425 | 9,58 | 41,45 → 9,74 |
| 15 - STIM OPTO NA | SG | 23384 | 21297 → 23776 | 1087 → 10 | 424 | 406 → 424 | 72,89 | 128,23 → 9,33 |
| 15 - STIM OPTO NA | Wavelet | 23791 | 23627 → 23802 | 28 → 13 | 424 | 422 → 424 | 9,91 | 34,46 → 9,69 |
| 15 - STIM OPTO NA | Envelope | 23744 | 21899 → 23730 | 1667 → 91 | 424 | 422 → 424 | 9,97 | 49,15 → 10,22 |
| 17 - NA | Auto | 14990 | 14995 → 14990 | 0 → 0 | 272 | 272 → 272 | 7,73 | 8,37 → 7,66 |
| 17 - NA | SG | 14989 | 5758 → 14989 | 963 → 0 | 272 | 114 → 272 | 7,57 | 8303,22 → 7,57 |
| 17 - NA | Wavelet | 14990 | 14922 → 14989 | 3 → 0 | 272 | 271 → 272 | 7,68 | 23,50 → 7,57 |
| 17 - NA | Envelope | 14990 | 14838 → 14972 | 140 → 17 | 272 | 272 → 272 | 7,77 | 11,51 → 9,62 |
| 1935F | Auto | 26930 | 26968 → 26920 | 0 → 0 | 287 | 288 → 287 | 5,71 | 8,07 → 5,33 |
| 1935F | SG | 26915 | 10217 → 26911 | 1712 → 1 | 287 | 121 → 287 | 4,56 | 747,51 → 5,17 |
| 1935F | Wavelet | 26927 | 26908 → 26912 | 11 → 1 | 287 | 287 → 287 | 5,56 | 8,42 → 4,84 |
| 1935F | Envelope | 26925 | 26860 → 26910 | 103 → 10 | 287 | 288 → 287 | 5,71 | 7,93 → 5,33 |
| 2343M | Auto | 26156 | 26179 → 26149 | 0 → 0 | 278 | 278 → 278 | 4,80 | 8,90 → 3,91 |
| 2343M | SG | 26122 | 18920 → 26149 | 4116 → 0 | 278 | 253 → 278 | 5,82 | 138,50 → 3,91 |
| 2343M | Wavelet | 26154 | 22714 → 26149 | 2893 → 0 | 278 | 277 → 278 | 4,60 | 29,12 → 3,91 |
| 2343M | Envelope | 26136 | 25095 → 26133 | 1013 → 16 | 278 | 278 → 278 | 4,80 | 11,79 → 3,91 |
| 2347F | Auto | 36601 | 36228 → 36601 | 3 → 0 | 385 | 381 → 385 | 1,69 | 25,01 → 1,68 |
| 2347F | SG | 36588 | 30987 → 36601 | 1856 → 0 | 385 | 352 → 385 | 1,69 | 88,94 → 1,68 |
| 2347F | Wavelet | 36601 | 35692 → 36601 | 688 → 0 | 385 | 389 → 385 | 1,69 | 13,32 → 1,68 |
| 2347F | Envelope | 36586 | 23640 → 36582 | 172 → 19 | 385 | 250 → 385 | 1,69 | 347,45 → 1,68 |
| 246-Stim Opto CeA | Auto | 23683 | 23926 → 23683 | 0 → 0 | 373 | 377 → 373 | 4,19 | 14,78 → 3,86 |
| 246-Stim Opto CeA | SG | 23672 | 78 → 23677 | 12 → 0 | 373 | 1 → 373 | 3,50 | 194160,72 → 3,74 |
| 246-Stim Opto CeA | Wavelet | 23677 | 23670 → 23679 | 5 → 0 | 373 | 373 → 373 | 4,23 | 8,98 → 3,71 |
| 246-Stim Opto CeA | Envelope | 23665 | 21903 → 23609 | 1642 → 70 | 373 | 373 → 373 | 4,16 | 9,54 → 3,94 |
| BNST - 208 | Auto | 26810 | 27379 → 26810 | 3 → 0 | 422 | 431 → 422 | 1,81 | 18,27 → 1,49 |
| BNST - 208 | SG | 26809 | 24618 → 26810 | 1721 → 0 | 422 | 417 → 422 | 1,75 | 25,21 → 1,50 |
| BNST - 208 | Wavelet | 26810 | 26668 → 26810 | 68 → 0 | 422 | 421 → 422 | 1,74 | 10,62 → 1,49 |
| BNST - 208 | Envelope | 26806 | 26242 → 26797 | 723 → 13 | 422 | 425 → 422 | 1,81 | 20,13 → 1,49 |
| Data 2 | Auto | 29119 | 24969 → 29087 | 511 → 2 | 485 | 424 → 484 | 3,74 | 75,64 → 3,25 |
| Data 2 | SG | 29046 | 18363 → 22027 | 795 → 4383 | 484 | 319 → 463 | 2,11 | 164,13 → 61,03 |
| Data 2 | Wavelet | 29084 | 19268 → 29079 | 520 → 2 | 484 | 329 → 484 | 2,69 | 153,78 → 2,14 |
| Data 2 | Envelope | 29103 | 22091 → 29064 | 428 → 25 | 485 | 374 → 484 | 3,88 | 111,95 → 3,25 |
| Stim BNST - 1148 F | Auto | 28971 | 28966 → 28968 | 0 → 1 | 476 | 476 → 476 | 2,18 | 7,36 → 1,48 |
| Stim BNST - 1148 F | SG | 28961 | 23801 → 28968 | 2413 → 0 | 476 | 455 → 476 | 7,27 | 71,81 → 1,36 |
| Stim BNST - 1148 F | Wavelet | 28968 | 28792 → 28968 | 137 → 1 | 476 | 476 → 476 | 1,91 | 4,78 → 1,58 |
| Stim BNST - 1148 F | Envelope | 28956 | 28715 → 28950 | 137 → 19 | 476 | 474 → 476 | 2,07 | 12,74 → 1,48 |
| Stim BNST - 1150 F | Auto | 31708 | 31709 → 31708 | 0 → 0 | 518 | 518 → 518 | 1,62 | 10,02 → 1,14 |
| Stim BNST - 1150 F | SG | 15772 | 24517 → 31708 | 4914 → 0 | 298 | 498 → 518 | 231,09 | 51,02 → 1,08 |
| Stim BNST - 1150 F | Wavelet | 31708 | 31702 → 31708 | 3 → 0 | 518 | 518 → 518 | 1,62 | 10,00 → 1,14 |
| Stim BNST - 1150 F | Envelope | 31705 | 31606 → 31701 | 96 → 7 | 518 | 518 → 518 | 1,62 | 10,20 → 1,14 |
| Stim CeA - 1722M | Auto | 14309 | 14328 → 14284 | 0 → 0 | 234 | 234 → 234 | 8,07 | 10,70 → 4,51 |
| Stim CeA - 1722M | SG | 14309 | 13481 → 14299 | 695 → 0 | 234 | 233 → 234 | 6,28 | 17,46 → 6,80 |
| Stim CeA - 1722M | Wavelet | 14307 | 13623 → 14283 | 609 → 0 | 234 | 233 → 234 | 8,15 | 13,87 → 4,24 |
| Stim CeA - 1722M | Envelope | 14297 | 14249 → 14282 | 76 → 2 | 234 | 234 → 234 | 8,08 | 10,57 → 4,51 |
| Stim CeA - 1727F | Auto | 26817 | 26804 → 26803 | 0 → 0 | 439 | 439 → 439 | 2,83 | 3,59 → 1,07 |
| Stim CeA - 1727F | SG | 26801 | 19967 → 26803 | 2993 → 0 | 439 | 390 → 439 | 1,55 | 122,57 → 1,07 |
| Stim CeA - 1727F | Wavelet | 26803 | 26785 → 26803 | 9 → 0 | 439 | 439 → 439 | 1,30 | 5,01 → 1,07 |
| Stim CeA - 1727F | Envelope | 26801 | 25024 → 26790 | 651 → 13 | 439 | 421 → 439 | 1,86 | 45,84 → 1,07 |
| Tom L - 298M - Agoniste VIP CeA - 241126 | Auto | 31181 | 31633 → 31050 | 32 → 0 | 406 | 412 → 404 | 8,16 | 22,12 → 1,33 |
| Tom L - 298M - Agoniste VIP CeA - 241126 | SG | 31048 | 25856 → 31045 | 2511 → 5 | 404 | 376 → 404 | 1,39 | 69,25 → 7,84 |
| Tom L - 298M - Agoniste VIP CeA - 241126 | Wavelet | 31111 | 29787 → 31050 | 188 → 0 | 405 | 391 → 404 | 5,18 | 44,28 → 1,33 |
| Tom L - 298M - Agoniste VIP CeA - 241126 | Envelope | 31126 | 31105 → 31019 | 329 → 31 | 406 | 410 → 404 | 7,62 | 24,17 → 1,33 |

**Reste à voir :**
- SG avec Filtering ON perd encore un quart des battements de Data 2, et son RMSSD sur 298M est plus haut
  qu'avec Filtering OFF (7,84 contre 1,39 ms). C'est à revoir avec C5.
- Les pics avec Filtering ON sont décalés de façon constante, jusqu'à 4 ms selon le fichier (premières 10 min,
  Auto) ; un décalage constant ne change pas les intervalles RR.
- La borne basse du passe-bande reste relevée à 1 % de Nyquist (10 Hz à 2 kHz). La rétablir à 1 Hz n'a
  presque rien changé (Auto, 10 min, 14 fichiers) : non modifiée.

Tests : `tests/core/test_filtering_cleaning.py`, `test_c2_filtering_keeps_the_peaks_on_the_r`.

## C4 : onde J prise pour R (2026-12-24)

Défaut des tracés simulés (onde J de 0,8 à 1,2 fois R). **Non retrouvé** sur 14 enregistrements entiers (Auto,
Filtering OFF) : la deuxième onde du battement médian ne dépasse pas 0,64 fois le pic retenu, et aucun saut
répété d'une onde à l'autre n'a été vu. Ce contrôle est peu sûr sur les passages bruités (31 % des battements de
Data 2 et 24 % de ceux de 298M ressemblent trop peu au battement médian). Tom a confirmé sur les tracés de 298M,
246 et 1935F que R est le grand pic retenu par l'app. La détection n'est pas changée ; le défaut reste un échec
attendu des tests.

## C5 : battements perdus par SG et Envelope (2026-12-24)

**Correction non retenue** : Tom a choisi de garder ces deux détecteurs tels quels (PR 98 fermée sans fusion). Les
deux défauts restent des échecs attendus des tests.

SG + Derivative est la méthode choisie au démarrage de l'app. Sur Stim BNST - 1150 F entier, Filtering OFF, il
donne 15772 pics et 298 bpm, contre 518 bpm avec Auto. Sur ce fichier, choisir Auto avant Detect Peaks.

## C6 : bande HF au-delà de la moitié de la FC (2026-12-24)

Il n'y a qu'un intervalle RR par battement : une oscillation plus rapide que FC/2 est comptée à une fréquence plus
basse. Tracé simulé à 240 bpm avec une respiration à 3 Hz : elle ressort à 1 Hz, dans LF.

Enregistrements entiers, SG + Derivative, Filtering OFF. « Au-delà » : part de la puissance HF (1,5–5 Hz)
située au-dessus de FC/2.

| Fichier | FC/2 (Hz) | LF (ms²) | HF (ms²) | Au-delà |
| --- | --- | --- | --- | --- |
| 298M | 3,38 | 0,17 | 0,431 | 6 % |
| 246-Stim Opto CeA | 3,09 | 6,13 | 1,880 | 4 % |
| 17 - NA | 2,39 | 21,77 | 2,361 | 5 % |
| 2343M | 2,33 | 4,32 | 1,676 | 10 % |
| 2347F | 3,62 | 0,53 | 0,537 | 4 % |
| Stim BNST - 1150 F | 4,35 | 0,22 | 0,719 | 4 % |
| Stim BNST - 1148 F | 3,94 | 0,59 | 0,499 | 4 % |
| BNST - 208 | 3,52 | 0,44 | 0,485 | 4 % |
| 1935F | 2,38 | 5,68 | 1,712 | 16 % |
| Stim CeA - 1722M | 1,95 | 8,12 | 8,617 | 49 % |
| Stim CeA - 1727F | 3,68 | 0,14 | 0,267 | 5 % |
| Data 2 | 4,07 | 0,99 | 0,888 | 4 % |
| 15 - STIM OPTO DMX | 3,57 | 3,25 | 0,879 | 0 % |
| 15 - STIM OPTO NA | 3,61 | 76,33 | 3,469 | 1 % |

**Changement :** un avertissement donne la limite FC/2 à côté de LF/HF, sur le graphe PSD, dans le rapport et dans
les exports. **Aucune valeur ne change.** Il n'est pas donné pour la VRC glissante ni pour LF/HF (SPWVD).

### HF respiratoire (demande de Tom, 2026-12-24)

Animaux sous isoflurane (2 à 1 %). La respiration est trouvée sur la voie ECG. Contrôle à l'œil par Tom, sans connaître
les comptes de l'app, sur 4 passages calmes de 30 s : mêmes nombres (298M : 12, 1722M : 19, 208 : 42, 2347F : 43).
Les moments agités n'ont pas été contrôlés.

Enregistrements entiers, Auto, Filtering OFF. « HF resp. » : puissance des RR à ± 20 % de la fréquence respiratoire,
médiane des minutes. « Pic » : rapport aux bandes voisines (proche de 1 : pas de pic respiratoire).

| Fichier | Resp./min | Hz | LF (ms²) | HF (ms²) | HF resp. (ms²) | Pic | Minutes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tom L - 298M - Agoniste VIP  | 19 | 0.32 | 10.26 | 20.60 | 1.38 | 1.2 | 76/76 |
| 246-Stim Opto CeA | 90 | 1.49 | 3.89 | 4.12 | 2.08 | 5.0 | 63/63 |
| 17 - NA | 53 | 0.88 | 22.56 | 2.75 | 1.42 | 1.8 | 55/55 |
| 2343M | 66 | 1.10 | 5.35 | 3.14 | 1.22 | 2.4 | 94/94 |
| 2347F | 78 | 1.30 | 0.52 | 0.54 | 0.29 | 3.1 | 95/95 |
| Stim BNST - 1150 F | 92 | 1.54 | 0.21 | 0.72 | 0.36 | 6.2 | 61/61 |
| Stim BNST - 1148 F | 98 | 1.64 | 0.94 | 1.49 | 0.49 | 2.6 | 60/60 |
| BNST - 208 | 88 | 1.47 | 0.50 | 0.85 | 0.16 | 1.3 | 63/63 |
| 1935F | 77 | 1.28 | 7.89 | 3.96 | 3.82 | 6.2 | 93/93 |
| Stim CeA - 1722M | 45 | 0.75 | 9.60 | 9.77 | 1.52 | 3.8 | 61/61 |
| Stim CeA - 1727F | 102 | 1.69 | 1.55 | 2.37 | 0.11 | 2.3 | 61/61 |
| Data 2 | 86 | 1.43 | 2.15 | 4.13 | 0.47 | 4.9 | 59/60 |
| 15 - STIM OPTO DMX | 53 | 0.88 | 3.23 | 1.07 | 0.56 | 18.9 | 26/26 |
| 15 - STIM OPTO NA | 41 | 0.68 | 75.36 | 5.83 | 0.55 | 18.6 | 54/56 |

La respiration médiane est sous 1,5 Hz sur 11 fichiers sur 14. Sur 298M et 208, aucun pic respiratoire net : la valeur
y mesure surtout le fond. LF, HF et LF/HF ne changent pas. LF et HF sont calculées sur tout l'enregistrement, HF resp. est une
médiane des minutes : leurs valeurs ne s'additionnent pas.

## I4 : références (2026-12-24)

Thireau et al. 2008 est Exp Physiol 93(1):83-94 (doi:10.1113/expphysiol.2007.040733), et non Am J Physiol 294:H977.
Aucun calcul ne change. Les références non vérifiables (seuil pNN6, fenêtres des ondes, battement de démonstration)
sont retirées.

**Borne basse de LF.** Tom a retenu 0,4 Hz après lecture de l'article. Trois articles lus ici, qui citent Thireau 2008 pour leurs
bandes, donnent pourtant LF 0,15–1,5 Hz : PMC10390160, PMC5912255 et doi:10.3389/fphys.2012.00456. Le dernier dit
aussi que d'autres auteurs utilisent 0,4–1,5 Hz. Le texte de Thireau 2008 n'a pas pu être lu ici. La borne est gardée ; la question est posée à Tom.

## I1 : « Invert signal » annulé par la polarité automatique (2026-12-24)

Avec Auto et Wavelet, la polarité automatique passait après l'inversion demandée et pouvait la défaire. Sur les 14
enregistrements (5 premières minutes, Filtering OFF), elle remettait le tracé à l'endroit sur 6 fichiers : 246, 2343M,
2347F, 208, 1935F et Data 2. Après correction, l'inversion est gardée sur les 14, avec Filtering OFF et ON. SG, Envelope
et ML respectaient déjà le choix. Sans « Invert signal », rien ne change. SG indique maintenant quand la polarité
automatique a retourné le tracé. Une session enregistrée avec l'ancien comportement le signale à la réouverture.

## I2 : échecs de filtre ou de détecteur passés sous silence (2026-12-24)

Un filtre qui échouait restait cité dans les rapports, et un détecteur qui échouait donnait « Signal ready — 0 peaks ».
Les deux sont maintenant dits dans la barre d'état, et le rapport écrit « not applied (failed) ». Même chose à la
réouverture d'une session. Aucune valeur ne change quand rien n'échoue.

## I5 : registre verrouillé, ligne perdue sans un mot (2026-12-24)

Si le registre (liste des enregistrements récents, notes) était verrouillé plus de 5 s, l'écriture était perdue avec une
simple ligne de log. L'app le dit maintenant, et la fenêtre des notes reste ouverte. Aucun calcul touché.

## Bande LF : dès 0,15 Hz par défaut, 0,4 Hz au choix (2026-12-26)

Choix de Tom : un sélecteur dans Rhythm & HRV (2026-12-24), puis 0,15 Hz par défaut (2026-12-26).
Raisons : la limite VLF / LF mesurée chez la souris éveillée est 0,152 Hz, avec un pic LF moyen à 0,34 Hz (Behar et al.
2018, PMC6083004) ; Baudrie et al. 2007 font aussi commencer la zone LF à 0,15 Hz (pression artérielle, souris éveillées).
**LF, LFn, HFn, LF/HF et VLF changent.** HF, FC, SDNN et RMSSD ne changent pas.
Sur les 14 enregistrements (10 premières minutes, Auto) : HF identique, LF/HF plus haut de 2 % (DMX) à 57 % (Data 2).
Exemples (0,4 → 0,15 Hz) : 208 0,57 → 0,88 ; NA 1,55 → 1,94 ; 2347F 0,41 → 0,46.
Une ancienne session garde ses valeurs, signalées « out of date » jusqu'au recalcul ou au choix de 0,4 Hz.
Reste vrai avec les deux bandes : sous isoflurane, la respiration tombe souvent dans LF, donc LF/HF n'y mesure pas
l'équilibre sympathique / vagal.

Référence synthétique (`tools.reliability_benchmark --compare`) : seules `lf_ms2` et `lf_hf` bougent.

| Cas | LF (ms²) avant → après | LF/HF avant → après |
| --- | --- | --- |
| exact | 4,265 → 5,130 | 0,348 → 0,418 |
| missed_1% | 4,915 → 6,090 | 0,408 → 0,506 |
| extra_0.5% | 7,102 → 8,574 | 0,411 → 0,496 |
| variable | 38,519 → 46,350 | 0,327 → 0,393 |
| low_rmssd_2000Hz | 0,070 → 0,083 | 0,447 → 0,534 |

## I3 : correction d'artefacts sur un rythme très variable (2026-12-24), laissée telle quelle

Sur un signal de synthèse très variable (SD 12 ms), la règle des 20 % retire de vrais battements. Mesure sur les 14
enregistrements (15 premières minutes, Auto) : 76 pics retirés sur 84 661, dont 9 seulement ressemblent au battement
médian (corrélation > 0,9) : les autres n'ont pas la forme d'un battement. Règle adaptative essayée (seuil de
Lipponen et Tarvainen, 5,2 × l'écart quartile de 91 battements) : elle ne change qu'un fichier, Data 2, où elle garde
18 pics de plus dont 14 n'ont pas la forme d'un battement, et sur la synthèse variable elle ne trouve plus que 12
battements prématurés sur 60 au lieu de 53. Pas de changement proposé.

## I6 : tolérance du benchmark (2026-12-24)

`tools/detection_benchmark.py` compte à ± 5 ms, avec le F1 à ± 10 ms à côté (accord de Tom). Les anciens scores
(± 10 ms) ne se comparent pas aux nouveaux. L'app ne change pas.

## M3 : LF/HF sur une fenêtre trop courte (2026-12-26)

L'app donnait LF/HF dès 60 battements (7 à 15 s) sans rien dire. Elle indique maintenant « LF/HF uncertain » sous 10
périodes de la borne basse de LF : 67 s dès 0,15 Hz, 25 s dès 0,4 Hz. C'est la règle de la Task Force (1996).
**Aucune valeur ne change**, aucune n'est masquée.
Mesure sur 120 tirages simulés à LF/HF constant (110 ms de RR moyen, LF dès 0,15 Hz) :

| Durée | LF/HF médian | 5e à 95e centile | Dispersion (écart-type / moyenne) |
| --- | --- | --- | --- |
| 10 s | 1,05 | 0,50–2,03 | 50 % |
| 30 s | 1,07 | 0,72–1,63 | 25 % |
| 67 s | 1,12 | 0,87–1,54 | 17 % |
| 120 s | 1,14 | 0,96–1,32 | 10 % |
| 300 s | 1,12 | 1,03–1,24 | 6 % |

Le seuil dit où LF devient mesurable, pas où il devient précis : 5 min restent préférables pour comparer.

## M1 : fréquence exacte des .mat (2026-12-26)

Une fréquence non entière était arrondie : 972 µs donne 1028,807 Hz, lue 1029 Hz. Le signal est maintenant rééchantillonné
à une fréquence ronde (1000 Hz) par un rapport exact, comme c'était déjà fait pour les `.smr`.
**Les résultats changent, très peu, et seulement pour les `.mat` à fréquence non entière.** Les autres ne changent pas.
Mesure sur un ECG synthétique de 20 min à 1028,807 Hz, détecteur Auto (10 910 battements, tous trouvés avant et après) :

| Mesure | Vrai | Avant (1029 Hz) | Après (1000 Hz) |
| --- | --- | --- | --- |
| FC (bpm) | 545,556 | 545,658 | 545,555 |
| Dernier battement (s) | 1199,868 | 1199,642 | 1199,868 |
| RMSSD (ms) | 3,837 | 3,888 | 3,907 |
| LF/HF | non calculé | 0,8083 | 0,8027 |

Le RMSSD monte de 0,5 %, car 1000 Hz est un peu plus grossier que 1029 Hz (voir M2).
Une session enregistrée avant garde son signal à 1029 Hz, ses pics et ses résultats, jusqu'à une nouvelle détection.
Non vérifié sur un vrai fichier : le disque de Tom n'était pas branché.

## M2 : RMSSD très bas et fréquence d'échantillonnage (2026-12-26)

R est placé à l'échantillon près (dt). Cela ajoute dt²/2 au RMSSD². L'app indique maintenant « RMSSD limited by the
sampling rate » quand l'excès dépasse 5 %, avec une estimation. **Aucune valeur ne change.** SD1 est concerné aussi.

| Fréquence | RMSSD lu pour 0,71 ms vrai | RMSSD prévu par la formule | Avertissement sous |
| --- | --- | --- | --- |
| 500 Hz | 1,44 ms | 1,58 ms | 4,6 ms |
| 1000 Hz | 1,01 ms | 1,00 ms | 2,3 ms |
| 2000 Hz | 0,79 ms | 0,79 ms | 1,2 ms |
| 10 000 Hz | 0,71 ms | 0,71 ms | 0,23 ms |

La formule suppose un rythme qui bouge d'au moins un échantillon d'un battement à l'autre. À 500 Hz, ce n'est plus le
cas ici, d'où l'écart. Le seuil de 5 % est un choix de l'app. Non fait : placer R entre deux échantillons
(interpolation), qui changerait les RMSSD.
