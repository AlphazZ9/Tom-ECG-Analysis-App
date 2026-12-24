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
