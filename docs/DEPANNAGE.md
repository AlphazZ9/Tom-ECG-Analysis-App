# Dépannage

*[English version](TROUBLESHOOTING.md)*

Commencez par le journal et l'auto-test : ensemble, ils disent ce qui s'est
passé dans la plupart des cas, et c'est ce qu'il faut joindre à un
signalement de bug.

## Où est le journal ?

**⋯ → Open log folder** dans l'application l'ouvre. Sinon :

| Système | Dossier                                                    |
|---------|------------------------------------------------------------|
| macOS   | `~/Library/Logs/TomECG`                                     |
| Windows | `%LOCALAPPDATA%\TomECG\Logs`                                |
| Linux   | `~/.local/state/tomecg/logs` (ou `$XDG_STATE_HOME/tomecg/logs`) |

Envoyez `ecg.log` (et `ecg.log.1`… si le problème est plus ancien). Chaque
démarrage y écrit les versions de l'application, de Python, de Tk et des
bibliothèques ; toute erreur inattendue y est écrite avec sa trace complète,
même quand aucune fenêtre ne s'est affichée. Cinq fichiers de 1 Mo au plus
sont gardés. Le journal contient des chemins de fichiers et des messages,
aucune donnée de signal.

Le lanceur en un clic a son propre journal pour les erreurs survenues avant
le démarrage de l'application : `dernier_lancement.log` dans
`%LOCALAPPDATA%\TomECG` (Windows).

## L'application ne démarre pas : lancez l'auto-test

L'auto-test vérifie les bibliothèques, une détection de pics sur un ECG
synthétique, les processus de calcul et la fenêtre principale (ouverte puis
refermée), et note OK ou FAIL avec l'erreur pour chaque étape. Il ne modifie
rien.

- Application autonome, Windows (PowerShell, dans le dossier extrait) :
  `& ".\Tom ECG Analysis.exe" --self-test --report "$env:USERPROFILE\Desktop\self_test.txt"`
- Application autonome, macOS (Terminal) :
  `"/Applications/Tom ECG Analysis.app/Contents/MacOS/Tom ECG Analysis" --self-test`
- Depuis le code ou l'environnement du lanceur : `python -m ecg --self-test`

Sans `--report`, le rapport va dans le dossier du journal (`self_test.txt`).
Si le test passe mais que l'application ne s'ouvre pas par double-clic,
c'est le poste (antivirus, droits) qui la bloque, pas l'application.

**Windows, « Failed to load Python DLL … python312.dll ».** Le dossier
extrait est incomplet (extraire tout le zip, pas seulement le `.exe`), un
antivirus a supprimé un fichier, ou le dossier est dans un OneDrive
synchronisé. Détails dans
[packaging/README_BUILD.md](../packaging/README_BUILD.md#dépannage).

## macOS : « impossible d'ouvrir » (Gatekeeper)

Ni l'application ni le lanceur ne sont signés par un développeur Apple : macOS
bloque la première ouverture.

- macOS 15 (Sequoia) ou plus récent : essayez de l'ouvrir une fois, cliquez
  sur **OK**, puis *Réglages Système > Confidentialité et sécurité* >
  **Ouvrir quand même**, et confirmez avec votre mot de passe.
- macOS 14 ou plus ancien : clic droit (ou Ctrl+clic) > **Ouvrir** >
  **Ouvrir**.
- « est endommagé et ne peut pas être ouvert » (fréquent sur Apple Silicon
  pour une application téléchargée) : dans le Terminal,
  `xattr -cr "/Applications/Tom ECG Analysis.app"`. Pour le lanceur :
  `xattr -d com.apple.quarantine "/chemin/vers/Lancer ECG.command"` (glissez
  le fichier dans le Terminal pour écrire son chemin), et `chmod +x` sur le
  même chemin si macOS indique que le fichier n'est pas exécutable.

## Tcl/Tk : la fenêtre ne s'ouvre pas, ou l'application est très lente sur macOS

L'interface utilise Tk, fourni avec Python.

- **« Can't find a usable init.tcl »** — les Python de uv jusqu'au 3.12.11
  cherchent Tcl à côté du Python de l'environnement virtuel. L'application
  pointe elle-même Tcl et Tk vers l'installation de base ; si vous voyez
  cette erreur, vérifiez que `TCL_LIBRARY` / `TK_LIBRARY` ne désignent pas
  un mauvais dossier dans votre shell.
- **Dessin très lent sur macOS** — Tk 9 dessine 20 à 40 fois plus lentement
  que Tk 8.6 sur macOS. Le lanceur installe Python 3.12.11 (Tk 8.6) pour
  cette raison, et le journal avertit « Tk 9 … » au démarrage quand
  l'application tourne sur Tk 9. Avec votre propre Python : utilisez un
  Python avec Tk 8.6. Le Python d'Apple (`/usr/bin/python3`, Tk 8.5) n'est
  pas pris en charge.
- **Linux, « No module named tkinter »** — installez le paquet Tk de votre
  distribution (par ex. `sudo apt install python3-tk`).

## Trous dans le signal (échantillons manquants)

Un fichier peut contenir des échantillons manquants (valeurs NaN ou
infinies : pause de l'enregistreur, paquet perdu, export avec des trous). Ils
sont repérés au chargement ; chaque trou devient une région bruitée à part,
note *Missing samples*, élargie de 50 ms de chaque côté, et la ligne d'état
indique en orange combien de trous et quelle durée. Aucun pic R n'est pris
dans le trou ni dans ses marges, tout intervalle RR qui le traverse est
écarté de la fréquence cardiaque et de la VFC, et l'onglet Breathing n'y
cherche pas de respiration. Avant la 6.3.0, un tel fichier ne donnait aucun
pic : mettez l'application à jour. Plus de détails dans le
[guide utilisateur](USER_GUIDE.md) (*Missing samples*, en anglais).

## Aucun pic, ou beaucoup trop

- Vérifiez la fréquence d'échantillonnage affichée avec le nom du canal dans
  l'en-tête (elle est demandée si le fichier ne la donne pas, et se corrige
  alors dans la fiche Recording) : une fréquence fausse décale toutes les
  fenêtres utilisées par la détection.
- Les cœurs lents (sous ~450 bpm : anesthésie profonde, bradycardie) sont
  détectés de façon fiable depuis la correction listée dans le
  [journal des modifications](../CHANGELOG.md) (#48).
- Longs passages plats ou saturés : marquez-les comme bruit (**Mark Noise**),
  puis relancez **Detect Peaks**.

## Remettre les réglages à zéro

Les réglages sont dans votre dossier personnel, un fichier chacun, et
peuvent être supprimés application fermée : `~/.ecg_theme.json` (apparence),
`~/.ecg_marker_prefs.json`, `~/.ecg_analyze_all.json`,
`~/.ecg_segment_templates.json`, `~/.ecg_wave_template.json`,
`~/.ecg_ml_detector.json` / `.skops` (détecteur entraîné) et le dossier
`~/.ecg_sessions` (sessions enregistrées — gardez-le si vous voulez retrouver
vos sessions). Voir [Désinstaller](../README.fr.md#désinstaller).
