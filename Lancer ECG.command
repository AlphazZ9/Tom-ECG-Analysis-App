#!/bin/bash
# ===========================================================================
#  Lancer ECG.command -- lanceur "un clic" de Tom ECG Analysis (macOS)
#
#  Double-cliquez sur ce fichier dans le Finder. Au premier lancement
#  (connexion Internet requise), il installe l'outil "uv", un Python 3.12
#  prive et les bibliotheques de l'application. Les lancements suivants
#  demarrent directement l'application, meme hors ligne.
#
#  PREMIER LANCEMENT - avertissement de securite macOS (Gatekeeper) :
#    macOS 15 (Sequoia) ou plus recent : double-cliquez une fois, cliquez
#    sur "OK", puis ouvrez Reglages Systeme > Confidentialite et securite,
#    descendez et cliquez sur "Ouvrir quand meme" a cote de
#    "Lancer ECG.command", puis confirmez avec votre mot de passe.
#    macOS 14 ou plus ancien : clic droit (ou Ctrl+clic) sur
#    "Lancer ECG.command" > Ouvrir, puis confirmez "Ouvrir".
#    A faire une seule fois.
#    Si cela ne suffit pas, ouvrez le Terminal et tapez :
#      xattr -d com.apple.quarantine "/chemin/vers/Lancer ECG.command"
#    (glissez le fichier dans la fenetre du Terminal pour ecrire le chemin).
#    Si le message dit que le fichier n'est pas executable :
#      chmod +x "/chemin/vers/Lancer ECG.command"
#
#  Environnement prive : ~/Library/Application Support/TomECG (Python 3.12 +
#  bibliotheques ; supprimez ce dossier pour tout reinstaller). uv garde aussi
#  un cache dans ~/.cache/uv ("uv cache clean" le vide). Variables optionnelles :
#    TOM_ECG_HOME            autre dossier pour l'environnement
#    UV_PYTHON_INSTALL_DIR   autre dossier pour Python (defaut TOM_ECG_HOME/python)
#    UV_CACHE_DIR            autre dossier pour le cache de uv
#  Mode diagnostic (Terminal) :  "./Lancer ECG.command" debug
#
#  Teste depuis le Terminal sur un Mac Apple Silicon, macOS 26 (dec. 2026).
# ===========================================================================
set -u

fail() {
    echo
    echo "  ERREUR : $*"
    echo
    read -r -p "  Appuyez sur Entree pour fermer cette fenetre..." _ || true
    exit 1
}

# Se placer dans le dossier du script (le Finder lance depuis ~).
cd "$(dirname "$0")" || fail "impossible d'acceder au dossier du lanceur."

if [ ! -f "ecg_app.py" ] || [ ! -f "requirements.txt" ] || [ ! -f "packaging/constraints.txt" ]; then
    fail "ce fichier doit rester dans le dossier de l'application
  (a cote de ecg_app.py et requirements.txt). Si vous avez telecharge le
  ZIP depuis GitHub, decompressez-le entierement puis relancez."
fi

TOM_ECG_HOME="${TOM_ECG_HOME:-$HOME/Library/Application Support/TomECG}"
# Python 3.12 prive, range lui aussi dans le dossier TomECG.
# 3.12.11 precisement : la derniere version de uv livree avec Tk 8.6. Les
# suivantes ont Tk 9, qui dessine 20 a 40 fois plus lentement sur macOS
# (35 s au lieu de 2 s pour ouvrir la fenetre, onglets qui rament).
PYVER="3.12.11"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$TOM_ECG_HOME/python}"
VENV="$TOM_ECG_HOME/venv"
PY="$VENV/bin/python"
STAMP="$TOM_ECG_HOME/requirements.sha256"
LOG="$TOM_ECG_HOME/dernier_lancement.log"
# Incrementer LAYOUT force une reinstallation chez tout le monde.
# v4 : Python 3.12.11 (Tk 8.6) au lieu du dernier 3.12 (Tk 9, tres lent).
# v5 : bibliotheques precompilees (--compile-bytecode), demarrage plus rapide.
LAYOUT="py31211-tk86-v5"
# uv prive dans TomECG : version connue, PATH de l'utilisateur non modifie
# (un vieux uv deja installe ne connait pas toutes les options ci-dessous).
export UV_INSTALL_DIR="${UV_INSTALL_DIR:-$TOM_ECG_HOME/uv}"
export UV_NO_MODIFY_PATH=1

HASH="$(shasum -a 256 requirements.txt 2>/dev/null | awk '{print $1}')"
HASH2="$(shasum -a 256 packaging/constraints.txt 2>/dev/null | awk '{print $1}')"
[ -n "$HASH" ] && [ -n "$HASH2" ] || fail "impossible de lire requirements.txt ou packaging/constraints.txt (shasum)."
WANT="$LAYOUT-$HASH-$HASH2"
HAVE=""
[ -f "$STAMP" ] && HAVE="$(head -n 1 "$STAMP")"

find_uv() {
    # Uniquement le uv prive (installe par ce lanceur dans UV_INSTALL_DIR).
    UV="$UV_INSTALL_DIR/uv"
    [ -x "$UV" ] && return 0
    UV=""
    return 1
}

# Etapes 2 et 3 : Python prive puis environnement et bibliotheques.
# $1 = "--reinstall" pour retelecharger Python, "" sinon.
make_env() {
    echo "  [2/4] Installation de Python $PYVER (prive, n'affecte pas le systeme)..."
    # --no-bin : ne pas ajouter de commande python3.12 dans ~/.local/bin.
    "$UV" python install "$PYVER" --no-bin ${1:+"$1"} \
        || fail "le telechargement de Python $PYVER a echoue. Verifiez la connexion Internet."
    echo

    echo "  [3/4] Preparation de l'environnement et des bibliotheques..."
    # Environnement recree a chaque mise a jour (rapide : uv garde un cache).
    # --managed-python : jamais le Python d'Apple (Tk 8.5) ni celui du systeme.
    "$UV" venv --clear --managed-python --python "$PYVER" "$VENV" \
        || fail "creation de l'environnement impossible dans $VENV.
  Supprimez ce dossier puis relancez."
    # -c : les versions testees (packaging/constraints.txt), pas les plus recentes.
    # --compile-bytecode : uv ne precompile pas les .py (pip le fait). Sans les
    # .pyc, chaque demarrage recompile tout (6,6 s au lieu de 2,3 s sur Mac).
    "$UV" pip install --python "$PY" --compile-bytecode \
        -r requirements.txt -c packaging/constraints.txt \
        || fail "l'installation des bibliotheques a echoue (voir ci-dessus).
  Le plus souvent : connexion Internet coupee ou bloquee. Relancez ; si
  l'erreur persiste, supprimez le dossier $TOM_ECG_HOME et reessayez."
}

check_app() {
    # Comme au demarrage de l'app : dire a Tcl ou est sa bibliotheque, sinon
    # "Can't find a usable init.tcl" s'affiche alors que tout va bien.
    "$PY" -c "from ecg.__main__ import _point_tcl_at_its_library as p; p()
import tkinter, customtkinter, neurokit2, ecg.ui.app" \
        || fail "les bibliotheques sont installees mais l'application ne se
  charge pas (voir le message Python ci-dessus). Envoyez une capture de
  cette fenetre au responsable de l'application."
}

# Version de Tk du Python de l'environnement (ex. "8.6"), vide si illisible.
tk_version() {
    "$PY" -c "import tkinter; print(tkinter.TkVersion)" 2>/dev/null || true
}

# Vrai si la version $1 est 9 ou plus (illisible : faux, check_app a deja
# verifie que tkinter se charge).
tk_too_new() {
    major="${1%%.*}"
    case "$major" in
        ""|*[!0-9]*) return 1 ;;
    esac
    [ "$major" -ge 9 ]
}

install_env() {
    echo
    echo "  ============================================================"
    echo "   Tom ECG Analysis - installation / mise a jour"
    echo "  ============================================================"
    echo "   Une connexion Internet est necessaire pour cette etape."
    echo "   Premiere installation : quelques minutes (environ 400 Mo)."
    echo "   Dossier utilise : $TOM_ECG_HOME"
    echo "  ------------------------------------------------------------"
    echo
    mkdir -p "$TOM_ECG_HOME" || fail "impossible de creer le dossier $TOM_ECG_HOME"

    if find_uv; then
        echo "  [1/4] Outil \"uv\" deja present."
    else
        echo "  [1/4] Installation de l'outil \"uv\" (gestionnaire Python)..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        find_uv || fail "l'installation de \"uv\" a echoue.
  Verifiez la connexion Internet (proxy / pare-feu ?) puis relancez.
  Installation manuelle possible : https://docs.astral.sh/uv/"
    fi
    echo "        $UV"
    echo

    make_env ""
    echo

    echo "  [4/4] Verification de l'application..."
    check_app
    # Tk 9 dessine 20 a 40 fois plus lentement sur macOS : si le Python
    # installe l'a quand meme (build uv different, UV_PYTHON_INSTALL_DIR
    # partage...), on le reinstalle une fois, puis on abandonne.
    TKV="$(tk_version)"
    if tk_too_new "$TKV"; then
        echo "  Tk $TKV detecte (attendu : 8.6). Reinstallation de Python $PYVER..."
        echo
        make_env "--reinstall"
        check_app
        TKV="$(tk_version)"
        tk_too_new "$TKV" && fail "Python $PYVER fournit Tk $TKV au lieu de Tk 8.6 ; l'application
  serait tres lente. Supprimez le dossier $TOM_ECG_HOME et relancez ; si
  le message revient, envoyez une capture de cette fenetre au responsable
  de l'application."
    fi
    echo "        Tk $TKV"

    printf '%s\n' "$WANT" > "$STAMP"
    echo
    echo "  Installation terminee. Demarrage de l'application..."
    echo
}

if [ ! -x "$PY" ] || [ "$HAVE" != "$WANT" ]; then
    install_env
fi

if [ "${1:-}" = "debug" ]; then
    echo "  Mode diagnostic : erreurs affichees ci-dessous."
    "$PY" ecg_app.py
    echo
    read -r -p "  Application fermee. Appuyez sur Entree..." _ || true
    exit 0
fi

# Demarrage detache : l'application continue si la fenetre Terminal est
# fermee. Les erreurs Python eventuelles vont dans $LOG.
nohup "$PY" ecg_app.py < /dev/null > "$LOG" 2>&1 &
disown 2>/dev/null || true
sleep 2
if ! kill -0 $! 2>/dev/null; then
    tail -n 30 "$LOG" 2>/dev/null
    fail "l'application s'est arretee au demarrage (voir le journal ci-dessus :
  $LOG)."
fi
echo "  Application demarree. Vous pouvez fermer cette fenetre Terminal."
exit 0
