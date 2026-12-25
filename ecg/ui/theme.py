# -*- coding: utf-8 -*-
"""
ecg.ui.theme
------------
Colour/font globals, ThemeConfig, and apply_theme_config().

This module owns all mutable UI colour globals (BG, PANEL, BLUE, ...) and
the PLOT and CHART dicts.  After a theme change, call apply_theme_config(tc) which
updates every global in-place and then calls _sync_to_submodules() to push
the new values into all already-imported ecg.ui.* modules so that their
references (captured at import time) stay current.
"""
from __future__ import annotations

import colorsys
import contextlib
import dataclasses
import functools
import json
import logging
import sys
import types as _types
from pathlib import Path
from typing import Optional

import customtkinter as ctk  # type: ignore[import-untyped]
import matplotlib.pyplot as plt

log = logging.getLogger("ecg")

# Optional deps (checked at runtime)
# neurokit2 is imported on first use (half of the start-up's imports).
# Re-exported: other modules import NK_AVAILABLE / nk from here.
from ecg.lazy_nk import NK_AVAILABLE, nk  # noqa: E402, F401

try:
    import h5py  # type: ignore[import-untyped]
    H5_AVAILABLE = True
except ImportError:
    h5py: Optional[_types.ModuleType] = None
    H5_AVAILABLE = False

ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

# ════════════════════════════════════════════════════════════
#  THEME SYSTEM  (colours, fonts, presets, persistence)
# ════════════════════════════════════════════════════════════

THEME_PATH:        Path = Path.home() / ".ecg_theme.json"
_THEME_PATH_LEGACY: Path = Path.home() / ".ecg_theme.pkl"   # migrated on first load

# App icon (the red "chat narquois"): PNGs for the window and taskbar, and the
# .ico Windows uses for title bars. Generated from packaging/icon/*.svg by
# tools/build_icons.py; bundled into the standalone apps by packaging/ecg.spec.
APP_ICON_DIR: Path = Path(__file__).resolve().parent / "assets"
APP_ICON_PATH: str | None = (str(APP_ICON_DIR / "icon_256.png")
                             if (APP_ICON_DIR / "icon_256.png").exists() else None)


# ── Chart colour palettes ────────────────────────────────────────────────
# The colours of the charts only, chosen apart from the Light / Dark preset
# (the window keeps its own colours). Each palette gives the ECG trace, the
# accepted R peaks, the filtered trace and six series colours. The series
# take the place of the six hue families the charts draw with (see
# _CHART_FAMILIES): 0 blue, 1 green, 2 purple, 3 pink, 4 teal, 5 orange --
# the order also used for segments (Compare) and groups (Group tab).
#
# Colours that carry a meaning never follow the palette: the red threshold
# and rejected peaks, the artefact-type colours, the noise zones, the
# selection highlight, the arrhythmia types, the wave identities.
#
# "Classic" is the colours the app has always had (series None: every
# chart keeps its own colour, nothing is derived). A palette may give its
# own colours for dark mode ("dark"), used as given; the others are
# lightened for it like the extended palette (_adapt_for_mode).
DEFAULT_CHART_PALETTE = "Classic"
CHART_PALETTES: "dict[str, dict]" = {
    "Classic": dict(
        description="The app's original colours",
        signal=None, rpeak=None, filtered=None, series=None),
    "Okabe-Ito": dict(
        description="Colour-blind safe (Okabe & Ito, 2008)",
        signal="#0072B2", rpeak="#009E73", filtered="#CC79A7",
        series=("#0072B2", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#E69F00")),
    "Tol Bright": dict(
        description="Colour-blind safe (Paul Tol, bright)",
        signal="#4477AA", rpeak="#228833", filtered="#AA3377",
        series=("#4477AA", "#228833", "#AA3377", "#EE6677", "#66CCEE", "#CCBB44")),
    "Tol Vibrant": dict(
        description="Colour-blind safe (Paul Tol, vibrant)",
        signal="#0077BB", rpeak="#009988", filtered="#EE3377",
        series=("#0077BB", "#009988", "#EE3377", "#CC3311", "#33BBEE", "#EE7733")),
    "Tol Muted": dict(
        description="Colour-blind safe (Paul Tol, muted)",
        signal="#332288", rpeak="#117733", filtered="#882255",
        series=("#332288", "#117733", "#882255", "#CC6677", "#44AA99", "#DDCC77")),
    "Viridis": dict(
        description="Blue, teal and green of the viridis map",
        signal="#3B528B", rpeak="#5EC962", filtered="#440154",
        series=("#3B528B", "#5EC962", "#440154", "#21918C", "#2C728E", "#B5DE2B")),
    "Plasma": dict(
        description="Deep blue, magenta and orange of the plasma map",
        signal="#0D0887", rpeak="#E16462", filtered="#9C179E",
        series=("#0D0887", "#6A00A8", "#B12A90", "#E16462", "#5B02A3", "#FCA636")),
    "Matplotlib": dict(
        description="The default colours of matplotlib",
        signal="#1F77B4", rpeak="#2CA02C", filtered="#9467BD",
        series=("#1F77B4", "#2CA02C", "#9467BD", "#E377C2", "#17BECF", "#FF7F0E")),
    "Ocean": dict(
        description="Blues and sea greens",
        signal="#145C9E", rpeak="#1B998B", filtered="#0B4F6C",
        series=("#145C9E", "#1B998B", "#0B4F6C", "#5DA9E9", "#00A6A6", "#7FB069")),
    "Forest": dict(
        description="Greens, moss and bark",
        signal="#2D6A4F", rpeak="#95A532", filtered="#6B4226",
        series=("#2D6A4F", "#74A57F", "#6B4226", "#A68A64", "#40916C", "#BC6C25")),
    "Earth": dict(
        description="Browns and blue-greens (BrBG)",
        signal="#01665E", rpeak="#BF812D", filtered="#8C510A",
        series=("#01665E", "#35978F", "#8C510A", "#BF812D", "#80CDC1", "#DFC27D")),
    "Autumn": dict(
        description="Rust, olive and ochre",
        signal="#8B4513", rpeak="#6B8E23", filtered="#556B2F",
        series=("#8B4513", "#6B8E23", "#A0522D", "#CD853F", "#556B2F", "#D2691E")),
    "Sunset": dict(
        description="Indigo, rose and amber",
        signal="#2E294E", rpeak="#F46036", filtered="#9B2D6F",
        series=("#2E294E", "#1B998B", "#9B2D6F", "#F46036", "#541388", "#FFAA33")),
    "Lavender": dict(
        description="Purples and soft blues",
        signal="#5E4FA2", rpeak="#8E6C8A", filtered="#9E7BB5",
        series=("#5E4FA2", "#6A8EAE", "#9E7BB5", "#C27BA0", "#3288BD", "#B07AA1")),
    "Pastel": dict(
        description="Soft colours (darkened where needed to stay legible)",
        signal="#6C8EBF", rpeak="#82B366", filtered="#B5739D",
        series=("#6C8EBF", "#82B366", "#B5739D", "#E6A0C4", "#7EC8C8", "#F2B880")),
    "Neon": dict(
        description="Bright cyan, magenta and violet",
        signal="#00BBF9", rpeak="#00F5D4", filtered="#9B5DE5",
        series=("#00BBF9", "#00F5D4", "#9B5DE5", "#F15BB5", "#00C2A8", "#FF6D00")),
    "Nordic": dict(
        description="Frost blues and aurora tones",
        signal="#5E81AC", rpeak="#A3BE8C", filtered="#B48EAD",
        series=("#5E81AC", "#A3BE8C", "#B48EAD", "#D08770", "#88C0D0", "#EBCB8B")),
    "Solar": dict(
        description="Warm accents of a solarised scheme",
        signal="#268BD2", rpeak="#859900", filtered="#6C71C4",
        series=("#268BD2", "#859900", "#6C71C4", "#D33682", "#2AA198", "#B58900")),
    "High contrast": dict(
        description="Pure, saturated colours for projectors",
        signal="#0000CC", rpeak="#008000", filtered="#CC00CC",
        series=("#0000CC", "#008000", "#CC00CC", "#FF0080", "#008B8B", "#FF8000")),
    "Graphite": dict(
        description="Greys only, for black and white printing",
        signal="#222222", rpeak="#555555", filtered="#777777",
        series=("#222222", "#4D4D4D", "#6B6B6B", "#3A3A3A", "#5C5C5C", "#2B2B2B"),
        # Dark greys cannot be lightened apart on a dark plot: light greys
        # of their own there (used as given, not adapted).
        dark=dict(signal="#EEEEEE", rpeak="#BBBBBB", filtered="#999999",
                  series=("#EEEEEE", "#BDBDBD", "#9E9E9E", "#D6D6D6", "#ADADAD", "#E3E3E3"))),
}
APP_ICON_ICO: str | None = (str(APP_ICON_DIR / "icon.ico")
                            if (APP_ICON_DIR / "icon.ico").exists() else None)


class ThemeConfig:
    """Full UI colour + font configuration.

    All UI globals (BG, PANEL, CARD etc.) are derived from this object via
    apply_theme_config().  A ThemeConfig is serialised to THEME_PATH so it
    is restored automatically on next launch.
    """

    # Exactly two themes -- colours pulled from the Adaptive Workbench mockup
    # (ecg_layout_concepts.html) shown during the redesign brief.
    PRESETS: "dict[str, dict]" = {
        "Light": dict(
            is_dark=False,
            # PANEL == CARD deliberately (both pure white): the app's one
            # unified "neutral surface" token (chrome, workspace, plots,
            # dialogs -- see app.py's self.main/self.tabs and theme.py's
            # _make_plot_theme()) should read as white, not grey. Matching
            # CARD's exact value rather than a "close but different" off-white
            # avoids reintroducing the seam that BG-vs-PANEL used to cause.
            BG="#F4F5F7", PANEL="#FFFFFF", CARD="#FFFFFF",
            BORDER="#DCE0E5", BORDER2="#C7CDD4",
            TEXT="#1B222C", MUTED="#4F5866", LIGHT="#7E8895",   # contrast on white: 7.2 / 3.6
            RED="#D64545",  BLUE="#2D6CDF", GREEN="#2E9E5B", ORANGE="#E08A2A",
            plot_signal="#2D6CDF", plot_rpeak="#2E9E5B", plot_filtered="#6A1B9A",
            # Mockup tokens: context strip, hairlines inside cards, the
            # selected tab's text, warning text.
            STRIP_BG="#EEF3FC", HAIRLINE="#EEF0F3", ACCENT_TEXT="#1344A8",
            WARN_TEXT="#9A5A12", STRIP_EDGE="#9DB6E8",
            description="Clean, modern, restrained — the app's default look",
        ),
        "Dark": dict(
            is_dark=True,
            BG="#14171C", PANEL="#1B1F26", CARD="#1B1F26",
            BORDER="#2B3138", BORDER2="#3A4149",
            TEXT="#E7EAEE", MUTED="#A7B0BC", LIGHT="#7A838E",
            RED="#E5695F",  BLUE="#5B8DF5", GREEN="#4CBA7C", ORANGE="#E8A552",
            plot_signal="#5B8DF5", plot_rpeak="#4CBA7C", plot_filtered="#9125D2",
            STRIP_BG="#1C2635", HAIRLINE="#232831", ACCENT_TEXT="#8FB2F8",
            WARN_TEXT="#E8B36A", STRIP_EDGE="#3E5A85",
            description="The same design, low-light",
        ),
    }

    def __init__(self) -> None:
        self.preset_name: str   = "Light"
        self.font_family: str   = _detect_system_font()
        self.font_scale:  float = 1.0
        self.is_dark:     bool  = False
        self._colors:     dict  = dict(ThemeConfig.PRESETS["Light"])
        # Colours of the charts only (CHART_PALETTES): independent of the
        # Light / Dark preset, which apply_preset() leaves it alone.
        self.chart_palette: str = DEFAULT_CHART_PALETTE

    def __getattr__(self, name: str) -> str:
        """Forward colour attribute lookups to the internal _colors dict."""
        if name.startswith("_") or name in ("preset_name", "font_family",
                                             "font_scale", "is_dark",
                                             "chart_palette"):
            raise AttributeError(name)
        try:
            return self._colors[name]
        except KeyError:
            raise AttributeError(name)

    def apply_preset(self, name: str) -> None:
        preset = self.PRESETS.get(name)
        if preset is None:
            return
        self.preset_name = name
        self._colors     = dict(preset)
        self.is_dark     = preset["is_dark"]

    def font(self, size: int, bold: "bool | str" = False) -> "tuple[str, int, str]":
        """bold: False, True, or "semibold" (the mockup's weight 600: Tk
        has no numeric weights, so it is the family's Semibold face)."""
        scaled = max(8, int(round(size * self.font_scale)))
        if bold == "semibold":
            semi = _semibold_family(self.font_family)
            if semi:
                return (semi, scaled, "normal")
            bold = True
        return (self.font_family, scaled, "bold" if bold else "normal")

    def mono_font(self, size: int = 12) -> "tuple[str, int, str]":
        scaled = max(8, int(round(size * self.font_scale)))
        # Tk replaces a family the system does not have by a proportional one,
        # and the text tables lose their columns: Macs have no Consolas.
        family = "Menlo" if sys.platform == "darwin" else "Consolas"
        return (family, scaled, "normal")

    def save(self) -> None:
        """Persist this theme to ``THEME_PATH`` as a human-readable JSON file.

        JSON replaces the previous pickle format so theme files survive Python
        version upgrades and are inspectable with any text editor.
        """
        data = {
            "preset_name": self.preset_name,
            "font_family": self.font_family,
            "font_scale":  self.font_scale,
            "is_dark":     self.is_dark,
            "_colors":     self._colors,
            "chart_palette": self.chart_palette,
        }
        with open(THEME_PATH, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls) -> "ThemeConfig":
        """Load theme from ``THEME_PATH`` (JSON).

        Falls back to defaults on any error. Legacy pickle themes are not
        deserialised because pickle can execute arbitrary code during loading.
        """
        obj = cls()

        # ── Primary path: JSON ──────────────────────────────────────────────
        if THEME_PATH.exists():
            try:
                with open(THEME_PATH, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                # Only update recognised fields; ignore any unknown keys.
                # font_family is deliberately excluded -- it's no longer
                # user-configurable (no picker), so it always stays whatever
                # _detect_system_font() gave the fresh obj = cls() above,
                # rather than carrying forward a value someone picked back
                # when the now-removed font-family combo still existed.
                for field in ("preset_name", "font_scale", "is_dark", "_colors",
                              "chart_palette"):
                    if field in data:
                        setattr(obj, field, data[field])
                # A palette name this version does not know (an older or
                # newer theme file): the default colours, not an error.
                if obj.chart_palette not in CHART_PALETTES:
                    obj.chart_palette = DEFAULT_CHART_PALETTE
                # Migrate a preset removed in the 2-theme consolidation (e.g.
                # a pre-existing ~/.ecg_theme.json still says "Apple" or
                # "Nordic*") -- snap to whichever current preset matches the
                # saved is_dark, re-deriving _colors cleanly instead of
                # carrying the old palette forward under a name that no
                # longer exists.
                if obj.preset_name.rstrip("*") not in cls.PRESETS:
                    obj.apply_preset("Dark" if obj.is_dark else "Light")
                return obj
            except Exception as exc:
                log.warning(
                    "Theme file unreadable (%s) — using defaults. "
                    "Delete %s to suppress this message.", exc, THEME_PATH)
                return obj

        # Preserve old data but never execute pickle payloads during startup.
        if _THEME_PATH_LEGACY.exists():
            log.warning(
                "Ignoring legacy pickle theme at %s; set the theme again to "
                "save it in JSON", _THEME_PATH_LEGACY)

        return obj


@functools.lru_cache(maxsize=1)
def _detect_system_font() -> str:
    """Pick the best available UI font for the current platform.

    Memoized: font_family is deliberately NOT persisted to THEME_PATH (see
    the comment in ThemeConfig.load()), so without this cache every
    ThemeConfig() -- including one built fresh each time the Theme dialog
    opens (dialogs.py's `self._working = ThemeConfig.load()`) -- spins up
    and tears down a whole second Tk() interpreter purely to enumerate
    fonts again. Caching in-process (not on disk) keeps the "always
    re-detect, never carry forward a stale value" intent while paying the
    cost once per run instead of once per ThemeConfig().
    """
    import sys
    import tkinter as _tk
    import tkinter.font as _tkf
    try:
        root = _tk.Tk(); root.withdraw()
        available = set(_tkf.families(root)); root.destroy()
        candidates = (
            ["Segoe UI Variable", "Segoe UI", "Calibri"] if sys.platform == "win32"
            else ["SF Pro Text", "SF Pro Display", ".AppleSystemUIFont",
                  "Helvetica Neue", "Helvetica"] if sys.platform == "darwin"
            else ["Inter", "Ubuntu", "Cantarell", "Noto Sans", "DejaVu Sans"]
        )
        for f in candidates:
            if f in available:
                return f
    except Exception as e:
        log.warning("Font detection failed: %s", e)
    return "Helvetica"


@functools.lru_cache(maxsize=4)
def _semibold_family(family: str) -> str:
    """The Semibold face of *family* ("Segoe UI" -> "Segoe UI Semibold"), or
    "" when the system has none."""
    import tkinter as _tk
    import tkinter.font as _tkf
    try:
        root = _tk.Tk(); root.withdraw()
        available = set(_tkf.families(root)); root.destroy()
    except Exception:
        return ""
    for name in (f"{family} Semibold", f"{family} SemiBold", f"{family} Semibol"):
        if name in available:
            return name
    return ""


# Active theme singleton (loaded from disk or defaults)
THEME: ThemeConfig = ThemeConfig.load()


# Module-level UI globals mutated by apply_theme_config()
# ─────────────────────────────────────────────────────────
# These are module-level names because matplotlib drawing closures and widget
# constructors throughout ECGApp capture them by name at call time, not at
# definition time.  apply_theme_config() updates all of them atomically.
#
# ThemeColors is a typed snapshot — use it when you need to pass the full
# colour set as a value (e.g. to ExcelExporter or test helpers) without
# depending on the mutable globals directly.
@dataclasses.dataclass(frozen=True)
class ThemeColors:
    """Immutable snapshot of the active UI colour palette.

    Created by ``ThemeColors.from_globals()`` whenever you need a stable
    reference to the current theme (e.g. to pass into a background worker
    or a standalone test).  The module-level globals (BG, CARD, GREEN…)
    remain the live source of truth; this class is a value copy.
    """
    BG:      str = "#F5F5F7"
    PANEL:   str = "#FAFAFA"
    CARD:    str = "#FFFFFF"
    BORDER:  str = "#D2D2D7"
    BORDER2: str = "#AEAEB2"
    RED:     str = "#FF3B30"
    BLUE:    str = "#0071E3"
    GREEN:   str = "#34C759"
    ORANGE:  str = "#FF9500"
    MUTED:   str = "#6E6E73"
    LIGHT:   str = "#AEAEB2"
    TEXT:    str = "#1D1D1F"

    @classmethod
    def from_globals(cls) -> "ThemeColors":
        """Capture the current module-level colour globals into a frozen copy."""
        return cls(
            BG=BG, PANEL=PANEL, CARD=CARD, BORDER=BORDER, BORDER2=BORDER2,
            RED=RED, BLUE=BLUE, GREEN=GREEN, ORANGE=ORANGE,
            MUTED=MUTED, LIGHT=LIGHT, TEXT=TEXT,
        )


BG      = THEME._colors.get("BG",      "#F5F5F7")
PANEL   = THEME._colors.get("PANEL",   "#FAFAFA")
CARD    = THEME._colors.get("CARD",    "#FFFFFF")
BORDER  = THEME._colors.get("BORDER",  "#D2D2D7")
BORDER2 = THEME._colors.get("BORDER2", "#AEAEB2")
RED     = THEME._colors.get("RED",     "#FF3B30")
BLUE    = THEME._colors.get("BLUE",    "#0071E3")
GREEN   = THEME._colors.get("GREEN",   "#34C759")
ORANGE  = THEME._colors.get("ORANGE",  "#FF9500")
MUTED   = THEME._colors.get("MUTED",   "#6E6E73")
LIGHT   = THEME._colors.get("LIGHT",   "#AEAEB2")
TEXT    = THEME._colors.get("TEXT",    "#1D1D1F")
# Mockup surface tokens. A theme file saved before they existed has no such
# keys: fall back on the current preset's values.
_PRESET_OF = lambda tc: ThemeConfig.PRESETS["Dark" if tc.is_dark else "Light"]  # noqa: E731
STRIP_BG    = THEME._colors.get("STRIP_BG",    _PRESET_OF(THEME)["STRIP_BG"])
HAIRLINE    = THEME._colors.get("HAIRLINE",    _PRESET_OF(THEME)["HAIRLINE"])
ACCENT_TEXT = THEME._colors.get("ACCENT_TEXT", _PRESET_OF(THEME)["ACCENT_TEXT"])
WARN_TEXT   = THEME._colors.get("WARN_TEXT",   _PRESET_OF(THEME)["WARN_TEXT"])
STRIP_EDGE  = THEME._colors.get("STRIP_EDGE",  _PRESET_OF(THEME)["STRIP_EDGE"])

# ── Extended colour palette (hover states, domain-specific accents) ──────
# Base (light-mode) hex values -- dark-mode variants are derived
# algorithmically by _adapt_for_mode()/_apply_extended_palette() below,
# computed once at import time and again in apply_theme_config(), rather
# than hand-tuned per preset: none of these historically varied with
# light/dark at all (unlike BG/PANEL/BLUE/... above, which come from
# THEME.PRESETS and already have real per-preset light+dark values).
_EXTENDED_PALETTE_BASE: "dict[str, str]" = {
    "BLUE_DARK":   "#1565C0",   # dark variant of BLUE (titles, active states)
    "BLUE_HOVER":  "#1344A8",   # hover state for BLUE buttons
    "BLUE_MID":    "#2196F3",   # mid-tone blue (info badges)
    "BLUE_DEEP":   "#0D47A1",   # deep navy blue
    "PURPLE":      "#6A1B9A",   # interpretation / annotation accent
    "PURPLE_DARK": "#4A148C",   # darker purple (annotation button)
    "PURPLE_LIGHT": "#AB47BC",  # artifact-review "duplicate" marker accent
    "PINK":        "#AD1457",   # PR / cardiac axis accent
    "TEAL":        "#26A69A",   # HRV / frequency domain accent
    "TEAL_DARK":   "#00695C",   # hover state for TEAL buttons (Compare Segments)
    "CYAN":        "#00BCD4",   # nonlinear metrics accent
    "CYAN_BRIGHT": "#00E5FF",   # Poincaré / scatter accent
    "GREEN_DARK":  "#2E7D32",   # QRS / normal range accent
    "GREEN_MID":   "#4CAF50",   # healthy threshold indicator
    "ORANGE_DARK": "#E65100",   # RR / heart-rate accent
    "ORANGE_DEEP": "#BF360C",   # QTc / deep orange accent
    "AMBER":       "#FF9800",   # warning / marginal value
    "AMBER_DARK":  "#FF6F00",   # QT dispersion accent
    "RED_DARK":    "#B71C1C",   # arrhythmia / danger hover
    "RED_MID":     "#F44336",   # arrhythmia mid-tone
    "RED_LIGHT":   "#EF5350",   # arrhythmia light tone
    "CORAL":       "#FF7043",   # rolling HRV accent
    "NAVY":        "#1A1A2E",   # dark background accent
    "GRAY":        "#888888",   # neutral / disabled text
    "GRAY_LIGHT":  "#E0E0E0",   # light separator / disabled bg
}


# Type-only declarations (no assignment -- a no-op at runtime) so static
# analyzers can resolve `from ecg.ui.theme import BLUE_DARK` etc. across
# every importing file. The real string values are still set exactly as
# by _set_extended_palette() below (one assignment per name); these give
# each its type for the importing files.
BLUE_DARK: str; BLUE_HOVER: str; BLUE_MID: str; BLUE_DEEP: str
PURPLE: str; PURPLE_DARK: str; PURPLE_LIGHT: str
PINK: str; TEAL: str; TEAL_DARK: str; CYAN: str; CYAN_BRIGHT: str
GREEN_DARK: str; GREEN_MID: str
ORANGE_DARK: str; ORANGE_DEEP: str; AMBER: str; AMBER_DARK: str
RED_DARK: str; RED_MID: str; RED_LIGHT: str
CORAL: str; NAVY: str; GRAY: str; GRAY_LIGHT: str


def _adapt_for_mode(hex_val: str, is_dark: bool) -> str:
    """Lighten an extended-palette colour for dark mode; unchanged in light.

    These accents never varied with the theme preset before. Rather than
    hand-tune 24 colours x 8 presets, bump HSL lightness by a fixed amount
    in dark mode so they stay legible/vivid against dark backgrounds
    instead of looking identical to (and often too dark/muddy on) light
    ones. Light mode returns hex_val unchanged, so the default theme's
    rendering is byte-for-byte the same as before this function existed.
    """
    if not is_dark:
        return hex_val
    r = int(hex_val[1:3], 16) / 255.0
    g = int(hex_val[3:5], 16) / 255.0
    b = int(hex_val[5:7], 16) / 255.0
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    r2, g2, b2 = colorsys.hls_to_rgb(h, min(1.0, l + 0.13), s)
    return "#{:02X}{:02X}{:02X}".format(
        int(round(r2 * 255)), int(round(g2 * 255)), int(round(b2 * 255)))


def _relative_luminance(hex_val: str) -> float:
    """WCAG 2 relative luminance of a #RRGGBB colour."""
    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (int(hex_val[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def contrast_ratio(a: str, b: str) -> float:
    """WCAG 2 contrast ratio of two #RRGGBB colours (1 to 21)."""
    la, lb = _relative_luminance(a), _relative_luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


# A line or a marker must stand out from the plot: WCAG 2's 3:1 for
# graphical objects.
CHART_MIN_CONTRAST = 3.0


def _palette_for_mode(palette: str, is_dark: bool) -> "tuple[dict, bool]":
    """(the palette's colours for the mode, whether to adapt them for it)."""
    pal = CHART_PALETTES.get(palette) or CHART_PALETTES[DEFAULT_CHART_PALETTE]
    if is_dark and pal.get("dark"):
        return {**pal, **pal["dark"]}, False
    return pal, is_dark


def _shift_lightness(hex_val: str, delta: float) -> str:
    r, g, b = (int(hex_val[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    r2, g2, b2 = colorsys.hls_to_rgb(h, min(0.97, max(0.03, l + delta)), s)
    return "#{:02X}{:02X}{:02X}".format(
        int(round(r2 * 255)), int(round(g2 * 255)), int(round(b2 * 255)))


def _legible_on(hex_val: str, bg: str, ratio: float = CHART_MIN_CONTRAST) -> str:
    """hex_val, darkened (light plot) or lightened (dark plot) just enough
    to reach *ratio* against *bg*; unchanged when it already does."""
    step = -0.02 if _relative_luminance(bg) > 0.18 else 0.02
    out = hex_val
    for _ in range(50):
        if contrast_ratio(out, bg) >= ratio:
            break
        out = _shift_lightness(out, step)
    return out


# Every hue name a chart draws with and can take from a palette: the
# palette's series it follows and the lightness offset that keeps the
# shades of one family (BLUE / BLUE_DARK / NAVY ...) apart.
_CHART_FAMILIES: "dict[str, tuple[int, float]]" = {
    "BLUE": (0, 0.0), "BLUE_DARK": (0, -0.08), "BLUE_MID": (0, 0.08),
    "BLUE_DEEP": (0, -0.14), "NAVY": (0, -0.20),
    "GREEN": (1, 0.0), "GREEN_DARK": (1, -0.08), "GREEN_MID": (1, 0.08),
    "PURPLE": (2, 0.0), "PURPLE_DARK": (2, -0.10),
    "PINK": (3, 0.0), "CORAL": (3, 0.08),
    "TEAL": (4, 0.0), "TEAL_DARK": (4, -0.08), "CYAN_BRIGHT": (4, 0.08),
    "ORANGE_DARK": (5, 0.0), "ORANGE_DEEP": (5, -0.08),
    "AMBER": (5, 0.08), "AMBER_DARK": (5, -0.04),
}
# The Classic colours of the Group tab's groups (group_tab_figure): blue /
# orange first, told apart by lightness too, not hue alone.
CLASSIC_GROUP_COLORS = ("#2563eb", "#ea580c", "#059669", "#7c3aed", "#db2777", "#0891b2")


def _make_chart(palette: str, is_dark: bool, bg: str,
                base: "dict[str, str]", ext: "dict[str, str]") -> "dict[str, str]":
    """The chart colours of *palette*: every name of _CHART_FAMILIES, plus
    seg0..seg5 (Compare segments) and grp0..grp5 (Group tab groups).

    base: the preset's BLUE / GREEN / RED, ext: the extended palette, both
    for the mode drawn in -- Classic returns exactly those, as before
    palettes existed. Any other palette is adapted to the mode
    (_adapt_for_mode, like the extended palette) and made legible on *bg*.
    """
    pal, adapt = _palette_for_mode(palette, is_dark)
    series = pal.get("series")
    if not series:
        out = {name: (base[name] if name in base else ext[name])
               for name in _CHART_FAMILIES}
        seg = (base["BLUE"], ext["ORANGE_DARK"], base["GREEN"],
               ext["PURPLE"], ext["TEAL"], base["RED"])
        grp = CLASSIC_GROUP_COLORS
    else:
        def fit(hex_val: str, delta: float = 0.0) -> str:
            shaded = _shift_lightness(hex_val, delta) if delta else hex_val
            return _legible_on(_adapt_for_mode(shaded, adapt), bg)
        out = {name: fit(series[i], d) for name, (i, d) in _CHART_FAMILIES.items()}
        seg = grp = tuple(fit(c) for c in series)
    out.update({f"seg{k}": c for k, c in enumerate(seg)})
    out.update({f"grp{k}": c for k, c in enumerate(grp)})
    return out


def _palette_plot_colours(tc, axes_bg: str) -> "dict[str, str]":
    """The PLOT entries a palette sets (trace, raw trace, filtered trace,
    accepted R peaks); empty for Classic, which keeps the preset's."""
    pal, adapt = _palette_for_mode(
        getattr(tc, "chart_palette", DEFAULT_CHART_PALETTE), tc.is_dark)
    if not pal.get("series"):
        return {}

    def fit(hex_val: str) -> str:
        return _legible_on(_adapt_for_mode(hex_val, adapt), axes_bg)
    return dict(signal=fit(pal["signal"]), raw=fit(pal["signal"]),
                filtered=fit(pal["filtered"]), rpeak_ok=fit(pal["rpeak"]))


def _apply_extended_palette(is_dark: bool) -> "dict[str, str]":
    """(Re)compute every extended-palette colour for the given mode, set the
    module's names (_set_extended_palette: plain assignments, visible to
    static analysis) and return the values (the COLOR_* aliases read them)."""
    values = {name: _adapt_for_mode(base, is_dark)
              for name, base in _EXTENDED_PALETTE_BASE.items()}
    _set_extended_palette(values)
    return values


def _set_extended_palette(ext: "dict") -> None:
    """The extended-palette names, one assignment each (was globals().update)."""
    global BLUE_DARK, BLUE_HOVER, BLUE_MID, BLUE_DEEP, PURPLE, PURPLE_DARK, PURPLE_LIGHT
    global PINK, TEAL, TEAL_DARK, CYAN, CYAN_BRIGHT, GREEN_DARK, GREEN_MID, ORANGE_DARK
    global ORANGE_DEEP, AMBER, AMBER_DARK, RED_DARK, RED_MID, RED_LIGHT, CORAL, NAVY, GRAY
    global GRAY_LIGHT
    BLUE_DARK = ext["BLUE_DARK"]
    BLUE_HOVER = ext["BLUE_HOVER"]
    BLUE_MID = ext["BLUE_MID"]
    BLUE_DEEP = ext["BLUE_DEEP"]
    PURPLE = ext["PURPLE"]
    PURPLE_DARK = ext["PURPLE_DARK"]
    PURPLE_LIGHT = ext["PURPLE_LIGHT"]
    PINK = ext["PINK"]
    TEAL = ext["TEAL"]
    TEAL_DARK = ext["TEAL_DARK"]
    CYAN = ext["CYAN"]
    CYAN_BRIGHT = ext["CYAN_BRIGHT"]
    GREEN_DARK = ext["GREEN_DARK"]
    GREEN_MID = ext["GREEN_MID"]
    ORANGE_DARK = ext["ORANGE_DARK"]
    ORANGE_DEEP = ext["ORANGE_DEEP"]
    AMBER = ext["AMBER"]
    AMBER_DARK = ext["AMBER_DARK"]
    RED_DARK = ext["RED_DARK"]
    RED_MID = ext["RED_MID"]
    RED_LIGHT = ext["RED_LIGHT"]
    CORAL = ext["CORAL"]
    NAVY = ext["NAVY"]
    GRAY = ext["GRAY"]
    GRAY_LIGHT = ext["GRAY_LIGHT"]


_EXT = _apply_extended_palette(THEME.is_dark)


def _make_artifact_type_color(ext: "dict[str, str]") -> "dict[str, str]":
    return {"nonphysio": ext["RED_LIGHT"], "ectopic": ext["AMBER"], "duplicate": ext["PURPLE_LIGHT"]}


ARTIFACT_TYPE_COLOR: dict[str, str] = _make_artifact_type_color(_EXT)


def _chart_for(tc, ext: "dict[str, str]", bg: "Optional[str]" = None) -> "dict[str, str]":
    """_make_chart for a theme config (its palette, mode and plot colour)."""
    colors = tc._colors
    preset = ThemeConfig.PRESETS["Dark" if tc.is_dark else "Light"]
    base = {k: colors.get(k, preset[k]) for k in ("BLUE", "GREEN", "RED")}
    return _make_chart(getattr(tc, "chart_palette", DEFAULT_CHART_PALETTE), tc.is_dark,
                       bg or colors.get("PANEL", preset["PANEL"]), base, ext)


def chart_palette_swatches(palette: str, is_dark: bool) -> "list[str]":
    """The colours *palette* draws with on a plot of the Light / Dark
    preset: the ECG trace, the accepted R peaks, the filtered trace, then
    the six series (the Appearance dialog's swatches)."""
    preset = ThemeConfig.PRESETS["Dark" if is_dark else "Light"]
    tc = _types.SimpleNamespace(is_dark=is_dark, _colors=dict(preset), chart_palette=palette)
    ext = {k: _adapt_for_mode(v, is_dark) for k, v in _EXTENDED_PALETTE_BASE.items()}
    chart = _chart_for(tc, ext)
    plot = _make_plot_theme(tc)
    return ([plot["signal"], plot["rpeak_ok"], plot["filtered"]]
            + [chart[f"seg{k}"] for k in range(6)])


# The chart colours in use, read by the charts at draw time
# (CHART["BLUE_DARK"], CHART["seg2"] ...): updated in place, like PLOT,
# when the theme or the palette changes, and swapped for the light
# variant on white while a figure is exported (light_plot_theme).
CHART: dict[str, str] = _chart_for(THEME, _EXT)

# ── Semantic action-colour tokens (rationalised palette, UI redesign) ────
# Aliases onto the already theme-aware core palette above -- not new
# colours, just names that describe INTENT (primary action / success /
# warning / danger / secondary) instead of a raw hue, so call sites stop
# picking colours ad hoc. See _btn()'s variant= parameter in app.py.
COLOR_PRIMARY         = BLUE
COLOR_PRIMARY_HOVER   = _EXT["BLUE_HOVER"]
COLOR_SUCCESS         = GREEN
COLOR_SUCCESS_HOVER   = _EXT["GREEN_DARK"]
COLOR_WARNING         = ORANGE
COLOR_WARNING_HOVER   = _EXT["ORANGE_DARK"]
COLOR_DANGER          = RED
COLOR_DANGER_HOVER    = _EXT["RED_DARK"]
COLOR_SECONDARY       = BORDER
COLOR_SECONDARY_HOVER = BORDER2

# ── Layout spacing tokens (single source of truth) ────────────────────────
# Previously duplicated byte-for-byte in app.py (twice) and re-derived with
# a `_`-prefixed local copy in analysis_controller.py/plots.py/sidebar.py to
# work around an imagined circular import -- theme.py is a leaf module (it
# imports nothing from ecg.ui.*), so every one of those modules can import
# these directly instead.
SPACE_XS = 2
SPACE_S  = 4
SPACE_M  = 8
SPACE_L  = 12
SPACE_XL = 16

# ── Control and surface sizes, from the mockup ───────────────────────────
BTN_H       = 30    # every button (compact: one density across the tabs)
BTN_H_LG    = 32    # header commands, mode pills
TAB_H       = 44    # tab heads
RADIUS      = 6     # buttons, entries, chips, plot frames, stat cells
CARD_RADIUS = 8     # cards
CARD_PAD    = 16    # inside a card (the mockup's padding)
PAGE_PAD_X  = 24    # page margin left / right of the cards
PAGE_PAD_Y  = 16    # above the first card (the mockup's 20, less on a laptop)
PAGE_GAP    = 12    # between cards (the mockup's 16, less on a laptop)


def button_style(kind: str = "secondary", *, large: bool = False, **overrides) -> "dict":
    """CTkButton keyword arguments for the mockup's button kinds, read from
    the live palette (call it at build time, after any theme change):

    - "primary":   blue fill, white text (one per area: the main action);
    - "secondary": white with a 1 px #C7CDD4 border, dark text;
    - "pill_on" / "pill_off": a selected / unselected segment (rounded ends);
    - "accent":    white with a 1 px blue border and blue text (the main
                   ones of a row of secondary buttons, e.g. Excel / Prism);
    - "link":      no fill, blue text (inline actions);
    - "danger":    red fill, white text.

    Height is BTN_H (BTN_H_LG with large=True or for pills), scaled with the
    fonts. Callers pass width/command/text beside it; any key given in
    *overrides* (a taller height, another font) replaces the style's.
    """
    h = int(round((BTN_H_LG if large or kind.startswith("pill") else BTN_H)
                  * THEME.font_scale))
    base = dict(height=h, corner_radius=RADIUS, border_width=0, font=FONT_BTN_SEC,
                text_color_disabled=LIGHT)
    if kind == "primary":
        base.update(fg_color=BLUE, hover_color=BLUE_HOVER, text_color="white",
                    font=FONT_BTN_PRIMARY)
    elif kind == "danger":
        base.update(fg_color=RED, hover_color=RED_DARK, text_color="white")
    elif kind == "pill_on":
        base.update(fg_color=BLUE, hover_color=BLUE_HOVER, text_color="white",
                    border_width=1, border_color=BLUE, corner_radius=h // 2,
                    font=FONT_CARD_TITLE)
    elif kind == "pill_off":
        base.update(fg_color=CARD, hover_color=BG, text_color=TEXT, border_width=1,
                    border_color=BORDER2, corner_radius=h // 2, font=FONT_BODY)
    elif kind == "accent":
        base.update(fg_color=CARD, hover_color=BG, text_color=BLUE, border_width=1,
                    border_color=BLUE)
    elif kind == "link":
        base.update(fg_color="transparent", hover_color=BG, text_color=BLUE)
    else:
        base.update(fg_color=CARD, hover_color=BG, text_color=TEXT, border_width=1,
                    border_color=BORDER2)
    base.update(overrides)
    return base


def disabled_style() -> "dict":
    """The look of a disabled button of any kind: no fill colour that reads
    as clickable, a light border, light text."""
    return dict(fg_color=BG, hover_color=BG, text_color=LIGHT, text_color_disabled=LIGHT,
                border_width=1, border_color=BORDER)


def input_style(*, strip: bool = False, **overrides) -> "dict":
    """CTkEntry / CTkComboBox / CTkOptionMenu-compatible keyword arguments for
    an input: white, 1 px #C7CDD4 border, 6 px corners, BTN_H tall. With
    strip=True, the context strip's compact bold entry (28 px, blue edge)."""
    if strip:
        return dict(height=int(round(28 * THEME.font_scale)), corner_radius=4,
                    border_width=1, border_color=STRIP_EDGE, fg_color=CARD,
                    text_color=TEXT, placeholder_text_color=MUTED, font=THEME.font(12, True))
    base = dict(height=int(round(BTN_H * THEME.font_scale)), corner_radius=RADIUS,
                border_width=1, border_color=BORDER2, fg_color=CARD, text_color=TEXT,
                placeholder_text_color=LIGHT, font=FONT_BODY)
    base.update(overrides)
    return base


def combo_style(**overrides) -> "dict":
    """CTkComboBox keyword arguments: the mockup's white select, its list in
    the same colours."""
    base = input_style()
    base.pop("placeholder_text_color")     # an entry's option, not a combobox's
    # CTkComboBox paints its arrow area over the border: a light grey tab
    # keeps the outline whole and the arrow visible.
    base.update(button_color=BORDER, button_hover_color=BORDER2, dropdown_fg_color=CARD,
                dropdown_hover_color=BG, dropdown_text_color=TEXT, dropdown_font=FONT_BODY)
    base.update(overrides)
    return base


def chip_style(active: bool = False) -> "dict":
    """A rounded chip of the detection bar (Filters, Annotations, Noise):
    white bordered, or the strip blue with a blue edge while it is open /
    applies something."""
    h = int(round(BTN_H * THEME.font_scale))
    if active:
        return dict(height=h, corner_radius=h // 2, border_width=1, border_color=BLUE,
                    fg_color=STRIP_BG, hover_color=STRIP_BG, text_color=ACCENT_TEXT,
                    font=FONT_BTN_SEC)
    return dict(height=h, corner_radius=h // 2, border_width=1, border_color=BORDER2,
                fg_color=CARD, hover_color=BG, text_color=TEXT, font=FONT_BODY)


def toggle_style(on: bool, *, warn: bool = False) -> "dict":
    """The colours of an on/off button: off is a secondary button; on is the
    strip blue with a blue edge (the mockup's open Filters chip), or an
    orange fill for a mode that changes what a click does (warn=True)."""
    if on and warn:
        return dict(fg_color=ORANGE, hover_color=ORANGE_DEEP, text_color="white",
                    border_width=1, border_color=ORANGE)
    if on:
        return dict(fg_color=STRIP_BG, hover_color=STRIP_BG, text_color=ACCENT_TEXT,
                    border_width=1, border_color=BLUE)
    return dict(fg_color=CARD, hover_color=BG, text_color=TEXT, border_width=1,
                border_color=BORDER2)


def card_style() -> "dict":
    """CTkFrame keyword arguments for a card: white, 1 px border, 8 px corners."""
    return dict(fg_color=CARD, corner_radius=CARD_RADIUS, border_width=1, border_color=BORDER)


def cell_style() -> "dict":
    """A stat cell inside a card: the page grey, 6 px corners, no border."""
    return dict(fg_color=BG, corner_radius=RADIUS, border_width=0)


def _make_preset_plot_theme(tc: "ThemeConfig") -> "dict[str, str]":
    if tc.is_dark:
        return dict(
            # bg == axes deliberately: BG and PANEL are two subtly different
            # greys (workspace vs chrome), which read as an unwanted seam
            # between a plot's figure margin and its own axes rectangle, and
            # between the plot and the panel around it. Using PANEL for both
            # makes every plot one flat, consistent grey that matches its
            # surroundings -- see also self.main/self.tabs in app.py, which
            # apply the same fix to the workspace area itself.
            bg=tc._colors.get("PANEL",  "#1B1F26"),
            axes=tc._colors.get("PANEL", "#1B1F26"),
            grid=tc._colors.get("BORDER","#4C566A"),
            text=tc._colors.get("TEXT",  "#ECEFF4"),
            muted=tc._colors.get("MUTED","#BEC7D8"),
            border=tc._colors.get("BORDER2","#5E81AC"),
            signal=tc._colors.get("plot_signal", "#88C0D0"),
            raw=tc._colors.get("BLUE", "#5B8DF5"),
            filtered=tc._colors.get("plot_filtered", "#9125D2"),
            rpeak_ok=tc._colors.get("plot_rpeak", "#A3BE8C"),
            rpeak_bad=tc._colors.get("MUTED", "#7D8590"),
            threshold=tc._colors.get("RED", "#BF616A"),
        )
    else:
        return dict(
            bg=tc._colors.get("PANEL",  "#ECEEF1"),
            axes=tc._colors.get("PANEL", "#ECEEF1"),
            grid=tc._colors.get("BORDER","#DDE1EA"),
            text=tc._colors.get("TEXT",  "#0F172A"),
            muted=tc._colors.get("MUTED","#64748B"),
            border=tc._colors.get("BORDER2","#B0B7C3"),
            signal=tc._colors.get("plot_signal", "#1A56DB"),
            raw=tc._colors.get("BLUE", "#2D6CDF"),
            filtered=tc._colors.get("plot_filtered", "#6A1B9A"),
            rpeak_ok=tc._colors.get("plot_rpeak", "#1B5E20"),
            rpeak_bad=tc._colors.get("BORDER2", "#B0B7C3"),
            threshold=tc._colors.get("RED", "#C62828"),
        )


def _make_plot_theme(tc: "ThemeConfig") -> "dict[str, str]":
    """The plot colours of the preset, with the chart palette's traces."""
    plot = _make_preset_plot_theme(tc)
    plot.update(_palette_plot_colours(tc, plot["axes"]))
    return plot


PLOT: dict[str, str] = _make_plot_theme(THEME)


def apply_theme_config(tc: "ThemeConfig") -> None:
    """Update all module-level colour globals and matplotlib rcParams from tc.

    Must be followed by ECGApp._rebuild_ui() to repaint the entire widget tree.
    """
    global BG, PANEL, CARD, BORDER, BORDER2, RED, BLUE, GREEN, ORANGE
    global MUTED, LIGHT, TEXT, PLOT
    global STRIP_BG, HAIRLINE, ACCENT_TEXT, WARN_TEXT, STRIP_EDGE
    global COLOR_PRIMARY, COLOR_PRIMARY_HOVER, COLOR_SUCCESS, COLOR_SUCCESS_HOVER
    global COLOR_WARNING, COLOR_WARNING_HOVER, COLOR_DANGER, COLOR_DANGER_HOVER
    global COLOR_SECONDARY, COLOR_SECONDARY_HOVER

    BG      = tc._colors.get("BG",      BG)
    PANEL   = tc._colors.get("PANEL",   PANEL)
    CARD    = tc._colors.get("CARD",    CARD)
    BORDER  = tc._colors.get("BORDER",  BORDER)
    BORDER2 = tc._colors.get("BORDER2", BORDER2)
    RED     = tc._colors.get("RED",     RED)
    BLUE    = tc._colors.get("BLUE",    BLUE)
    GREEN   = tc._colors.get("GREEN",   GREEN)
    ORANGE  = tc._colors.get("ORANGE",  ORANGE)
    MUTED   = tc._colors.get("MUTED",   MUTED)
    LIGHT   = tc._colors.get("LIGHT",   LIGHT)
    TEXT    = tc._colors.get("TEXT",    TEXT)
    STRIP_BG    = tc._colors.get("STRIP_BG",    _PRESET_OF(tc)["STRIP_BG"])
    HAIRLINE    = tc._colors.get("HAIRLINE",    _PRESET_OF(tc)["HAIRLINE"])
    ACCENT_TEXT = tc._colors.get("ACCENT_TEXT", _PRESET_OF(tc)["ACCENT_TEXT"])
    WARN_TEXT   = tc._colors.get("WARN_TEXT",   _PRESET_OF(tc)["WARN_TEXT"])
    STRIP_EDGE  = tc._colors.get("STRIP_EDGE",  _PRESET_OF(tc)["STRIP_EDGE"])

    # Extended palette must be recomputed before the semantic aliases below,
    # which reference BLUE_HOVER/GREEN_DARK/ORANGE_DARK/RED_DARK from it.
    _ext = _apply_extended_palette(tc.is_dark)
    ARTIFACT_TYPE_COLOR.update(_make_artifact_type_color(_ext))

    COLOR_PRIMARY         = BLUE
    COLOR_PRIMARY_HOVER   = _ext["BLUE_HOVER"]
    COLOR_SUCCESS         = GREEN
    COLOR_SUCCESS_HOVER   = _ext["GREEN_DARK"]
    COLOR_WARNING         = ORANGE
    COLOR_WARNING_HOVER   = _ext["ORANGE_DARK"]
    COLOR_DANGER          = RED
    COLOR_DANGER_HOVER    = _ext["RED_DARK"]
    COLOR_SECONDARY       = BORDER
    COLOR_SECONDARY_HOVER = BORDER2

    plot_theme = _make_plot_theme(tc)
    PLOT.update(plot_theme)
    CHART.clear()
    CHART.update(_chart_for(tc, _ext))

    plt.rcParams.update({
        "figure.facecolor": plot_theme["bg"],
        "axes.facecolor":   plot_theme["axes"],
        "grid.color":       plot_theme["grid"],
        "axes.labelcolor":  plot_theme["text"],
        "xtick.color":      plot_theme["muted"],
        "ytick.color":      plot_theme["muted"],
        "text.color":       plot_theme["text"],
    })

    ctk.set_appearance_mode("dark" if tc.is_dark else "light")

    _set_fonts(_build_fonts(tc))

    _sync_to_submodules()


@contextlib.contextmanager
def light_plot_theme():
    """Draw with the Light theme's plot colours on white, whatever the theme
    on screen: a figure saved to a file (PNG / PDF / SVG on white paper)
    must not carry the dark theme's light text and grey axes. PLOT and the
    matplotlib text colours are put back on exit."""
    light = _types.SimpleNamespace(is_dark=False,
                                   _colors=dict(ThemeConfig.PRESETS["Light"]),
                                   chart_palette=THEME.chart_palette)
    paper = dict(_make_plot_theme(light), bg="#FFFFFF", axes="#FFFFFF")
    saved, saved_chart = dict(PLOT), dict(CHART)
    PLOT.update(paper)
    # The chart palette too, in its light variant on white.
    CHART.update(_chart_for(light, dict(_EXTENDED_PALETTE_BASE), bg="#FFFFFF"))
    try:
        with plt.rc_context({
                "figure.facecolor": paper["bg"], "axes.facecolor": paper["axes"],
                "grid.color": paper["grid"], "axes.labelcolor": paper["text"],
                "xtick.color": paper["muted"], "ytick.color": paper["muted"],
                "text.color": paper["text"]}):
            yield PLOT
    finally:
        PLOT.clear()
        PLOT.update(saved)
        CHART.clear()
        CHART.update(saved_chart)


# Figures written to a file for a paper: one style for every export.
# Journal sizes (≈8 pt text, 7 pt ticks), a sans-serif font available on
# Windows and macOS (Arial / Helvetica), and text kept as text in PDF and
# SVG so it stays editable in Illustrator / Inkscape.
PUBLICATION_RC: "dict[str, object]" = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.0, "savefig.dpi": 300,
    "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
}
# Widths of a journal figure (single and double column), inches.
FIG_W_1COL, FIG_W_2COL = 3.35, 6.9


@contextlib.contextmanager
def publication_style():
    """light_plot_theme (on white whatever the theme on screen) with
    PUBLICATION_RC: the style of every figure written to a file."""
    with light_plot_theme() as plot, plt.rc_context(PUBLICATION_RC):
        yield plot


def make_font(size: int = 12, bold: "bool | str" = False) -> "tuple[str, int, str]":
    """Return a font tuple scaled by the active THEME.font_scale."""
    return THEME.font(size, bold)


# ── Type scale, from the mockup (Segoe UI; sizes in px, × font_scale) ─────
# Weights: the mockup's 700 is bold, its 600 Segoe UI Semibold.
_FONT_SPECS: "dict[str, tuple[int, bool | str]]" = {
    "FONT_TITLE":        (15, True),        # app name in the header
    "FONT_SECTION_HDR":  (12, True),        # card titles (uppercase, muted)
    "FONT_LABEL":        (12, False),       # labels, context strip, chips
    "FONT_SMALL":        (11, False),       # captions, legends, notes
    "FONT_BODY":         (13, False),       # body text, tables, tab names
    "FONT_KPI_VALUE":    (18, "semibold"),  # stat-cell values
    "FONT_KPI_LABEL":    (11, False),       # stat-cell / KPI labels
    "FONT_KPI_HERO":     (24, True),        # KPI tile values
    "FONT_SCORE":        (40, True),        # the signal-quality score
    "FONT_BTN_PRIMARY":  (13, "semibold"),  # buttons (all weight 600)
    "FONT_BTN_SEC":      (13, "semibold"),
    "FONT_SIDEBAR_HDR":  (12, True),        # panel titles (uppercase, muted)
    "FONT_MICRO":        (10, False),
    "FONT_HINT":         (11, False),       # help / status text
    "FONT_BADGE":        (10, True),
    "FONT_SUBSECTION":   (11, True),
    "FONT_CARD_TITLE":   (13, True),        # bold body: selected tab, row heads
    "FONT_DIALOG_TITLE": (18, True),
}


def _build_fonts(tc: "ThemeConfig") -> "dict[str, tuple[str, int, str]]":
    fonts = {name: tc.font(size, weight) for name, (size, weight) in _FONT_SPECS.items()}
    fonts["FONT_MONO"] = tc.mono_font(12)
    return fonts


# Type-only declarations (set by _build_fonts below), as for the palette.
FONT_TITLE: "tuple[str, int, str]"; FONT_SECTION_HDR: "tuple[str, int, str]"
FONT_LABEL: "tuple[str, int, str]"; FONT_SMALL: "tuple[str, int, str]"
FONT_BODY: "tuple[str, int, str]"; FONT_MONO: "tuple[str, int, str]"
FONT_KPI_VALUE: "tuple[str, int, str]"; FONT_KPI_LABEL: "tuple[str, int, str]"
FONT_KPI_HERO: "tuple[str, int, str]"; FONT_SCORE: "tuple[str, int, str]"
FONT_BTN_PRIMARY: "tuple[str, int, str]"; FONT_BTN_SEC: "tuple[str, int, str]"
FONT_SIDEBAR_HDR: "tuple[str, int, str]"; FONT_MICRO: "tuple[str, int, str]"
FONT_HINT: "tuple[str, int, str]"; FONT_BADGE: "tuple[str, int, str]"
FONT_SUBSECTION: "tuple[str, int, str]"; FONT_CARD_TITLE: "tuple[str, int, str]"
FONT_DIALOG_TITLE: "tuple[str, int, str]"
def _set_fonts(fonts: "dict") -> None:
    """The FONT_* names, one assignment each (was globals().update)."""
    global FONT_TITLE, FONT_SECTION_HDR, FONT_LABEL, FONT_SMALL, FONT_BODY, FONT_KPI_VALUE
    global FONT_KPI_LABEL, FONT_KPI_HERO, FONT_SCORE, FONT_BTN_PRIMARY, FONT_BTN_SEC
    global FONT_SIDEBAR_HDR, FONT_MICRO, FONT_HINT, FONT_BADGE, FONT_SUBSECTION
    global FONT_CARD_TITLE, FONT_DIALOG_TITLE, FONT_MONO
    FONT_TITLE = fonts["FONT_TITLE"]
    FONT_SECTION_HDR = fonts["FONT_SECTION_HDR"]
    FONT_LABEL = fonts["FONT_LABEL"]
    FONT_SMALL = fonts["FONT_SMALL"]
    FONT_BODY = fonts["FONT_BODY"]
    FONT_KPI_VALUE = fonts["FONT_KPI_VALUE"]
    FONT_KPI_LABEL = fonts["FONT_KPI_LABEL"]
    FONT_KPI_HERO = fonts["FONT_KPI_HERO"]
    FONT_SCORE = fonts["FONT_SCORE"]
    FONT_BTN_PRIMARY = fonts["FONT_BTN_PRIMARY"]
    FONT_BTN_SEC = fonts["FONT_BTN_SEC"]
    FONT_SIDEBAR_HDR = fonts["FONT_SIDEBAR_HDR"]
    FONT_MICRO = fonts["FONT_MICRO"]
    FONT_HINT = fonts["FONT_HINT"]
    FONT_BADGE = fonts["FONT_BADGE"]
    FONT_SUBSECTION = fonts["FONT_SUBSECTION"]
    FONT_CARD_TITLE = fonts["FONT_CARD_TITLE"]
    FONT_DIALOG_TITLE = fonts["FONT_DIALOG_TITLE"]
    FONT_MONO = fonts["FONT_MONO"]


_set_fonts(_build_fonts(THEME))

_SYNC_COLOUR_NAMES = (
    "BG", "PANEL", "CARD", "BORDER", "BORDER2",
    "RED", "BLUE", "GREEN", "ORANGE", "MUTED", "LIGHT", "TEXT", "PLOT", "CHART",
    "STRIP_BG", "HAIRLINE", "ACCENT_TEXT", "WARN_TEXT", "STRIP_EDGE",
    "BLUE_DARK", "BLUE_HOVER", "BLUE_MID", "BLUE_DEEP",
    "PURPLE", "PURPLE_DARK", "PURPLE_LIGHT", "PINK", "TEAL", "TEAL_DARK", "CYAN", "CYAN_BRIGHT",
    "GREEN_DARK", "GREEN_MID", "ORANGE_DARK", "ORANGE_DEEP",
    "AMBER", "AMBER_DARK", "RED_DARK", "RED_MID", "RED_LIGHT",
    "CORAL", "NAVY", "GRAY", "GRAY_LIGHT",
    # Semantic action-colour tokens (rationalised palette, UI redesign)
    "COLOR_PRIMARY", "COLOR_PRIMARY_HOVER", "COLOR_SUCCESS", "COLOR_SUCCESS_HOVER",
    "COLOR_WARNING", "COLOR_WARNING_HOVER", "COLOR_DANGER", "COLOR_DANGER_HOVER",
    "COLOR_SECONDARY", "COLOR_SECONDARY_HOVER",
    "ARTIFACT_TYPE_COLOR",
)
_SYNC_FONT_NAMES = (
    "FONT_TITLE", "FONT_SECTION_HDR", "FONT_LABEL", "FONT_SMALL",
    "FONT_BODY", "FONT_MONO", "FONT_KPI_VALUE", "FONT_KPI_LABEL", "FONT_KPI_HERO",
    "FONT_BTN_PRIMARY", "FONT_BTN_SEC", "FONT_SIDEBAR_HDR",
    "FONT_MICRO", "FONT_HINT", "FONT_BADGE", "FONT_SUBSECTION", "FONT_CARD_TITLE",
    "FONT_DIALOG_TITLE", "FONT_SCORE",
)
# Every module below does `from ecg.ui.theme import BG, PANEL, ...` at
# import time, which copies the value once -- when apply_theme_config()
# rebinds these globals here, those copies go stale unless re-synced.
# Names are the fully-qualified dotted paths under the ecg.* package
# (matching sys.modules keys) since the reorg out of the old flat
# module layout; a bare "sidebar" or "app" would no longer match
# anything in sys.modules and this loop would silently become a no-op
# again (that exact bug -- a stale pre-package-move name list -- is why
# this function was a no-op for a while before the reorg too).
_SYNC_MODULES = (
    "ecg.ui.app", "ecg.ui.popover", "ecg.ui.plots", "ecg.ui.dialogs",
    "ecg.io.export", "ecg.core.models", "ecg.core.detection",
    "ecg.io.loaders", "ecg.core.analysis", "ecg.ui.wave_editor", "ecg.ui.pipeline",
    # Controller modules extracted from app.py -- each imports its own
    # subset of colour/font names at module scope, so each needs the
    # same re-sync or its colours freeze at whatever theme was active
    # when it was first imported (the same bug this function exists to
    # fix, just introduced by any new sibling module going forward).
    "ecg.ui.navigation_controller", "ecg.ui.export_controller",
    "ecg.ui.plot_controller", "ecg.ui.session_controller",
    "ecg.ui.detection_controller", "ecg.ui.signal_controller",
    "ecg.ui.analysis_controller",
    # New in the UI redesign (Phase 0) -- same requirement as every
    # module above: it imports colour/font names at module scope.
    "ecg.ui.widgets",
    # The mixin modules ecg.ui.app was split into -- same requirement.
    "ecg.ui.app_state_props", "ecg.ui.app_header_menus", "ecg.ui.app_toolbar",
    "ecg.ui.app_detection_bar", "ecg.ui.app_async", "ecg.ui.app_helpers",
    "ecg.ui.app_delegates", "ecg.ui.params_dialog", "ecg.ui.compare_segments",
    "ecg.ui.poincare_figure", "ecg.ui.group_figure", "ecg.ui.group_tab_figure",
    "ecg.ui.interval_figure",
    "ecg.ui.tab_detection", "ecg.ui.tab_hrv", "ecg.ui.tab_time_course", "ecg.ui.tab_events",
    "ecg.ui.tab_morphology", "ecg.ui.tab_report", "ecg.ui.tab_group",
    "ecg.ui.tabbar", "ecg.ui.context_strip", "ecg.ui.annotation_suggest_dialog",
    "ecg.ui.channel_dialog",
    "ecg.ui.fs_dialog",
    "ecg.ui.experiment_dialog",
    "ecg.ui.tab_breathing",
)


def _sync_to_submodules() -> None:
    """Push updated colour/font globals into all already-imported ecg.ui.* modules.

    Python module-level ``from ecg.ui.theme import BG`` copies the value at
    import time.  When apply_theme_config() mutates the globals here, those
    copies go stale.  This function iterates sys.modules and overwrites the
    copied names so every submodule always sees the current theme without
    needing a full reimport.
    """
    _this = sys.modules[__name__]
    _all  = _SYNC_COLOUR_NAMES + _SYNC_FONT_NAMES
    for mod_name, mod in list(sys.modules.items()):
        if mod_name in _SYNC_MODULES and mod is not _this and isinstance(mod, type(sys)):
            for name in _all:
                if hasattr(mod, name) and hasattr(_this, name):
                    try:
                        setattr(mod, name, getattr(_this, name))
                    except (AttributeError, TypeError):
                        pass
            # A plain name copy only helps modules that read PLOT/BG/... etc.
            # directly. A module that derives its OWN values from those names
            # once at import time (e.g. plots.py's Y-scale-bar colours, which
            # are computed from PANEL/BG/TEXT/BORDER2/MUTED) needs a chance to
            # recompute those derived values now that the names above were
            # just refreshed. Any submodule that defines a bare
            # `_on_theme_changed()` function gets called here for that.
            hook = getattr(mod, "_on_theme_changed", None)
            if callable(hook):
                try:
                    hook()
                except Exception as exc:
                    log.debug("%s._on_theme_changed() failed: %s", mod_name, exc)
