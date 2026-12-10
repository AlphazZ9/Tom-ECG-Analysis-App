"""theme.py sets its extended palette and fonts by plain assignments
(_set_extended_palette / _set_fonts, P2-4): every name exists at import and
follows a light <-> dark switch, as the old globals().update did."""
from __future__ import annotations

import pytest

from ecg.ui import theme


def _check(tc) -> None:
    for name, base in theme._EXTENDED_PALETTE_BASE.items():
        assert getattr(theme, name) == theme._adapt_for_mode(base, tc.is_dark), name
    for name, value in theme._build_fonts(tc).items():
        assert getattr(theme, name) == value, name


def test_names_set_at_import():
    _check(theme.THEME)


def test_names_follow_the_mode():
    tkinter = pytest.importorskip("tkinter")
    try:
        tkinter.Tk().destroy()
    except tkinter.TclError:
        pytest.skip("no display")
    original = theme.THEME.preset_name
    try:
        for preset in ("Dark", "Light"):
            tc = theme.ThemeConfig()
            tc.apply_preset(preset)
            theme.apply_theme_config(tc)
            _check(tc)
            assert theme.COLOR_PRIMARY_HOVER == theme.BLUE_HOVER
    finally:
        tc = theme.ThemeConfig()
        tc.apply_preset(original)
        theme.apply_theme_config(tc)
