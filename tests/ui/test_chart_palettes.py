"""Chart colour palettes (theme.CHART_PALETTES): the charts' colours,
chosen apart from the Light / Dark preset.

Classic must reproduce the colours the charts had before palettes existed;
every other palette must stay legible on the plot (3:1, WCAG 2's contrast
for graphical objects) in both modes and on the white of an export; the
choice is saved with the theme and survives a Light <-> Dark switch."""
from __future__ import annotations

import json
import types

import pytest

from ecg.ui import theme


def _tc(palette: str, dark: bool):
    preset = theme.ThemeConfig.PRESETS["Dark" if dark else "Light"]
    return types.SimpleNamespace(is_dark=dark, _colors=dict(preset), chart_palette=palette)


def _ext(dark: bool) -> "dict[str, str]":
    return {k: theme._adapt_for_mode(v, dark) for k, v in theme._EXTENDED_PALETTE_BASE.items()}


@pytest.fixture
def restore_chart():
    """Put THEME's palette, CHART and PLOT back after a test that changes them."""
    palette = theme.THEME.chart_palette
    chart, plot = dict(theme.CHART), dict(theme.PLOT)
    yield
    theme.THEME.chart_palette = palette
    theme.CHART.clear()
    theme.CHART.update(chart)
    theme.PLOT.clear()
    theme.PLOT.update(plot)


def test_about_twenty_palettes_classic_first_and_default():
    names = list(theme.CHART_PALETTES)
    assert len(names) == 20
    assert names[0] == theme.DEFAULT_CHART_PALETTE == "Classic"
    assert theme.ThemeConfig().chart_palette == "Classic"
    for name, pal in theme.CHART_PALETTES.items():
        assert pal["description"], name
        if name != "Classic":
            assert len(pal["series"]) == 6, name
            assert pal["signal"] and pal["rpeak"] and pal["filtered"], name


@pytest.mark.parametrize("dark", [False, True])
def test_classic_is_the_colours_the_charts_always_had(dark):
    tc = _tc("Classic", dark)
    ext = _ext(dark)
    chart = theme._chart_for(tc, ext)
    colors = tc._colors
    for name in theme._CHART_FAMILIES:
        expected = colors[name] if name in ("BLUE", "GREEN") else ext[name]
        assert chart[name] == expected, name
    # The old segment_color sequence and Group tab colours.
    assert [chart[f"seg{k}"] for k in range(6)] == [
        colors["BLUE"], ext["ORANGE_DARK"], colors["GREEN"], ext["PURPLE"], ext["TEAL"],
        colors["RED"]]
    assert tuple(chart[f"grp{k}"] for k in range(6)) == theme.CLASSIC_GROUP_COLORS
    # The plot traces stay the preset's own.
    assert theme._make_plot_theme(tc) == theme._make_preset_plot_theme(tc)


@pytest.mark.parametrize("dark", [False, True])
@pytest.mark.parametrize("name", [n for n in theme.CHART_PALETTES if n != "Classic"])
def test_every_palette_is_legible_and_its_series_distinct(name, dark):
    tc = _tc(name, dark)
    plot = theme._make_plot_theme(tc)
    chart = theme._chart_for(tc, _ext(dark))
    bg = plot["axes"]
    drawn = dict(chart, **{k: plot[k] for k in ("signal", "raw", "filtered", "rpeak_ok")})
    for key, color in drawn.items():
        assert theme.contrast_ratio(color, bg) >= theme.CHART_MIN_CONTRAST, (key, color, bg)
    assert len({chart[f"seg{k}"] for k in range(6)}) == 6
    # Colours with a meaning never follow the palette.
    preset = theme._make_preset_plot_theme(tc)
    for key in ("threshold", "rpeak_bad", "bg", "axes", "grid", "text", "muted"):
        assert plot[key] == preset[key], key


@pytest.mark.parametrize("name", [n for n in theme.CHART_PALETTES if n != "Classic"])
def test_every_palette_is_legible_on_the_white_of_an_export(name):
    chart = theme._chart_for(_tc(name, False), dict(theme._EXTENDED_PALETTE_BASE),
                             bg="#FFFFFF")
    for key, color in chart.items():
        assert theme.contrast_ratio(color, "#FFFFFF") >= theme.CHART_MIN_CONTRAST, key


def test_the_palette_is_saved_and_survives_a_preset_switch(tmp_path, monkeypatch):
    path = tmp_path / "theme.json"
    monkeypatch.setattr(theme, "THEME_PATH", path)
    tc = theme.ThemeConfig()
    tc.chart_palette = "Viridis"
    tc.apply_preset("Dark")            # the Light / Dark switch keeps it
    assert tc.chart_palette == "Viridis"
    tc.save()
    assert json.loads(path.read_text(encoding="utf-8"))["chart_palette"] == "Viridis"
    loaded = theme.ThemeConfig.load()
    assert (loaded.chart_palette, loaded.preset_name) == ("Viridis", "Dark")


def test_an_unknown_or_missing_palette_loads_as_classic(tmp_path, monkeypatch):
    path = tmp_path / "theme.json"
    monkeypatch.setattr(theme, "THEME_PATH", path)
    path.write_text(json.dumps({"preset_name": "Light", "chart_palette": "Nope"}),
                    encoding="utf-8")
    assert theme.ThemeConfig.load().chart_palette == "Classic"
    # A theme file from before palettes existed.
    path.write_text(json.dumps({"preset_name": "Dark", "is_dark": True}), encoding="utf-8")
    assert theme.ThemeConfig.load().chart_palette == "Classic"


def test_an_export_draws_the_light_variant_on_white_and_puts_it_back(restore_chart):
    # On screen: the dark variant of Okabe-Ito.
    theme.THEME.chart_palette = "Okabe-Ito"
    screen = theme._chart_for(_tc("Okabe-Ito", True), _ext(True))
    theme.CHART.update(screen)
    with theme.light_plot_theme() as plot:
        assert plot["bg"] == plot["axes"] == "#FFFFFF"
        light = theme._chart_for(_tc("Okabe-Ito", False),
                                 dict(theme._EXTENDED_PALETTE_BASE), bg="#FFFFFF")
        assert theme.CHART == light
        assert plot["signal"] == theme._make_plot_theme(_tc("Okabe-Ito", False))["signal"]
        assert theme.CHART["seg0"] != screen["seg0"]
    assert theme.CHART == screen


def test_segment_and_group_colours_follow_the_palette(restore_chart):
    from ecg.ui import compare_segments as cs
    from ecg.ui import group_tab_figure as gtf
    for name in ("Classic", "Tol Bright"):
        theme.CHART.update(theme._chart_for(_tc(name, False), _ext(False)))
        assert [cs.segment_color(k) for k in range(7)] == (
            [theme.CHART[f"seg{k}"] for k in range(6)] + [theme.CHART["seg0"]])
        assert [gtf.group_color(k) for k in range(6)] == [
            theme.CHART[f"grp{k}"] for k in range(6)]
    assert gtf.group_color(0) == theme.CHART["grp0"] != theme.CLASSIC_GROUP_COLORS[0]


def test_dialog_swatches_show_the_palette_as_drawn():
    sw = theme.chart_palette_swatches("Graphite", True)
    tc = _tc("Graphite", True)
    plot = theme._make_plot_theme(tc)
    chart = theme._chart_for(tc, _ext(True))
    assert sw == [plot["signal"], plot["rpeak_ok"], plot["filtered"]] + [
        chart[f"seg{k}"] for k in range(6)]


def test_the_dialog_picks_and_applies_a_palette(restore_chart, monkeypatch, tmp_path):
    """Theme… → click a palette → Apply: THEME takes it and the charts'
    colours (CHART, PLOT) follow, the window's colours do not."""
    tkinter = pytest.importorskip("tkinter")
    ctk = pytest.importorskip("customtkinter")
    try:
        root = ctk.CTk()
    except tkinter.TclError:
        pytest.skip("no display")
    from ecg.ui import dialogs
    monkeypatch.setattr(theme, "THEME_PATH", tmp_path / "theme.json")
    blue_before = theme.BLUE
    rebuilt = []
    root._park_focus = lambda: None
    root._rebuild_ui = lambda: rebuilt.append(True)
    try:
        dlg = dialogs.ThemeDialog(root)
        root.update()
        assert set(dlg._palette_rows) == set(theme.CHART_PALETTES)
        dlg._select_palette("Tol Vibrant")
        assert dlg._working.chart_palette == "Tol Vibrant"
        assert dlg._palette_rows["Tol Vibrant"].cget("border_width") == 3
        dlg._apply()
        assert rebuilt == [True]
        assert theme.THEME.chart_palette == "Tol Vibrant"
        expected = theme._chart_for(theme.THEME, {
            k: theme._adapt_for_mode(v, theme.THEME.is_dark)
            for k, v in theme._EXTENDED_PALETTE_BASE.items()})
        assert theme.CHART == expected
        assert theme.PLOT["signal"] == theme._make_plot_theme(theme.THEME)["signal"]
        assert theme.BLUE == blue_before          # the window keeps its colours
        assert not (tmp_path / "theme.json").exists()   # Apply does not save
    finally:
        theme.THEME.chart_palette = "Classic"
        theme.apply_theme_config(theme.THEME)
        root.destroy()
