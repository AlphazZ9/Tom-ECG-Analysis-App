"""🧪 Experimental — Breathing (⋯ menu): the breathing bursts found between
the beats of the recording open (ecg.experimental.respiration), in a window
of their own. Nothing here is saved in the session nor used by the analyses
or the exports, except the CSV this window writes when asked."""
from __future__ import annotations

import csv
import logging
import threading
from typing import TYPE_CHECKING, Any, Optional

import customtkinter as ctk  # type: ignore[import-untyped]
import numpy as np

from ecg.experimental import respiration as resp
from ecg.ui import theme as th
from ecg.ui.plots import CanvasSlot
from ecg.ui.theme import (
    FONT_HINT, FONT_SMALL, MUTED, ORANGE, PANEL, TEXT, button_style, input_style,
)

if TYPE_CHECKING:
    from ecg.ui.app import ECGApp

log = logging.getLogger("ecg")

VIEW_S = 10.0       # seconds shown in the trace / envelope panels at first


def recording_inputs(app: "ECGApp") -> "tuple[np.ndarray, float, np.ndarray, float]":
    """(raw trace, fs, accepted R peaks, time of its first sample) of the
    recording open; ValueError when there is none or no beats yet."""
    x = app.signal.raw
    rp = app.detection.rpeaks_ok
    if x is None or not len(x):
        raise ValueError("Open a recording first.")
    if rp is None or not len(rp):
        raise ValueError("Detect the beats first (Detect Peaks): the bursts are looked "
                         "for between them.")
    t = app.signal.time
    t0 = float(t[0]) if t is not None and len(t) else 0.0
    return np.asarray(x, dtype=np.float64), float(app.signal.fs), np.asarray(rp), t0


class RespirationWindow(ctk.CTkToplevel):
    """Find the bursts, see them, export them as CSV."""

    def __init__(self, parent: Any, app: "ECGApp") -> None:
        super().__init__(parent)
        self.title("🧪 Experimental — Breathing from the ECG trace")
        self.geometry("1100x760")
        self.configure(fg_color=PANEL)
        self._app = app
        self._res: "Optional[resp.Breaths]" = None
        self._t0 = 0.0
        self._x: "Optional[np.ndarray]" = None
        self._fs = 1.0
        self._tuning: "Optional[resp.Tuning]" = None

        ctk.CTkLabel(
            self, text="Experimental: breaths found as the bursts of fast activity between "
                       "the beats (respiratory muscles). Not saved in the session, not used "
                       "by the analyses or exports.",
            font=FONT_HINT, text_color=ORANGE, anchor="w", justify="left",
            wraplength=1060).pack(fill="x", padx=12, pady=(10, 2))

        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", padx=12, pady=(2, 4))
        self._ent: "dict[str, ctk.CTkEntry]" = {}
        for key, label, val in (("lo", "Band (Hz)", resp.EMG_BAND_HZ[0]),
                                ("hi", "–", resp.EMG_BAND_HZ[1]),
                                ("pre", "Blank QRS (ms) −", resp.QRS_BLANK_MS[0]),
                                ("post", "+", resp.QRS_BLANK_MS[1]),
                                ("k", "Sensitivity k", 0.5)):
            ctk.CTkLabel(bar, text=label, font=FONT_SMALL, text_color=MUTED
                         ).pack(side="left", padx=(0, 4))
            e = ctk.CTkEntry(bar, width=60, **input_style())
            e.insert(0, f"{val:g}")
            e.pack(side="left", padx=(0, 10))
            self._ent[key] = e
        self._btn_tune = ctk.CTkButton(bar, text="Auto-tune", width=0,
                                       command=lambda: self.run(tune=True),
                                       **button_style("primary"))
        self._btn_tune.pack(side="left", padx=(4, 6))
        self._btn_run = ctk.CTkButton(bar, text="Find breaths", width=0, command=self.run,
                                      **button_style("secondary"))
        self._btn_run.pack(side="left", padx=(0, 6))
        self._btn_csv = ctk.CTkButton(bar, text="Export CSV…", width=0, state="disabled",
                                      command=self._export, **button_style("secondary"))
        self._btn_csv.pack(side="left")
        ctk.CTkLabel(self, text="Auto-tune picks, for this recording, the blanking around the "
                     "beats, the band with the clearest breathing rhythm and the k giving one "
                     "regular burst per cycle. Find breaths uses the settings as typed "
                     "(lower k finds weaker bursts).", font=FONT_HINT, text_color=MUTED,
                     anchor="w", justify="left", wraplength=1060
                     ).pack(fill="x", padx=12, pady=(0, 2))
        self._lbl_tune = ctk.CTkLabel(self, text="", font=FONT_HINT, text_color=MUTED,
                                      anchor="w", justify="left")
        self._lbl_tune.pack(fill="x", padx=12)

        self._lbl = ctk.CTkLabel(self, text="", font=FONT_SMALL, text_color=TEXT,
                                 anchor="w", justify="left")
        self._lbl.pack(fill="x", padx=12, pady=(0, 4))
        holder = ctk.CTkFrame(self, fg_color="transparent")
        holder.pack(fill="both", expand=True, padx=6, pady=(0, 8))
        self.slot = CanvasSlot(holder, width=10, height=6.5, toolbar=True,
                               placeholder="Find breaths to display")
        self.transient(parent.winfo_toplevel())
        self.after(50, lambda: self.run(tune=True))

    # ── computing ──────────────────────────────────────────────────

    def _params(self) -> "tuple[tuple[float, float], tuple[float, float], float]":
        try:
            lo, hi, pre, post, k = (float(self._ent[n].get())
                                    for n in ("lo", "hi", "pre", "post", "k"))
        except ValueError:
            raise ValueError("Every setting must be a number.") from None
        if not (0 < lo < hi) or k <= 0 or pre < 0 or post < 0:
            raise ValueError("The band must be 0 < low < high, the blanking ≥ 0 and k > 0.")
        return (lo, hi), (pre, post), k

    def _set_entries(self, tu: "resp.Tuning") -> None:
        for key, val in (("lo", tu.band[0]), ("hi", tu.band[1]), ("pre", tu.blank_ms[0]),
                         ("post", tu.blank_ms[1]), ("k", tu.k)):
            self._ent[key].delete(0, "end")
            self._ent[key].insert(0, f"{val:g}")

    def run(self, tune: bool = False) -> None:
        """Find the breaths with the settings typed, or (*tune*) with the
        ones auto_tune picks for this recording (written in the entries)."""
        try:
            band, blank, k = self._params()
            x, fs, rp, t0 = recording_inputs(self._app)
        except ValueError as exc:
            self._lbl.configure(text=str(exc), text_color=ORANGE)
            return
        for b in (self._btn_run, self._btn_tune):
            b.configure(state="disabled")
        self._lbl.configure(text="Choosing the settings for this recording…" if tune else
                            "Looking for the breathing bursts…", text_color=MUTED)
        self._x, self._fs, self._t0 = x, fs, t0
        box: "dict[str, Any]" = {}

        def work() -> None:
            try:
                nonlocal band, blank, k
                if tune:
                    tu = resp.auto_tune(x, fs, rp)
                    box["tune"] = tu
                    band, blank, k = tu.band, tu.blank_ms, tu.k
                box["res"] = resp.detect_breaths(x, fs, rp, band=band, k_prominence=k,
                                                 blank_ms=blank)
            except Exception as exc:    # shown, never raised in a thread
                log.warning("breathing bursts: %s", exc)
                box["err"] = str(exc)
        threading.Thread(target=work, daemon=True).start()
        self._poll(box)

    def _poll(self, box: dict) -> None:
        if not self.winfo_exists():
            return
        if "res" not in box and "err" not in box:     # "tune" alone: still running
            self.after(100, lambda: self._poll(box))
            return
        for b in (self._btn_run, self._btn_tune):
            b.configure(state="normal")
        if "tune" in box:
            self._tuning = box["tune"]
            self._set_entries(box["tune"])
            self._lbl_tune.configure(text="Auto-tuned for this recording: " + box["tune"].text())
        elif self._tuning is not None:
            self._lbl_tune.configure(text="Settings typed (Auto-tune to choose them again).")
        if "err" in box:
            self._lbl.configure(text=f"Could not find the breaths: {box['err']}",
                                text_color=ORANGE)
            return
        self.show(box["res"])

    def show(self, res: "resp.Breaths") -> None:
        self._res = res
        self._btn_csv.configure(state="normal" if res.n else "disabled")
        if not res.n:
            self._lbl.configure(text="; ".join(res.notes) or "No breath found.",
                                text_color=ORANGE)
        else:
            dur = res.duration_ms
            self._lbl.configure(
                text=(f"{res.n} breaths  ·  rate {res.rate_bpm:.0f} /min (median)  ·  "
                      f"interval CV {100 * res.interval_cv:.1f} %  ·  burst "
                      f"{np.median(dur):.0f} ms (median)  ·  rhythm {res.dominant_hz:.2f} Hz"),
                text_color=TEXT)
        self.slot.update(self._draw)

    def _draw(self, fig: Any) -> None:
        res, x = self._res, self._x
        if res is None or x is None:
            return
        P = th.PLOT
        t0, fs = self._t0, self._fs
        ax1 = fig.add_subplot(3, 1, 1)
        ax2 = fig.add_subplot(3, 1, 2, sharex=ax1)
        ax3 = fig.add_subplot(3, 1, 3)
        end = min(len(x) / fs, VIEW_S * 3)   # trace drawn on the first 30 s
        n = int(end * fs)
        ax1.plot(t0 + np.arange(n) / fs, x[:n], lw=0.5, color=P["raw"])
        for a, b in zip(res.t_on, res.t_off):
            if a > end:
                break
            ax1.axvspan(t0 + a, t0 + b, color=ORANGE, alpha=0.25, lw=0)
        ax1.set_ylabel("ECG")
        ax2.plot(t0 + res.env_t, res.envelope, lw=0.6, color=P["muted"], label="EMG RMS")
        ax2.plot(t0 + res.env_t, res.smooth + float(np.median(res.envelope)), lw=1.0,
                 color=P["signal"], label="smoothed")
        ax2.plot(t0 + res.t_peak, np.interp(res.t_peak, res.env_t, res.smooth)
                 + float(np.median(res.envelope)), "o", ms=3, color=ORANGE, label="breath")
        ax2.set_ylabel("Activity")
        ax2.legend(loc="upper right", fontsize=7, frameon=False, labelcolor=P["text"], ncol=3)
        ax1.set_xlim(t0, t0 + min(VIEW_S, end))
        if res.n > 1:
            ax3.plot(t0 + res.t_peak[1:], 60.0 / res.intervals, ".", ms=3, color=P["signal"])
            ax3.axhline(res.rate_bpm, ls="--", lw=0.8, color=P["muted"])
        ax3.set_ylabel("Breaths / min")
        ax3.set_xlabel("Time (s)")
        for ax in (ax1, ax2, ax3):
            ax.set_facecolor(P["axes"])
            ax.grid(True, color=P["grid"], lw=0.5)
            ax.tick_params(colors=P["muted"], labelsize=8)
            ax.yaxis.label.set_color(P["text"])
            ax.xaxis.label.set_color(P["text"])
            for s in ax.spines.values():
                s.set_color(P["border"])

    # ── export ─────────────────────────────────────────────────────

    def _export(self) -> None:
        if self._res is None or not self._res.n:
            return
        from tkinter import filedialog
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".csv",
                                            filetypes=[("CSV", "*.csv")],
                                            initialfile="breaths.csv")
        if path:
            self.write_csv(path)

    def write_csv(self, path: str) -> None:
        rows = self._res.rows() if self._res is not None else []
        for r in rows:              # times of the recording, not of the crop
            for key in ("t_on_s", "t_peak_s", "t_off_s"):
                r[key] = round(r[key] + self._t0, 4)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["breath"])
            w.writeheader()
            w.writerows(rows)
        self._lbl.configure(text=f"{len(rows)} breaths written to {path}", text_color=TEXT)
