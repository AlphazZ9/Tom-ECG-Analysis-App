"""Analyze all: every module of the recording, one after the other, in the
background (P1-6, decision 2a of the 2026 audit).

Before, "Analyze all" ran the core analysis, then Frequency and Non-linear
HRV (and the epochs when their auto-run was on); Time course (autonomic),
Morphology & intervals, Events and Breathing each waited for a click on
their own tab. Now the chain goes on with

    core (+ frequency, non-linear) -> epochs -> autonomic -> intervals
    -> events -> breathing

Events after Intervals: the classification uses the PR intervals, and
measuring them afterwards marks it out of date. Intervals and Breathing can
be left out (Parameters, "Analyze all includes"; ecg.io.analyze_all_prefs).

Each step starts the job its own tab's button starts -- same workers, same
checks of the peaks and window a result was computed on -- and the next one
starts once nothing runs any more. A step that fails or cannot run does not
stop the chain (its own message and the log say why); the status line ends
with what is up to date and what is not. Only a core analysis that does not
complete stops it: every other step extends its results. Opening another
recording stops it; so does Stop (the button reads Stop while the chain
runs), after the step under way, whose result is kept.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional

from ecg.io import analyze_all_prefs
from ecg.ui.freshness import UP_TO_DATE
from ecg.ui.theme import GREEN, MUTED, ORANGE

if TYPE_CHECKING:
    from ecg.ui.app import ECGApp

log = logging.getLogger("ecg")

POLL_MS = 100
IDLE_TICKS = 3            # nothing running for this many polls: the step is over
START_DELAY_MS = 300      # a job started with after() has started by then
STOP_LABEL = "Stop"


@dataclass(frozen=True)
class Step:
    key: str
    label: str
    start: Callable[[], None]
    done: Callable[[], bool]          # its result is up to date


def _up_to_date(app: Any, *modules: str) -> Callable[[], bool]:
    return lambda: all(app.freshness.status(m).state == UP_TO_DATE for m in modules)


def build_steps(app: "ECGApp", prefs: "Optional[dict[str, bool]]" = None) -> "list[Step]":
    """The steps in their order, without those left out in *prefs*."""
    prefs = prefs if prefs is not None else analyze_all_prefs.load()
    steps = [
        Step("core", "Core analysis", app._run_analysis,
             _up_to_date(app, "core", "frequency", "nonlinear")),
        Step("epochs", "Epochs", app._compute_epochs, _up_to_date(app, "epochs")),
        Step("autonomic", "Autonomic", app._compute_autonomic, _up_to_date(app, "autonomic")),
        Step("intervals", "Intervals", app._run_intervals, _up_to_date(app, "intervals")),
        Step("events", "Events", app._run_arrhythmia_analysis, _up_to_date(app, "events")),
        Step("breathing", "Breathing", lambda: _start_breathing(app),
             lambda: app._breathing_state() == UP_TO_DATE),
    ]
    return [s for s in steps if prefs.get(s.key, True)]


def _start_breathing(app: Any) -> None:
    """What opening the tab does (auto-tuned the first time, the session's
    settings when it brought some); out of date: again with the settings
    shown. The tab is built first when it has never been opened (its
    entries hold the settings; the tab shown does not change)."""
    from ecg.ui.tab_keys import TAB_BREATHING
    lazy = getattr(app, "_lazy_tabs", None)
    builder = lazy.pop(TAB_BREATHING, None) if lazy else None
    if builder is not None:
        builder()
    if app._breathing_current() is None:
        app._breathing_on_open()
    else:
        app._run_breathing(tune=False)


class AnalyzeAllPipeline:
    """Runs *steps* one after the other on the Tk main loop of *app*."""

    def __init__(self, app: Any, steps: "list[Step]", left_out: "tuple[str, ...]" = ()) -> None:
        self.app = app
        self.steps = steps
        self.left_out = left_out
        self.outcome: "dict[str, str]" = {}      # key -> "done" | "skipped" | "not computed"
        self.timings: "dict[str, float]" = {}    # key -> seconds the step took
        self._step_t0 = 0.0
        self.running = False
        self.cancelled = False
        self.current: Optional[int] = None
        self._gen: Optional[int] = None         # set once the core step is over
        self._t0 = 0.0

    # ── public ──────────────────────────────────────────────────────────
    def start(self) -> None:
        self.running = True
        self._t0 = time.monotonic()
        log.info("Analyze all: %s", ", ".join(s.label for s in self.steps))
        self._run(0)

    def cancel(self) -> None:
        """Stop after the step under way (its result is kept)."""
        if self.running and not self.cancelled:
            self.cancelled = True
            log.info("Analyze all: stop asked")
            self.app._set_status("Analyze all: stopping after the step under way…", ORANGE)

    # ── chain ───────────────────────────────────────────────────────────
    def _busy(self) -> bool:
        app = self.app
        return bool(getattr(app, "_async_busy", False) or getattr(app, "_br_busy", False)
                    or getattr(getattr(app, "ui", None), "running_modules", None))

    def _recording_changed(self) -> bool:
        """Another recording (or a new Detect Peaks) since the core step.
        Not checked during it: Analyze itself detects the peaks when there
        are none yet, which starts a new generation."""
        return self._gen is not None and getattr(self.app, "_generation", 0) != self._gen

    def _run(self, i: int) -> None:
        if self._recording_changed():
            self._finish(stopped="another recording was opened")
            return
        if self.cancelled:
            self._finish(stopped="stopped")
            return
        if i >= len(self.steps):
            self._finish()
            return
        step = self.steps[i]
        self.current = i
        if i > 0 and step.done():                 # computed already, on these peaks
            self.outcome[step.key] = "skipped"
            self._run(i + 1)
            return
        self.app._set_status(f"Analyze all — {i + 1}/{len(self.steps)} {step.label}…", MUTED)
        if i == 1:
            self._show_stop()
        self._step_t0 = time.monotonic()
        try:
            step.start()
        except Exception:                          # its own dialog may not have shown
            log.exception("Analyze all: %s could not start", step.label)
        self.app.after(START_DELAY_MS, lambda: self._wait(i, 0))

    def _wait(self, i: int, idle: int) -> None:
        if self._recording_changed():
            self._finish(stopped="another recording was opened")
            return
        idle = 0 if self._busy() else idle + 1
        if idle < IDLE_TICKS:
            self.app.after(POLL_MS, lambda: self._wait(i, idle))
            return
        step = self.steps[i]
        self.timings[step.key] = round(time.monotonic() - self._step_t0
                                       - IDLE_TICKS * POLL_MS / 1000.0, 2)
        ok = False
        try:
            ok = bool(step.done())
        except Exception:
            log.exception("Analyze all: state of %s not read", step.label)
        self.outcome[step.key] = "done" if ok else "not computed"
        if not ok:
            log.warning("Analyze all: %s not computed (see its tab)", step.label)
        if step.key == "core":
            if not ok:
                self._finish(stopped="the core analysis did not complete")
                return
            self._gen = getattr(self.app, "_generation", 0)
        self._run(i + 1)

    # ── end ─────────────────────────────────────────────────────────────
    def summary(self, stopped: "Optional[str]" = None) -> "tuple[str, str]":
        """(status text, colour) of the chain's end."""
        n = len(self.steps)
        ok = [s for s in self.steps if self.outcome.get(s.key) in ("done", "skipped")]
        failed = [s.label for s in self.steps if self.outcome.get(s.key) == "not computed"]
        not_run = [s.label for s in self.steps if s.key not in self.outcome]
        secs = time.monotonic() - self._t0
        parts = [f"{len(ok)}/{n} up to date ({secs:.0f} s)"]
        if failed:
            parts.append("not computed: " + ", ".join(failed) + " (see their tabs and the log)")
        if not_run and stopped:
            parts.append("not run: " + ", ".join(not_run))
        if self.left_out:
            parts.append("left out: " + ", ".join(self.left_out) + " (Parameters)")
        if not stopped:
            head = "Analyze all"
        elif stopped == "stopped":
            head = "Analyze all stopped"
        else:
            head = f"Analyze all stopped — {stopped}"
        color = GREEN if len(ok) == n and not stopped else ORANGE
        return f"{head} — " + "; ".join(parts), color

    def _finish(self, stopped: "Optional[str]" = None) -> None:
        self.running = False
        self.current = None
        text, color = self.summary(stopped)
        log.info(text)
        if stopped != "another recording was opened":
            self.app._set_status(text, color)
        self._restore_button()
        done = getattr(self.app, "_on_analyze_all_finished", None)
        if callable(done):
            done(self)

    # ── the Analyze all button reads Stop while the chain runs ─────────
    def _show_stop(self) -> None:
        btn = getattr(self.app, "btn_run", None)
        if btn is None:
            return
        try:
            btn.configure(text=STOP_LABEL, state="normal")
        except Exception as exc:          # destroyed by a UI rebuild
            log.debug("Stop label not shown: %s", exc)

    def _restore_button(self) -> None:
        btn = getattr(self.app, "btn_run", None)
        if btn is None:
            return
        try:
            if btn.cget("text") == STOP_LABEL:
                btn.configure(text="Analyze all")
        except Exception as exc:
            log.debug("Analyze all label not restored: %s", exc)


def left_out_labels(prefs: "dict[str, bool]") -> "tuple[str, ...]":
    names = {"intervals": "Intervals", "breathing": "Breathing"}
    return tuple(names[k] for k in analyze_all_prefs.OPTIONAL_STEPS if not prefs.get(k, True))
