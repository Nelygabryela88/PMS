"""VoxInsight - Tab 2: Emoții și stres din pitch și energie, cu gauge live.

Pentru fiecare chunk de 100 ms se estimează nivelul (dBFS) și f0. Pe o fereastră glisantă
de ~3 s, doar din segmentele cu vorbire, se calculează:
  * pitch mediu (semitonuri față de 100 Hz), variația pitch-ului (std) și jitter-ul
    (variația de la un chunk la altul);
  * energia medie.
Valorile se compară cu un BASELINE (calibrare pe vorbire neutră, 10 s):
  arousal (-1..1) = combinație de abatere pitch + abatere energie + variație pitch
  stres   (0..100)= creștere de pitch + creștere de energie + creștere de jitter
Eticheta emoțională se alege din arousal și variația pitch-ului.

Atenție: euristică prozodică, nu un diagnostic. Calibrează per vorbitor pentru rezultate bune.
"""
import io
import threading
import time
import tkinter as tk
from collections import Counter, deque
from tkinter import messagebox

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import theme as T
from vox_common import AudioTab, estimate_pitch, make_progress_row, rms_dbfs

WINDOW_CHUNKS = 30        # 3 s
HISTORY_CHUNKS = 100      # 10 s pentru estimarea zgomotului de fond
MIN_SPEECH_CHUNKS = 8
MIN_VOICED_CHUNKS = 5
CALIBRATION_SECONDS = 10

DEFAULT_BASELINE = {"pitch_st": 12 * np.log2(140 / 100), "pitch_std": 2.0, "energy": -30.0, "jitter": 0.8}

EMOTION_COLORS = {
    "Calm": T.CYAN, "Neutru": T.TEXT, "Vesel / Animat": T.GREEN, "Entuziasmat": T.AMBER,
    "Tensionat": "#FB923C", "Furios": T.RED, "Obosit": "#A78BFA", "Trist / Abătut": "#818CF8",
}


def hz_to_st(f):
    return 12 * np.log2(np.asarray(f, dtype=np.float64) / 100.0)


def st_to_hz(st):
    return 100.0 * 2 ** (st / 12.0)


class ProsodyAnalyzer:
    """Acumulează chunk-uri din thread-ul DSP și calculează trăsături prozodice."""

    def __init__(self):
        self.records = deque(maxlen=HISTORY_CHUNKS)  # (dbfs, f0)
        self._lock = threading.Lock()
        self._cal_records = None
        self.baseline = dict(DEFAULT_BASELINE)
        self.calibrated = False

    def feed(self, chunk):
        db = rms_dbfs(chunk)
        f0, _ = estimate_pitch(chunk)
        with self._lock:
            self.records.append((db, f0))
            if self._cal_records is not None:
                self._cal_records.append((db, f0))

    def reset(self):
        with self._lock:
            self.records.clear()

    # --- trăsături
    def _speech_floor(self, records):
        dbs = np.array([r[0] for r in records])
        return float(np.clip(np.percentile(dbs, 10) + 10, -55, -38))

    def features(self, records=None, floor=None):
        """Trăsături pe ultimele WINDOW_CHUNKS chunk-uri; None dacă nu e destulă vorbire."""
        if records is None:
            with self._lock:
                all_records = list(self.records)
            if len(all_records) < WINDOW_CHUNKS // 2:
                return None
            floor = self._speech_floor(all_records)
            records = all_records[-WINDOW_CHUNKS:]
        elif floor is None:
            floor = self._speech_floor(records)

        speech = [(i, db, f0) for i, (db, f0) in enumerate(records) if db > floor]
        if len(speech) < MIN_SPEECH_CHUNKS:
            return None
        voiced = [(i, f0) for i, _, f0 in speech if f0 > 0]
        if len(voiced) < MIN_VOICED_CHUNKS:
            return None

        idx = np.array([v[0] for v in voiced])
        st = hz_to_st([v[1] for v in voiced])
        adjacent = np.diff(idx) == 1
        jitter = float(np.mean(np.abs(np.diff(st))[adjacent])) if adjacent.any() else 0.0
        return {
            "pitch_st": float(np.mean(st)),
            "pitch_hz": float(st_to_hz(np.mean(st))),
            "pitch_std": float(np.std(st)),
            "jitter": jitter,
            "energy": float(np.mean([s[1] for s in speech])),
            "energy_std": float(np.std([s[1] for s in speech])),
            "speech_ratio": len(speech) / len(records),
        }

    # --- calibrare
    def start_calibration(self):
        with self._lock:
            self._cal_records = []

    def finish_calibration(self):
        """Returnează True dacă baseline-ul a fost setat."""
        with self._lock:
            records, self._cal_records = self._cal_records or [], None
        if not records:
            return False
        feats = self.features(records=records)
        if feats is None:
            return False
        self.baseline = {
            "pitch_st": feats["pitch_st"],
            "pitch_std": max(feats["pitch_std"], 0.8),
            "energy": feats["energy"],
            "jitter": max(feats["jitter"], 0.3),
        }
        self.calibrated = True
        return True

    # --- interpretare
    def interpret(self, f):
        b = self.baseline
        dp = f["pitch_st"] - b["pitch_st"]
        de = f["energy"] - b["energy"]
        var_ratio = f["pitch_std"] / b["pitch_std"]
        jit_ratio = f["jitter"] / b["jitter"]

        arousal = float(np.tanh(0.45 * dp / 3 + 0.35 * de / 6 + 0.20 * np.clip(var_ratio - 1, -1, 1.5)))
        stress = 100 * float(np.clip(0.45 * max(dp, 0) / 4 + 0.35 * max(de, 0) / 8
                                     + 0.20 * min(max(jit_ratio - 1, 0), 1.5), 0, 1))
        return {"arousal": arousal, "stress": stress, "label": self._label(arousal, var_ratio)}

    @staticmethod
    def _label(arousal, var_ratio):
        if arousal >= 0.5:
            return "Entuziasmat" if var_ratio >= 1.2 else "Furios"
        if arousal >= 0.2:
            return "Vesel / Animat" if var_ratio >= 1.0 else "Tensionat"
        if arousal > -0.2:
            return "Neutru"
        if arousal > -0.5:
            return "Calm" if var_ratio >= 0.8 else "Obosit"
        return "Trist / Abătut"


def stress_level_text(stress):
    if stress < 25:
        return "Relaxat", T.GREEN
    if stress < 50:
        return "Stres moderat", T.AMBER
    if stress < 75:
        return "Stres ridicat", T.AMBER
    return "Stres foarte ridicat", T.RED


class EmotionTab(AudioTab):
    title = "😊 Emoții & Stres"

    GAUGE_W, GAUGE_H = 440, 270

    def __init__(self, parent, app):
        super().__init__(parent, app)
        self.analyzer = ProsodyAnalyzer()
        self.history = []          # dict-uri cu t, stress, arousal, label, pitch_hz, energy
        self.t0 = time.time()
        self.smoothed_stress = 0.0
        self.shown_stress = 0.0
        self.calibrating = False
        self._tick = 0
        self._build_ui()
        self.after(200, self._update)

    # --- thread DSP
    def on_audio(self, raw, processed):
        self.analyzer.feed(raw)

    # --- UI
    def _build_ui(self):
        left = tk.Frame(self, width=480)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
        left.pack_propagate(False)

        self.gauge = tk.Canvas(left, width=self.GAUGE_W, height=self.GAUGE_H, bg=T.CARD, highlightthickness=1,
                               highlightbackground=T.BORDER)
        self.gauge.pack(pady=5)
        self._draw_gauge_static()

        self.level_label = tk.Label(left, text="Aștept vorbire...", font=(T.FONT, 13, "bold"), fg=T.MUTED)
        self.level_label.pack()
        tk.Label(left, text="EMOȚIE DETECTATĂ", font=(T.FONT, 8, "bold"), fg=T.MUTED).pack(pady=(10, 0))
        self.emotion_label = tk.Label(left, text="-", font=(T.FONT, 22, "bold"), fg=T.TEXT)
        self.emotion_label.pack(pady=(0, 4))

        stats = tk.LabelFrame(left, text="Trăsături (fereastră 3 s)", font=(T.FONT, 10, "bold"), padx=8, pady=6)
        stats.pack(fill=tk.X, pady=6)
        self.stat_labels = {}
        for key, text in [("pitch", "Pitch mediu"), ("pitch_std", "Variație pitch"), ("energy", "Energie"),
                          ("arousal", "Arousal (activare)")]:
            row = tk.Frame(stats)
            row.pack(fill=tk.X)
            tk.Label(row, text=text + ":", width=18, anchor=tk.W, font=(T.FONT, 9)).pack(side=tk.LEFT)
            lbl = tk.Label(row, text="-", anchor=tk.W, font=(T.FONT, 9, "bold"))
            lbl.pack(side=tk.LEFT)
            self.stat_labels[key] = lbl

        cal = tk.LabelFrame(left, text="Calibrare (baseline personal)", font=(T.FONT, 10, "bold"), padx=8, pady=6)
        cal.pack(fill=tk.X, pady=6)
        self.cal_button = T.Button(cal, text="🎯 Calibrează (10 s vorbire neutră)", command=self.start_calibration,
                                    bg="#FF5722")
        self.cal_button.pack(anchor=tk.W)
        prog, self.cal_bar, self.cal_label = make_progress_row(cal)
        prog.pack(anchor=tk.W, pady=3)
        self.baseline_label = tk.Label(cal, text="Baseline: implicit (necalibrat)", font=(T.FONT, 8), fg=T.RED)
        self.baseline_label.pack(anchor=tk.W)
        T.Button(cal, text="↺ Resetează istoric", command=self.reset_history).pack(anchor=tk.E)

        tk.Label(left, text="Estimare euristică din prozodie, nu diagnostic.", font=(T.FONT, 8, "italic"),
                 fg=T.MUTED).pack(side=tk.BOTTOM)

        right = tk.Frame(self)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.fig = Figure(figsize=(7, 6), dpi=100)
        self.ax_stress = self.fig.add_subplot(211)
        self.ax_pitch = self.fig.add_subplot(212, sharex=self.ax_stress)
        self.line_stress, = self.ax_stress.plot([], [], "-", color=T.PINK, linewidth=2, label="Stres (0-100)")
        self.line_arousal, = self.ax_stress.plot([], [], "-", color=T.CYAN, linewidth=1.2, alpha=0.8, label="Arousal (x50+50)")
        self.ax_stress.set_ylim(0, 100)
        self.ax_stress.set_title("Stres și activare în timp", fontsize=9, fontweight="bold")
        self.ax_stress.legend(loc="upper left", fontsize=7)
        self.line_pitch, = self.ax_pitch.plot([], [], ".-", color=T.GREEN, markersize=3, linewidth=1.2)
        self.ax_pitch.set_title("Pitch (Hz)", fontsize=9, fontweight="bold")
        self.ax_pitch.set_xlabel("Timp (s)", fontsize=8)
        self.ax_stress.set_xlim(0, 10)
        self.ax_pitch.set_ylim(50, 300)
        for ax in (self.ax_stress, self.ax_pitch):
            ax.grid(True, alpha=0.3)
        self.fig.tight_layout()
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _draw_gauge_static(self):
        c, w, h = self.gauge, self.GAUGE_W, self.GAUGE_H
        self.cx, self.cy, self.radius = w / 2, h - 44, 165
        r = self.radius
        self.gauge_box = (self.cx - r, self.cy - r, self.cx + r, self.cy + r)
        # pistă (fundal) + arc de valoare, colorat după nivel
        c.create_arc(*self.gauge_box, start=0, extent=180, style=tk.ARC, outline=T.CARD2, width=26)
        self.value_arc = c.create_arc(*self.gauge_box, start=180, extent=-0.01, style=tk.ARC,
                                      outline=T.GREEN, width=26)
        for v in (0, 25, 50, 75, 100):
            ang = np.radians(180 - 1.8 * v)
            x, y = self.cx + (r + 28) * np.cos(ang), self.cy - (r + 28) * np.sin(ang)
            c.create_text(x, y, text=str(v), font=(T.FONT, 8), fill=T.MUTED)
        self.needle = c.create_line(self.cx, self.cy, self.cx - r + 30, self.cy, width=3, fill=T.TEXT,
                                    capstyle=tk.ROUND)
        c.create_oval(self.cx - 8, self.cy - 8, self.cx + 8, self.cy + 8, fill=T.TEXT, outline=T.CARD, width=3)
        self.gauge_text = c.create_text(self.cx, self.cy + 30, text="0", font=(T.FONT, 26, "bold"), fill=T.GREEN)
        c.create_text(self.cx, 16, text="NIVEL DE STRES", font=(T.FONT, 10, "bold"), fill=T.MUTED)

    @staticmethod
    def _stress_color(value):
        if value < 50:
            return T.blend(T.GREEN, T.AMBER, value / 50)
        return T.blend(T.AMBER, T.RED, (value - 50) / 50)

    def _set_needle(self, value):
        value = float(np.clip(value, 0, 100))
        ang = np.radians(180 - 1.8 * value)
        length = self.radius - 34
        color = self._stress_color(value)
        self.gauge.coords(self.needle, self.cx, self.cy,
                          self.cx + length * np.cos(ang), self.cy - length * np.sin(ang))
        self.gauge.itemconfig(self.value_arc, extent=-max(1.8 * value, 0.01), outline=color)
        self.gauge.itemconfig(self.gauge_text, text=f"{value:.0f}", fill=color)
    # --- actualizare periodică (thread UI)
    def _update(self):
        try:
            self._tick += 1
            feats = self.analyzer.features()
            if feats is not None:
                res = self.analyzer.interpret(feats)
                self.smoothed_stress = 0.7 * self.smoothed_stress + 0.3 * res["stress"]
                self._show_features(feats, res)
                if self._tick % 3 == 0:  # ~0.6 s între puncte de istoric
                    self.history.append({
                        "t": time.time() - self.t0, "stress": self.smoothed_stress, "arousal": res["arousal"],
                        "label": res["label"], "pitch_hz": feats["pitch_hz"], "energy": feats["energy"],
                    })
            else:
                self.smoothed_stress *= 0.92  # revine spre 0 în liniște
                self.level_label.config(text="Aștept vorbire...", fg=T.MUTED)

            self.shown_stress += (self.smoothed_stress - self.shown_stress) * 0.5
            self._set_needle(self.shown_stress)

            if self.calibrating:
                self._update_calibration()
            if self._tick % 3 == 0 and self.app.is_tab_visible(self):
                self._update_plots()
        except Exception as e:
            print(f"Error in EmotionTab._update: {e}")
        self.after(200, self._update)

    def _show_features(self, f, res):
        text, color = stress_level_text(self.smoothed_stress)
        self.level_label.config(text=text, fg=color)
        self.emotion_label.config(text=res['label'], fg=EMOTION_COLORS.get(res['label'], T.TEXT))
        self.stat_labels["pitch"].config(text=f"{f['pitch_hz']:.0f} Hz")
        self.stat_labels["pitch_std"].config(text=f"{f['pitch_std']:.2f} semitonuri")
        self.stat_labels["energy"].config(text=f"{f['energy']:.1f} dBFS")
        self.stat_labels["arousal"].config(text=f"{res['arousal']:+.2f}")

    def _update_plots(self):
        if not self.history:
            return
        recent = self.history[-300:]
        t = [h["t"] for h in recent]
        self.line_stress.set_data(t, [h["stress"] for h in recent])
        self.line_arousal.set_data(t, [50 + 50 * h["arousal"] for h in recent])
        self.line_pitch.set_data(t, [h["pitch_hz"] for h in recent])
        self.ax_stress.set_xlim(t[0], max(t[-1], t[0] + 10))
        pitches = [h["pitch_hz"] for h in recent]
        self.ax_pitch.set_ylim(max(0, min(pitches) - 30), max(pitches) + 30)
        self.canvas.draw_idle()

    # --- calibrare
    def start_calibration(self):
        if not self.app.audio_ready():
            messagebox.showerror("Audio", "Nu este deschis niciun dispozitiv de intrare.")
            return
        self.calibrating = True
        self.cal_deadline = time.time() + CALIBRATION_SECONDS
        self.cal_button.config(state=tk.DISABLED)
        self.analyzer.start_calibration()

    def _update_calibration(self):
        left = self.cal_deadline - time.time()
        self.cal_bar["value"] = 100 * (1 - max(left, 0) / CALIBRATION_SECONDS)
        self.cal_label.config(text="Vorbește natural, calm..." if left > 0 else "")
        if left > 0:
            return
        self.calibrating = False
        self.cal_bar["value"] = 0
        self.cal_button.config(state=tk.NORMAL)
        if self.analyzer.finish_calibration():
            b = self.analyzer.baseline
            self.baseline_label.config(
                text=f"Baseline calibrat: {st_to_hz(b['pitch_st']):.0f} Hz, {b['energy']:.0f} dBFS", fg=T.GREEN)
        else:
            self.baseline_label.config(text="Calibrare eșuată (prea puțină vorbire) — reîncearcă.", fg=T.RED)

    def reset_history(self):
        self.history.clear()
        self.analyzer.reset()
        self.t0 = time.time()
        self.smoothed_stress = self.shown_stress = 0.0

    # --- integrare cu celelalte tab-uri / raport
    def current_label(self):
        """Eticheta emoțională curentă (sau None dacă nu se vorbește)."""
        if not self.history or time.time() - (self.t0 + self.history[-1]["t"]) > 2.0:
            return None
        return self.history[-1]["label"]

    def summary(self):
        """Statistici pentru raportul PDF; None dacă nu există date."""
        if not self.history:
            return None
        stress = np.array([h["stress"] for h in self.history])
        labels = Counter(h["label"] for h in self.history)
        total = sum(labels.values())
        peak = self.history[int(np.argmax(stress))]
        return {
            "samples": total,
            "stress_mean": float(stress.mean()),
            "stress_max": float(stress.max()),
            "stress_peak_t": float(peak["t"]),
            "pitch_mean": float(np.mean([h["pitch_hz"] for h in self.history])),
            "energy_mean": float(np.mean([h["energy"] for h in self.history])),
            "emotions": {k: 100.0 * v / total for k, v in labels.most_common()},
            "calibrated": self.analyzer.calibrated,
        }

    def timeline_png(self, width_in=7.0, height_in=3.2):
        """Grafic stres/arousal în timp, ca bytes PNG (pentru PDF)."""
        if not self.history:
            return None
        with matplotlib.rc_context(T.LIGHT_RC):  # fundal alb, indiferent de tema aplicației
            fig = Figure(figsize=(width_in, height_in), dpi=150)
            ax = fig.add_subplot(111)
            t = [h["t"] for h in self.history]
            ax.plot(t, [h["stress"] for h in self.history], color="#C62828", label="Stres (0-100)")
            ax.plot(t, [50 + 50 * h["arousal"] for h in self.history], color="#1565C0", alpha=0.7,
                    label="Arousal (scalat)")
            ax.axhspan(0, 25, color="#66BB6A", alpha=0.12)
            ax.axhspan(25, 50, color="#FDD835", alpha=0.12)
            ax.axhspan(50, 100, color="#EF5350", alpha=0.10)
            ax.set_ylim(0, 100)
            ax.set_xlabel("Timp (s)")
            ax.set_ylabel("Valoare")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper left", fontsize=8)
            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png")
        return buf.getvalue()
