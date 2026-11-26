"""VoxInsight - elemente comune (constante audio, pitch, captură, clasa de bază pentru tab-uri).

Contract între aplicația principală și tab-uri:
  * aplicația principală (voxinsight.py) ține o listă `listeners`;
  * pentru fiecare chunk audio, thread-ul DSP apelează `tab.on_audio(raw, processed)`;
  * `on_audio` rulează în thread-ul DSP -> NU are voie să atingă widgeturi Tk.
    Stochează datele într-o structură thread-safe (deque / Lock) și le afișează
    din UI cu `self.after(...)`.
"""
import threading
import tkinter as tk
from tkinter import ttk

import numpy as np

RATE = 16000
CHUNK = int(RATE / 10)  # 100 ms
CHUNK_SECONDS = CHUNK / RATE

FULL_SCALE = 32768.0


def rms_dbfs(x):
    """Nivel RMS în dB față de full-scale (0 dBFS = amplitudine maximă int16)."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return -100.0
    rms = np.sqrt(np.mean(x ** 2))
    if rms <= 0:
        return -100.0
    return float(20 * np.log10(rms / FULL_SCALE))


def estimate_pitch(x, rate=RATE, fmin=70.0, fmax=400.0, min_strength=0.3):
    """Estimează f0 prin autocorelație normalizată.

    Returnează (f0_hz, strength). f0 = 0.0 dacă segmentul nu e vocalizat.
    strength = valoarea normalizată a vârfului de autocorelație (0..1).
    """
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    n = len(x)
    if n < int(rate / fmin) * 2 or not np.any(x):
        return 0.0, 0.0

    # autocorelație prin FFT (zero-padding ca să evităm wrap-around)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(x, nfft)
    ac = np.fft.irfft(spec * np.conj(spec))[:n]
    if ac[0] <= 0:
        return 0.0, 0.0
    ac = ac / ac[0]

    lag_min = int(rate / fmax)
    lag_max = min(int(rate / fmin), n - 2)
    if lag_max <= lag_min:
        return 0.0, 0.0

    seg = ac[lag_min:lag_max]
    peak = int(np.argmax(seg)) + lag_min
    strength = float(ac[peak])
    if strength < min_strength:
        return 0.0, max(strength, 0.0)

    # interpolare parabolică pentru rezoluție sub-eșantion
    if 0 < peak < n - 1:
        a, b, c = ac[peak - 1], ac[peak], ac[peak + 1]
        denom = a - 2 * b + c
        shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
        peak = peak + float(np.clip(shift, -1, 1))
    return float(rate / peak), strength


class Capture:
    """Colectează `seconds` secunde de audio brut din fluxul on_audio.

    start() se apelează din UI, feed() din thread-ul DSP, progress()/result() din UI.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._chunks = []
        self._target = 0
        self._count = 0
        self._active = False

    def start(self, seconds):
        with self._lock:
            self._chunks = []
            self._target = int(round(seconds / CHUNK_SECONDS))
            self._count = 0
            self._active = True

    def cancel(self):
        with self._lock:
            self._active = False
            self._chunks = []

    def feed(self, chunk):
        with self._lock:
            if not self._active:
                return
            self._chunks.append(np.array(chunk, copy=True))
            self._count += 1
            if self._count >= self._target:
                self._active = False

    @property
    def active(self):
        with self._lock:
            return self._active

    def progress(self):
        with self._lock:
            return self._count / self._target if self._target else 0.0

    def result(self):
        with self._lock:
            if not self._chunks:
                return np.zeros(0, dtype=np.int16)
            return np.concatenate(self._chunks)


class AudioTab(ttk.Frame):
    """Clasa de bază pentru tab-urile de analiză."""

    title = "Tab"

    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app

    def on_audio(self, raw, processed):
        """Apelat din thread-ul DSP la fiecare chunk (100 ms). Fără Tk aici!"""

    def shutdown(self):
        """Apelat la închiderea aplicației."""


def make_progress_row(parent):
    """Bară de progres + etichetă, folosite la captări cronometrate."""
    frame = tk.Frame(parent)
    bar = ttk.Progressbar(frame, orient=tk.HORIZONTAL, length=220, mode="determinate", maximum=100)
    bar.pack(side=tk.LEFT, padx=5)
    label = tk.Label(frame, text="", font=("Arial", 9, "italic"))
    label.pack(side=tk.LEFT, padx=5)
    return frame, bar, label
