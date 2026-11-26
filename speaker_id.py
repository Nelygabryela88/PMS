"""VoxInsight - Tab 1: Autentificare / identificare pe voce (amprentă vocală).

Metodă: MFCC + cuantizare vectorială (codebook k-means) per utilizator, clasică pentru
recunoaștere de vorbitor independentă de text.

  * înrolare : 3 fraze x 5 s -> MFCC pe cadre vocalizate -> codebook k-means (K=32);
               pragul de referință `d_ref` se calculează leave-one-phrase-out;
  * verificare: distorsiunea medie a cadrelor de test față de codebook-ul utilizatorului,
               împărțită la d_ref (raport). Acceptat dacă raport <= prag (slider);
  * identificare: raportul minim între toți utilizatorii înrolați.

Atenție: e o demonstrație DSP, nu un sistem biometric sigur (o înregistrare redată
poate păcăli sistemul).
"""
import os
import re
import time
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from scipy.fft import dct
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import theme as T
from vox_common import RATE, AudioTab, Capture, make_progress_row

VOICEPRINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voiceprints")

N_MFCC = 20          # se păstrează c1..c19 (c0 = energie, se elimină)
N_MELS = 26
FRAME_LEN = 400      # 25 ms
FRAME_HOP = 160      # 10 ms
NFFT = 512
CODEBOOK_SIZE = 32
MIN_VOICED_FRAMES = 150  # ~1.5 s de vorbire efectivă

ENROLL_SECONDS = 5
ENROLL_PHRASES = [
    "Spune: „Numele meu este ... și mă autentific cu vocea mea.”",
    "Spune: „Astăzi este o zi frumoasă și testez recunoașterea vocală.”",
    "Numără rar de la unu la zece, apoi spune zilele săptămânii.",
]
TEST_SECONDS = 4
DEFAULT_STRICTNESS = 1.4


# ---------------------------------------------------------------- DSP / model

def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def _mel_filterbank(n_mels=N_MELS, nfft=NFFT, rate=RATE, fmin=100.0, fmax=None):
    fmax = fmax or rate / 2
    mels = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    bins = np.floor((nfft + 1) * _mel_to_hz(mels) / rate).astype(int)
    fb = np.zeros((n_mels, nfft // 2 + 1))
    for i in range(1, n_mels + 1):
        left, center, right = bins[i - 1], bins[i], bins[i + 1]
        for k in range(left, center):
            fb[i - 1, k] = (k - left) / max(center - left, 1)
        for k in range(center, right):
            fb[i - 1, k] = (right - k) / max(right - center, 1)
    return fb


_FILTERBANK = _mel_filterbank()
_WINDOW = np.hamming(FRAME_LEN)


def mfcc_frames(audio):
    """MFCC (c1..c19) + energia fiecărui cadru în dBFS. audio = int16/float, 16 kHz."""
    x = np.asarray(audio, dtype=np.float64)
    if len(x) < FRAME_LEN:
        return np.zeros((0, N_MFCC - 1)), np.zeros(0)
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])  # pre-accentuare
    n_frames = 1 + (len(x) - FRAME_LEN) // FRAME_HOP
    idx = np.arange(FRAME_LEN)[None, :] + FRAME_HOP * np.arange(n_frames)[:, None]
    frames = x[idx] * _WINDOW
    power = np.abs(np.fft.rfft(frames, NFFT)) ** 2 / NFFT
    mel = np.log(power @ _FILTERBANK.T + 1e-10)
    coeffs = dct(mel, type=2, axis=1, norm="ortho")[:, 1:N_MFCC]
    energy_db = 10 * np.log10(np.mean(frames ** 2, axis=1) / (32768.0 ** 2) + 1e-12)
    return coeffs, energy_db


def voiced_features(audio):
    """MFCC doar pentru cadrele cu vorbire (peste zgomot de fond)."""
    coeffs, energy_db = mfcc_frames(audio)
    if len(coeffs) == 0:
        return coeffs
    keep = (energy_db > energy_db.max() - 30) & (energy_db > -55)
    return coeffs[keep]


def kmeans(X, k, iters=25, seed=0):
    rng = np.random.default_rng(seed)
    k = max(1, min(k, len(X) // 8))
    centers = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        d = _sq_dists(X, centers)
        labels = np.argmin(d, axis=1)
        for j in range(k):
            members = X[labels == j]
            if len(members):
                centers[j] = members.mean(axis=0)
            else:  # cluster gol -> repornește dintr-un punct aleator
                centers[j] = X[rng.integers(len(X))]
    return centers


def _sq_dists(X, C):
    return (X ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None, :] - 2 * X @ C.T


def distortion(X, codebook):
    """Distanța euclidiană medie dintre fiecare cadru și cel mai apropiat cuvânt din codebook."""
    d = np.maximum(_sq_dists(X, codebook).min(axis=1), 0)
    return float(np.mean(np.sqrt(d)))


def train_voiceprint(utterances):
    """utterances: listă de array-uri audio. Returnează (codebook, d_ref)."""
    feats = [voiced_features(u) for u in utterances]
    feats = [f for f in feats if len(f) >= 30]
    total = sum(len(f) for f in feats)
    if total < MIN_VOICED_FRAMES:
        raise ValueError(
            f"Prea puțină vorbire detectată ({total / 100:.1f} s). Vorbește mai tare / mai aproape de microfon."
        )
    allX = np.vstack(feats)
    codebook = kmeans(allX, CODEBOOK_SIZE)

    if len(feats) >= 2:
        refs = []
        for i in range(len(feats)):
            rest = np.vstack([f for j, f in enumerate(feats) if j != i])
            refs.append(distortion(feats[i], kmeans(rest, CODEBOOK_SIZE)))
        d_ref = float(np.mean(refs))
    else:
        d_ref = distortion(allX, codebook) * 1.25
    return codebook, d_ref


def score_against(users, audio):
    """Returnează {nume: raport distorsiune/d_ref} sau None dacă nu e destulă vorbire."""
    X = voiced_features(audio)
    if len(X) < 60:
        return None
    return {name: distortion(X, vp["codebook"]) / vp["d_ref"] for name, vp in users.items()}


def safe_name(name):
    return re.sub(r"[^\w\- ]", "", name, flags=re.UNICODE).strip()


def save_voiceprint(name, codebook, d_ref):
    os.makedirs(VOICEPRINT_DIR, exist_ok=True)
    np.savez(os.path.join(VOICEPRINT_DIR, safe_name(name) + ".npz"),
             codebook=codebook, d_ref=d_ref, created=time.time())


def load_voiceprints():
    users = {}
    if not os.path.isdir(VOICEPRINT_DIR):
        return users
    for fn in sorted(os.listdir(VOICEPRINT_DIR)):
        if fn.endswith(".npz"):
            try:
                data = np.load(os.path.join(VOICEPRINT_DIR, fn))
                users[fn[:-4]] = {"codebook": data["codebook"], "d_ref": float(data["d_ref"])}
            except Exception as e:
                print(f"Voiceprint invalid {fn}: {e}")
    return users


# ------------------------------------------------------------------------ UI

class SpeakerTab(AudioTab):
    title = "🔐 Speaker ID"

    def __init__(self, parent, app):
        super().__init__(parent, app)
        self.capture = Capture()
        self.users = load_voiceprints()
        self.busy = False
        self.last_result = None  # dict folosit în raportul PDF

        self._build_ui()
        self._refresh_users()

    # --- thread DSP
    def on_audio(self, raw, processed):
        self.capture.feed(raw)

    # --- UI
    def _build_ui(self):
        left = tk.Frame(self, width=430)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
        left.pack_propagate(False)

        users_frame = tk.LabelFrame(left, text="Utilizatori înrolați", font=(T.FONT, 10, "bold"), padx=8, pady=8)
        users_frame.pack(fill=tk.X, pady=5)
        self.user_list = tk.Listbox(users_frame, height=5, exportselection=False)
        self.user_list.pack(fill=tk.X)
        T.Button(users_frame, text="🗑 Șterge selectat", command=self.delete_user).pack(anchor=tk.E, pady=(5, 0))

        enroll_frame = tk.LabelFrame(left, text="1. Înrolare (3 fraze x 5 s)", font=(T.FONT, 10, "bold"),
                                     padx=8, pady=8)
        enroll_frame.pack(fill=tk.X, pady=5)
        row = tk.Frame(enroll_frame)
        row.pack(fill=tk.X)
        tk.Label(row, text="Nume:").pack(side=tk.LEFT)
        self.name_var = tk.StringVar()
        tk.Entry(row, textvariable=self.name_var, width=20).pack(side=tk.LEFT, padx=5)
        self.enroll_button = T.Button(row, text="🎤 Începe înrolarea", command=self.start_enrollment,
                                       bg="#4CAF50", fg="white", font=(T.FONT, 9, "bold"))
        self.enroll_button.pack(side=tk.LEFT, padx=5)
        self.prompt_label = tk.Label(enroll_frame, text="", wraplength=390, justify=tk.LEFT,
                                     font=(T.FONT, 10, "italic"), fg=T.CYAN)
        self.prompt_label.pack(fill=tk.X, pady=5)
        prog_row, self.progress_bar, self.progress_label = make_progress_row(enroll_frame)
        prog_row.pack(anchor=tk.W)

        verify_frame = tk.LabelFrame(left, text="2. Login pe voce / Identificare", font=(T.FONT, 10, "bold"),
                                     padx=8, pady=8)
        verify_frame.pack(fill=tk.X, pady=5)
        row = tk.Frame(verify_frame)
        row.pack(fill=tk.X)
        tk.Label(row, text="Mă autentific ca:").pack(side=tk.LEFT)
        self.claim_combo = ttk.Combobox(row, state="readonly", width=18)
        self.claim_combo.pack(side=tk.LEFT, padx=5)

        row = tk.Frame(verify_frame)
        row.pack(fill=tk.X, pady=5)
        tk.Label(row, text="Toleranță:").pack(side=tk.LEFT)
        self.strictness_value = tk.Label(row, text=f"{DEFAULT_STRICTNESS:.2f}", width=4, font=(T.FONT, 10, "bold"),
                                         fg=T.CYAN)
        self.strictness = ttk.Scale(row, from_=1.05, to=2.0, orient=tk.HORIZONTAL, length=200,
                                    command=lambda v: self.strictness_value.config(text=f"{float(v):.2f}"))
        self.strictness.set(DEFAULT_STRICTNESS)
        self.strictness.pack(side=tk.LEFT, padx=5)
        self.strictness_value.pack(side=tk.LEFT)
        tk.Label(row, text="(mic = strict)", font=(T.FONT, 8), fg=T.MUTED).pack(side=tk.LEFT)

        row = tk.Frame(verify_frame)
        row.pack(fill=tk.X, pady=5)
        self.login_button = T.Button(row, text="🔐 Login (4 s)", command=lambda: self.start_test("verify"),
                                      bg="#2196F3", fg="white", font=(T.FONT, 9, "bold"), width=14)
        self.login_button.pack(side=tk.LEFT, padx=3)
        self.identify_button = T.Button(row, text="🕵 Cine vorbește? (4 s)",
                                         command=lambda: self.start_test("identify"),
                                         bg="#673AB7", fg="white", font=(T.FONT, 9, "bold"), width=18)
        self.identify_button.pack(side=tk.LEFT, padx=3)
        T.Button(row, text="Logout", command=self.logout, width=8).pack(side=tk.LEFT, padx=3)

        self.result_label = tk.Label(left, text="Neautentificat", font=(T.FONT, 15, "bold"), fg=T.MUTED,
                                     wraplength=410, justify=tk.LEFT)
        self.result_label.pack(fill=tk.X, pady=10)
        self.detail_label = tk.Label(left, text="", font=(T.FONT, 9), fg=T.MUTED, wraplength=410, justify=tk.LEFT)
        self.detail_label.pack(fill=tk.X)

        right = tk.Frame(self)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.fig = Figure(figsize=(6, 5), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self._draw_scores({}, DEFAULT_STRICTNESS)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _draw_scores(self, scores, threshold, title="Distorsiune relativă față de amprenta fiecărui utilizator"):
        ax = self.ax
        ax.clear()
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel("Raport distorsiune / referință (mai mic = mai similar)", fontsize=8)
        if scores:
            names = list(scores)
            vals = [scores[n] for n in names]
            colors = [T.GREEN if v <= threshold else T.RED for v in vals]
            bars = ax.bar(names, vals, color=colors)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
            ax.set_ylim(0, max(max(vals), threshold) * 1.25)
        else:
            ax.text(0.5, 0.5, "Rulează „Login” sau „Cine vorbește?”\npentru a vedea scorurile",
                    ha="center", va="center", transform=ax.transAxes, color=T.MUTED)
            ax.set_ylim(0, threshold * 1.5)
        ax.axhline(threshold, color=T.AMBER, linestyle="--", label=f"Prag acceptare ({threshold:.2f})")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, axis="y", alpha=0.3)
        self.fig.tight_layout()

    def _refresh_users(self):
        self.users = load_voiceprints()
        names = list(self.users)
        self.user_list.delete(0, tk.END)
        for n in names:
            self.user_list.insert(tk.END, n)
        self.claim_combo["values"] = names
        if names and self.claim_combo.get() not in names:
            self.claim_combo.set(names[0])
        elif not names:
            self.claim_combo.set("")

    def delete_user(self):
        sel = self.user_list.curselection()
        if not sel:
            return
        name = self.user_list.get(sel[0])
        if not messagebox.askyesno("Șterge", f"Ștergi amprenta vocală a utilizatorului „{name}”?"):
            return
        try:
            os.remove(os.path.join(VOICEPRINT_DIR, name + ".npz"))
        except OSError as e:
            messagebox.showerror("Eroare", str(e))
        if self.app.current_user == name:
            self.logout()
        self._refresh_users()

    # --- captură cronometrată
    def _set_busy(self, busy):
        self.busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        for b in (self.enroll_button, self.login_button, self.identify_button):
            b.config(state=state)

    def _capture(self, seconds, label, on_done):
        if not self.app.audio_ready():
            messagebox.showerror("Audio", "Nu este deschis niciun dispozitiv de intrare.")
            self._set_busy(False)
            return
        self.capture.start(seconds)
        self.progress_label.config(text=label)

        def poll():
            self.progress_bar["value"] = self.capture.progress() * 100
            if self.capture.active:
                self.after(80, poll)
            else:
                self.progress_bar["value"] = 0
                self.progress_label.config(text="")
                on_done(self.capture.result())
        poll()

    # --- înrolare
    def start_enrollment(self):
        name = safe_name(self.name_var.get())
        if not name:
            messagebox.showwarning("Nume", "Introdu un nume pentru utilizator.")
            return
        if name in self.users and not messagebox.askyesno("Înlocuire", f"„{name}” există deja. Înlocuiești amprenta?"):
            return
        self._set_busy(True)
        self._enroll_step(name, 0, [])

    def _enroll_step(self, name, i, utterances):
        if i >= len(ENROLL_PHRASES):
            self._finish_enrollment(name, utterances)
            return
        self.prompt_label.config(text=f"Fraza {i + 1}/{len(ENROLL_PHRASES)}: {ENROLL_PHRASES[i]}")
        # pauză scurtă ca utilizatorul să apuce să citească fraza
        self.after(1500, lambda: self._capture(
            ENROLL_SECONDS, f"Înregistrez fraza {i + 1}...",
            lambda audio: self._enroll_step(name, i + 1, utterances + [audio])))

    def _finish_enrollment(self, name, utterances):
        self.prompt_label.config(text="Calculez amprenta vocală...")
        self.update_idletasks()
        try:
            codebook, d_ref = train_voiceprint(utterances)
        except ValueError as e:
            self.prompt_label.config(text="")
            messagebox.showwarning("Înrolare eșuată", str(e))
            self._set_busy(False)
            return
        save_voiceprint(name, codebook, d_ref)
        self._refresh_users()
        self.claim_combo.set(name)
        self.prompt_label.config(text=f"✅ „{name}” a fost înrolat.")
        self._set_busy(False)

    # --- verificare / identificare
    def start_test(self, mode):
        if not self.users:
            messagebox.showinfo("Speaker ID", "Înrolează mai întâi cel puțin un utilizator.")
            return
        claimed = self.claim_combo.get()
        if mode == "verify" and not claimed:
            return
        self._set_busy(True)
        self.prompt_label.config(text="Vorbește natural timp de 4 secunde (orice text).")
        self._capture(TEST_SECONDS, "Ascult...", lambda audio: self._finish_test(mode, claimed, audio))

    def _finish_test(self, mode, claimed, audio):
        self._set_busy(False)
        self.prompt_label.config(text="")
        scores = score_against(self.users, audio)
        threshold = self.strictness.get()
        if scores is None:
            self._show_result("Nu am detectat vorbire", T.MUTED, "Vorbește mai tare sau apropie-te de microfon.")
            return

        best = min(scores, key=scores.get)
        self._draw_scores(scores, threshold)
        self.canvas.draw_idle()
        detail = "  |  ".join(f"{n}: {v:.2f}" for n, v in scores.items())

        if mode == "verify":
            accepted = scores[claimed] <= threshold and best == claimed
            if accepted:
                self._show_result(f"✅ Autentificat: {claimed}", T.GREEN, detail)
                self.app.on_login(claimed)
            else:
                why = "alt utilizator se potrivește mai bine" if scores[claimed] <= threshold else "voce diferită"
                self._show_result(f"⛔ Acces refuzat pentru „{claimed}” ({why})", T.RED, detail)
                self.app.on_login(None)
            self.last_result = {"mode": "verify", "claimed": claimed, "accepted": accepted,
                                "ratio": scores[claimed], "time": time.time()}
        else:
            if scores[best] <= threshold:
                self._show_result(f"🕵 Vorbitor identificat: {best}", T.CYAN, detail)
            else:
                self._show_result("🕵 Vorbitor necunoscut", T.AMBER, detail)
            self.last_result = {"mode": "identify", "best": best,
                                "accepted": scores[best] <= threshold,
                                "ratio": scores[best], "time": time.time()}

    def _show_result(self, text, color, detail=""):
        self.result_label.config(text=text, fg=color)
        self.detail_label.config(text=("Rapoarte distorsiune — " + detail) if detail else "")

    def logout(self):
        self.app.on_login(None)
        self._show_result("Neautentificat", T.MUTED)
