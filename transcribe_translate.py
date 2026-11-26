"""VoxInsight - Tab 3: transcriere live + traducere + raport PDF.

Fluxul audio procesat (după DSP) merge către Google Speech-to-Text (streaming). Dacă proiectul
Google Cloud nu are facturare/API activate, se trece automat pe recunoaștere gratuită
(SpeechRecognition, pe fraze). Fiecare rezultat final este etichetat cu vorbitorul autentificat
(tab 1) și emoția curentă (tab 2), tradus în limba țintă și adăugat la raportul PDF.
"""
import os
import queue
import threading
import time
import tkinter as tk
from collections import deque
from tkinter import ttk, filedialog, messagebox

import numpy as np
from google.cloud import speech

from report import build_report
import theme as T
from vox_common import RATE, AudioTab, rms_dbfs

# nume afișat -> cod limbă (Speech-to-Text; prefixul de 2 litere e codul de traducere)
LANGUAGES = {
    "Română": "ro-RO",
    "Engleză": "en-US",
    "Greacă": "el-GR",
    "Franceză": "fr-FR",
    "Germană": "de-DE",
    "Spaniolă": "es-ES",
}

SPEAKER_COLORS = [T.CYAN, T.PINK, T.GREEN, T.AMBER, "#A78BFA", "#FB923C"]

ENGINE_COOLDOWN_S = 120  # după o eroare, un motor de traducere e ocolit un timp


class PhraseSegmenter:
    """Taie fluxul audio (chunk-uri int16 de 100 ms, ca bytes) în fraze, după pauze de liniște.

    feed(chunk) întoarce bytes-ul unei fraze complete sau None. Pragul de vorbire e
    zgomotul de fond estimat + 9 dB.
    """

    PREROLL = 3          # chunk-uri păstrate înaintea începutului de vorbire
    END_SILENCE = 8      # 0,8 s de liniște încheie fraza
    MAX_CHUNKS = 150     # 15 s
    MIN_SPEECH = 3       # sub 0,3 s de vorbire = zgomot

    def __init__(self):
        self.floor = None
        self.preroll = deque(maxlen=self.PREROLL)
        self.phrase = []
        self.speech_chunks = 0
        self.silence = 0
        self.in_speech = False

    def feed(self, chunk_bytes):
        db = rms_dbfs(np.frombuffer(chunk_bytes, dtype=np.int16))
        if self.floor is None:
            self.floor = db
        # coboară repede, urcă încet (vorbirea nu trebuie să ridice zgomotul de fond)
        self.floor = db if db < self.floor else self.floor + 0.01 * (db - self.floor)
        is_speech = db > max(self.floor + 9, -50)

        if not self.in_speech:
            if is_speech:
                self.in_speech = True
                self.phrase = list(self.preroll) + [chunk_bytes]
                self.speech_chunks, self.silence = 1, 0
            else:
                self.preroll.append(chunk_bytes)
            return None

        self.phrase.append(chunk_bytes)
        if is_speech:
            self.speech_chunks += 1
            self.silence = 0
        else:
            self.silence += 1
        if self.silence >= self.END_SILENCE or len(self.phrase) >= self.MAX_CHUNKS:
            data = b"".join(self.phrase) if self.speech_chunks >= self.MIN_SPEECH else None
            self.in_speech = False
            self.phrase, self.preroll = [], deque(maxlen=self.PREROLL)
            return data
        return None


class Translator:
    """Traduce prin primul motor disponibil:
      1. Google Cloud Translation (credențialele proiectului; API-ul trebuie activat în consolă)
      2. Google Translate web (deep-translator; poate fi limitat de rată)
      3. MyMemory (deep-translator; gratuit, fără cheie)
    """

    def __init__(self):
        self._cloud = None
        self._cooldown = {}
        self.engine = "-"

    def _cloud_translate(self, text, src, tgt, src_locale, tgt_locale):
        if self._cloud is None:
            from google.cloud import translate_v2
            self._cloud = translate_v2.Client()
        return self._cloud.translate(text, source_language=src, target_language=tgt,
                                     format_="text")["translatedText"]

    @staticmethod
    def _web_translate(text, src, tgt, src_locale, tgt_locale):
        from deep_translator import GoogleTranslator
        return GoogleTranslator(source=src, target=tgt).translate(text)

    @staticmethod
    def _mymemory_translate(text, src, tgt, src_locale, tgt_locale):
        from deep_translator import MyMemoryTranslator
        return MyMemoryTranslator(source=src_locale, target=tgt_locale).translate(text)

    def translate(self, text, src_locale, tgt_locale):
        src, tgt = src_locale.split("-")[0], tgt_locale.split("-")[0]
        if src == tgt:
            return text
        engines = (("Google Cloud Translation", self._cloud_translate),
                   ("Google Translate (web)", self._web_translate),
                   ("MyMemory", self._mymemory_translate))
        last_error = None
        for name, fn in engines:
            if self._cooldown.get(name, 0) > time.time():
                continue
            try:
                out = fn(text, src, tgt, src_locale, tgt_locale)
                if out:
                    self.engine = name
                    return out
            except Exception as e:
                last_error = e
                print(f"Motor de traducere indisponibil ({name}): {str(e)[:160]}")
                self._cooldown[name] = time.time() + ENGINE_COOLDOWN_S
        raise RuntimeError(f"niciun motor de traducere disponibil ({last_error})")



class TranscriptionTab(AudioTab):
    title = "📝 Transcriere & Raport"

    def __init__(self, parent, app):
        super().__init__(parent, app)
        self.translator = Translator()
        self.listening = False
        self.audio_queue = queue.Queue()
        self.ui_queue = queue.Queue()          # evenimente din thread-uri -> UI
        self.translate_queue = queue.Queue()
        self.segments = []
        self.session_start = time.time()
        self.src_name = "Engleză"
        self._build_ui()
        threading.Thread(target=self._translation_worker, daemon=True).start()
        self.after(100, self._poll_events)

    # --- thread DSP
    def on_audio(self, raw, processed):
        if self.listening:
            self.audio_queue.put(processed.astype("int16").tobytes())

    # --- UI
    def _build_ui(self):
        top = tk.LabelFrame(self, text="")
        top.pack(fill=tk.X, padx=14, pady=(12, 8))
        tk.Label(top, text="Limba vorbită:").pack(side=tk.LEFT)
        self.src_combo = ttk.Combobox(top, values=list(LANGUAGES), state="readonly", width=12)
        self.src_combo.set("Engleză")
        self.src_combo.pack(side=tk.LEFT, padx=5)
        tk.Label(top, text="Tradu în:").pack(side=tk.LEFT, padx=(15, 0))
        self.tgt_combo = ttk.Combobox(top, values=list(LANGUAGES), state="readonly", width=12)
        self.tgt_combo.set("Română")
        self.tgt_combo.pack(side=tk.LEFT, padx=5)

        self.start_button = T.Button(top, text="▶ Start", command=self.start_recognition, bg="#4CAF50", width=10)
        self.start_button.pack(side=tk.LEFT, padx=(20, 4))
        self.stop_button = T.Button(top, text="⏹ Stop", command=self.stop_recognition, bg="#f44336", width=10, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=4)
        T.Button(top, text="💾 Salvează text", command=self.save_text, bg="#2196F3").pack(side=tk.LEFT, padx=4)
        T.Button(top, text="🗑 Șterge", command=self.clear, bg="#FF9800").pack(side=tk.LEFT, padx=4)
        T.Button(top, text="📄 Generează raport PDF", command=self.generate_report, bg="#6D4AFF").pack(side=tk.RIGHT, padx=4)

        panes = tk.PanedWindow(self, orient=tk.HORIZONTAL, sashwidth=8, sashrelief=tk.FLAT)
        panes.pack(fill=tk.BOTH, expand=True, padx=14)
        self.orig_text = self._make_text(panes, "Text recunoscut")
        self.trans_text = self._make_text(panes, "Traducere")

        self.interim_label = tk.Label(self, text="", anchor=tk.W, fg=T.CYAN, font=(T.FONT, 10, "italic"))
        self.interim_label.pack(fill=tk.X, padx=16, pady=(6, 0))
        status_bar = tk.LabelFrame(self, text="")
        status_bar.pack(fill=tk.X, padx=14, pady=(4, 12))
        self.status_label = tk.Label(status_bar, text="Gata.", anchor=tk.W, fg=T.MUTED, font=(T.FONT, 9))
        self.status_label.pack(fill=tk.X)

    def _make_text(self, panes, title):
        frame = tk.Frame(panes)
        tk.Label(frame, text=title.upper(), font=(T.FONT, 9, "bold"), fg=T.MUTED).pack(anchor=tk.W, padx=4, pady=(0, 4))
        inner = tk.Frame(frame)
        inner.pack(fill=tk.BOTH, expand=True)
        txt = tk.Text(inner, wrap=tk.WORD, padx=16, pady=14, font=(T.FONT, 11), spacing1=2, spacing3=2)
        scroll = ttk.Scrollbar(inner, orient=tk.VERTICAL, command=txt.yview)
        txt.config(yscrollcommand=scroll.set)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        txt.tag_config("meta", foreground=T.MUTED, font=(T.FONT, 8), spacing1=10)
        for i, color in enumerate(SPEAKER_COLORS):
            txt.tag_config(f"spk{i}", foreground=color, font=(T.FONT, 9, "bold"), spacing1=10)
        txt.tag_config("pending", foreground=T.MUTED)
        panes.add(frame, stretch="always")
        return txt

    # --- recunoaștere
    def start_recognition(self):
        if self.listening:
            return
        if not self.app.audio_ready():
            messagebox.showerror("Audio", "Nu este deschis niciun dispozitiv de intrare.")
            return
        self.src_name = self.src_combo.get()
        self.src_combo.config(state=tk.DISABLED)
        while not self.audio_queue.empty():
            self.audio_queue.get_nowait()
        self.listening = True
        self.start_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        self.status_label.config(text=f"Ascult ({self.src_name})...")
        threading.Thread(target=self._recognize_loop, args=(LANGUAGES[self.src_name],), daemon=True).start()

    def stop_recognition(self):
        self.listening = False
        self.audio_queue.put(None)
        self.src_combo.config(state="readonly")
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.interim_label.config(text="")
        self.status_label.config(text="Oprit.")

    def _recognize_loop(self, language_code):
        """Sesiunile streaming Google durează max. ~5 min -> se repornesc automat."""
        try:
            client = speech.SpeechClient()
        except Exception as e:
            if self._cloud_unavailable(e):
                self._recognize_free_loop(language_code)
            else:
                self.ui_queue.put(("fatal", f"Nu pot inițializa Speech-to-Text: {e}"))
            return

        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=RATE,
            language_code=language_code,
            enable_automatic_punctuation=True,
        )
        streaming_config = speech.StreamingRecognitionConfig(config=config, interim_results=True)

        def audio_generator():
            while self.listening:
                try:
                    chunk = self.audio_queue.get(timeout=1)
                except queue.Empty:
                    continue
                if chunk is None:
                    return
                yield speech.StreamingRecognizeRequest(audio_content=chunk)

        while self.listening:
            try:
                for response in client.streaming_recognize(streaming_config, audio_generator()):
                    if not self.listening:
                        break
                    if not response.results or not response.results[0].alternatives:
                        continue
                    result = response.results[0]
                    text = result.alternatives[0].transcript.strip()
                    self.ui_queue.put(("final" if result.is_final else "interim", text))
            except Exception as e:
                if "duration" in str(e).lower() or "OutOfRange" in type(e).__name__:
                    continue  # limita de durată a sesiunii -> repornim
                if self.listening and self._cloud_unavailable(e):
                    print(f"Speech-to-Text Cloud indisponibil: {e}")
                    self._recognize_free_loop(language_code)
                    return
                if self.listening:
                    self.ui_queue.put(("fatal", f"Eroare recunoaștere: {e}"))
                return

    @staticmethod
    def _cloud_unavailable(error):
        """Facturare dezactivată, API neactivat, permisiuni/credențiale lipsă."""
        text = str(error).lower()
        name = type(error).__name__
        return (name in ("PermissionDenied", "Unauthenticated", "DefaultCredentialsError", "Forbidden")
                or "billing" in text or "403" in text or "has not been used" in text)

    def _recognize_free_loop(self, language_code):
        """Rezervă fără cont: API-ul web Google (SpeechRecognition), pe fraze delimitate prin tăcere."""
        try:
            import speech_recognition as sr
        except ImportError:
            self.ui_queue.put(("fatal", "Instalează pachetul SpeechRecognition pentru recunoașterea gratuită."))
            return
        recognizer = sr.Recognizer()
        segmenter = PhraseSegmenter()
        self.ui_queue.put(("status", "Speech-to-Text Cloud indisponibil -> recunoaștere gratuită "
                                     "(rezultatele apar după fiecare frază)."))
        was_speaking = False
        while self.listening:
            try:
                chunk = self.audio_queue.get(timeout=1)
            except queue.Empty:
                continue
            if chunk is None:
                return
            phrase = segmenter.feed(chunk)
            if segmenter.in_speech and not was_speaking:
                self.ui_queue.put(("interim", "se vorbește..."))
            was_speaking = segmenter.in_speech
            if phrase is None:
                continue
            try:
                text = recognizer.recognize_google(sr.AudioData(phrase, RATE, 2), language=language_code)
                self.ui_queue.put(("final", text.strip()))
            except sr.UnknownValueError:
                self.ui_queue.put(("interim", ""))  # nimic de înțeles în fraza respectivă
            except sr.RequestError as e:
                self.ui_queue.put(("error", f"Recunoaștere gratuită indisponibilă: {e}"))

    # --- traducere (thread separat ca să nu blocheze UI)
    def _translation_worker(self):
        while True:
            seg_id, text, src, tgt = self.translate_queue.get()
            try:
                result = self.translator.translate(text, src, tgt)
            except Exception as e:
                result = None
                self.ui_queue.put(("error", f"Traducere eșuată: {e}"))
            self.ui_queue.put(("translated", seg_id, result))

    # --- evenimente către UI
    def _poll_events(self):
        try:
            while True:
                event = self.ui_queue.get_nowait()
                kind = event[0]
                if kind == "interim":
                    self.interim_label.config(text="… " + event[1])
                elif kind == "final":
                    self.interim_label.config(text="")
                    self._add_segment(event[1])
                elif kind == "translated":
                    self._set_translation(event[1], event[2])
                elif kind == "status":
                    self.status_label.config(text=event[1], fg=T.AMBER)
                elif kind == "error":
                    self._show_error(event[1])
                elif kind == "fatal":  # recunoașterea s-a oprit
                    self.stop_recognition()
                    self._show_error(event[1])
        except queue.Empty:
            pass
        self.after(100, self._poll_events)

    def _show_error(self, message):
        """Erorile Google sunt lungi și pe mai multe rânduri: în UI doar un rezumat, restul în consolă."""
        print(message)
        if "billing" in message.lower():
            short = ("Speech-to-Text cere facturare activată pe proiectul Google Cloud "
                     "(console.cloud.google.com/billing). Detalii în consolă.")
        else:
            first = message.strip().splitlines()[0]
            short = first if len(first) <= 200 else first[:197] + "..."
        self.status_label.config(text=short, fg=T.RED)

    def _add_segment(self, text):
        if not text:
            return
        emotion_tab = self.app.emotion_tab
        seg = {
            "id": len(self.segments),
            "time": time.strftime("%H:%M:%S"),
            "speaker": self.app.current_user or "Necunoscut",
            "emotion": emotion_tab.current_label() if emotion_tab else None,
            "original": text,
            "translation": None,
        }
        self.segments.append(seg)
        badge = f"● {seg['speaker']}"
        spk_tag = f"spk{sum(map(ord, seg['speaker'])) % len(SPEAKER_COLORS)}"
        meta = f"   {seg['time']}  ·  {seg['emotion'] or '-'}\n"
        for widget in (self.orig_text, self.trans_text):
            widget.insert(tk.END, badge, spk_tag)
            widget.insert(tk.END, meta, "meta")
        self.orig_text.insert(tk.END, text + "\n")
        self.trans_text.insert(tk.END, "…", ("pending", f"tr{seg['id']}"))
        self.trans_text.insert(tk.END, "\n")
        self.orig_text.see(tk.END)
        self.trans_text.see(tk.END)

        src = LANGUAGES[self.src_name]
        tgt = LANGUAGES[self.tgt_combo.get()]
        self.translate_queue.put((seg["id"], text, src, tgt))

    def _set_translation(self, seg_id, text):
        if text is not None:
            self.segments[seg_id]["translation"] = text
        tag = f"tr{seg_id}"
        ranges = self.trans_text.tag_ranges(tag)
        if ranges:
            start = ranges[0]
            self.trans_text.delete(*ranges[:2])
            self.trans_text.insert(start, text if text is not None else "(traducere indisponibilă)", tag)
            self.trans_text.tag_config(tag, foreground=T.TEXT if text is not None else T.RED)
        if text is not None:
            self.status_label.config(text=f"Traducere: {self.translator.engine}", fg=T.MUTED)

    # --- text
    def clear(self):
        self.orig_text.delete("1.0", tk.END)
        self.trans_text.delete("1.0", tk.END)
        self.segments.clear()
        self.session_start = time.time()

    def save_text(self):
        if not self.segments:
            messagebox.showinfo("Salvează", "Nu există text de salvat.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".txt", filetypes=[("Text", "*.txt")],
            initialfile=f"transcriere_{time.strftime('%Y%m%d_%H%M%S')}.txt")
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            for s in self.segments:
                f.write(f"[{s['time']}] {s['speaker']} ({s['emotion'] or '-'})\n")
                f.write(f"  Original : {s['original']}\n")
                f.write(f"  Traducere: {s['translation'] or '-'}\n\n")
        self.status_label.config(text=f"Salvat: {path}", fg=T.GREEN)

    # --- raport PDF
    def generate_report(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".pdf", filetypes=[("PDF", "*.pdf")],
            initialfile=f"VoxInsight_raport_{time.strftime('%Y%m%d_%H%M%S')}.pdf")
        if not path:
            return
        emotion_tab = self.app.emotion_tab
        session = {
            "user": self.app.current_user,
            "started": time.strftime("%d.%m.%Y %H:%M:%S", time.localtime(self.app.session_start)),
            "duration_s": time.time() - self.app.session_start,
            "src_lang": self.src_name,
            "tgt_lang": self.tgt_combo.get(),
            "dsp": self.app.dsp_summary(),
        }
        try:
            build_report(
                path,
                [dict(s) for s in self.segments],
                session,
                emotion_summary=emotion_tab.summary() if emotion_tab else None,
                timeline_png=emotion_tab.timeline_png() if emotion_tab else None,
                speaker_result=self.app.speaker_tab.last_result if self.app.speaker_tab else None,
            )
        except Exception as e:
            messagebox.showerror("Raport PDF", f"Nu am putut genera raportul:\n{e}")
            return
        self.status_label.config(text=f"Raport salvat: {path}", fg=T.GREEN)
        if messagebox.askyesno("Raport PDF", "Raport generat. Îl deschid acum?"):
            try:
                os.startfile(path)
            except OSError as e:
                messagebox.showerror("Raport PDF", str(e))

    def shutdown(self):
        self.listening = False
        self.audio_queue.put(None)
