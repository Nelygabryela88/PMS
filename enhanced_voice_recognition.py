import os
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from google.cloud import speech
import pyaudio
import queue
import threading
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy import signal
from scipy.fft import fft, ifft, fftfreq
import time
import wave
from collections import deque

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "vast-nectar-477214-g0-f6386ae280fe.json"
)

RATE = 16000
CHUNK = int(RATE / 10)

LANGUAGES = {
    "Engleză": "en-US",
    "Greacă": "el-GR"
}

class SignalProcessingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Speech Recognition with DSP - Aplicație Procesare Semnale")
        self.root.geometry("1600x950")
        
        self.is_listening = False
        self.audio_queue = queue.Queue()
        self.raw_audio_queue = queue.Queue(maxsize=5)  # Pentru DSP thread
        self.selected_language = "en-US"
        self.selected_filter = "none"
        self.noise_reduction_enabled = False
        self.noise_gate_enabled = True  # IMPLICIT ACTIVAT
        self.noise_gate_threshold = -45  # dB (Adjusted for better sensitivity)
        self.input_device_index = None
        
        # Pentru recording
        self.is_recording = False
        self.recorded_raw = []
        self.recorded_processed = []
        self.recording_settings = {}
        
        # Pentru noise profile (spectral subtraction)
        self.noise_profile = None
        self.is_learning_noise = False
        self.noise_learning_buffer = []
        
        # Pentru analiza în timp real
        self.spectrum_data = (np.linspace(0, RATE/2, CHUNK//2), np.zeros(CHUNK//2))
        self.time_data = np.zeros(CHUNK)
        self.pitch_history = deque(maxlen=100)
        self.energy_history = deque(maxlen=100)
        
        # Start DSP processing thread
        self.dsp_thread_running = True
        self.dsp_thread = threading.Thread(target=self.dsp_processing_loop, daemon=True)
        self.dsp_thread.start()
        
        self.setup_ui()
        self.setup_audio()
        self.start_visualization_update()
        
    def setup_ui(self):
        """Configurează interfața grafică."""
        main_frame = tk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Partea stângă
        left_frame = tk.Frame(main_frame, width=540)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=(0, 10))
        left_frame.pack_propagate(False)
        
        # Text display
        tk.Label(left_frame, text="Recognized Text:", font=("Arial", 12, "bold")).pack(pady=5)
        self.text_display = tk.Text(left_frame, wrap=tk.WORD, height=10, padx=10, pady=10)
        self.text_display.pack(fill=tk.BOTH, expand=True)
        
        # Selectare limbă
        lang_frame = tk.Frame(left_frame)
        lang_frame.pack(pady=10)
        tk.Label(lang_frame, text="Language:").pack(side=tk.LEFT, padx=5)
        self.language_combobox = ttk.Combobox(lang_frame, values=list(LANGUAGES.keys()), state="readonly", width=15)
        self.language_combobox.set("Engleză")
        self.language_combobox.bind("<<ComboboxSelected>>", self.change_language)
        self.language_combobox.pack(side=tk.LEFT, padx=5)
        
        # Selectare Device Audio
        device_frame = tk.Frame(left_frame)
        device_frame.pack(pady=5)
        tk.Label(device_frame, text="Input Device:").pack(side=tk.LEFT, padx=5)
        self.device_combobox = ttk.Combobox(device_frame, state="readonly", width=35)
        self.device_combobox.pack(side=tk.LEFT, padx=5)
        self.populate_devices()
        self.device_combobox.bind("<<ComboboxSelected>>", self.change_device)

        # Butoane de control principale
        button_frame = tk.Frame(left_frame)
        button_frame.pack(pady=10)
        
        self.start_button = tk.Button(button_frame, text="▶ Start Recognition", command=self.start_recognition, 
                                      bg="#4CAF50", fg="white", font=("Arial", 9, "bold"), width=15)
        self.start_button.grid(row=0, column=0, padx=5, pady=5)
        
        self.stop_button = tk.Button(button_frame, text="⏹ Stop Recognition", command=self.stop_recognition,
                                     bg="#f44336", fg="white", font=("Arial", 9, "bold"), width=15, state=tk.DISABLED)
        self.stop_button.grid(row=0, column=1, padx=5, pady=5)
        
        save_button = tk.Button(button_frame, text="💾 Save Text", command=self.save_text,
                               bg="#2196F3", fg="white", font=("Arial", 9, "bold"), width=15)
        save_button.grid(row=1, column=0, padx=5, pady=5)
        
        clear_button = tk.Button(button_frame, text="🗑 Clear Text", command=self.clear_text,
                                bg="#FF9800", fg="white", font=("Arial", 9, "bold"), width=15)
        clear_button.grid(row=1, column=1, padx=5, pady=5)
        
        # === RECORDING ===
        recording_frame = tk.LabelFrame(left_frame, text="🎙️ Audio Recording & Comparison", 
                                        font=("Arial", 11, "bold"), padx=10, pady=10, bg="#f0f0f0")
        recording_frame.pack(fill=tk.X, pady=10)
        
        rec_buttons_frame = tk.Frame(recording_frame, bg="#f0f0f0")
        rec_buttons_frame.pack(pady=5)
        
        self.record_button = tk.Button(rec_buttons_frame, text="⏺ Record (5s)", command=self.start_recording,
                                       bg="#e91e63", fg="white", font=("Arial", 10, "bold"), width=14)
        self.record_button.grid(row=0, column=0, padx=5, pady=3)
        
        self.play_raw_button = tk.Button(rec_buttons_frame, text="🔊 Play Original", command=self.play_raw,
                                         bg="#9C27B0", fg="white", font=("Arial", 10, "bold"), width=14, state=tk.DISABLED)
        self.play_raw_button.grid(row=0, column=1, padx=5, pady=3)
        
        self.play_processed_button = tk.Button(rec_buttons_frame, text="🔊 Play Filtered", command=self.play_processed,
                                               bg="#673AB7", fg="white", font=("Arial", 10, "bold"), width=14, state=tk.DISABLED)
        self.play_processed_button.grid(row=1, column=0, padx=5, pady=3)
        
        self.compare_button = tk.Button(rec_buttons_frame, text="📊 Compare Spectra", command=self.show_comparison,
                                        bg="#3F51B5", fg="white", font=("Arial", 10, "bold"), width=14, state=tk.DISABLED)
        self.compare_button.grid(row=1, column=1, padx=5, pady=3)
        
        self.save_audio_button = tk.Button(rec_buttons_frame, text="💾 Save WAV", command=self.save_audio,
                                           bg="#009688", fg="white", font=("Arial", 10, "bold"), width=14, state=tk.DISABLED)
        self.save_audio_button.grid(row=2, column=0, columnspan=2, padx=5, pady=3)
        
        self.recording_status = tk.Label(recording_frame, text="Status: Ready to record", 
                                         font=("Arial", 9, "italic"), bg="#f0f0f0", fg="#555")
        self.recording_status.pack(pady=5)
        
        # === DSP CONTROLS ===
        processing_frame = tk.LabelFrame(left_frame, text="🎛️ Digital Signal Processing (DSP)", 
                                        font=("Arial", 11, "bold"), padx=10, pady=10)
        processing_frame.pack(fill=tk.X, pady=10)
        
        # Filtrare
        filter_frame = tk.Frame(processing_frame)
        filter_frame.pack(fill=tk.X, pady=5)
        
        tk.Label(filter_frame, text="Audio Filter:").pack(side=tk.LEFT, padx=5)
        self.filter_combobox = ttk.Combobox(filter_frame, 
                                           values=["None", "Low-pass (Muffled)", "High-pass (Tinny)", 
                                                  "Band-pass (Telephone)", "Robot Voice (Ring Mod)", "Echo / Delay"],
                                           state="readonly", width=28)
        self.filter_combobox.set("None")
        self.filter_combobox.bind("<<ComboboxSelected>>", self.change_filter)
        self.filter_combobox.pack(side=tk.LEFT, padx=5)
        
        # Advanced noise reduction
        self.noise_var = tk.BooleanVar()
        noise_check = tk.Checkbutton(processing_frame, text="✨ Advanced Noise Reduction (Spectral Subtraction)", 
                                     variable=self.noise_var, command=self.toggle_noise_reduction,
                                     font=("Arial", 9, "bold"))
        noise_check.pack(anchor=tk.W, pady=5)
        
        # Learn noise profile
        noise_learn_frame = tk.Frame(processing_frame)
        noise_learn_frame.pack(fill=tk.X, pady=5)
        
        self.learn_noise_button = tk.Button(noise_learn_frame, text="🎧 Learn Noise (3s)", 
                                            command=self.learn_noise_profile,
                                            bg="#FF5722", fg="white", font=("Arial", 9, "bold"), width=20)
        self.learn_noise_button.pack(side=tk.LEFT, padx=5)
        
        self.noise_profile_status = tk.Label(noise_learn_frame, text="No profile", 
                                             font=("Arial", 8), fg="red")
        self.noise_profile_status.pack(side=tk.LEFT, padx=5)
        
        # Noise Gate
        self.noise_gate_var = tk.BooleanVar(value=True)
        noise_gate_check = tk.Checkbutton(processing_frame, text="🚪 Noise Gate (silence suppression)", 
                                         variable=self.noise_gate_var, command=self.toggle_noise_gate)
        noise_gate_check.pack(anchor=tk.W, pady=5)
        
        gate_threshold_frame = tk.Frame(processing_frame)
        gate_threshold_frame.pack(fill=tk.X, pady=5)
        tk.Label(gate_threshold_frame, text="Gate Threshold:").pack(side=tk.LEFT, padx=5)
        self.gate_threshold_scale = tk.Scale(gate_threshold_frame, from_=-70, to=-20, 
                                             orient=tk.HORIZONTAL, command=self.update_gate_threshold)
        self.gate_threshold_scale.set(-50)
        self.gate_threshold_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self.gate_threshold_label = tk.Label(gate_threshold_frame, text="-50 dB")
        self.gate_threshold_label.pack(side=tk.LEFT, padx=5)
        
        # Statistici
        stats_frame = tk.LabelFrame(processing_frame, text="Real-time Statistics", font=("Arial", 10))
        stats_frame.pack(fill=tk.X, pady=5)
        
        self.pitch_label = tk.Label(stats_frame, text="Pitch: - Hz", font=("Arial", 9))
        self.pitch_label.pack(anchor=tk.W, padx=5, pady=2)
        
        self.energy_label = tk.Label(stats_frame, text="Energy: - dB", font=("Arial", 9))
        self.energy_label.pack(anchor=tk.W, padx=5, pady=2)
        
        self.freq_label = tk.Label(stats_frame, text="Dominant Frequency: - Hz", font=("Arial", 9))
        self.freq_label.pack(anchor=tk.W, padx=5, pady=2)
        
        self.snr_label = tk.Label(stats_frame, text="SNR: - dB", font=("Arial", 9))
        self.snr_label.pack(anchor=tk.W, padx=5, pady=2)
        
        # Partea dreaptă - Vizualizări
        right_frame = tk.Frame(main_frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.fig = Figure(figsize=(9, 9), dpi=100)
        
        # Subplot 1: Time Domain
        self.ax1 = self.fig.add_subplot(221)
        self.ax1.set_title("Time Domain Signal", fontsize=9, fontweight='bold')
        self.ax1.set_xlabel("Samples", fontsize=8)
        self.ax1.set_ylabel("Amp", fontsize=8)
        self.ax1.set_ylim(-5000, 5000)  # Scală mai mică pentru vizibilitate mai bună
        self.ax1.grid(True, alpha=0.3)
        self.line1, = self.ax1.plot([], [], 'b-', linewidth=0.8)
        
        # Subplot 2: Frequency Spectrum
        self.ax2 = self.fig.add_subplot(222)
        self.ax2.set_title("Frequency Spectrum (FFT)", fontsize=9, fontweight='bold')
        self.ax2.set_xlabel("Freq (Hz)", fontsize=8)
        self.ax2.set_ylabel("dB", fontsize=8)
        self.ax2.grid(True, alpha=0.3)
        self.line2, = self.ax2.plot([], [], 'r-', linewidth=1)
        
        # Subplot 3: Energy & Pitch
        self.ax3 = self.fig.add_subplot(223)
        self.ax3.set_title("Energy & Pitch", fontsize=9, fontweight='bold')
        self.ax3.set_xlabel("Time", fontsize=8)
        self.ax3.set_ylabel("Val", fontsize=8)
        self.ax3.grid(True, alpha=0.3)
        self.line3_energy, = self.ax3.plot([], [], 'g-', label='Energy', linewidth=1.5)
        self.line3_pitch, = self.ax3.plot([], [], 'b-', label='Pitch', linewidth=1.5)
        self.ax3.legend(loc='upper right', fontsize=7)

        # Subplot 4: Spectrogram
        self.ax4 = self.fig.add_subplot(224)
        self.ax4.set_title("Spectrogram (Real-time)", fontsize=9, fontweight='bold')
        self.ax4.set_xlabel("Time (s)", fontsize=8)
        self.ax4.set_ylabel("Frequency (Hz)", fontsize=8)
        # Initialize with empty data
        self.spectrogram_buffer = np.array([])
        
        self.fig.tight_layout()
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=right_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
    def populate_devices(self):
        """Populează lista de dispozitive de intrare."""
        self.pyaudio_instance = pyaudio.PyAudio()
        devices = []
        default_index = -1
        
        try:
            info = self.pyaudio_instance.get_host_api_info_by_index(0)
            numdevices = info.get('deviceCount')
            
            for i in range(0, numdevices):
                if (self.pyaudio_instance.get_device_info_by_host_api_device_index(0, i).get('maxInputChannels')) > 0:
                    name = self.pyaudio_instance.get_device_info_by_host_api_device_index(0, i).get('name')
                    devices.append(f"{i}: {name}")
                    if self.pyaudio_instance.get_default_input_device_info().get('index') == i:
                        default_index = len(devices) - 1
            
            self.device_combobox['values'] = devices
            if devices:
                if default_index >= 0:
                    self.device_combobox.current(default_index)
                    self.change_device(None)
                else:
                    self.device_combobox.current(0)
                    self.change_device(None)
                    
        except Exception as e:
            print(f"Error listing devices: {e}")

    def save_audio(self):
        if len(self.recorded_raw) == 0:
            return
        
        folder = filedialog.askdirectory(title="Select folder to save audio files")
        if not folder:
            return
        
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filter_safe = self.recording_settings['filter_name'].replace(" ", "_").replace("(", "").replace(")", "")
        
        raw_path = os.path.join(folder, f"recording_{timestamp}_ORIGINAL.wav")
        raw_full = np.concatenate(self.recorded_raw)
        self._save_wav(raw_path, raw_full)
        
        proc_path = os.path.join(folder, f"recording_{timestamp}_{filter_safe}.wav")
        proc_full = np.concatenate(self.recorded_processed)
        self._save_wav(proc_path, proc_full)
        
        messagebox.showinfo("Success", f"Saved 2 files:\n\n1. {os.path.basename(raw_path)}\n2. {os.path.basename(proc_path)}\n\nLocation: {folder}")
        self.recording_status.config(text=f"✅ Saved to {folder}", fg="green")
    
    def _save_wav(self, filepath, audio_data):
        with wave.open(filepath, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(RATE)
            wf.writeframes(audio_data.astype(np.int16).tobytes())

    def change_filter(self, event):
        selected = self.filter_combobox.get()
        filter_map = {
            "None": "none",
            "Low-pass (Muffled)": "lowpass",
            "High-pass (Tinny)": "highpass",
            "Band-pass (Telephone)": "bandpass",
            "Robot Voice (Ring Mod)": "robot",
            "Echo / Delay": "echo"
        }
        self.selected_filter = filter_map.get(selected, "none")
    
    def toggle_noise_reduction(self):
        self.noise_reduction_enabled = self.noise_var.get()
        if self.noise_reduction_enabled and self.noise_profile is None:
            messagebox.showwarning("No Noise Profile", 
                                  "Please click 'Learn Noise' first to capture the background noise profile!\n\n" +
                                  "1. Make sure only background noise is present\n" +
                                  "2. Click 'Learn Noise (3s)'\n" +
                                  "3. Wait 3 seconds\n" +
                                  "4. Enable 'Advanced Noise Reduction'")
            self.noise_var.set(False)
            self.noise_reduction_enabled = False
    
    def toggle_noise_gate(self):
        self.noise_gate_enabled = self.noise_gate_var.get()
    
    def update_gate_threshold(self, value):
        self.noise_gate_threshold = float(value)
        self.gate_threshold_label.config(text=f"{int(float(value))} dB")

    def start_visualization_update(self):
        self.update_visualizations()
    
    def update_visualizations(self):
        try:
            # Time Domain
            if len(self.time_data) > 0:
                self.line1.set_data(range(len(self.time_data)), self.time_data)
                self.ax1.set_xlim(0, len(self.time_data))
            
            # Frequency Spectrum
            if hasattr(self, 'spectrum_data') and len(self.spectrum_data) == 2:
                freqs, mags = self.spectrum_data
                if len(freqs) > 0 and len(mags) > 0:
                    valid_mask = np.isfinite(mags)
                    if np.any(valid_mask):
                        self.line2.set_data(freqs[valid_mask], mags[valid_mask])
                        self.ax2.set_xlim(0, 4000)
                        valid_mags = mags[valid_mask]
                        if len(valid_mags) > 0:
                            self.ax2.set_ylim(np.min(valid_mags)-10, np.max(valid_mags)+10)
            
            # Energy & Pitch
            if len(self.energy_history) > 0 and len(self.pitch_history) > 0:
                min_len = min(len(self.energy_history), len(self.pitch_history))
                energy_sync = list(self.energy_history)[-min_len:]
                pitch_sync = list(self.pitch_history)[-min_len:]
                time_axis = np.arange(min_len) * (CHUNK / RATE)
                
                energy_valid = [e if np.isfinite(e) else -60.0 for e in energy_sync]
                pitch_valid = [p/10 if np.isfinite(p) else 0.0 for p in pitch_sync]
                
                if len(time_axis) == len(energy_valid) == len(pitch_valid):
                    self.line3_energy.set_data(time_axis, energy_valid)
                    self.line3_pitch.set_data(time_axis, pitch_valid)
                    
                    self.ax3.set_xlim(0, max(10, time_axis[-1]))
                    
                    all_values = energy_valid + pitch_valid
                    valid_values = [v for v in all_values if np.isfinite(v)]
                    if len(valid_values) > 0:
                        y_min = min(valid_values)
                        y_max = max(valid_values)
                        if np.isfinite(y_min) and np.isfinite(y_max) and y_min != y_max:
                            self.ax3.set_ylim(y_min-10, y_max+10)
                        else:
                            self.ax3.set_ylim(-80, 50)
            
            # Spectrogram - update only if we have enough data
            if len(self.spectrogram_buffer) > RATE:  # At least 1 second
                self.ax4.clear()
                self.ax4.specgram(self.spectrogram_buffer, Fs=RATE, NFFT=256, 
                                 noverlap=128, cmap='inferno', vmin=-80, vmax=-10)
                self.ax4.set_title("Spectrogram (Real-time)", fontsize=9, fontweight='bold')
                self.ax4.set_xlabel("Time (s)", fontsize=8)
                self.ax4.set_ylabel("Frequency (Hz)", fontsize=8)
                self.ax4.set_ylim(0, 4000)  # Speech frequencies
            
            self.canvas.draw_idle()
            
        except Exception as e:
            print(f"Error in update_visualizations: {e}")
        
        self.root.after(100, self.update_visualizations)

    def change_device(self, event):
        """Schimbă dispozitivul de intrare selectat."""
        selection = self.device_combobox.get()
        if selection:
            try:
                self.input_device_index = int(selection.split(":")[0])
                # Restart audio if running
                if hasattr(self, 'audio_stream') and self.audio_stream.is_active():
                    self.audio_stream.stop_stream()
                    self.audio_stream.close()
                    self.setup_audio()
            except:
                pass

    def setup_audio(self):
        """Configurează stream-ul audio."""
        if self.input_device_index is None:
            return

        try:
            if hasattr(self, 'audio_stream'):
                self.audio_stream.close()
                
            self.audio_stream = self.pyaudio_instance.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=RATE,
                input=True,
                input_device_index=self.input_device_index,
                frames_per_buffer=CHUNK,
                stream_callback=self.audio_callback
            )
            self.audio_stream.start_stream()
        except Exception as e:
            messagebox.showerror("Audio Error", f"Could not open audio device: {e}")
    
    def audio_callback(self, in_data, frame_count, time_info, status):
        """Callback MINIMALIST - doar pune datele în coadă."""
        try:
            audio_data = np.frombuffer(in_data, dtype=np.int16)
            
            # Pune în coadă pentru DSP thread (non-blocking)
            if not self.raw_audio_queue.full():
                self.raw_audio_queue.put(audio_data.copy())
            
        except Exception as e:
            print(f"Error in audio_callback: {e}")
        
        return (in_data, pyaudio.paContinue)
    
    def dsp_processing_loop(self):
        """Thread separat pentru procesare DSP - NU BLOCHEAZĂ audio callback!"""
        while self.dsp_thread_running:
            try:
                # Așteaptă date din coadă (cu timeout)
                audio_data = self.raw_audio_queue.get(timeout=0.5)
                
                if len(audio_data) == 0:
                    continue
                
                # === PROCESARE DSP ===
                processed_data = self.process_audio(audio_data)
                
                # === RECORDING ===
                if self.is_recording:
                    self.recorded_raw.append(audio_data.copy())
                    self.recorded_processed.append(processed_data.copy())
                
                # === NOISE LEARNING ===
                if self.is_learning_noise:
                    self.noise_learning_buffer.append(audio_data.copy())
                
                # === ACTUALIZARE VIZUALIZĂRI ===
                self.time_data = processed_data.copy()
                self.calculate_spectrum(processed_data)
                self.calculate_audio_features(processed_data)
                
                # Update spectrogram buffer
                if len(self.spectrogram_buffer) == 0:
                    self.spectrogram_buffer = processed_data.copy()
                else:
                    self.spectrogram_buffer = np.concatenate([self.spectrogram_buffer, processed_data])
                    # Keep only last 5 seconds
                    max_samples = RATE * 5
                    if len(self.spectrogram_buffer) > max_samples:
                        self.spectrogram_buffer = self.spectrogram_buffer[-max_samples:]
                
                # === TRIMITE LA GOOGLE API ===
                if self.is_listening:
                    processed_bytes = processed_data.astype(np.int16).tobytes()
                    self.audio_queue.put(processed_bytes)
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Error in DSP loop: {e}")
    
    def process_audio(self, audio_data):
        """Procesare audio ÎMBUNĂTĂȚITĂ."""
        try:
            processed = audio_data.astype(np.float64)
            
            # 1. NOISE GATE (elimină sunetele sub pragul de zgomot)
            if self.noise_gate_enabled:
                processed = self.apply_noise_gate(processed)
            
            # 2. SPECTRAL NOISE REDUCTION (dacă avem profil)
            if self.noise_reduction_enabled and self.noise_profile is not None:
                processed = self.apply_spectral_subtraction(processed)
            
            # 3. FILTRARE & EFECTE
            if self.selected_filter == "lowpass":
                # Lowpass la 600Hz - sunet înfundat (Muffled)
                processed = self.apply_lowpass_filter(processed, 600)
            elif self.selected_filter == "highpass":
                # Highpass la 1500Hz - sunet subțire (Tinny/Radio)
                processed = self.apply_highpass_filter(processed, 1500)
            elif self.selected_filter == "bandpass":
                # Telephone: 300Hz - 3400Hz
                processed = self.apply_bandpass_filter(processed, 300, 3400)
            elif self.selected_filter == "robot":
                # Ring Modulation
                processed = self.apply_ring_modulation(processed)
            elif self.selected_filter == "echo":
                # Simple Delay
                processed = self.apply_echo(processed)
            
            # 4. NORMALIZARE (previne clipping)
            max_val = np.max(np.abs(processed))
            if max_val > 32000:
                processed = processed * (32000 / max_val)
            
            # Verificare validitate
            if not np.isfinite(processed).all():
                return audio_data.astype(np.int16)
            
            processed = np.clip(processed, -32768, 32767)
            
            return processed.astype(np.int16)
        except Exception as e:
            print(f"Error in process_audio: {e}")
            return audio_data.astype(np.int16)
    
    def apply_noise_gate(self, data):
        """Noise Gate - elimină sunetele sub un prag de energie."""
        try:
            # Calculare energie în dB
            rms = np.sqrt(np.mean(data**2))
            if rms > 0:
                energy_db = 20 * np.log10(rms)
            else:
                energy_db = -100
            
            # Dacă energia e sub prag, reduce semnalul dramatic
            if energy_db < self.noise_gate_threshold:
                return data * 0.01  # Reduce la 1%
            else:
                return data
        except:
            return data
    
    def apply_spectral_subtraction(self, data):
        """Spectral Subtraction REAL - în domeniul frecvenței."""
        try:
            # FFT
            spectrum = fft(data)
            magnitude = np.abs(spectrum)
            phase = np.angle(spectrum)
            
            # Subtracție cu noise profile
            # Over-subtraction factor pentru zgomot persistent (CRESCUT la 4.0 pentru efect mai puternic)
            alpha = 4.0
            clean_magnitude = magnitude - alpha * self.noise_profile[:len(magnitude)]
            
            # Spectral floor (SCĂZUT la 0.02 pentru mai multă liniște)
            beta = 0.02
            clean_magnitude = np.maximum(clean_magnitude, beta * self.noise_profile[:len(magnitude)])
            
            # Reconstruire semnal
            clean_spectrum = clean_magnitude * np.exp(1j * phase)
            clean_signal = np.real(ifft(clean_spectrum))
            
            return clean_signal.astype(np.float64)
        except Exception as e:
            print(f"Error in spectral_subtraction: {e}")
            return data
    
    def learn_noise_profile(self):
        """Învață profilul spectral al zgomotului de fond."""
        if self.is_learning_noise:
            return
        
        self.is_learning_noise = True
        self.noise_learning_buffer = []
        self.learn_noise_button.config(state=tk.DISABLED, text="🎧 Learning...")
        self.noise_profile_status.config(text="Learning...", fg="orange")
        
        # Oprește după 3 secunde
        self.root.after(3000, self.finish_noise_learning)
    
    def finish_noise_learning(self):
        """Finalizează învățarea profilului de zgomot."""
        self.is_learning_noise = False
        self.learn_noise_button.config(state=tk.NORMAL, text="🎧 Learn Noise (3s)")
        
        if len(self.noise_learning_buffer) > 0:
            # Concatenare toate chunk-urile
            noise_samples = np.concatenate(self.noise_learning_buffer)
            
            # Calculare spectru mediu al zgomotului
            spectrum = fft(noise_samples)
            self.noise_profile = np.abs(spectrum)
            
            self.noise_profile_status.config(text="✓ Profile learned", fg="green")
            messagebox.showinfo("Success", "Noise profile learned!\n\nNow enable 'Advanced Noise Reduction' to apply it.")
        else:
            self.noise_profile_status.config(text="Failed", fg="red")
    
    def apply_lowpass_filter(self, data, cutoff):
        try:
            nyquist = RATE / 2
            normal_cutoff = cutoff / nyquist
            # Ordin 10 pentru tăiere abruptă (foarte observabil)
            b, a = signal.butter(10, normal_cutoff, btype='low', analog=False)
            filtered = signal.filtfilt(b, a, data)
            return filtered if np.isfinite(filtered).all() else data
        except:
            return data
    
    def apply_highpass_filter(self, data, cutoff):
        try:
            nyquist = RATE / 2
            normal_cutoff = cutoff / nyquist
            # Ordin 10
            b, a = signal.butter(10, normal_cutoff, btype='high', analog=False)
            filtered = signal.filtfilt(b, a, data)
            return filtered if np.isfinite(filtered).all() else data
        except:
            return data
    
    def apply_bandpass_filter(self, data, low, high):
        try:
            nyquist = RATE / 2
            low_normal = low / nyquist
            high_normal = high / nyquist
            b, a = signal.butter(6, [low_normal, high_normal], btype='band', analog=False)
            filtered = signal.filtfilt(b, a, data)
            return filtered if np.isfinite(filtered).all() else data
        except:
            return data
    
    def apply_notch_filter(self, data, freq):
        try:
            nyquist = RATE / 2
            Q = 30.0
            w0 = freq / nyquist
            b, a = signal.iirnotch(w0, Q)
            filtered = signal.filtfilt(b, a, data)
            return filtered if np.isfinite(filtered).all() else data
        except:
            return data

    def apply_ring_modulation(self, data):
        """Efect Robot - Multiplicare cu o undă purtătoare (Ring Modulation)."""
        try:
            # Generăm o undă purtătoare de 400Hz (frecvență fixă)
            t = np.arange(len(data)) / RATE
            carrier = np.sin(2 * np.pi * 400 * t)
            # Modulăm semnalul
            modulated = data * carrier
            return modulated
        except:
            return data

    def apply_echo(self, data):
        """Efect Echo simplu."""
        try:
            # Delay de 0.2 secunde
            delay_samples = int(0.2 * RATE)
            decay = 0.5
            
            # Avem nevoie de un buffer persistent pentru un echo real, 
            # dar pentru simplitate pe chunk-uri, facem un echo "local" sau
            # folosim un buffer static în clasă (mai complex).
            # Aici facem un echo simplu prin convoluție cu un kernel [1, 0...0, 0.5]
            
            # Varianta simplificată: adăugăm semnalul decalat
            # (Nota: asta funcționează bine doar dacă chunk-ul e mare, altfel se taie)
            # Pentru un efect mai bun, ar trebui un buffer circular.
            # Vom simula un sunet "cavernous" prin reverb scurt
            
            kernel = np.zeros(2000)
            kernel[0] = 1.0
            kernel[500] = 0.6
            kernel[1000] = 0.4
            kernel[1500] = 0.2
            
            filtered = signal.convolve(data, kernel, mode='same')
            return filtered
        except:
            return data
    
    def calculate_spectrum(self, audio_data):
        try:
            windowed = audio_data * np.hamming(len(audio_data))
            spectrum = fft(windowed)
            freqs = fftfreq(len(spectrum), 1/RATE)
            positive_freqs = freqs[:len(freqs)//2]
            magnitude = np.abs(spectrum[:len(spectrum)//2])
            magnitude_db = 20 * np.log10(np.maximum(magnitude, 1e-10))
            
            if np.isfinite(magnitude_db).all():
                self.spectrum_data = (positive_freqs, magnitude_db)
        except Exception as e:
            print(f"Error in calculate_spectrum: {e}")
    
    def calculate_audio_features(self, audio_data):
        try:
            # Energie
            mean_square = np.mean(audio_data.astype(np.float64)**2)
            if mean_square > 0 and np.isfinite(mean_square):
                rms = np.sqrt(mean_square)
                energy_db = 20 * np.log10(max(rms, 1e-10))
                
                if np.isfinite(energy_db):
                    self.energy_history.append(float(energy_db))
                else:
                    self.energy_history.append(-60.0)
            else:
                self.energy_history.append(-60.0)
            
            # Pitch
            pitch = self.detect_pitch(audio_data)
            self.pitch_history.append(float(pitch) if pitch > 0 and np.isfinite(pitch) else 0.0)
            
            # Actualizare labels
            if len(self.energy_history) > 0:
                latest_energy = self.energy_history[-1]
                latest_pitch = self.pitch_history[-1]
                
                self.pitch_label.config(text=f"Pitch: {latest_pitch:.1f} Hz")
                self.energy_label.config(text=f"Energy: {latest_energy:.1f} dB")
            
            # Frecvență dominantă
            if hasattr(self, 'spectrum_data') and len(self.spectrum_data) == 2:
                freqs, mags = self.spectrum_data
                if len(mags) > 0 and np.isfinite(mags).any():
                    valid_indices = np.isfinite(mags)
                    if np.any(valid_indices):
                        dominant_idx = np.argmax(mags[valid_indices])
                        dominant_freq = freqs[valid_indices][dominant_idx]
                        if np.isfinite(dominant_freq):
                            self.freq_label.config(text=f"Dominant Frequency: {dominant_freq:.1f} Hz")

            # SNR estimation (dacă avem noise profile)
            if self.noise_profile is not None and len(self.noise_profile) > 0:
                signal_power = np.mean(audio_data**2)
                noise_power = np.mean(self.noise_profile**2)
                
                if noise_power > 0 and signal_power > 0 and np.isfinite(signal_power) and np.isfinite(noise_power):
                    snr = 10 * np.log10(signal_power / noise_power)
                    if np.isfinite(snr):
                        self.snr_label.config(text=f"SNR: {snr:.1f} dB")
                    else:
                        self.snr_label.config(text="SNR: - dB")
                else:
                    self.snr_label.config(text="SNR: - dB")
                    
        except Exception as e:
            print(f"Error in calculate_audio_features: {e}")
    
    def detect_pitch(self, audio_data):
        try:
            normalized = audio_data.astype(np.float64) - np.mean(audio_data)
            autocorr = np.correlate(normalized, normalized, mode='full')
            autocorr = autocorr[len(autocorr)//2:]
            
            min_lag = int(RATE / 500)
            max_lag = int(RATE / 50)
            
            if max_lag >= len(autocorr) or min_lag >= max_lag:
                return 0.0
            
            search_range = autocorr[min_lag:max_lag]
            if len(search_range) == 0:
                return 0.0
            
            peak = np.argmax(search_range) + min_lag
            
            if peak > 0:
                pitch = RATE / peak
                return pitch if np.isfinite(pitch) else 0.0
            return 0.0
        except:
            return 0.0
    
    # === RECORDING FUNCTIONS ===
    
    def start_recording(self):
        if self.is_recording:
            return
        
        self.recording_settings = {
            'filter': self.selected_filter,
            'noise_reduction': self.noise_reduction_enabled,
            'noise_gate': self.noise_gate_enabled,
            'filter_name': self.filter_combobox.get()
        }
        
        self.is_recording = True
        self.recorded_raw = []
        self.recorded_processed = []
        
        self.record_button.config(state=tk.DISABLED, text="⏺ Recording...")
        self.recording_status.config(text="🔴 Recording... (5 seconds)", fg="red")
        
        self.root.after(5000, self.stop_recording_auto)
        
    def stop_recording_auto(self):
        self.is_recording = False
        self.record_button.config(state=tk.NORMAL, text="⏺ Record (5s)")
        
        if len(self.recorded_raw) > 0:
            self.recording_status.config(text=f"✅ Recorded {len(self.recorded_raw)*0.1:.1f}s | Filter: {self.recording_settings['filter_name']}", fg="green")
            
            self.play_raw_button.config(state=tk.NORMAL)
            self.play_processed_button.config(state=tk.NORMAL)
            self.compare_button.config(state=tk.NORMAL)
            self.save_audio_button.config(state=tk.NORMAL)
        else:
            self.recording_status.config(text="❌ Recording failed", fg="red")
    
    def play_raw(self):
        if len(self.recorded_raw) == 0:
            return
        
        self.recording_status.config(text="🔊 Playing ORIGINAL audio...", fg="blue")
        threading.Thread(target=self._play_audio, args=(self.recorded_raw,), daemon=True).start()
    
    def play_processed(self):
        if len(self.recorded_processed) == 0:
            return
        
        filter_name = self.recording_settings['filter_name']
        self.recording_status.config(text=f"🔊 Playing FILTERED audio ({filter_name})...", fg="blue")
        threading.Thread(target=self._play_audio, args=(self.recorded_processed,), daemon=True).start()
    
    def _play_audio(self, audio_chunks):
        try:
            p = pyaudio.PyAudio()
            stream = p.open(format=pyaudio.paInt16,
                           channels=1,
                           rate=RATE,
                           output=True)
            
            for chunk in audio_chunks:
                stream.write(chunk.astype(np.int16).tobytes())
            
            stream.stop_stream()
            stream.close()
            p.terminate()
            
            self.recording_status.config(text=f"✅ Playback complete | Filter: {self.recording_settings['filter_name']}", fg="green")
        except Exception as e:
            self.recording_status.config(text=f"❌ Playback error: {e}", fg="red")
    
    def show_comparison(self):
        if len(self.recorded_raw) == 0 or len(self.recorded_processed) == 0:
            return
        
        raw_full = np.concatenate(self.recorded_raw)
        processed_full = np.concatenate(self.recorded_processed)
        
        comparison_window = tk.Toplevel(self.root)
        comparison_window.title(f"Spectral Comparison - Filter: {self.recording_settings['filter_name']}")
        comparison_window.geometry("1400x800")
        
        fig = Figure(figsize=(14, 8), dpi=100)
        
        # Time Domain
        ax1 = fig.add_subplot(221)
        ax1.set_title("ORIGINAL - Time Domain", fontweight='bold', fontsize=11)
        time_axis = np.arange(len(raw_full)) / RATE
        ax1.plot(time_axis, raw_full, 'b-', linewidth=0.5, alpha=0.7)
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Amplitude")
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(-5000, 5000)
        
        ax2 = fig.add_subplot(222)
        ax2.set_title(f"FILTERED ({self.recording_settings['filter_name']}) - Time Domain", fontweight='bold', fontsize=11)
        ax2.plot(time_axis, processed_full, 'r-', linewidth=0.5, alpha=0.7)
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Amplitude")
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(-5000, 5000)
        
        # Frequency Spectrum
        windowed_raw = raw_full * np.hamming(len(raw_full))
        spectrum_raw = fft(windowed_raw)
        freqs_raw = fftfreq(len(spectrum_raw), 1/RATE)
        positive_freqs_raw = freqs_raw[:len(freqs_raw)//2]
        magnitude_raw = np.abs(spectrum_raw[:len(spectrum_raw)//2])
        magnitude_db_raw = 20 * np.log10(np.maximum(magnitude_raw, 1e-10))
        
        windowed_proc = processed_full * np.hamming(len(processed_full))
        spectrum_proc = fft(windowed_proc)
        freqs_proc = fftfreq(len(spectrum_proc), 1/RATE)
        positive_freqs_proc = freqs_proc[:len(freqs_proc)//2]
        magnitude_proc = np.abs(spectrum_proc[:len(spectrum_proc)//2])
        magnitude_db_proc = 20 * np.log10(np.maximum(magnitude_proc, 1e-10))
        
        ax3 = fig.add_subplot(223)
        ax3.set_title("ORIGINAL - Frequency Spectrum (FFT)", fontweight='bold', fontsize=11)
        ax3.plot(positive_freqs_raw, magnitude_db_raw, 'b-', linewidth=1, label='Original Signal')
        ax3.set_xlabel("Frequency (Hz)")
        ax3.set_ylabel("Magnitude (dB)")
        ax3.grid(True, alpha=0.3)
        ax3.set_xlim(0, 4000)
        
        if 'bandpass' in self.recording_settings['filter']:
            ax3.axvspan(0, 300, alpha=0.2, color='red', label='Filtered out')
            ax3.axvspan(3400, 4000, alpha=0.2, color='red')
            ax3.axvspan(300, 3400, alpha=0.1, color='green', label='Pass band')
        elif 'lowpass' in self.recording_settings['filter']:
            ax3.axvspan(600, 4000, alpha=0.2, color='red', label='Filtered out')
            ax3.axvspan(0, 600, alpha=0.1, color='green', label='Pass band')
        elif 'highpass' in self.recording_settings['filter']:
            ax3.axvspan(0, 1500, alpha=0.2, color='red', label='Filtered out')
            ax3.axvspan(1500, 4000, alpha=0.1, color='green', label='Pass band')
        
        ax3.legend(fontsize=9, loc='upper right')
        
        ax4 = fig.add_subplot(224)
        ax4.set_title(f"FILTERED ({self.recording_settings['filter_name']}) - Frequency Spectrum", fontweight='bold', fontsize=11)
        ax4.plot(positive_freqs_proc, magnitude_db_proc, 'r-', linewidth=1, label='Filtered Signal')
        ax4.set_xlabel("Frequency (Hz)")
        ax4.set_ylabel("Magnitude (dB)")
        ax4.grid(True, alpha=0.3)
        ax4.set_xlim(0, 4000)
        
        if 'bandpass' in self.recording_settings['filter']:
            ax4.axvspan(0, 300, alpha=0.15, color='red')
            ax4.axvspan(3400, 4000, alpha=0.15, color='red')
            ax4.axvspan(300, 3400, alpha=0.1, color='green', label='Pass band')
        elif 'lowpass' in self.recording_settings['filter']:
            ax4.axvspan(0, 600, alpha=0.1, color='green', label='Pass band')
            ax4.axvspan(600, 4000, alpha=0.15, color='red')
        elif 'highpass' in self.recording_settings['filter']:
            ax4.axvspan(1500, 4000, alpha=0.1, color='green', label='Pass band')
            ax4.axvspan(0, 1500, alpha=0.15, color='red')
        
        ax4.legend(fontsize=9, loc='upper right')
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, master=comparison_window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        info_text = f"""
Recording Settings:
- Filter: {self.recording_settings['filter_name']}
- Advanced Noise Reduction: {'ON' if self.recording_settings['noise_reduction'] else 'OFF'}
- Noise Gate: {'ON' if self.recording_settings['noise_gate'] else 'OFF'}
- Duration: {len(raw_full)/RATE:.2f} seconds
- Samples: {len(raw_full):,}
        """
        info_label = tk.Label(comparison_window, text=info_text, justify=tk.LEFT, 
                             font=("Courier", 9), bg="#f0f0f0")
        info_label.pack(pady=10)
    
    def start_recognition(self):
        if self.is_listening:
            return
        self.is_listening = True
        self.start_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        threading.Thread(target=self.recognize_speech, daemon=True).start()
    
    def stop_recognition(self):
        self.is_listening = False
        self.audio_queue.put(None)
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
    
    def recognize_speech(self):
        try:
            client = speech.SpeechClient()
            
            config = speech.RecognitionConfig(
                encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
                sample_rate_hertz=RATE,
                language_code=self.selected_language,
                enable_automatic_punctuation=True
            )
            streaming_config = speech.StreamingRecognitionConfig(config=config)
            
            def audio_generator():
                while self.is_listening:
                    chunk = self.audio_queue.get()
                    if chunk is None:
                        break
                    yield speech.StreamingRecognizeRequest(audio_content=chunk)
            
            responses = client.streaming_recognize(streaming_config, audio_generator())
            for response in responses:
                if not self.is_listening:
                    break
                if response.results and response.results[0].alternatives:
                    text = response.results[0].alternatives[0].transcript.strip()
                    self.update_text_display(text)
        except Exception as e:
            self.update_text_display(f"Error: {e}")
    
    def update_text_display(self, text):
        self.text_display.insert(tk.END, text + "\n")
        self.text_display.see(tk.END)
    
    def clear_text(self):
        self.text_display.delete("1.0", tk.END)
    
    def save_text(self):
        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
            initialfile=f"transcription_{time.strftime('%Y%m%d_%H%M%S')}.txt"
        )
        if file_path:
            try:
                with open(file_path, "w", encoding="utf-8") as file:
                    file.write(self.text_display.get("1.0", tk.END))
                self.update_text_display(f"\n[Saved to: {file_path}]\n")
            except Exception as e:
                self.update_text_display(f"\n[Save error: {e}]\n")
    
    def change_language(self, event):
        self.selected_language = LANGUAGES[self.language_combobox.get()]
        self.clear_text()
    
    def cleanup(self):
        self.is_listening = False
        self.dsp_thread_running = False
        if hasattr(self, 'audio_stream'):
            self.audio_stream.stop_stream()
            self.audio_stream.close()
        if hasattr(self, 'pyaudio_instance'):
            self.pyaudio_instance.terminate()


if __name__ == "__main__":
    root = tk.Tk()
    app = SignalProcessingApp(root)
    
    def on_closing():
        app.cleanup()
        root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()
