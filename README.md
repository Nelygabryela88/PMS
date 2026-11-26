# VoxInsight - stație de analiză vocală

Trei întrebări despre ce se aude în microfon: **cine vorbește**, **ce simte**, **ce spune (tradus)**.
Baza DSP (filtre, noise gate, spectral subtraction, înregistrări, spectrograma) rămâne în tab-ul
„DSP & Înregistrări".

## Rulare

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe voxinsight.py
```

Fișierul de credențiale Google Cloud (`vast-nectar-*.json`) NU e în repo: pune-l în același folder cu `voxinsight.py`.
Fără el, recunoașterea trece pe varianta gratuită, iar traducerea pe motoarele gratuite.

`enhanced_voice_recognition.py` este versiunea veche (neatinsă, în afară de calea credențialelor).

## Împărțirea pe oameni

| Persoană | Fișiere | Ce livrează |
|---|---|---|
| 1 - Cine vorbește | `speaker_id.py` | Înrolare (3 fraze x 5 s), login pe voce, „cine vorbește?", amprentă MFCC + codebook k-means în `voiceprints/` |
| 2 - Ce simte | `emotion.py` | Pitch/energie/jitter pe fereastră de 3 s, calibrare personală, gauge de stres, etichetă emoțională, grafice live |
| 3 - Ce spune + integrare | `transcribe_translate.py`, `report.py`, `voxinsight.py`, `theme.py` | Transcriere streaming, traducere, raport PDF, interfața cu tab-uri și legarea modulelor |

`theme.py` conține tema dark (culori, butoane, stiluri ttk/matplotlib); culorile se iau din `theme as T`, nu se scriu hex în cod.

`vox_common.py` e comun (constante audio, estimare pitch, `Capture`, clasa `AudioTab`) - orice schimbare
se face de comun acord.

## Contractul dintre module

* Fiecare tab moștenește `AudioTab` și primește audio prin `on_audio(raw, processed)` (thread DSP,
  fără widgeturi Tk acolo, UI se actualizează cu `after`).
* `app.current_user` - setat de Speaker ID la login (`app.on_login(nume | None)`), citit de transcriere/raport.
* `speaker_tab.last_result` - ultima verificare/identificare, intră în raport.
* `emotion_tab.current_label()`, `.summary()`, `.timeline_png()` - folosite de transcriere (eticheta
  fiecărui segment) și de raport.

## Recunoaștere vocală

Google Speech-to-Text (streaming) cere facturare activată pe proiectul Google Cloud. Dacă primește eroare
de facturare/permisiuni, aplicația trece automat pe recunoaștere gratuită (SpeechRecognition, API web Google),
pe fraze delimitate prin pauze, fără text intermediar.

## Traducere

Ordinea motoarelor: Google Cloud Translation -> Google Translate web -> MyMemory.
Pentru Cloud Translation trebuie activat API-ul „Cloud Translation API" în proiectul din fișierul de
credențiale; până atunci aplicația folosește automat motoarele gratuite.

## Limite cunoscute

* Speaker ID e o demonstrație DSP, nu biometrie sigură (o înregistrare redată poate păcăli sistemul).
* Emoțiile/stresul sunt euristici din prozodie; calibrează per vorbitor.

