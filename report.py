"""VoxInsight - generare raport PDF (reportlab).

build_report(...) e o funcție pură: primește datele sesiunii și scrie PDF-ul.
Fontul DejaVu Sans (livrat cu matplotlib) acoperă diacriticele românești și alfabetul grecesc.
"""
import io
import os
import time
from xml.sax.saxutils import escape

import matplotlib
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

_FONT = "DejaVuSans"
_FONT_BOLD = "DejaVuSans-Bold"


def _register_fonts():
    if _FONT in pdfmetrics.getRegisteredFontNames():
        return
    font_dir = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    pdfmetrics.registerFont(TTFont(_FONT, os.path.join(font_dir, "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont(_FONT_BOLD, os.path.join(font_dir, "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily(_FONT, normal=_FONT, bold=_FONT_BOLD, italic=_FONT, boldItalic=_FONT_BOLD)


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=base["Title"], fontName=_FONT_BOLD, fontSize=22, textColor="#1A237E"),
        "h": ParagraphStyle("h", parent=base["Heading2"], fontName=_FONT_BOLD, fontSize=13, textColor="#283593",
                            spaceBefore=14, spaceAfter=6),
        "p": ParagraphStyle("p", parent=base["BodyText"], fontName=_FONT, fontSize=9.5, leading=13),
        "cell": ParagraphStyle("c", parent=base["BodyText"], fontName=_FONT, fontSize=8, leading=10),
        "cellh": ParagraphStyle("ch", parent=base["BodyText"], fontName=_FONT_BOLD, fontSize=8, leading=10,
                                textColor=colors.white),
        "small": ParagraphStyle("s", parent=base["BodyText"], fontName=_FONT, fontSize=7.5, textColor="#666666"),
    }


def _fmt_duration(seconds):
    seconds = int(seconds)
    return f"{seconds // 60} min {seconds % 60} s"


def _kv_table(rows, st):
    data = [[Paragraph(f"<b>{escape(k)}</b>", st["cell"]), Paragraph(escape(str(v)), st["cell"])] for k, v in rows]
    t = Table(data, colWidths=[5 * cm, 11.5 * cm])
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BDBDBD")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E8EAF6")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return t


def _page_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont(_FONT, 7.5)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(2 * cm, 1.2 * cm, "VoxInsight - raport generat automat")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Pagina {doc.page}")
    canvas.restoreState()


def build_report(path, segments, session, emotion_summary=None, timeline_png=None, speaker_result=None):
    """
    segments       : listă de dict-uri {time, speaker, emotion, original, translation}
    session        : dict {user, started, duration_s, src_lang, tgt_lang, dsp}
    emotion_summary: rezultat EmotionTab.summary() sau None
    timeline_png   : bytes PNG sau None
    speaker_result : SpeakerTab.last_result sau None
    """
    _register_fonts()
    st = _styles()
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm,
                            bottomMargin=2 * cm, title="VoxInsight - Raport", author="VoxInsight")
    story = [Paragraph("VoxInsight", st["title"]),
             Paragraph("Raport de analiză vocală: vorbitor, emoții și transcriere tradusă", st["p"]),
             Paragraph(f"Generat la {time.strftime('%d.%m.%Y %H:%M:%S')}", st["small"])]

    # 1. Sesiune și vorbitor
    story.append(Paragraph("1. Sesiune și identitatea vorbitorului", st["h"]))
    rows = [
        ("Utilizator autentificat", session.get("user") or "Neautentificat"),
        ("Început sesiune", session.get("started", "-")),
        ("Durată sesiune", _fmt_duration(session.get("duration_s", 0))),
        ("Limba vorbită", session.get("src_lang", "-")),
        ("Limba traducerii", session.get("tgt_lang", "-")),
        ("Setări DSP", session.get("dsp", "-")),
        ("Segmente transcrise", len(segments)),
    ]
    if speaker_result:
        when = time.strftime("%H:%M:%S", time.localtime(speaker_result["time"]))
        if speaker_result["mode"] == "verify":
            verdict = "ACCEPTAT" if speaker_result["accepted"] else "RESPINS"
            rows.append(("Ultima verificare vocală",
                         f"{when} - {speaker_result['claimed']}: {verdict} (raport {speaker_result['ratio']:.2f})"))
        else:
            rows.append(("Ultima identificare vocală",
                         f"{when} - {speaker_result['best']} (raport {speaker_result['ratio']:.2f})"))
    story.append(_kv_table(rows, st))

    # 2. Emoții și stres
    story.append(Paragraph("2. Emoții și nivel de stres", st["h"]))
    if emotion_summary:
        es = emotion_summary
        story.append(_kv_table([
            ("Stres mediu / maxim", f"{es['stress_mean']:.0f} / {es['stress_max']:.0f} (0-100), "
                                    f"maxim la {es['stress_peak_t']:.0f} s"),
            ("Pitch mediu", f"{es['pitch_mean']:.0f} Hz"),
            ("Energie medie", f"{es['energy_mean']:.1f} dBFS"),
            ("Distribuția emoțiilor", ", ".join(f"{k} {v:.0f}%" for k, v in es["emotions"].items())),
            ("Calibrare personală", "Da" if es["calibrated"] else "Nu (valori implicite)"),
        ], st))
        if timeline_png:
            story.append(Spacer(1, 8))
            img = Image(io.BytesIO(timeline_png), width=16.5 * cm, height=16.5 * cm * 3.2 / 7.0)
            story.append(img)
        story.append(Paragraph("Estimările provin din pitch și energie (euristică prozodică) și nu reprezintă "
                               "un diagnostic.", st["small"]))
    else:
        story.append(Paragraph("Nu au fost înregistrate date de emoție în această sesiune.", st["p"]))

    # 3. Transcriere
    story.append(Paragraph("3. Transcriere și traducere", st["h"]))
    if segments:
        header = [Paragraph(h, st["cellh"]) for h in ("Ora", "Vorbitor", "Emoție", "Original", "Traducere")]
        data = [header]
        for s in segments:
            data.append([Paragraph(escape(s.get("time", "")), st["cell"]),
                         Paragraph(escape(s.get("speaker", "")), st["cell"]),
                         Paragraph(escape(s.get("emotion") or "-"), st["cell"]),
                         Paragraph(escape(s.get("original", "")), st["cell"]),
                         Paragraph(escape(s.get("translation") or "-"), st["cell"])])
        t = Table(data, colWidths=[1.9 * cm, 2.1 * cm, 2.1 * cm, 5.45 * cm, 5.45 * cm], repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3949AB")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BDBDBD")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F5FA")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(t)
    else:
        story.append(Paragraph("Nu există text transcris în această sesiune.", st["p"]))

    doc.build(story, onFirstPage=_page_footer, onLaterPages=_page_footer)
    return path
