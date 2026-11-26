"""VoxInsight - temă vizuală (dark / neon).

  * `setup(root)`           - setează culorile implicite Tk/ttk + stilul matplotlib (apelat înainte de UI);
  * `restyle(widget)`       - după construirea UI-ului: colorează LabelFrame-urile ca "carduri" și
                              copiii lor (apelat și pentru ferestre Toplevel noi);
  * `Button`                - buton plat cu hover și aspect corect la `state=DISABLED`;
  * `MiniSpectrum`          - mini-spectru animat pentru antet;
  * `gradient_bar(...)`     - bandă cu gradient pentru antet.
"""
import tkinter as tk
from tkinter import ttk

import matplotlib

# --- paletă
BG = "#0E1224"
CARD = "#171B33"
CARD2 = "#20254A"
BORDER = "#2D3360"
TEXT = "#E6E9FF"
MUTED = "#8B93C0"
ACCENT = "#7C5CFF"
CYAN = "#22D3EE"
PINK = "#FF4D8D"
GREEN = "#34D399"
AMBER = "#FBBF24"
RED = "#FB5B6E"

# nume butoane vechi (culori Material) -> nuanțe din temă
BUTTON_COLORS = {
    "#4CAF50": "#16A34A", "#f44336": "#E11D48", "#2196F3": "#0EA5E9", "#FF9800": "#D97706",
    "#e91e63": "#DB2777", "#9C27B0": "#9333EA", "#673AB7": "#6D4AFF", "#3F51B5": "#4F46E5",
    "#009688": "#0D9488", "#FF5722": "#EA580C",
}
FONT = "Segoe UI"


def font(size=10, weight="normal"):
    return (FONT, size, weight)


def lighten(color, amount=0.15):
    c = color.lstrip("#")
    r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    r, g, b = (int(v + (255 - v) * amount) for v in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


def blend(c1, c2, t):
    a, b = c1.lstrip("#"), c2.lstrip("#")
    ca = [int(a[i:i + 2], 16) for i in (0, 2, 4)]
    cb = [int(b[i:i + 2], 16) for i in (0, 2, 4)]
    return "#" + "".join(f"{int(x + (y - x) * t):02x}" for x, y in zip(ca, cb))


def setup(root):
    """Culori implicite pentru widgeturile Tk clasice + stil ttk + matplotlib."""
    root.configure(bg=BG)
    opt = root.option_add
    opt("*Background", BG)
    opt("*Foreground", TEXT)
    opt("*Font", font(10))
    opt("*activeBackground", CARD2)
    opt("*activeForeground", TEXT)
    opt("*highlightThickness", 0)
    opt("*Text.background", "#12162A")
    opt("*Text.foreground", TEXT)
    opt("*Text.insertBackground", CYAN)
    opt("*Text.selectBackground", ACCENT)
    opt("*Text.relief", "flat")
    opt("*Text.borderWidth", 0)
    opt("*Entry.background", CARD2)
    opt("*Entry.foreground", TEXT)
    opt("*Entry.insertBackground", CYAN)
    opt("*Entry.relief", "flat")
    opt("*Listbox.background", CARD2)
    opt("*Listbox.foreground", TEXT)
    opt("*Listbox.selectBackground", ACCENT)
    opt("*Listbox.relief", "flat")
    opt("*Listbox.highlightThickness", 0)
    opt("*TCombobox*Listbox.background", CARD2)
    opt("*TCombobox*Listbox.foreground", TEXT)
    opt("*TCombobox*Listbox.selectBackground", ACCENT)
    opt("*TCombobox*Listbox.selectForeground", "white")

    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=BG, foreground=TEXT, font=font(10))

    style.configure("TNotebook", background=BG, borderwidth=0, bordercolor=BG, lightcolor=BG, darkcolor=BG,
                    tabmargins=(12, 8, 12, 0))
    style.configure("Horizontal.TScale", background=ACCENT, troughcolor=BORDER, bordercolor=BG,
                    lightcolor=ACCENT, darkcolor=ACCENT)
    style.map("Horizontal.TScale", background=[("active", CYAN)])
    style.configure("TNotebook.Tab", background=CARD, foreground=MUTED, padding=(20, 9), borderwidth=0,
                    bordercolor=BG, lightcolor=CARD, darkcolor=CARD,
                    font=font(10, "bold"))
    style.map("TNotebook.Tab",
              background=[("selected", ACCENT), ("active", CARD2)],
              foreground=[("selected", "white"), ("active", TEXT)])
    style.layout("TNotebook.Tab", [("Notebook.tab", {"sticky": "nswe", "children": [
        ("Notebook.padding", {"side": "top", "sticky": "nswe", "children": [
            ("Notebook.label", {"side": "top", "sticky": ""})]})]})])  # fără chenar de focus

    style.configure("TCombobox", fieldbackground=CARD2, background=CARD2, foreground=TEXT, arrowcolor=CYAN,
                    bordercolor=BORDER, lightcolor=CARD2, darkcolor=CARD2, selectbackground=CARD2,
                    selectforeground=TEXT, padding=4)
    style.map("TCombobox", fieldbackground=[("readonly", CARD2), ("disabled", CARD)],
              foreground=[("disabled", MUTED)], selectbackground=[("readonly", CARD2)],
              selectforeground=[("readonly", TEXT)])
    style.configure("Horizontal.TProgressbar", troughcolor=CARD2, background=CYAN, bordercolor=CARD2,
                    lightcolor=CYAN, darkcolor=CYAN, thickness=10)
    style.configure("Vertical.TScrollbar", background=CARD2, troughcolor=BG, bordercolor=BG, arrowcolor=MUTED,
                    lightcolor=CARD2, darkcolor=CARD2)
    style.map("Vertical.TScrollbar", background=[("active", ACCENT)])

    matplotlib.rcParams.update({
        "figure.facecolor": CARD, "axes.facecolor": "#12162A", "axes.edgecolor": BORDER,
        "axes.labelcolor": MUTED, "axes.titlecolor": TEXT, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": BORDER, "grid.alpha": 0.5,
        "legend.facecolor": CARD2, "legend.edgecolor": BORDER, "legend.labelcolor": TEXT,
        "axes.axisbelow": True, "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
    })


# parametri matplotlib pentru grafice destinate PDF-ului (fundal alb)
LIGHT_RC = {
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#444444",
    "axes.labelcolor": "#222222", "axes.titlecolor": "#222222", "text.color": "#222222",
    "xtick.color": "#222222", "ytick.color": "#222222", "grid.color": "#cccccc", "grid.alpha": 0.6,
    "legend.facecolor": "white", "legend.edgecolor": "#cccccc", "legend.labelcolor": "#222222",
}

_INPUT_CLASSES = (tk.Text, tk.Entry, tk.Listbox, tk.Canvas, tk.Button)


def restyle(widget, card=False):
    """Colorează recursiv LabelFrame-urile ca "carduri" (fundal CARD) cu copiii lor."""
    for child in widget.winfo_children():
        if getattr(child, "_keep_style", False):  # widget cu culori proprii (ex. chip-uri din antet)
            continue
        if isinstance(child, tk.LabelFrame):
            child.configure(bg=CARD, fg=CYAN, font=font(10, "bold"), relief="flat", bd=0, highlightthickness=1,
                            highlightbackground=BORDER, highlightcolor=BORDER, padx=12, pady=10)
            restyle(child, card=True)
            continue
        if isinstance(child, ttk.Widget) or isinstance(child, _INPUT_CLASSES):
            restyle(child, card)
            continue
        bg = CARD if card else BG
        try:
            if isinstance(child, tk.Scale):
                child.configure(bg=bg, fg=TEXT, troughcolor=CARD2 if card else CARD, activebackground=ACCENT,
                                highlightthickness=0, bd=0, sliderrelief="flat", width=14)
            elif isinstance(child, tk.Checkbutton):
                child.configure(bg=bg, fg=TEXT, selectcolor=CARD2, activebackground=bg, activeforeground=TEXT,
                                highlightthickness=0)
            elif isinstance(child, (tk.Frame, tk.Label, tk.PanedWindow)):
                child.configure(bg=bg)
        except tk.TclError:
            pass
        restyle(child, card)


class Button(tk.Button):
    """Buton plat cu hover. `bg` poate fi o culoare Material veche (mapată în paletă);
    fără `bg` -> stil „ghost”. Starea DISABLED se vede (fundal stins)."""

    def __init__(self, parent, text="", command=None, bg=None, **kw):
        self._accent = BUTTON_COLORS.get(bg, bg) if bg else None
        kw.pop("fg", None)
        kw.setdefault("font", font(9, "bold"))
        kw.setdefault("padx", 12)
        kw.setdefault("pady", 6)
        super().__init__(parent, text=text, command=command, relief="flat", bd=0, cursor="hand2",
                         **kw)
        self._hover = False
        self.bind("<Enter>", lambda e: self._set_hover(True))
        self.bind("<Leave>", lambda e: self._set_hover(False))
        self._paint()

    def _set_hover(self, value):
        self._hover = value
        self._paint()

    def _paint(self):
        disabled = str(super().cget("state")) == "disabled"
        base = self._accent or CARD2
        if disabled:
            bg, fg, cursor = CARD2 if self._accent else CARD, MUTED, "arrow"
        else:
            bg = lighten(base, 0.18) if self._hover else base
            fg, cursor = "white" if self._accent else TEXT, "hand2"
        super().configure(bg=bg, fg=fg, activebackground=lighten(base, 0.25), activeforeground="white",
                          disabledforeground=MUTED, cursor=cursor)

    def configure(self, cnf=None, **kw):
        result = super().configure(cnf, **kw)
        if "state" in kw or (cnf and "state" in cnf):
            self._paint()
        return result

    config = configure


class MiniSpectrum(tk.Canvas):
    """Bare de spectru animate (logo + indicator de nivel)."""

    def __init__(self, parent, bars=9, width=64, height=34, bg=BG):
        super().__init__(parent, width=width, height=height, bg=bg, highlightthickness=0)
        self.bars, self.w, self.h = bars, width, height
        self.items = []
        gap = 3
        bw = (width - gap * (bars - 1)) / bars
        for i in range(bars):
            x0 = i * (bw + gap)
            color = blend(ACCENT, CYAN, i / max(bars - 1, 1))
            self.items.append((self.create_rectangle(x0, height - 3, x0 + bw, height, fill=color, outline=""),
                               x0, x0 + bw))

    def update_levels(self, levels):
        for (item, x0, x1), v in zip(self.items, levels):
            top = self.h - max(3, min(self.h, 3 + v * (self.h - 3)))
            self.coords(item, x0, top, x1, self.h)


def gradient_bar(parent, height=3, c1=ACCENT, c2=CYAN):
    """Bandă orizontală cu gradient (se redesenează la redimensionare)."""
    canvas = tk.Canvas(parent, height=height, bg=BG, highlightthickness=0)

    def draw(event=None):
        canvas.delete("all")
        w = max(canvas.winfo_width(), 2)
        steps = 80
        for i in range(steps):
            canvas.create_rectangle(w * i / steps, 0, w * (i + 1) / steps + 1, height,
                                    fill=blend(c1, c2, i / (steps - 1)), outline="")
    canvas.bind("<Configure>", draw)
    return canvas
