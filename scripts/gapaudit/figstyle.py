"""Publication figure style, after figures4papers (github.com/ChenLiu-1996/figures4papers,
commit daa2833f03878454cb9b6ad3f9ecb68acad36ade).

Taken from it: the colour palette, the rcParams for compact multi-panel figures (top and right
spines off, frameless legends), bars with black edges and hatching, and the final layout call.

Added here:
  * The font is Liberation Sans 2.1.5 (metric-compatible with Arial; SIL Open Font License 1.1),
    shipped in scripts/gapaudit/fonts/ with its licence, so a figure looks the same everywhere;
    mathtext uses the same face.
  * Figures are drawn at twice their printed size (a full-width figure is 15 in wide and prints at
    7.5 in, 190 mm), so 16 pt type prints at 8 pt and 2 pt axes at 1 pt.
  * One colour per outcome class, used in every figure (CLASS_COLOR, CLASS_HATCH).
  * PDF output embeds TrueType (Type 42) fonts.
"""
from __future__ import annotations

import pathlib
import re
from dataclasses import dataclass

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B",
    "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
    "neutral": "#CFCECE", "highlight": "#FFD700",
    "teal": "#42949E", "violet": "#9A4D8E",
}
GREYS = {"grey_1": "#767676", "grey_2": "#4D4D4D", "grey_3": "#272727"}
DEFAULT_COLORS = [PALETTE["blue_main"], PALETTE["green_3"], PALETTE["red_strong"], PALETTE["teal"],
                  PALETTE["violet"], PALETTE["neutral"]]

# Outcome classes of the candidate list one colour each, in every figure.
CLASS_ORDER = ["survives the audit", "undetermined", "not reproduced by an independent code",
               "not testable", "struck by the structural audit", "not anomalous in either code"]
CLASS_COLOR = {
    "survives the audit": PALETTE["blue_main"],
    "undetermined": PALETTE["teal"],
    "not reproduced by an independent code": PALETTE["red_2"],
    "not testable": PALETTE["neutral"],
    "struck by the structural audit": "#FFFFFF",
    "not anomalous in either code": PALETTE["green_3"],
}
CLASS_SHORT = {"survives the audit": "survives the audit", "undetermined": "undetermined",
               "not reproduced by an independent code": "not reproduced", "not testable": "not testable",
               "struck by the structural audit": "struck (structural audit)", "not anomalous in either code": "control"}
CLASS_HATCH = {"struck by the structural audit": "///", "not testable": ".."}

FONT_DIR = pathlib.Path(__file__).resolve().parent / "fonts"
FONT_FILES = ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationSans-Italic.ttf",
              "LiberationSans-BoldItalic.ttf")
FONT_NAME = "Liberation Sans"


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 16
    axes_linewidth: float = 2.0
    use_tex: bool = False
    font_family: tuple = (FONT_NAME, "Arial", "Helvetica", "DejaVu Sans", "sans-serif")


def register_fonts():
    """Add the shipped Liberation Sans files to matplotlib; return the family that will be used."""
    from matplotlib import font_manager
    found = []
    for f in FONT_FILES:
        p = FONT_DIR / f
        if p.is_file():
            font_manager.fontManager.addfont(str(p))
            found.append(f)
    names = {fe.name for fe in font_manager.fontManager.ttflist}
    return (FONT_NAME if FONT_NAME in names else "DejaVu Sans"), found


def apply_publication_style(style: FigureStyle | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = style or FigureStyle()
    family, _ = register_fonts()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [family] + [f for f in style.font_family if f != family],
        "font.size": style.font_size,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": style.axes_linewidth,
        "axes.labelsize": style.font_size + 2,
        "axes.titlesize": style.font_size + 2,
        "xtick.major.width": style.axes_linewidth,
        "ytick.major.width": style.axes_linewidth,
        "xtick.major.size": 6, "ytick.major.size": 6,
        "xtick.minor.width": style.axes_linewidth * 0.6, "ytick.minor.width": style.axes_linewidth * 0.6,
        "legend.frameon": False,
        "legend.fontsize": style.font_size - 1,
        "text.usetex": style.use_tex,
        "mathtext.fontset": "custom",
        "mathtext.rm": family, "mathtext.it": f"{family}:italic", "mathtext.bf": f"{family}:bold",
        "mathtext.sf": family, "mathtext.tt": family, "mathtext.cal": family, "mathtext.default": "regular",
        "svg.fonttype": "none",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "hatch.linewidth": 1.2,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "lines.linewidth": 2.5,
        "patch.linewidth": 1.5,
        "axes.unicode_minus": True,
    })
    return family


def panel_label(ax, text, x=-0.12, y=1.04, size=22):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=size, fontweight="bold", va="bottom", ha="left")


TEXTS = {}   # figure name -> every text string drawn (axis labels, tick labels, legends, annotations)


def figure_texts(fig):
    """Every non-empty text string of a figure, in drawing order (used to check figure wording)."""
    from matplotlib.text import Text
    return [t.get_text() for t in fig.findobj(Text) if t.get_text().strip()]


def finalize_figure(fig, out_base, formats=("pdf", "png"), dpi=600, pad=1.0, tight=True):
    """tight_layout, then save out_base.<fmt> for each format; returns the written paths.
    The figure's texts are kept in TEXTS[<file stem>] before it is closed."""
    import matplotlib.pyplot as plt
    out_base = pathlib.Path(out_base)
    TEXTS[out_base.name] = figure_texts(fig)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout(pad=pad)
    paths = []
    for f in formats:
        p = out_base.with_suffix("." + f)
        fig.savefig(p, dpi=dpi if f in ("png", "jpg", "jpeg", "tif", "tiff") else None, bbox_inches="tight",
                    pad_inches=0.08, metadata={"CreationDate": None} if f == "pdf" else None)
        paths.append(p)
    plt.close(fig)
    return paths


def annotate_bars(ax, bars, fmt="{:.2f}", fontsize=13, padding=3, color="black"):
    for b in bars:
        h = b.get_height()
        if h != h:
            continue
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, padding),
                    textcoords="offset points", ha="center", va="bottom", fontsize=fontsize, color=color)


_FORMULA = re.compile(r"([A-Z][a-z]?|\(|\))(\d*)")


def formula_tex(f: str) -> str:
    """'Mg2H2O3' -> 'Mg$_{2}$H$_{2}$O$_{3}$' for mathtext; text in brackets after the formula is kept."""
    f = str(f)
    head, sep, tail = f.partition(" ")
    out = "".join(e + (f"$_{{{n}}}$" if n else "") for e, n in _FORMULA.findall(head))
    if out.replace("$", "").replace("_", "").replace("{", "").replace("}", "") != head:
        return f
    return out + (sep + tail if sep else "")
