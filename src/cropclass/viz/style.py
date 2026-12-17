"""Visual identity shared by every figure.

Dark theme. The crop palette was validated with the dataviz six-checks
validator (OKLab CVD separation, normal-vision floor, lightness band, chroma,
contrast) on the dark surface under the *all-pairs* rule required for maps:

    Mustard #d28e05 · Wheat #2bb38a · Gram #338ced · Garlic #d6455d
    -> all six checks PASS (worst CVD pair ΔE 8.3, normal-vision ΔE >= 15)

Any further class (Fallow, minor crops) is drawn in neutral greys as context,
never as a ninth generated hue.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

# ------------------------------------------------------------------- surfaces
SURFACE = "#0e1117"
SURFACE_2 = "#161b22"  # panels / cards
GRID = "#262c36"
AXIS = "#3a414d"
TEXT = "#e6e8eb"
TEXT_2 = "#9aa3ad"
TEXT_3 = "#6b7480"
ACCENT = "#338ced"

# ----------------------------------------------------------------- categories
CROP_COLORS: dict[str, str] = {
    "Mustard": "#d28e05",
    "Wheat": "#2bb38a",
    "Gram": "#338ced",
    "Garlic": "#d6455d",
}
CONTEXT_COLORS: dict[str, str] = {
    "Fallow": "#59616c",
    "Other crops": "#8b939d",
}
CROP_ORDER = ["Mustard", "Wheat", "Gram", "Garlic", "Fallow", "Other crops"]


def crop_color(name: str) -> str:
    return CROP_COLORS.get(name) or CONTEXT_COLORS.get(name) or CONTEXT_COLORS["Other crops"]


def map_class(name: str) -> str:
    """Collapse classes for maps: 4 main crops + Fallow + Other crops."""
    if name in CROP_COLORS or name == "Fallow":
        return name
    return "Other crops"


# Feature families (adjacent bars only) - validated adjacent-pairs, dark.
FAMILY_COLORS = {
    "Spectral index": "#338ced",
    "S2 band": "#e76624",
    "Sentinel-1 radar": "#9887ef",
    "Phenology metric": "#00a888",
}

# ---------------------------------------------------------------- sequentials
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", [SURFACE_2, "#0f4a96", "#257de0", "#84b9f3", "#e3efff"])
SEQ_GREEN = LinearSegmentedColormap.from_list(
    "seq_green", ["#2a2118", "#5b4a2a", "#7d7a2e", "#4f9a3a", "#22b45a", "#8ff0a8"]
)  # NDVI: bare soil (brown) -> dense green canopy
SEQ_CONF = LinearSegmentedColormap.from_list("seq_conf", ["#3b1f2b", "#7a3550", "#c0566e", "#f2a37a", "#fde9b8"])

# --------------------------------------------------------------------- fonts
FONT_DIR = Path("C:/Windows/Fonts")
FONT_REGULAR = FONT_DIR / "segoeui.ttf"
FONT_BOLD = FONT_DIR / "segoeuib.ttf"
FONT_NUM = FONT_DIR / "bahnschrift.ttf"


def font_path(kind: str = "regular") -> str | None:
    p = {"regular": FONT_REGULAR, "bold": FONT_BOLD, "num": FONT_NUM}[kind]
    return str(p) if p.exists() else None


def apply_theme() -> None:
    family = "DejaVu Sans"
    if FONT_REGULAR.exists():
        for f in (FONT_REGULAR, FONT_BOLD):
            font_manager.fontManager.addfont(str(f))
        family = "Segoe UI"
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": family,
            "font.size": 11,
            "text.color": TEXT,
            "axes.labelcolor": TEXT_2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "xtick.labelcolor": TEXT_2,
            "ytick.labelcolor": TEXT_2,
            "legend.frameon": False,
            "legend.labelcolor": TEXT,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
        }
    )


def header(fig: plt.Figure, title: str, subtitle: str | None = None, y: float | None = None) -> None:
    """Title + subtitle with spacing fixed in inches (independent of figure height)."""
    h = fig.get_figheight()
    y = 1 - 0.22 / h if y is None else y
    fig.text(0.035, y, title, fontsize=20, fontweight="bold", color=TEXT, va="top")
    if subtitle:
        fig.text(0.035, y - 0.45 / h, subtitle, fontsize=12, color=TEXT_2, va="top")


def footer(fig: plt.Figure, text: str) -> None:
    fig.text(0.035, 0.018, text, fontsize=8.5, color=TEXT_3, va="bottom")


def save(fig: plt.Figure, path: Path, dpi: int = 220) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


SOURCES = (
    "Ground truth: AgriFieldNet India (IDinsight & Radiant Earth, CC-BY-4.0) · Imagery: Copernicus Sentinel-1/2 (ESA) via "
    "Google Earth Engine; basemap: Esri World Imagery · Boundaries: Delineate Anything v2"
)
