"""
fig1_candidates.py
==================
論文（SICE 論文集）の Fig. 1（アイキャッチ図）の候補を 2 つ描いて比べる。全幅（171 mm）、図中の文字は英語。

伝えたいこと（1 つ）：米国の個票で学んだ生成器は日本の 1 日（例：昼食の山）を再現しない。
日本の公表集計 A* だけで更新すると、その差が埋まる。

- 2 枚組（fig1_two_panel）：(a) 2 段階学習の流れ、(b) 食事の時刻別行動者率（A*・Pre-trained・Fine-tuned）
- 3 枚組（fig1_three_panel）：(a) 日米差（A*・ATUS）、(b) 2 段階学習の流れ、(c) A*・Pre-trained・Fine-tuned

設計は Rougier et al. (2014) "Ten Simple Rules for Better Figures" に沿う。
色は黒（A*）と灰色（米国・Pre-trained）を基本にし、強調色は Fine-tuned の 1 色だけにする。
凡例の代わりに線の横に名前を書き、昼食（12:00〜12:15）の値を図中に書く。

線は種 SEEDS の平均、帯は種の最小〜最大。28 群は日本の推定人口で加重して全国 1 本に畳む。
新しい学習・生成はしない。保存済みの *_rates.npz と ATUS 平日の個票だけを読む。

使い方:
    .venv/bin/python src/models/Stage2_Common/fig1_candidates.py

データフロー:

```mermaid
flowchart LR
    TGT["sc.st.load_stula_targets()<br/>tgt"] --> AS["national_pct(tgt['group_rates_tbl'], tgt)<br/>a_star (12, 96)"]
    RT["np.load(rates_path(arm, seed))['rates']<br/>(28, 12, 96)"] --> SR["seed_rates(arm, tgt)<br/>pre_rates・fine_rates (種, 12, 96)"]
    AT["ujg.load_atus()"] --> US["national_pct(ujg.atus_rates(atus), tgt)<br/>us (12, 96)"]
    TGT --> SR
    TGT --> US
    AS --> CD["CurveData"]
    SR --> CD
    US --> CD
    CD --> F2["make_two_panel(data)<br/>figures/fig1_two_panel.{pdf,png}"]
    CD --> F3["make_three_panel(data)<br/>figures/fig1_three_panel.{pdf,png}"]
```
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p08_page_data as p08  # noqa: E402  # pyright: ignore[reportMissingImports]
import us_jp_gap as ujg  # noqa: E402  # pyright: ignore[reportMissingImports]

sc = p08.sc
FloatArr = npt.NDArray[np.float64]

# ---------------------------------------------------------------- 設定
MM = 1 / 25.4                                     # mm → inch
FIG_W_MM = 171.0                                  # sice.cls の \textwidth（figure*）
FIG_H_MM = 52.0
FONT_SIZE = 7.0
OUT_DIR = Path(__file__).resolve().parent / "figures"

ARM_PRE = next(a for a in p08.ARMS if a.key == "pre")
ARM_FINE = next(a for a in p08.ARMS if a.key == "omega_gnb0.3")         # P08
SEEDS = p08.SEEDS
MEALS = ujg.MEALS                                 # 共通分類の食事の番号
LUNCH_SLOT = ujg.LUNCH_SLOT                       # 12:00〜12:15（スロット 0 は 04:00〜04:15）
SLOT_START_HOUR = 4
N_SLOTS = 96
LABEL_X = 64                                      # 線の名前を書く横位置（20:00、夕食の山の右）

# 色：黒と灰色が基本、強調色は Fine-tuned の 1 色だけ
TEXT = "#191919"
INK = "#555555"
A_STAR_COLOR = "#191919"
US_COLOR = "#8c8c8c"                              # ATUS と Pre-trained（Pre-trained は米国の値とほぼ同じ）
FINE_COLOR = "#c0392b"
US_FILL = "#f0f0f0"
JP_FILL = "#fbeeee"
MODEL_FILL = "#ffffff"


@dataclass(frozen=True)
class CurveData:
    """図に使う全国の時刻別行動者率（%）

    Attributes:
        a_star: 日本の公表集計 A*, (12, 96)
        us: ATUS 平日を日本の群構成で加重した値, (12, 96)
        pre_rates: Pre-trained の種ごとの値, (種, 12, 96)
        fine_rates: Fine-tuned（P08）の種ごとの値, (種, 12, 96)
    """
    a_star: FloatArr
    us: FloatArr
    pre_rates: FloatArr
    fine_rates: FloatArr


# ---------------------------------------------------------------- データ
def rates_path(arm: p08.Arm, seed: int) -> Path:
    """保存済みの群別の時刻別行動者率（*_rates.npz）のパス"""
    return sc.RATES_DIR / f"{p08.stem_of(arm, seed)}_rates.npz"


def national_pct(group_rates: FloatArr, tgt: dict[str, Any]) -> FloatArr:
    """28 群の時刻別行動者率を日本の推定人口で加重して全国 1 本に畳む

    Args:
        group_rates: 群別の時刻別行動者率（比）, (28, 12, 96)
        tgt: sc.st.load_stula_targets() の戻り値

    Returns:
        全国の時刻別行動者率（%）, (12, 96)
    """
    return 100.0 * ujg.national_curve(np.asarray(group_rates, dtype=np.float64), tgt)


def seed_rates(arm: p08.Arm, tgt: dict[str, Any]) -> FloatArr:
    """種 SEEDS ごとの全国の時刻別行動者率（%）, (種, 12, 96)"""
    out = []
    for seed in SEEDS:
        with np.load(rates_path(arm, seed)) as z:
            out.append(national_pct(np.asarray(z["rates"], dtype=np.float64), tgt))
    return np.stack(out)


def load_curve_data() -> CurveData:
    """A*・ATUS・Pre-trained・Fine-tuned の全国の時刻別行動者率を読む"""
    tgt = sc.st.load_stula_targets()
    return CurveData(a_star=national_pct(tgt["group_rates_tbl"], tgt),
                     us=national_pct(ujg.atus_rates(ujg.load_atus()), tgt),
                     pre_rates=seed_rates(ARM_PRE, tgt),
                     fine_rates=seed_rates(ARM_FINE, tgt))


def lunch_values(data: CurveData) -> dict[str, float]:
    """昼食（12:00〜12:15）の食事の行動者率（%）と、Pre-trained の差を Fine-tuned が埋めた割合

    Returns:
        a_star・us・pre・fine（種の平均, %）と closure（1 − |fine − a_star| / |pre − a_star|）
    """
    a = float(data.a_star[MEALS, LUNCH_SLOT])
    pre = float(data.pre_rates[:, MEALS, LUNCH_SLOT].mean())
    fine = float(data.fine_rates[:, MEALS, LUNCH_SLOT].mean())
    return {"a_star": a, "us": float(data.us[MEALS, LUNCH_SLOT]), "pre": pre, "fine": fine,
            "closure": 1.0 - abs(fine - a) / abs(pre - a)}


# ---------------------------------------------------------------- 描画の部品
def _setup_rc() -> None:
    """文字の大きさとフォントを決める（既定値を使わない：規則 5）"""
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "mathtext.fontset": "dejavusans",
                         "pdf.fonttype": 42, "font.size": FONT_SIZE})


def _slot_of_hour(hour: int) -> int:
    """時刻（時）をスロットの番号に直す（スロット 0 は 04:00〜04:15）"""
    return ((hour - SLOT_START_HOUR) % 24) * 4


def _style_time_axis(ax: Axes) -> None:
    """横軸を時刻にし、上と右の枠を消す"""
    hours = (6, 12, 18, 0)
    ax.set_xticks([_slot_of_hour(h) for h in hours], [f"{h}:00" for h in hours])
    ax.set_xlim(0, N_SLOTS)
    ax.set_ylim(0, 50)
    ax.set_yticks([0, 20, 40])
    ax.set_ylabel("Participation rate (%)", color=INK)
    ax.text(0.02, 0.98, "Meals", transform=ax.transAxes, ha="left", va="top", color=TEXT,
            fontsize=FONT_SIZE, fontweight="bold")
    ax.tick_params(labelsize=FONT_SIZE - 0.5, colors=INK, length=2, width=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(0.6)


def _line(ax: Axes, y: FloatArr, color: str, lw: float, ls: Any = "-", z: int = 2) -> None:
    """96 スロットの曲線を 1 本描く（スロットの中央に点を置く）"""
    ax.plot(np.arange(N_SLOTS) + 0.5, y, color=color, lw=lw, ls=ls, zorder=z)


def _seed_band(ax: Axes, rates: FloatArr, color: str, ls: Any) -> None:
    """種の平均の線と、最小〜最大の帯を描く

    Args:
        ax: 描く先
        rates: 1 活動の種ごとの値（%）, (種, 96)
        color: 線と帯の色
        ls: 線の種類
    """
    ax.fill_between(np.arange(N_SLOTS) + 0.5, rates.min(0), rates.max(0), color=color, alpha=0.25, lw=0)
    _line(ax, rates.mean(0), color, 1.1, ls, z=3)


def _label(ax: Axes, x_slot: float, y: float, text: str, color: str, ha: str = "left") -> None:
    """線の横に名前を書く（凡例の代わり：規則 8）"""
    ax.text(x_slot, y, text, color=color, fontsize=FONT_SIZE, ha=ha, va="center")


def _lunch_marker(ax: Axes, y_from: float, y_to: float, color: str, text: str) -> None:
    """12:00 の山のすぐ左に、y_from から y_to への矢印と、その左に値の文字を書く

    12:00 の左（8:00〜11:45）は食事の率が低く空いているので、文字が線に重ならない
    """
    x = LUNCH_SLOT - 1.0
    ax.annotate("", xy=(x, y_to), xytext=(x, y_from), zorder=5,
                arrowprops={"arrowstyle": "-|>", "color": color, "lw": 0.9, "mutation_scale": 7,
                            "shrinkA": 0, "shrinkB": 0})
    ax.text(x - 1.5, (y_from + y_to) / 2, text, color=color, fontsize=FONT_SIZE - 0.5,
            ha="right", va="center", linespacing=1.2)


def _box(ax: Axes, center: tuple[float, float], wh: tuple[float, float], text: str, fill: str,
         bold: bool = False) -> None:
    """角の丸い箱と中央の文字を描く（座標は ax の 0..1）"""
    x0, y0 = center[0] - wh[0] / 2, center[1] - wh[1] / 2
    ax.add_patch(FancyBboxPatch((x0, y0), wh[0], wh[1], boxstyle="round,pad=0,rounding_size=0.03",
                                facecolor=fill, edgecolor=TEXT, linewidth=0.7))
    ax.text(center[0], center[1], text, ha="center", va="center", color=TEXT,
            fontsize=FONT_SIZE, fontweight="bold" if bold else "normal", linespacing=1.25)


def _arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float], label: str = "",
           label_offset: tuple[float, float] = (0.0, 0.0), ha: str = "center") -> None:
    """start から end への矢印と、その横の文字（座標は ax の 0..1）"""
    ax.annotate("", xy=end, xytext=start,
                arrowprops={"arrowstyle": "-|>", "color": TEXT, "lw": 0.8, "mutation_scale": 8,
                            "shrinkA": 0, "shrinkB": 0})
    if label:
        x = (start[0] + end[0]) / 2 + label_offset[0]
        y = (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(x, y, label, ha=ha, va="center", color=INK, fontsize=FONT_SIZE - 0.5, linespacing=1.2)


def _panel_label(fig: Figure, ax: Axes, label: str, dx: float = 0.03) -> None:
    """パネルの左上に (a) などを書く"""
    box = ax.get_position()
    fig.text(max(box.x0 - dx, 0.0), box.y1 + 0.04, label, ha="left", va="bottom", color=TEXT,
             fontsize=FONT_SIZE + 1, fontweight="bold")


# ---------------------------------------------------------------- パネル
def draw_pipeline(ax: Axes) -> None:
    """2 段階学習の流れを描く（2 枚組の (a)・3 枚組の (b)）

    左の列：データ（米国の個票・日本の集計）、右の列：モデル（Pre-trained → Fine-tuned）
    """
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    w, h = 0.48, 0.21
    x_l, x_r = 0.25, 0.78
    y_top, y_bot = 0.80, 0.22
    _box(ax, (x_l, y_top), (w, h), "US microdata\n(ATUS)", US_FILL)
    _box(ax, (x_l, y_bot), (w, h + 0.08), "Japanese aggregate\ntables $A^{*}$\n(no microdata)", JP_FILL)
    _box(ax, (x_r, y_top), (0.40, h), "Pre-trained", MODEL_FILL)
    _box(ax, (x_r, y_bot), (0.40, h), "Fine-tuned", MODEL_FILL, bold=True)
    _arrow(ax, (x_l + w / 2, y_top), (x_r - 0.20, y_top))
    _arrow(ax, (x_l + w / 2, y_bot), (x_r - 0.20, y_bot))
    _arrow(ax, (x_r, y_top - h / 2), (x_r, y_bot + h / 2))
    ax.text(x_r - 0.03, (y_top + y_bot) / 2, "Stage 2", color=INK, fontsize=FONT_SIZE - 0.5,
            ha="right", va="center")
    ax.text((x_l + x_r) / 2 + 0.01, y_top + h / 2 + 0.05, "Stage 1", color=INK, fontsize=FONT_SIZE - 0.5,
            ha="center", va="bottom")


def draw_us_jp_gap(ax: Axes, data: CurveData, lv: dict[str, float]) -> None:
    """日米差：A*（日本）と ATUS（米国、日本の群構成で加重）の食事の曲線（3 枚組の (a)）"""
    _line(ax, data.us[MEALS], US_COLOR, 1.1)
    _line(ax, data.a_star[MEALS], A_STAR_COLOR, 1.5)
    _style_time_axis(ax)
    _label(ax, LABEL_X, 44, "Japan ($A^{*}$)", A_STAR_COLOR)
    _label(ax, LABEL_X, 37, "US (ATUS)", US_COLOR)
    _lunch_marker(ax, lv["us"], lv["a_star"], TEXT,
                  f"{lv['a_star'] - lv['us']:.0f} pt\ngap")


def draw_rate_curves(ax: Axes, data: CurveData, lv: dict[str, float]) -> None:
    """A*・Pre-trained・Fine-tuned の食事の曲線（2 枚組の (b)・3 枚組の (c)）"""
    _seed_band(ax, data.pre_rates[:, MEALS], US_COLOR, (0, (3, 1.5)))
    _seed_band(ax, data.fine_rates[:, MEALS], FINE_COLOR, "-")
    _line(ax, data.a_star[MEALS], A_STAR_COLOR, 1.5, z=4)
    _style_time_axis(ax)
    _label(ax, LABEL_X, 44, "Japan ($A^{*}$)", A_STAR_COLOR)
    _label(ax, LABEL_X, 37, "Fine-tuned", FINE_COLOR)
    _label(ax, LABEL_X, 30, "Pre-trained", US_COLOR)
    _lunch_marker(ax, lv["pre"], lv["fine"], FINE_COLOR,
                  f"{lv['pre']:.0f}% $\\rightarrow$ {lv['fine']:.0f}%\n{100 * lv['closure']:.0f}% closed")


# ---------------------------------------------------------------- 図
def make_two_panel(data: CurveData) -> Figure:
    """2 枚組：(a) 流れ図、(b) A*・Pre-trained・Fine-tuned の食事の曲線"""
    lv = lunch_values(data)
    fig = plt.figure(figsize=(FIG_W_MM * MM, FIG_H_MM * MM))
    grid = fig.add_gridspec(1, 2, width_ratios=(1.0, 1.15), left=0.01, right=0.985, bottom=0.15,
                            top=0.88, wspace=0.18)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    draw_pipeline(ax_a)
    draw_rate_curves(ax_b, data, lv)
    _panel_label(fig, ax_a, "(a)", dx=0.0)
    _panel_label(fig, ax_b, "(b)", dx=0.06)
    return fig


def make_three_panel(data: CurveData) -> Figure:
    """3 枚組：(a) 日米差、(b) 流れ図、(c) A*・Pre-trained・Fine-tuned の食事の曲線"""
    lv = lunch_values(data)
    fig = plt.figure(figsize=(FIG_W_MM * MM, FIG_H_MM * MM))
    grid = fig.add_gridspec(1, 3, width_ratios=(1.0, 0.95, 1.0), left=0.06, right=0.985, bottom=0.15,
                            top=0.88, wspace=0.32)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])
    draw_us_jp_gap(ax_a, data, lv)
    draw_pipeline(ax_b)
    draw_rate_curves(ax_c, data, lv)
    _panel_label(fig, ax_a, "(a) Problem", dx=0.05)
    _panel_label(fig, ax_b, "(b) Approach", dx=0.0)
    _panel_label(fig, ax_c, "(c) Result", dx=0.05)
    return fig


def main() -> None:
    """2 つの候補を PDF と PNG で保存し、図中に書いた昼食の値を表示する"""
    _setup_rc()
    data = load_curve_data()
    lv = lunch_values(data)
    print("昼食 12:00〜12:15 の食事（%、Pre/Fine は種の平均）: "
          + ", ".join(f"{k}={v:.2f}" for k, v in lv.items()))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, fig in (("fig1_two_panel", make_two_panel(data)), ("fig1_three_panel", make_three_panel(data))):
        for ext in ("pdf", "png"):
            out = OUT_DIR / f"{name}.{ext}"
            fig.savefig(out, dpi=300, facecolor="white")
            print(f"書いた: {out}")
        plt.close(fig)


if __name__ == "__main__":
    main()
