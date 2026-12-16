"""
fig1_eye_catch.py
=================
論文（SICE 論文集）の Fig. 1（アイキャッチ図）を描く。全幅（171 mm）の 3 枚組で、図中の文字は英語。

- (a) 2 段階学習の流れ：ATUS の個票で Stage 1 → Pre-trained、集計表 A* で Stage 2 → Fine-tuned
- (b) 全国の時刻別行動者率：A*・Pre-trained・Fine-tuned（P08）を ACTIVITIES の活動ごとに重ねる。
  線は種 SEEDS の平均、帯は種の最小〜最大。28 群は日本の推定人口で加重して全国 1 本に畳む
- (c) 合成スケジュールの例：Fine-tuned（P08、種 POOL_SEED）の生成プールから N_PEOPLE 人を、
  群を日本の推定人口の割合で選んで、1 人 1 行の色帯で描く

新しい学習・生成はしない。保存済みの *_rates.npz と *_pool.npz だけを読む。

使い方:
    .venv/bin/python src/models/Stage2_Common/fig1_eye_catch.py

データフロー:

```mermaid
flowchart LR
    TGT["sc.st.load_stula_targets()<br/>tgt"] --> AS["national_rates(tgt['group_rates_tbl'], tgt)<br/>a_star (12, 96)"]
    RT["np.load(rates_path(arm, seed))['rates']<br/>(28, 12, 96)"] --> SR["seed_rates(arm, tgt)<br/>pre_rates・fine_rates (種, 12, 96)"]
    TGT --> SR
    AS --> B["draw_rate_curves(ax, a_star, pre_rates, fine_rates, act)"]
    SR --> B
    PL["mp.load_pool(POOL_PATH)<br/>pool (28, 2000, 96)"] --> PK["pick_people(pool, tgt['pop'], N_PEOPLE, PICK_SEED)<br/>people (N_PEOPLE, 96)"]
    TGT --> PK
    PK --> FD["tep.fold_sequences(people)<br/>people7 (N_PEOPLE, 96)"]
    FD --> C["draw_schedules(ax, people7)"]
    A["draw_pipeline(ax)"] --> FIG["make_figure()<br/>figures/fig1_eye_catch.{pdf,png}"]
    B --> FIG
    C --> FIG
```
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_eval_pools as mp  # noqa: E402  # pyright: ignore[reportMissingImports]
import p08_page_data as p08  # noqa: E402  # pyright: ignore[reportMissingImports]
import task_example_plot as tep  # noqa: E402  # pyright: ignore[reportMissingImports]

sc = p08.sc
FloatArr = npt.NDArray[np.float64]
IntArr = npt.NDArray[np.int64]

MM = 1 / 25.4                                     # mm → inch
FIG_W_MM, FIG_H_MM = 171.0, 62.0                  # sice.cls の \textwidth（figure*）
FONT_SIZE = 7.0
OUT_DIR = Path(__file__).resolve().parent / "figures"

ARM_PRE = next(a for a in p08.ARMS if a.key == "pre")
ARM_FINE = next(a for a in p08.ARMS if a.key == "omega_gnb0.3")         # P08
SEEDS = p08.SEEDS
POOL_SEED = 42
POOL_PATH = mp.POOL_DIR / f"{p08.stem_of(ARM_FINE, POOL_SEED)}_pool.npz"
N_PEOPLE = 10
PICK_SEED = 0

# (b) に描く活動：(共通分類の番号, 図に出す名前)。番号は crosswalk_atus_stula.Common
ACTIVITIES: tuple[tuple[int, str], ...] = ((1, "Meals"), (0, "Sleep"))

# (c) の 7 区分の英語名。並びは tep.PLOT_GROUPS と同じ
PLOT_GROUP_EN: tuple[str, ...] = ("Sleep", "Meals", "Work", "Housework", "Travel", "Leisure", "Other")

TEXT = "#191919"
INK = "#555555"
A_STAR_COLOR = "#191919"
PRE_COLOR = "#8c8c8c"
FINE_COLOR = "#c0392b"
US_FILL = "#eef3fb"
JP_FILL = "#fbeeee"
MODEL_FILL = "#ffffff"
SLOT_TICKS = np.arange(0, 97, 24)                                        # 6 時間ごと
SLOT_TICK_LABELS = [f"{(tep.eo.SLOT_START_HOUR + int(t) // 4) % 24}:00" for t in SLOT_TICKS]


# ---------------------------------------------------------------- データ
def rates_path(arm: p08.Arm, seed: int) -> Path:
    """保存済みの群別の時刻別行動者率（*_rates.npz）のパス"""
    return sc.RATES_DIR / f"{p08.stem_of(arm, seed)}_rates.npz"


def national_rates(group_rates: FloatArr, tgt: dict[str, Any]) -> FloatArr:
    """28 群の時刻別行動者率を日本の推定人口で加重して全国 1 本に畳む

    Args:
        group_rates: 群別の時刻別行動者率（比）, (28, 12, 96)
        tgt: sc.st.load_stula_targets() の戻り値

    Returns:
        全国の時刻別行動者率（%）, (12, 96)
    """
    return 100.0 * np.asarray(sc.cur.weighted_slot_rates(group_rates, tgt), dtype=np.float64)


def seed_rates(arm: p08.Arm, tgt: dict[str, Any]) -> FloatArr:
    """種 SEEDS ごとの全国の時刻別行動者率（%）, (種, 12, 96)"""
    out = []
    for seed in SEEDS:
        with np.load(rates_path(arm, seed)) as z:
            out.append(national_rates(np.asarray(z["rates"], dtype=np.float64), tgt))
    return np.stack(out)


def pick_people(pool: IntArr, pop: FloatArr, n: int, seed: int) -> IntArr:
    """生成プールから n 人を選ぶ。群は日本の推定人口の割合で選び、群の中の人は一様に選ぶ

    Args:
        pool: 生成プール, (28, 群あたりの人数, 96)
        pop: 群ごとの日本の推定人口, (28,)
        n: 選ぶ人数
        seed: 乱数の種

    Returns:
        活動スケジュール (n, 96)。群の番号の順に並べる
    """
    rng = np.random.default_rng(seed)
    p = np.asarray(pop, dtype=np.float64).reshape(-1)
    groups = np.sort(rng.choice(len(p), size=n, replace=True, p=p / p.sum()))
    persons = rng.integers(0, pool.shape[1], size=n)
    return np.asarray(pool[groups, persons], dtype=np.int64)


# ---------------------------------------------------------------- 描画
def _box(ax: Axes, xy: tuple[float, float], wh: tuple[float, float], text: str, fill: str,
         bold: bool = False) -> None:
    """角の丸い箱と中央の文字を描く（座標は ax の 0..1）"""
    ax.add_patch(FancyBboxPatch(xy, wh[0], wh[1], boxstyle="round,pad=0,rounding_size=0.03",
                                facecolor=fill, edgecolor=TEXT, linewidth=0.7))
    ax.text(xy[0] + wh[0] / 2, xy[1] + wh[1] / 2, text, ha="center", va="center", color=TEXT,
            fontsize=FONT_SIZE, fontweight="bold" if bold else "normal", linespacing=1.3)


def _arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float], label: str = "",
           label_xy: tuple[float, float] | None = None) -> None:
    """start から end への矢印（座標は ax の 0..1）"""
    ax.annotate("", xy=end, xytext=start,
                arrowprops={"arrowstyle": "-|>", "color": TEXT, "lw": 0.8, "mutation_scale": 7})
    if label:
        x, y = label_xy if label_xy else ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        ax.text(x, y, label, ha="left", va="center", color=INK, fontsize=FONT_SIZE - 1, style="italic")


def draw_pipeline(ax: Axes) -> None:
    """(a) 2 段階学習の流れを箱と矢印で描く"""
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 1)
    ax.axis("off")
    w_in, w_mod, h = 0.42, 0.42, 0.30
    x_in, x_mod = 0.0, 0.58
    y_top, y_bot = 0.62, 0.10
    _box(ax, (x_in, y_top), (w_in, h), "Source: US\nindividual diaries\n(ATUS)", US_FILL)
    _box(ax, (x_in, y_bot), (w_in, h), "Target: Japan\naggregate rates $A^{*}$\n(no microdata)", JP_FILL)
    _box(ax, (x_mod, y_top), (w_mod, h), "Stage 1\nlearn sequences\n$\\rightarrow$ Pre-trained", MODEL_FILL)
    _box(ax, (x_mod, y_bot), (w_mod, h),
         "Stage 2\nfit $A^{*}$ by $\\mathcal{L}_{\\mathrm{agg}}^{\\omega}$\n$\\rightarrow$ Fine-tuned", MODEL_FILL, bold=True)
    _arrow(ax, (x_in + w_in, y_top + h / 2), (x_mod, y_top + h / 2))
    _arrow(ax, (x_in + w_in, y_bot + h / 2), (x_mod, y_bot + h / 2))
    x_mid = x_mod + w_mod / 2
    _arrow(ax, (x_mid, y_top), (x_mid, y_bot + h), "init.", (x_mid + 0.02, (y_top + y_bot + h) / 2))
    _arrow(ax, (x_in + w_in / 2, y_top), (x_mod - 0.01, y_bot + h * 0.85), "rehearsal",
           (0.06, (y_top + y_bot + h) / 2))


def draw_rate_curves(ax: Axes, a_star: FloatArr, pre_rates: FloatArr, fine_rates: FloatArr,
                     act: int, title: str, show_xticks: bool) -> None:
    """(b) 1 活動の全国の時刻別行動者率を、A*・Pre-trained・Fine-tuned で重ねる

    Args:
        ax: 描く先
        a_star: 全国の A*（%）, (12, 96)
        pre_rates: Pre-trained の種ごとの全国の値（%）, (種, 12, 96)
        fine_rates: Fine-tuned の種ごとの全国の値（%）, (種, 12, 96)
        act: 活動の番号（共通分類）
        title: パネルの中に書く活動名
        show_xticks: 横軸の時刻の目盛りを書くか
    """
    x = np.arange(96) + 0.5
    for rates, color, style in ((pre_rates, PRE_COLOR, (0, (3, 1.5))), (fine_rates, FINE_COLOR, "-")):
        ax.fill_between(x, rates[:, act].min(0), rates[:, act].max(0), color=color, alpha=0.25, lw=0)
        ax.plot(x, rates[:, act].mean(0), color=color, lw=1.0, ls=style)
    ax.plot(x, a_star[act], color=A_STAR_COLOR, lw=1.6, zorder=1)
    ax.set_xlim(0, 96)
    ax.set_ylim(0, None)
    ax.text(0.55, 0.97, title, transform=ax.transAxes, ha="center", va="top", color=TEXT, fontsize=FONT_SIZE)
    ax.set_ylabel("Rate (%)", color=INK, fontsize=FONT_SIZE)
    _style_slot_axis(ax, show_xticks)


def draw_schedules(ax: Axes, people7: IntArr) -> None:
    """(c) 1 人 1 行の色帯で活動スケジュールを描く

    Args:
        ax: 描く先
        people7: 7 区分に畳んだ活動スケジュール, (人数, 96)
    """
    cmap = ListedColormap([c for _, _, c in tep.PLOT_GROUPS])
    ax.imshow(people7, aspect="auto", cmap=cmap, vmin=-0.5, vmax=len(tep.PLOT_GROUPS) - 0.5,
              interpolation="nearest", extent=(0, 96, len(people7), 0))
    for y in range(1, len(people7)):
        ax.axhline(y, color="white", lw=0.8)
    ax.set_yticks([])
    ax.set_ylabel("Synthetic individuals", color=INK, fontsize=FONT_SIZE)
    _style_slot_axis(ax, True)


def _style_slot_axis(ax: Axes, show_xticks: bool) -> None:
    """横軸を 04:00 起点の時刻にし、上と右の枠を消す"""
    ax.set_xticks(SLOT_TICKS, SLOT_TICK_LABELS if show_xticks else [])
    ax.tick_params(labelsize=FONT_SIZE - 0.5, colors=INK, length=2, width=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(0.6)


def _panel_label(fig: Figure, ax: Axes, label: str) -> None:
    """パネルの左上に (a) などを書く"""
    box = ax.get_position()
    fig.text(max(box.x0 - 0.035, 0.0), box.y1 + 0.03, label, ha="left", va="bottom", color=TEXT,
             fontsize=FONT_SIZE + 1, fontweight="bold")


def make_figure() -> Figure:
    """3 枚組の Fig. 1 を作る"""
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "mathtext.fontset": "dejavusans",
                         "pdf.fonttype": 42, "font.size": FONT_SIZE})
    tgt = sc.st.load_stula_targets()
    a_star = national_rates(np.asarray(tgt["group_rates_tbl"], dtype=np.float64), tgt)
    pre_rates = seed_rates(ARM_PRE, tgt)
    fine_rates = seed_rates(ARM_FINE, tgt)
    pool = mp.load_pool(POOL_PATH)
    people7 = tep.fold_sequences(pick_people(pool, np.asarray(tgt["pop"], dtype=np.float64), N_PEOPLE, PICK_SEED))

    fig = plt.figure(figsize=(FIG_W_MM * MM, FIG_H_MM * MM))
    grid = fig.add_gridspec(2, 3, width_ratios=(1.25, 1.0, 1.0), left=0.0, right=0.975, bottom=0.27,
                            top=0.90, wspace=0.30, hspace=0.18)
    ax_a = fig.add_subplot(grid[:, 0])
    ax_b = [fig.add_subplot(grid[k, 1]) for k in range(len(ACTIVITIES))]
    ax_c = fig.add_subplot(grid[:, 2])

    draw_pipeline(ax_a)
    for k, (act, name) in enumerate(ACTIVITIES):
        draw_rate_curves(ax_b[k], a_star, pre_rates, fine_rates, act, name, show_xticks=k == len(ACTIVITIES) - 1)
    draw_schedules(ax_c, people7)

    _panel_label(fig, ax_a, "(a)")
    _panel_label(fig, ax_b[0], "(b)")
    _panel_label(fig, ax_c, "(c)")

    line_handles = [Line2D([], [], color=A_STAR_COLOR, lw=1.6, label="$A^{*}$ (Japan)"),
                    Line2D([], [], color=PRE_COLOR, lw=1.0, ls=(0, (3, 1.5)), label="Pre-trained"),
                    Line2D([], [], color=FINE_COLOR, lw=1.0, label="Fine-tuned")]
    box_b = ax_b[-1].get_position()
    fig.legend(handles=line_handles, loc="upper center", bbox_to_anchor=((box_b.x0 + box_b.x1) / 2, 0.10),
               ncol=3, columnspacing=0.8, frameon=False, fontsize=FONT_SIZE - 0.5, handlelength=1.6, handletextpad=0.4, borderaxespad=0)
    patch_handles = [Patch(facecolor=c, edgecolor="none", label=name)
                     for name, (_, _, c) in zip(PLOT_GROUP_EN, tep.PLOT_GROUPS)]
    box_c = ax_c.get_position()
    fig.legend(handles=patch_handles, loc="upper center", bbox_to_anchor=((box_c.x0 + box_c.x1) / 2, 0.13),
               ncol=4, frameon=False, fontsize=FONT_SIZE - 0.5, handlelength=0.8, handletextpad=0.4, columnspacing=0.8,
               borderaxespad=0)
    return fig


def main() -> None:
    """Fig. 1 を PDF と PNG で保存する"""
    fig = make_figure()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig1_eye_catch.{ext}"
        fig.savefig(out, dpi=300, facecolor="white")
        print(f"書いた: {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
