"""
task_example_plot.py
====================
QA 3-3「対象タスクの代表例」の図を作る。1 つの群 d について、タスクの入力と出力を 3 列に並べる。

- 列 (a) 入力 1：元の国の個票（ATUS 平日）。上段は回答者 N_PEOPLE 人の活動スケジュール、
  下段は参考として、その群の個票から求めた時刻別行動者率（調査ウェイトで加重）
- 列 (b) 入力 2：対象国の集計表。上段は「対象国の個票は無い」の空枠、下段は A*（社会生活基本調査の時刻別行動者率）
- 列 (c) 出力：群 d を条件に生成した活動スケジュール。上段は N_PEOPLE 人分、下段は生成プールから求めた時刻別行動者率

12 活動は 7 区分（PLOT_GROUPS）に畳んで描く（色は dataviz の参照パレットの 1〜6 と灰色）。

使い方:
    .venv/bin/python src/models/Stage2_Common/task_example_plot.py
    .venv/bin/python src/models/Stage2_Common/task_example_plot.py --group 5 --people 8

データフロー:

```mermaid
flowchart LR
    LD["sc.sm.load_data()<br/>cond_idx・sched_real・w_real"] --> PICK_A["pick_rows(sched_real[d_real == d])<br/>atus_people (N_PEOPLE, 96)"]
    LD --> AR["eo.atus_group_rates()[d]<br/>atus_rates (12, 96)"]
    TG["sc.st.load_stula_targets()<br/>tgt['group_rates_tbl'][d]"] --> AS["a_star (12, 96)"]
    PL["mp.load_pool(POOL_PATH)<br/>pool (28, 2000, 96)"] --> PICK_G["pick_rows(pool[d])<br/>gen_people (N_PEOPLE, 96)"]
    PL --> GR["sc.cur.pool_to_slot_rates(pool)[d]<br/>gen_rates (12, 96)"]
    PICK_A --> FOLD["fold_sequences / fold_rates<br/>12 活動 → 7 区分"]
    AR --> FOLD
    AS --> FOLD
    PICK_G --> FOLD
    GR --> FOLD
    FOLD --> FIG["draw_figure(...)<br/>docs/qa60/figures/task_example_d{d}.png"]
```
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_overview as eo  # noqa: E402
import make_eval_pools as mp  # noqa: E402

sc = eo.sc
FloatArr = npt.NDArray[np.float64]
IntArr = npt.NDArray[np.int64]

# 生成の例に使う手法：LSTM の Fine-tuned（共通 Stage 2、λ=0.01、種 42）
POOL_PATH = mp.POOL_DIR / "stage2_common_lstm_time_learned_h64_wd0.01_lam0.01_cpu_seed42_all_pool.npz"
METHOD_LABEL = "LSTM（Fine-tuned）"
OUT_DIR = sc.REPO_ROOT / "docs" / "qa60" / "figures"

# 描くときの 7 区分：(名前, 共通分類の番号, 色)。番号は crosswalk_atus_stula.Common
PLOT_GROUPS: tuple[tuple[str, tuple[int, ...], str], ...] = (
    ("睡眠・身の回り", (0,), "#257de0"),
    ("食事", (1,), "#f47230"),
    ("仕事", (2,), "#00b894"),
    ("家事", (4,), "#f2a600"),
    ("移動", (7,), "#ee7fac"),
    ("余暇・交際", (8,), "#008a17"),
    ("その他（学業・介護・買い物・スポーツ・ボランティア・その他）", (3, 5, 6, 9, 10, 11), "#c2c2c2"),
)
SURFACE = "#ffffff"
INK = "#666666"
TEXT = "#191919"
SLOT_TICKS = np.arange(0, 97, 16)                                       # 4 時間ごと
SLOT_TICK_LABELS = [f"{(eo.SLOT_START_HOUR + int(t) // 4) % 24}:00" for t in SLOT_TICKS]


def set_japanese_font() -> None:
    """手元にある日本語フォントを選ぶ（stage2_teacher_fit.py と同じ候補）"""
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Hiragino Sans", "Hiragino Maru Gothic Pro", "YuGothic", "Noto Sans CJK JP"):
        if cand in names:
            plt.rcParams["font.family"] = cand
            return


def fold_index() -> IntArr:
    """共通分類の番号（0..11）→ 描く区分の番号（0..6）の対応表, (12,)"""
    table = np.full(len(sc.st.Common), -1, dtype=np.int64)
    for k, (_, acts, _) in enumerate(PLOT_GROUPS):
        table[list(acts)] = k
    if (table < 0).any():
        raise ValueError("PLOT_GROUPS に入っていない活動がある")
    return table


def fold_sequences(seqs: IntArr) -> IntArr:
    """活動スケジュール (N, 96) の活動番号を 7 区分の番号に置き換える"""
    return fold_index()[seqs]


def fold_rates(rates: FloatArr) -> FloatArr:
    """時刻別行動者率 (12, 96) を 7 区分ごとに足す, (7, 96)"""
    out = np.zeros((len(PLOT_GROUPS), rates.shape[1]), dtype=np.float64)
    np.add.at(out, fold_index(), np.nan_to_num(rates))
    return out


def pick_rows(seqs: IntArr, n: int, seed: int) -> IntArr:
    """活動スケジュールの集合から n 人を、置き換えなしで無作為に選ぶ"""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(seqs), size=n, replace=False)
    return seqs[np.sort(idx)]


def draw_people(ax: Axes, seqs7: IntArr, title: str) -> None:
    """1 人 1 行の色帯で活動スケジュールを描く"""
    cmap = ListedColormap([c for _, _, c in PLOT_GROUPS])
    ax.imshow(seqs7, aspect="auto", cmap=cmap, vmin=-0.5, vmax=len(PLOT_GROUPS) - 0.5,
              interpolation="nearest", extent=(0, 96, len(seqs7), 0))
    for y in range(1, len(seqs7)):                                       # 人の間に 2px の白い隙間
        ax.axhline(y, color=SURFACE, lw=2)
    ax.set_yticks(np.arange(len(seqs7)) + 0.5, [f"{i + 1}" for i in range(len(seqs7))], fontsize=8, color=INK)
    ax.set_ylabel("人", color=INK, fontsize=9)
    ax.set_title(title, fontsize=10, loc="left", color=TEXT)
    _slot_axis(ax)


def draw_rates(ax: Axes, rates7: FloatArr, title: str) -> None:
    """7 区分の時刻別行動者率を積み上げ面グラフで描く"""
    x = np.arange(rates7.shape[1] + 1)
    stacked = np.hstack([rates7, rates7[:, -1:]])                         # step="post" で最後のスロットも幅を持たせる
    ax.stackplot(x, stacked, colors=[c for _, _, c in PLOT_GROUPS], step="post",
                 edgecolor=SURFACE, linewidth=0.6)
    ax.set_xlim(0, 96)
    ax.set_ylim(0, 1)
    ax.set_ylabel("行動者率", color=INK, fontsize=9)
    ax.tick_params(axis="y", labelsize=8, colors=INK)
    ax.set_title(title, fontsize=10, loc="left", color=TEXT)
    _slot_axis(ax)


def draw_missing(ax: Axes, text: str, title: str) -> None:
    """手に入らないデータの空枠（点線の枠と説明）を描く"""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_linestyle((0, (4, 3)))
        side.set_color(INK)
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=10, color=INK)
    ax.set_title(title, fontsize=10, loc="left", color=TEXT)


def _slot_axis(ax: Axes) -> None:
    """横軸を 04:00 起点の時刻にする"""
    ax.set_xticks(SLOT_TICKS, SLOT_TICK_LABELS, fontsize=8, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)


def draw_figure(group: int, n_people: int, seed: int) -> Path:
    """3 列 × 2 段の図を作って保存する

    Args:
        group: 群の番号 d（0..27、d = 14 × 性 + 2 × 年齢 + 就業）
        n_people: 上段に描く人数
        seed: 人を選ぶ乱数の種

    Returns:
        保存した PNG のパス
    """
    cond_idx, sched_real, w_real, _ = sc.sm.load_data()
    d_real = np.asarray(sc.sm.cond_to_d(cond_idx), dtype=np.int64)
    sched_real = np.asarray(sched_real, dtype=np.int64)
    atus_people = pick_rows(sched_real[d_real == group], n_people, seed)
    atus_rates = np.asarray(eo.atus_group_rates()[group], dtype=np.float64)

    tgt = sc.st.load_stula_targets()
    a_star = np.asarray(tgt["group_rates_tbl"][group], dtype=np.float64)

    pool = mp.load_pool(POOL_PATH)
    gen_people = pick_rows(pool[group], n_people, seed)
    gen_rates = np.asarray(sc.cur.pool_to_slot_rates(pool)[group], dtype=np.float64)

    set_japanese_font()
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.4), layout="constrained",
                             gridspec_kw={"height_ratios": [1, 1]})
    draw_people(axes[0, 0], fold_sequences(atus_people), "(a) 入力 1：元の国（米国 ATUS）の個票")
    draw_rates(axes[1, 0], fold_rates(atus_rates), "参考：(a) の個票から求めた時刻別行動者率")
    draw_missing(axes[0, 1], "対象国の個票は無い", "(b) 入力 2：対象国（日本）")
    draw_rates(axes[1, 1], fold_rates(a_star), "集計表：時刻別行動者率（社会生活基本調査）")
    draw_people(axes[0, 2], fold_sequences(gen_people), f"(c) 出力：群 d を条件に生成した活動スケジュール")
    draw_rates(axes[1, 2], fold_rates(gen_rates), f"(c) の生成 {pool.shape[1]:,} 人から求めた時刻別行動者率")

    handles = [Patch(facecolor=c, edgecolor="none", label=name) for name, _, c in PLOT_GROUPS]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=9)
    fig.suptitle(f"対象タスクの代表例　群 d：{eo.group_label(group)}　生成例：{METHOD_LABEL}",
                 fontsize=12, color=TEXT)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"task_example_d{group}.png"
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[3] if __doc__ else None)
    parser.add_argument("--group", type=int, default=5, help="群の番号 d（既定 5 = 男有業 35–44）")
    parser.add_argument("--people", type=int, default=8, help="上段に描く人数")
    parser.add_argument("--seed", type=int, default=0, help="人を選ぶ乱数の種")
    args = parser.parse_args()
    print(f"書いた: {draw_figure(args.group, args.people, args.seed)}")


if __name__ == "__main__":
    main()
