"""
us_jp_gap_plots.py
==================
日米差（us_jp_gap.py）の図。eval_overview.ipynb の 6 章から呼ぶ。色と書式は eval_overview_plots と同じ
（モデルの色は MODEL_COLORS、ATUS は灰色、白抜きの丸 = Pre-trained、塗りの丸 = Fine-tuned、ひし形 = SA）。

図は 5 種類:

1. closure_matrix: 項目 × モデルの縮み率を、0 を中心にした 2 色の濃淡で塗る（青 = 縮んだ、赤 = 広がった）
2. gap_dots: 1 つのモデルについて、項目ごとの差（手法 − 日本）を ATUS・Pre・Fine・SA で並べる
3. sleep_floor_panels: 起床・就寝・長さのずれと、定義の床の区間
4. composition_bars: 日米の 1 日の割合の差を、群構成の差と群の中の行動の差に分けた棒
5. actor_scatter: する人の割合 × する人 1 人あたりの時間。日本の 1 日の割合と同じになる曲線を点線で引く

データの流れ:

```mermaid
flowchart LR
    R["ug.build()<br/>result"] --> CM["closure_matrix(result.closure, family)"]
    R --> GD["gap_dots(result, model)"]
    R --> SF["sleep_floor_panels(result)"]
    R --> CB["composition_bars(result.composition)"]
    R --> AM["ug.actor_minutes(result.sex)"] --> AS["actor_scatter(actor, activity)"]
```
"""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import eval_overview_plots as eop
import us_jp_gap as ug

ge = ug.ge
MODEL_COLORS = eop.MODEL_COLORS
INK = eop.INK
ATUS_COLOR = eop.ATUS_COLOR
BASE_COLOR = eop.BASE_COLOR
JAPAN_COLOR = "#191919"          # 日本（公表）の印
SMALL_COLOR = "#eeeeee"          # 「もともと小さい」のセル
FLOOR_COLOR = "#e7e7e7"          # 定義の床の帯
COMPOSITION_COLOR = "#c2c2c2"    # 群構成の差
BEHAVIOR_COLOR = "#4d4d4d"       # 群の中の行動の差


def _short(family: str) -> str:
    """分類の名前から括弧の単位を外す（図のタイトル用）"""
    return family.split("（")[0]


def _unit(family: str) -> str:
    """横軸の名前（手法 − 日本と単位）"""
    unit = family.split("（")[1].rstrip("）") if "（" in family else ""
    return f"手法 − 日本（{unit}）" if unit in ("pt", "時") else "手法 − 日本"


def _style_axes(ax: Axes) -> None:
    """目盛りを小さくし、横の格子だけ残す"""
    ax.tick_params(axis="both", labelsize=8)
    ax.grid(axis="y", visible=False)


def _legend_handles(color: str | None) -> list[Line2D]:
    """凡例：日本・ATUS・Pre・Fine・SA（color を渡すとその色で Pre/Fine を描く）"""
    c = color if color else INK
    return [Line2D([], [], marker="D", ls="", markerfacecolor=ATUS_COLOR, markeredgecolor="white", markersize=7,
                   label=ug.ATUS_JP_LABEL),
            Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=c, markeredgewidth=1.8,
                   markersize=7, label="Pre-trained"),
            Line2D([], [], marker="o", ls="", color=c, markersize=7, label="Fine-tuned"),
            Line2D([], [], marker="D", ls="", color=MODEL_COLORS["sa"], markersize=6, label="SA")]


def _row_of(model: str | eop.ModelRow) -> eop.ModelRow:
    """Arm のキー（eval_overview の 11 手法）か ModelRow → ModelRow"""
    if isinstance(model, eop.ModelRow):
        return model
    return next(r for r in eop.default_rows() if r.name == model)


# ------------------------------------------------------------
# 1. 縮み率の表
# ------------------------------------------------------------
def closure_matrix(closure_tbl: pd.DataFrame, family: str, us_jp_only: bool = True,
                   models: list[str] | None = None) -> Figure:
    """1 つの分類の項目 × モデルの縮み率を色で塗る

    Note:
        色は縮み率（−1〜1 に切る。−1 より小さいセルは「<−1」と書く）。「床の内」は 1 と同じ色、
        「もともと小さい」は灰色で「小」と書く。Pre の差が小さく縮み率が無い「広がった」は −1 の色にする。
        行の名前の括弧は日米差（ATUS − 日本。時刻の形は ATUS の MAE）

    Args:
        closure_tbl: ug.closure_table の戻り値
        family: ug.FAMILIES のどれか
        us_jp_only: True なら日米差のある項目だけ
        models: 列に並べるモデルの名前の順（closure_tbl の model 列の値）。None なら mp.ARMS の順

    Returns:
        Figure
    """
    sub = closure_tbl.loc[closure_tbl["family"] == family]
    if us_jp_only:
        sub = sub.loc[sub["us_jp"]]
    items = list(dict.fromkeys(sub["item"]))
    models = [ge.MODEL_LABELS[m] for m in ge.mp.ARMS] if models is None else models
    mat = np.full((len(items), len(models)), math.nan)
    cls = np.full((len(items), len(models)), "", dtype=object)
    below = np.zeros((len(items), len(models)), dtype=bool)       # 縮み率が −1 より小さい（色は −1 に切る）
    for i, item in enumerate(items):
        for j, model in enumerate(models):
            row = sub.loc[(sub["item"] == item) & (sub["model"] == model)].iloc[0]
            cls[i, j] = row["class"]
            v = 1.0 if row["class"] == "床の内" else float(row["closure"])
            if row["class"] == "広がった" and math.isnan(v):
                v = -math.inf
            below[i, j] = v < -1.0
            mat[i, j] = math.nan if row["class"] == "もともと小さい" else float(np.clip(v, -1.0, 1.0))
    labels = [f"{sub.loc[sub['item'] == it, 'label'].iloc[0]}（{sub.loc[sub['item'] == it, 'atus_gap'].iloc[0]:+.2f}）"
              for it in items]

    col_w = 1.15 if len(models) <= len(ge.mp.ARMS) else 0.78     # 候補モデル（22 列）は列を細くする
    fig, ax = plt.subplots(figsize=(col_w * len(models) + 4.2, 0.36 * len(items) + 1.5), layout="constrained")
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=1.0)
    ax.imshow(np.where(np.isnan(mat), 0.0, mat), cmap="RdBu", norm=norm, aspect="auto")
    for i in range(len(items)):
        for j in range(len(models)):
            if cls[i, j] == "もともと小さい":
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color=SMALL_COLOR, zorder=2))
                ax.text(j, i, "小", ha="center", va="center", fontsize=7.5, color=INK, zorder=3)
                continue
            text = "床" if cls[i, j] == "床の内" else ("<−1" if below[i, j] else f"{mat[i, j]:.2f}")
            dark = abs(float(norm(mat[i, j])) - 0.5) > 0.32
            ax.text(j, i, text, ha="center", va="center", fontsize=7.5, color="white" if dark else "#191919",
                    zorder=3)
    if len(models) <= len(ge.mp.ARMS):
        ax.set_xticks(range(len(models)), models, fontsize=8.5)
    else:
        ax.set_xticks(range(len(models)), models, fontsize=7.5, rotation=60, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(items)), labels, fontsize=8)
    ax.tick_params(length=0)
    ax.grid(visible=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    sm = plt.cm.ScalarMappable(norm=norm, cmap="RdBu")
    fig.colorbar(sm, ax=ax, shrink=0.8, pad=0.01, label="縮み率")
    ax.set_title(f"{_short(family)}の縮み率", fontsize=12, loc="left")
    return fig


# ------------------------------------------------------------
# 2. 項目ごとの差
# ------------------------------------------------------------
def gap_dots(result: ug.GapResult, model: str | eop.ModelRow,
             families: tuple[str, ...] = (ug.F_SHARE, ug.F_SEX, ug.F_PART)) -> Figure:
    """1 つのモデルについて、日米差のある項目の差（手法 − 日本）を分類ごとのパネルに並べる

    Args:
        result: ug.build の戻り値
        model: make_eval_pools.ARMS のキー（例: "lstm"）か ModelRow（候補モデル。keys に Pre と Fine の key、
            label に縮み率の表の model 列の値）
        families: 描く分類

    Returns:
        Figure
    """
    row = _row_of(model)
    pre_key, fine_key = row.key_of("pre"), row.key_of("fine")
    if pre_key is None or fine_key is None:
        raise ValueError(f"Pre と Fine の key が要る: {row.keys}")
    vals = {(r.method_key, r.item): r.gap for r in result.gaps.itertuples()}
    cl = result.closure
    rows_per = []
    for fam in families:
        sub = cl.loc[(cl["family"] == fam) & (cl["us_jp"]) & (cl["model"] == row.label)]
        rows_per.append(list(zip(sub["item"], sub["label"], strict=True)))
    heights = [max(len(r), 1) for r in rows_per]
    fig, axes = plt.subplots(len(families), 1, figsize=(7.4, 0.34 * sum(heights) + 1.2 * len(families)),
                             gridspec_kw={"height_ratios": heights}, layout="constrained")
    axes = np.atleast_1d(axes)
    c = row.color
    for ax, fam, rows in zip(axes, families, rows_per, strict=True):
        for i, (item, _label) in enumerate(rows):
            x_atus = vals[(ug.ATUS_JP_KEY, item)]
            x0, x1 = vals[(pre_key, item)], vals[(fine_key, item)]
            ax.scatter([x_atus], [i], s=44, marker="D", color=ATUS_COLOR, edgecolors="white", linewidths=1.2,
                       zorder=2)
            if x0 != x1:
                ax.annotate("", xy=(x1, i), xytext=(x0, i),
                            arrowprops={"arrowstyle": "-|>", "color": c, "lw": 1.4, "shrinkA": 4, "shrinkB": 4})
            ax.scatter([x0], [i], s=56, facecolors="white", edgecolors=c, linewidths=1.8, zorder=3)
            ax.scatter([x1], [i], s=56, color=c, edgecolors="white", linewidths=1.5, zorder=4)
            ax.scatter([vals[("sa", item)]], [i], s=40, marker="D", color=MODEL_COLORS["sa"], edgecolors="white",
                       linewidths=1.2, zorder=3)
        ax.axvline(0.0, color=JAPAN_COLOR, lw=1.0, ls=":", zorder=1)
        ax.set_yticks(range(len(rows)), [lab for _, lab in rows])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_title(_short(fam), fontsize=10, loc="left")
        ax.set_xlabel(_unit(fam), fontsize=8.5, color=INK)
        _style_axes(ax)
    fig.legend(handles=_legend_handles(c), loc="outside lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle(f"{row.label}：日米差のある項目", fontsize=12)
    return fig


# ------------------------------------------------------------
# 3. 起床・就寝の定義の床
# ------------------------------------------------------------
def sleep_floor_panels(result: ug.GapResult, rows: list[eop.ModelRow] | None = None) -> Figure:
    """起床・就寝・就寝から起床までの長さのずれ（手法 − 公表、時）を、定義の床の帯の上に並べる

    Note:
        帯は floor_lo〜floor_hi（ATUS で正確に測った差と、日本の近似を較正した差の間）。日本の生活を完全に
        再現したモデルでも、今の取り出し（睡眠・身の回りの用事を睡眠とみなす）ではこの帯のどこかに来る

    Args:
        result: ug.build の戻り値
        rows: ATUS の下に並べるモデル。None なら eop.default_rows()（11 手法）。Pre が無い行は Fine だけ描く
    """
    vals = {(r.method_key, r.item): r.gap for r in result.gaps.itertuples()}
    models = eop.default_rows() if rows is None else rows
    height = 3.6 if rows is None else 0.24 * (len(models) + 1) + 1.6
    fig, axes = plt.subplots(1, 3, figsize=(14.5, height), sharey=True, layout="constrained")
    titles = ("平均起床時刻のずれ", "平均就寝時刻のずれ", "就寝から起床までの長さのずれ")
    for ax, kind, title in zip(axes, ug.TIME_KINDS, titles, strict=True):
        f = result.floor.loc[kind]
        ax.axvspan(float(f["floor_lo"]), float(f["floor_hi"]), color=FLOOR_COLOR, zorder=0)
        ax.axvline(0.0, color=JAPAN_COLOR, lw=1.0, ls=":", zorder=1)
        merged, sleep = float(f["atus_merged_bias"]), float(f["atus_sleep_bias"])
        ax.scatter([merged], [0], s=48, marker="D", color=ATUS_COLOR, edgecolors="white", zorder=3)
        ax.scatter([sleep], [0], s=48, marker="D", facecolors="white", edgecolors=ATUS_COLOR,
                   linewidths=1.6, zorder=3)
        for i, model in enumerate(models, start=1):
            if model.is_sa:
                ax.scatter([vals[("sa", kind)]], [i], s=48, marker="D", color=MODEL_COLORS["sa"],
                           edgecolors="white", zorder=3)
                continue
            c = model.color
            pre_key, fine_key = model.key_of("pre"), model.key_of("fine")
            x1 = vals[(str(fine_key), kind)]
            if pre_key is not None:
                x0 = vals[(pre_key, kind)]
                ax.annotate("", xy=(x1, i), xytext=(x0, i),
                            arrowprops={"arrowstyle": "-|>", "color": c, "lw": 1.4, "shrinkA": 4, "shrinkB": 4})
                ax.scatter([x0], [i], s=56, facecolors="white", edgecolors=c, linewidths=1.8, zorder=3)
            ax.scatter([x1], [i], s=56, color=c, edgecolors="white", linewidths=1.5, zorder=4)
        names = ["ATUS", *[m.label for m in models]]
        ax.set_yticks(range(len(names)), names)
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_title(title, fontsize=10.5, loc="left")
        ax.set_xlabel("手法 − 公表（時）", fontsize=8.5, color=INK)
        _style_axes(ax)
    handles = [Patch(color=FLOOR_COLOR, label="定義の床（身の回りの用事を睡眠に含めたずれ）"),
               Line2D([], [], marker="D", ls="", markerfacecolor=ATUS_COLOR, markeredgecolor="white", markersize=7,
                      label="ATUS（今の取り出し）"),
               Line2D([], [], marker="D", ls="", markerfacecolor="white", markeredgecolor=ATUS_COLOR,
                      markeredgewidth=1.6, markersize=7, label="ATUS（睡眠だけ）"),
               *_legend_handles(None)[1:]]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle("起床・就寝・長さのずれと定義の床", fontsize=12)
    return fig


# ------------------------------------------------------------
# 4. 群構成の効果
# ------------------------------------------------------------
def composition_bars(comp: pd.DataFrame) -> Figure:
    """日本 − ATUS（米国の群構成）の 1 日の割合の差を、群構成の差と群の中の行動の差に分けた棒（pt）"""
    y = np.arange(len(comp))
    h = 0.38
    fig, ax = plt.subplots(figsize=(7.4, 0.36 * len(comp) + 1.6), layout="constrained")
    ax.barh(y - h / 2, comp["composition"], height=h, color=COMPOSITION_COLOR, label="群構成の差")
    ax.barh(y + h / 2, comp["behavior"], height=h, color=BEHAVIOR_COLOR, label="群の中の行動の差")
    ax.axvline(0.0, color=JAPAN_COLOR, lw=0.8, zorder=1)
    ax.set_yticks(y, comp["activity"])
    ax.set_ylim(len(comp) - 0.5, -0.5)
    ax.set_xlabel("日本 − ATUS（pt）", fontsize=9, color=INK)
    _style_axes(ax)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax.set_title("日米の 1 日の割合の差の内訳", fontsize=12, loc="left")
    return fig


# ------------------------------------------------------------
# 5. する人の割合 × 1 人あたりの時間
# ------------------------------------------------------------
def actor_scatter(actor: pd.DataFrame, activity: str,
                  models: tuple[str | eop.ModelRow, ...] = ("lstm", "ddpm_minimal")) -> Figure:
    """する人の割合（日次行動者率）× する人 1 人あたりの時間を、男女のパネルに描く

    Note:
        点線は日本の 1 日の割合と同じになる組（時間 = 割合 × 1440 ÷ する人の割合）。時刻別行動者率（A*）に
        合わせるだけなら、この線の上のどこに来ても同じになる

    Args:
        actor: ug.actor_minutes の戻り値
        activity: 活動の日本語名（例: "家事"）
        models: Pre → Fine を描くモデル（Arm のキーか ModelRow。ModelRow は keys に Pre と Fine の key）

    Returns:
        Figure
    """
    labels = ug.METHOD_LABELS
    model_rows = [_row_of(m) for m in models]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), sharey=True, layout="constrained")
    for ax, sex in zip(axes, ug.SEX_JA, strict=True):
        sub = actor.loc[(actor["activity"] == activity) & (actor["sex"] == sex)].set_index("source")
        jp = sub.loc["日本（公表）"]
        xs = np.linspace(0.05, 1.0, 200)
        ax.plot(xs, float(jp["share_pt"]) / 100.0 * 1440.0 / xs, color=JAPAN_COLOR, lw=1.0, ls=":", zorder=1)
        ax.scatter([jp["participation"]], [jp["minutes_per_actor"]], s=110, marker="*", color=JAPAN_COLOR, zorder=5)
        ax.annotate("日本", (float(jp["participation"]), float(jp["minutes_per_actor"])), xytext=(6, 4),
                    textcoords="offset points", fontsize=8.5, color=JAPAN_COLOR)
        at = sub.loc[ug.ATUS_JP_LABEL]
        ax.scatter([at["participation"]], [at["minutes_per_actor"]], s=48, marker="D", color=ATUS_COLOR,
                   edgecolors="white", zorder=3)
        for row in model_rows:
            c = row.color
            p0, p1 = sub.loc[labels[str(row.key_of("pre"))]], sub.loc[labels[str(row.key_of("fine"))]]
            ax.annotate("", xy=(float(p1["participation"]), float(p1["minutes_per_actor"])),
                        xytext=(float(p0["participation"]), float(p0["minutes_per_actor"])),
                        arrowprops={"arrowstyle": "-|>", "color": c, "lw": 1.4, "shrinkA": 4, "shrinkB": 4})
            ax.scatter([p0["participation"]], [p0["minutes_per_actor"]], s=56, facecolors="white", edgecolors=c,
                       linewidths=1.8, zorder=3)
            ax.scatter([p1["participation"]], [p1["minutes_per_actor"]], s=56, color=c, edgecolors="white", zorder=4)
        sa = sub.loc["SA"]
        ax.scatter([sa["participation"]], [sa["minutes_per_actor"]], s=44, marker="D", color=MODEL_COLORS["sa"],
                   edgecolors="white", zorder=3)
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("する人の割合（日次行動者率）", fontsize=9, color=INK)
        ax.set_title(sex, fontsize=10.5, loc="left")
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("する人 1 人あたりの時間（分）", fontsize=9, color=INK)
    axes[0].set_ylim(0.0, float(actor.loc[actor["activity"] == activity, "minutes_per_actor"].max()) * 1.15)
    handles = [Line2D([], [], marker="*", ls="", color=JAPAN_COLOR, markersize=10, label="日本（公表）"),
               Line2D([], [], color=JAPAN_COLOR, lw=1.0, ls=":", label="日本と同じ 1 日の割合"),
               Line2D([], [], marker="D", ls="", markerfacecolor=ATUS_COLOR, markeredgecolor="white", markersize=7,
                      label=ug.ATUS_JP_LABEL)]
    handles += [Line2D([], [], marker="o", ls="", color=r.color, markersize=7,
                       label=f"{r.label}（白抜き Pre → 塗り Fine）") for r in model_rows]
    handles.append(Line2D([], [], marker="D", ls="", color=MODEL_COLORS["sa"], markersize=6, label="SA"))
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle(f"{activity}：する人の割合と 1 人あたりの時間", fontsize=12)
    return fig
