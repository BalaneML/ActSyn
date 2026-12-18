"""
eval_overview_plots.py
======================
評価の基盤（eval_overview.py の一覧表）の図。notebooks/eval_overview/eval_overview.ipynb から呼ぶ

指標ごとに尺度が違うので、1 つの軸に複数の指標を載せない。図は 3 種類:

1. method_panels: 指標 1 つ = パネル 1 枚の小さな図の並び。行がモデル（LSTM・VAE・GAN・DDPM・SA）、
   横軸が指標の値。白抜きの丸 = Pre-trained、塗りの丸 = Fine-tuned、矢印 = Stage 2 の変化、ひし形 = SA、
   破線 = ATUS 平日（目盛り）、点線 = 基準線（0 や 1）
2. activity_heatmap: 12 活動 × 11 手法の表を色で塗る（活動ごとの指標）。数値もセルに書く
3. g3_share_bars: 群別の誤差の分解（G3）で、28 群の間のばらつきに占める各項の割合を積み上げ棒にする
4. hamming_hist_panels / group_hamming_panels: 個票間のハミング距離（全組み合わせ）の分布と、28 群の群内平均。
   一覧表ではなく eo.pair_distributions の戻り値から描く
5. curve_error_summary / curve_error_panels / group_slot_heatmaps: 時刻別行動者率の誤差（全国の曲線と群別の
   セル）。一覧表ではなく eo.slot_errors の戻り値から描く

モデルごとのパネル・線を描く図（4・5、group_fit_panels・group_activity_heatmaps・pre_fine_heatmap）は、行を
ModelRow の list（rows）で外から渡せる。既定（None）は default_rows() = 11 手法。候補モデルの比較は
eval_candidates.model_rows / group_rows を渡す

データの流れ:

```mermaid
flowchart LR
    TB["eo.build_overview(seed).table<br/>（縦持ち）"] --> VL["_value_lookup(table)<br/>values[(method_key, metric)]"]
    VL --> MP["method_panels(table, keys)"]
    VL --> AH["activity_heatmap(table, prefix)"]
    VL --> GS["g3_share_bars(table)"]
    MP --> FIG["Figure（notebook で FIG_DIR に保存）"]
    AH --> FIG
    GS --> FIG
    PL["ge.load_pools(seed)<br/>pools"] --> PD["eo.pair_distributions(pools)<br/>dist（hist・by_group）"]
    PD --> HH["hamming_hist_panels(dist)"]
    PD --> GH["group_hamming_panels(dist)"]
    HH --> FIG
    GH --> FIG
    PL --> SE["eo.slot_errors(pools, tgt)<br/>se（national・group・floor）"]
    SE --> CS["curve_error_summary(se)"]
    SE --> CP["curve_error_panels(se)"]
    SE --> GSH["group_slot_heatmaps(se, activity)"]
    CS --> FIG
    CP --> FIG
    GSH --> FIG
```
"""
from __future__ import annotations

import dataclasses
import math
import textwrap
from collections.abc import Callable, Container

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

import eval_overview as eo

ge = eo.ge
mp = ge.mp

# 参照パレットの 1〜6（dataviz の validate_palette.js で 6 色の並びを検証済み）。色はモデルに付ける
# （Pre/Fine で同じ色）。6 の緑は G3 の項「性」と同じ色だが、G3 の図にはモデルの色を使わないので重ならない
MODEL_COLORS: dict[str, str] = {"lstm": "#257de0", "vae_minimal": "#f47230", "gan_minimal_adamw_final": "#00b894",
                                "ddpm_minimal": "#f2a600", "sa": "#ee7fac", "gru_minimal": "#008a17"}
INK = "#666666"          # 目盛り・補助線の文字
ATUS_COLOR = "#999999"   # ATUS（目盛り）の破線
BASE_COLOR = "#c2c2c2"   # 基準線（0 や 1）の点線

# G3 の項の色（参照パレットの 6・7・8・4、隣どうしの CVD ΔE ≥ 15 で検証済み）と、残りの灰色
G3_TERM_COLORS: dict[str, str] = {"性": "#008a17", "年齢": "#6a4ce2", "就業": "#ec4647", "交互作用": "#f2a600"}
G3_REST_COLOR = "#d6d6d6"

Values = dict[tuple[str, str], float]


def _value_lookup(table: pd.DataFrame) -> Values:
    """縦持ちの一覧表を (method_key, metric) → 値 の辞書にする"""
    return {(str(mk), str(m)): float(v) for mk, m, v in
            zip(table["method_key"], table["metric"], table["value"], strict=True)}


def _rows() -> list[str]:
    """method_panels の行の順（上から LSTM・VAE・GAN・DDPM・SA）"""
    return [*mp.ARMS, "sa"]


def _row_label(model: str) -> str:
    """行の名前（モデル名。SA は SA）"""
    return "SA" if model == "sa" else ge.MODEL_LABELS[model]


def _draw_panel(ax: Axes, values: Values, key: str, log: bool, baseline: float | None) -> tuple[bool, bool]:
    """1 つの指標のパネルを描く

    Args:
        ax: 描く先
        values: _value_lookup の辞書
        key: 指標の key（METRICS の key）
        log: True なら横軸を対数にする（正の値だけの指標で使う）
        baseline: 点線を引く値（0 に近いほど良い指標の 0、比の指標の 1 など）。None なら引かない

    Returns:
        (ATUS の破線を引いたか, 基準の点線を引いたか)。凡例に載せる項目を決めるのに使う
    """
    rows = _rows()
    for i, model in enumerate(rows):
        c = MODEL_COLORS[model]
        if model == "sa":
            x = values.get(("sa", key), math.nan)
            ax.scatter([x], [i], s=56, marker="D", color=c, edgecolors="white", linewidths=1.5, zorder=3)
            continue
        x0 = values.get((f"{model}_pre", key), math.nan)
        x1 = values.get((f"{model}_fine", key), math.nan)
        if not (math.isnan(x0) or math.isnan(x1)) and x0 != x1:
            ax.annotate("", xy=(x1, i), xytext=(x0, i),
                        arrowprops={"arrowstyle": "-|>", "color": c, "lw": 1.4, "shrinkA": 4, "shrinkB": 4})
        ax.scatter([x0], [i], s=56, facecolors="white", edgecolors=c, linewidths=1.8, zorder=3)
        ax.scatter([x1], [i], s=56, color=c, edgecolors="white", linewidths=1.5, zorder=4)

    atus = values.get((eo.ATUS_KEY, key), math.nan)
    if not math.isnan(atus):
        ax.axvline(atus, color=ATUS_COLOR, lw=1.1, ls="--", zorder=1)
    if baseline is not None:
        ax.axvline(baseline, color=BASE_COLOR, lw=1.1, ls=":", zorder=1)
    if log:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))   # 0.5・1・2・5・10 …
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 4), useMathText=True)
    ax.set_yticks(range(len(rows)), [_row_label(m) for m in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)          # 上から LSTM
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="both", labelsize=8)
    ax.margins(x=0.12)
    return not math.isnan(atus), baseline is not None


def _default_baseline(key: str) -> float | None:
    """指標の向きと名前から基準線を決める（0 に近いほど良い → 0、生成 / ATUS の比・残り ÷ 床 → 1）"""
    spec = eo.metric_by_key(key)
    if spec.direction == "abs_lower":
        return 0.0
    if "比（生成 / ATUS）" in spec.label or key.endswith("resid_to_floor"):
        return 1.0
    return None


def method_panels(table: pd.DataFrame, keys: list[str], title: str, ncols: int = 4,
                  log_keys: tuple[str, ...] = (), wrap: int = 20) -> Figure:
    """指標 1 つ = パネル 1 枚で、11 手法（と ATUS）の値を並べる

    パネルごとに横軸を独立にするので、尺度の違う指標を同じ図に並べられる。
    値がすべて同じ指標（暗記の判定が全手法 0 など）と、値が無い（NaN）指標は飛ばす。

    Args:
        table: Overview.table（縦持ち）
        keys: 並べる指標の key（METRICS の key、この順に並べる）
        title: 図のタイトル
        ncols: 1 行のパネルの数
        log_keys: 横軸を対数にする指標の key
        wrap: パネルの見出しを折り返す文字数

    Returns:
        Figure
    """
    values = _value_lookup(table)
    method_keys = [m.key for m in ge.METHODS]
    shown: list[str] = []
    for k in keys:
        finite = {round(v, 12) for mk in method_keys if not math.isnan(v := values.get((mk, k), math.nan))}
        if len(finite) > 1:
            shown.append(k)
    nrows = max(1, math.ceil(len(shown) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 2.25 * nrows + 0.9), layout="constrained",
                             squeeze=False)
    has_atus = has_base = False
    for ax, key in zip(axes.flat, shown, strict=False):
        atus_drawn, base_drawn = _draw_panel(ax, values, key, log=key in log_keys, baseline=_default_baseline(key))
        has_atus, has_base = has_atus or atus_drawn, has_base or base_drawn
        ax.set_title(textwrap.fill(eo.metric_by_key(key).label, wrap), fontsize=9, loc="left")
    for ax in list(axes.flat)[len(shown):]:
        ax.set_visible(False)

    handles: list[Line2D] = [
        Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK, markersize=7,
               markeredgewidth=1.8, label="Pre-trained"),
        Line2D([], [], marker="o", ls="", color=INK, markersize=7, label="Fine-tuned"),
        Line2D([], [], marker="D", ls="", color=MODEL_COLORS["sa"], markersize=6, label="SA"),
    ]
    if has_atus:
        handles.append(Line2D([], [], color=ATUS_COLOR, ls="--", lw=1.1, label="ATUS 平日（目盛り）"))
    if has_base:
        handles.append(Line2D([], [], color=BASE_COLOR, ls=":", lw=1.1, label="基準（0 または 1）"))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=12)
    return fig


def activity_heatmap(table: pd.DataFrame, prefix: str, title: str, diverging: bool = False,
                     log_color: bool = False, fmt: str = "{:.2f}") -> Figure:
    """活動ごとの指標（{prefix}{活動名}）を、行 12 活動 × 列 11 手法 の色の表にする

    Args:
        table: Overview.table（縦持ち）
        prefix: 指標の key の頭（例: "rel_"・"curve_bias_pt_"）
        title: 図のタイトル
        diverging: True なら 0 を中心に 2 色で塗る（符号つきの指標）。False なら 1 色の濃淡
        log_color: True なら色の濃さを対数で決める（diverging = False のときだけ。1 つの活動だけ値が
            桁違いに大きいとき、ほかの活動の違いが色で見えるようにする）。セルの数値はそのまま
        fmt: セルに書く数値の書式

    Returns:
        Figure
    """
    values = _value_lookup(table)
    acts = list(eo.sc.st.Common)
    methods = list(ge.METHODS)
    mat = np.array([[values.get((m.key, f"{prefix}{c.name}"), math.nan) for m in methods] for c in acts])

    fig, ax = plt.subplots(figsize=(1.0 * len(methods) + 2.6, 0.42 * len(acts) + 1.6), layout="constrained")
    if diverging:
        lim = float(np.nanmax(np.abs(mat)))
        im = ax.imshow(mat, cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim), aspect="auto")
    elif log_color:
        positive = mat[mat > 0]
        im = ax.imshow(mat, cmap="Blues", norm=LogNorm(vmin=float(positive.min()), vmax=float(positive.max())),
                       aspect="auto")
    else:
        im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=float(np.nanmax(mat)), aspect="auto")
    norm = im.norm
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if math.isnan(v):
                continue
            dark = abs(float(norm(v)) - (0.5 if diverging else 0.0)) > (0.32 if diverging else 0.6)
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7.5,
                    color="white" if dark else "#191919")
    ax.set_xticks(range(len(methods)), [m.label.replace(" ", "\n") for m in methods], fontsize=8)
    ax.set_yticks(range(len(acts)), [ge.ACT_JA[int(c)] for c in acts], fontsize=8.5)
    ax.tick_params(length=0)
    ax.grid(visible=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01)
    ax.set_title(title, fontsize=12, loc="left")
    return fig


def g3_share_bars(table: pd.DataFrame) -> Figure:
    """群別の誤差の分解（G3）：28 群の間のばらつきに占める項の割合を、応答ごとに積み上げ棒にする

    残り（灰色）は 1 − 4 項の和で、3 次の交互作用と標本誤差の分。

    Args:
        table: Overview.table（縦持ち）

    Returns:
        Figure
    """
    values = _value_lookup(table)
    methods = list(ge.METHODS)
    responses = list(eo.G3_RESPONSES.items())
    fig, axes = plt.subplots(1, len(responses), figsize=(3.4 * len(responses), 3.8), layout="constrained",
                             sharey=True, squeeze=False)
    for ax, (resp, resp_ja) in zip(axes[0], responses, strict=True):
        left = np.zeros(len(methods))
        for term, color in G3_TERM_COLORS.items():
            share = np.array([values.get((m.key, f"g3_{resp}_{term}"), math.nan) for m in methods])
            share = np.nan_to_num(share)
            ax.barh(range(len(methods)), share, left=left, color=color, edgecolor="white", linewidth=1.0,
                    height=0.72)
            left += share
        ax.barh(range(len(methods)), np.clip(1.0 - left, 0.0, None), left=left, color=G3_REST_COLOR,
                edgecolor="white", linewidth=1.0, height=0.72)
        ax.set_title(textwrap.fill(resp_ja, 14), fontsize=10, loc="left")
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
        ax.grid(axis="y", visible=False)
        ax.tick_params(labelsize=8)
    axes[0][0].set_yticks(range(len(methods)), [m.label for m in methods])
    axes[0][0].set_ylim(len(methods) - 0.5, -0.5)
    handles = [Patch(color=c, label=eo.G3_TERMS[t].removesuffix("の割合")) for t, c in G3_TERM_COLORS.items()]
    handles.append(Patch(color=G3_REST_COLOR, label="残り"))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=9)
    fig.suptitle("28 群の間のばらつきに占める項の割合", fontsize=12)
    return fig


# ------------------------------------------------------------
# 個票間のハミング距離（全組み合わせ）
# ------------------------------------------------------------
ATUS_FILL = "#d6d6d6"    # ATUS 平日の分布の塗り
group_label = eo.group_label   # 群の番号 d → 「男有業 45–54」（表と図で同じ名前にするため eval_overview に置く）


def _model_title(model: str) -> str:
    """パネルの題（GRU は補足と書く）"""
    return _row_label(model) + ("（補足）" if model == "gru_minimal" else "")


def _model_keys(model: str) -> list[tuple[str, str]]:
    """モデルの (手法の key, 段階) の並び。SA は ("sa", "sa") だけ"""
    return [("sa", "sa")] if model == "sa" else [(f"{model}_{s}", s) for s in mp.STAGES]


@dataclasses.dataclass(frozen=True)
class ModelRow:
    """モデルごとのパネル・線を描く図の 1 行（1 モデル）

    Attributes:
        name: 行の名前（Arm のキー。SA は "sa"）
        label: 表の列と同じモデルの名前（例: LSTM。縮み率の表の model 列と合わせる）
        title: パネルの題・凡例の名前（例: GRU（補足））
        keys: (手法の key, 段階) の並び。段階は "pre"・"fine"・"sa"。Pre を持たない行は Fine だけ
        color: 色
    """
    name: str
    label: str
    title: str
    keys: tuple[tuple[str, str], ...]
    color: str

    @property
    def is_sa(self) -> bool:
        """SA の行か（ひし形で描く）"""
        return any(stage == "sa" for _, stage in self.keys)

    def key_of(self, stage: str) -> str | None:
        """段階 stage の手法の key（無ければ None）"""
        return next((k for k, s in self.keys if s == stage), None)


def default_rows() -> list[ModelRow]:
    """eval_overview の 11 手法の行（LSTM・VAE・GAN・DDPM・GRU・SA）"""
    return [ModelRow(m, _row_label(m), _model_title(m), tuple(_model_keys(m)), MODEL_COLORS[m]) for m in _rows()]


def _present(rows: list[ModelRow] | None, keys: Container[str]) -> list[ModelRow]:
    """rows（None なら default_rows()）のうち、keys に手法の key が 1 つでもある行"""
    return [r for r in (default_rows() if rows is None else rows) if any(k in keys for k, _ in r.keys)]


def hamming_hist_panels(dist: eo.PairDistributions, rows: list[ModelRow] | None = None, ncols: int = 3) -> Figure:
    """全組の個票間ハミング距離の分布を、モデルごとのパネルで ATUS 平日と重ねる

    破線 = Pre-trained、実線 = Fine-tuned（SA は実線だけ）、灰色の塗り = ATUS 平日、点線 = ATUS の平均。
    縦軸は組の割合（ヒストグラムを合計 1 に正規化）

    Args:
        dist: eo.pair_distributions の戻り値
        rows: パネルにするモデル。None なら default_rows()
        ncols: 1 行のパネルの数

    Returns:
        Figure
    """
    models = _present(rows, dist.hist)
    nrows = math.ceil(len(models) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.3 * nrows), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    atus = dist.hist.get(eo.ATUS_KEY)
    for ax, model in zip(axes.flat, models):
        if atus is not None:
            x = np.arange(len(atus)) / (len(atus) - 1)
            ax.fill_between(x, atus / atus.sum(), step="mid", color=ATUS_FILL, label="ATUS 平日", zorder=1)
            ax.axvline(dist.mean(eo.ATUS_KEY), color=ATUS_COLOR, lw=1.0, ls=":")
        for key, stage in model.keys:
            if key not in dist.hist:
                continue
            h = dist.hist[key]
            x = np.arange(len(h)) / (len(h) - 1)
            ax.step(x, h / h.sum(), where="mid", color=model.color, lw=1.5,
                    ls="--" if stage == "pre" else "-", label=ge.STAGE_LABELS.get(stage, "SA"), zorder=2)
        ax.set_title(model.title, fontsize=12)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        ax.set_xlim(0.1, 1.0)
    for ax in axes.flat[len(models):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("ハミング距離（活動が違うスロットの割合）")
    for ax in axes[:, 0]:
        ax.set_ylabel("組の割合")
    fig.suptitle("個票の間のハミング距離の分布（全組み合わせ）", fontsize=14)
    return fig


def group_hamming_panels(dist: eo.PairDistributions, rows: list[ModelRow] | None = None, ncols: int = 3) -> Figure:
    """28 群それぞれの、群の中の個票間ハミング距離の平均を、モデルごとのパネルで並べる

    白抜きの丸 = Pre-trained、塗りの丸 = Fine-tuned（SA は塗りの丸だけ）、線 = Pre → Fine、縦棒 = ATUS 平日

    Args:
        dist: eo.pair_distributions の戻り値
        rows: パネルにするモデル。None なら default_rows()
        ncols: 1 行のパネルの数

    Returns:
        Figure
    """
    models = _present(rows, dist.by_group)
    nrows = math.ceil(len(models) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 4.6 * nrows), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    yy = np.arange(len(next(iter(dist.by_group.values()))))
    for ax, model in zip(axes.flat, models):
        c = model.color
        if eo.ATUS_KEY in dist.by_group:
            ax.scatter(dist.by_group[eo.ATUS_KEY], yy, marker="|", s=120, color=ATUS_COLOR, linewidths=2,
                       zorder=2)
        pts = {stage: dist.by_group[key] for key, stage in model.keys if key in dist.by_group}
        if "pre" in pts and "fine" in pts:
            ax.hlines(yy, pts["pre"], pts["fine"], color=c, lw=1.0, alpha=0.6, zorder=2)
        if "pre" in pts:
            ax.scatter(pts["pre"], yy, s=28, facecolors="white", edgecolors=c, linewidths=1.4, zorder=3)
        for stage in ("fine", "sa"):
            if stage in pts:
                ax.scatter(pts[stage], yy, s=28, color=c, edgecolors="white", zorder=4)
        ax.set_title(model.title, fontsize=12)
        ax.set_yticks(yy, [group_label(int(d)) for d in yy], fontsize=7.5)
        ax.set_ylim(len(yy) - 0.5, -0.5)
    for ax in axes.flat[len(models):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("群の中の個票の間のハミング距離の平均")
    handles = [Line2D([], [], marker="|", ls="", ms=12, mew=2, color=ATUS_COLOR, label="ATUS 平日"),
               Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.4, label="Pre-trained"),
               Line2D([], [], marker="o", ls="", color=INK, label="Fine-tuned（SA は SA の値）")]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=10)
    fig.suptitle("群の中のハミング距離の平均（28 群、全組み合わせ）", fontsize=14)
    return fig


FLOOR_COLOR = "#999999"   # 群別の適合の図で、床（標本誤差だけで残る MAE）の印


def group_fit_panels(fit: pd.DataFrame, rows: list[ModelRow] | None = None, ncols: int = 3) -> Figure:
    """28 群それぞれの、時刻別行動者率の A* との MAE（12 活動の平均、pt）を、モデルごとのパネルで並べる

    白抜きの丸 = Pre-trained、塗りの丸 = Fine-tuned、線 = Pre → Fine、ひし形 = SA、縦棒 = ATUS 平日（目盛り）、
    灰色の × = 床（M = 2,000 のプールと教師の標本誤差だけで残る MAE）。横軸は対数

    Args:
        fit: eo.group_rate_fit の戻り値
        rows: パネルにするモデル。None なら default_rows()。床は最初の行の Pre/Fine のプールのもの
        ncols: 1 行のパネルの数

    Returns:
        Figure
    """
    sub = fit.loc[fit["activity"] == eo.GROUP_FIT_ALL]
    mae = {str(k): g.sort_values("d")["mae_pt"].to_numpy(dtype=np.float64) for k, g in sub.groupby("method_key")}
    models = _present(rows, mae)
    floor_key = next(k for r in models for k, s in r.keys if s != "sa" and k in mae)
    floor = sub.loc[sub["method_key"] == floor_key].sort_values("d")["floor_pt"].to_numpy(dtype=np.float64)
    nrows = math.ceil(len(models) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 4.6 * nrows), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    yy = np.arange(len(floor))
    for ax, model in zip(axes.flat, models):
        c = model.color
        ax.scatter(floor, yy, marker="x", s=18, color=FLOOR_COLOR, linewidths=1.0, zorder=2)
        if eo.ATUS_KEY in mae:
            ax.scatter(mae[eo.ATUS_KEY], yy, marker="|", s=120, color=ATUS_COLOR, linewidths=2, zorder=2)
        pts = {stage: mae[key] for key, stage in model.keys if key in mae}
        if "pre" in pts and "fine" in pts:
            ax.hlines(yy, pts["pre"], pts["fine"], color=c, lw=1.0, alpha=0.6, zorder=2)
        if "pre" in pts:
            ax.scatter(pts["pre"], yy, s=28, facecolors="white", edgecolors=c, linewidths=1.4, zorder=3)
        if "fine" in pts:
            ax.scatter(pts["fine"], yy, s=28, color=c, edgecolors="white", zorder=4)
        if "sa" in pts:
            ax.scatter(pts["sa"], yy, s=30, marker="D", color=c, edgecolors="white", zorder=4)
        ax.set_title(model.title, fontsize=12)
        ax.set_yticks(yy, [group_label(int(d)) for d in yy], fontsize=7.5)
        ax.set_ylim(len(yy) - 0.5, -0.5)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    for ax in axes.flat[len(models):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("A* との MAE（pt、12 活動 × 96 スロットの平均）")
    handles = [Line2D([], [], marker="|", ls="", ms=12, mew=2, color=ATUS_COLOR, label="ATUS 平日（目盛り）"),
               Line2D([], [], marker="x", ls="", ms=6, color=FLOOR_COLOR, label="床（M = 2,000）"),
               Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.4, label="Pre-trained"),
               Line2D([], [], marker="o", ls="", color=INK, label="Fine-tuned"),
               Line2D([], [], marker="D", ls="", color=INK, label="SA")]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=10)
    fig.suptitle("群ごとの時刻別行動者率の A* との MAE（28 群）", fontsize=14)
    return fig


GROUP_HEATMAP_VALUES: dict[str, tuple[str, str]] = {
    "mae_pt": ("MAE", "MAE（pt、96 スロットの平均）"),
    "wmape": ("wMAPE", "wMAPE（Σ|生成 − A*| ÷ Σ A*）"),
}


def group_activity_heatmaps(fit: pd.DataFrame, stage: str = "fine", value: str = "mae_pt",
                            rows: list[ModelRow] | None = None, ncols: int = 3) -> Figure:
    """群 × 活動の MAE（pt）か wMAPE を、モデルごとのパネルの色の表にする（色の目盛りは全パネルで共通、対数）

    Args:
        fit: eo.group_rate_fit の戻り値
        stage: "pre" か "fine"。SA のパネルは stage によらず SA の値
        value: 塗る列。"mae_pt" か "wmape"（GROUP_HEATMAP_VALUES の key）
        rows: パネルにするモデル。None なら default_rows()。段階 stage の key を持たない行は描かない
        ncols: 1 行のパネルの数

    Raises:
        ValueError: value が GROUP_HEATMAP_VALUES に無いとき

    Returns:
        Figure
    """
    if value not in GROUP_HEATMAP_VALUES:
        raise ValueError(f"value は {list(GROUP_HEATMAP_VALUES)} のどれか: {value}")
    name, cbar_label = GROUP_HEATMAP_VALUES[value]
    sub = fit.loc[fit["activity"] != eo.GROUP_FIT_ALL]
    acts = [c.name for c in eo.sc.st.Common]
    mats: dict[str, npt.NDArray[np.float64]] = {}
    titles: dict[str, str] = {}
    for model in default_rows() if rows is None else rows:
        key = model.key_of("sa") if model.is_sa else model.key_of(stage)
        if key is None:
            continue
        g = sub.loc[sub["method_key"] == key]
        if g.empty:
            continue
        piv = g.pivot(index="d", columns="activity", values=value)[acts]
        mats[model.name] = piv.to_numpy(dtype=np.float64)
        titles[model.name] = model.title + ("" if model.is_sa else f" {ge.STAGE_LABELS[stage]}")
    allv = np.concatenate([m[np.isfinite(m) & (m > 0)] for m in mats.values()])
    norm = LogNorm(vmin=float(allv.min()), vmax=float(allv.max()))
    nrows = math.ceil(len(mats) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 6.4 * nrows), sharey=True, squeeze=False,
                             layout="constrained")
    im = None
    for ax, (model, mat) in zip(axes.flat, mats.items()):
        im = ax.imshow(mat, cmap="Blues", norm=norm, aspect="auto")
        ax.set_title(titles[model], fontsize=11)
        ax.set_xticks(range(len(acts)), [ge.ACT_JA[int(c)] for c in eo.sc.st.Common], fontsize=7, rotation=90)
        ax.set_yticks(range(mat.shape[0]), [group_label(d) for d in range(mat.shape[0])], fontsize=7)
        ax.tick_params(length=0)
        ax.grid(visible=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    for ax in axes.flat[len(mats):]:
        ax.set_visible(False)
    if im is not None:
        fig.colorbar(im, ax=axes, shrink=0.5, pad=0.01, label=cbar_label)
    fig.suptitle(f"群 × 活動の時刻別行動者率の A* との {name}（{ge.STAGE_LABELS[stage]}・SA）", fontsize=13)
    return fig


# ------------------------------------------------------------
# 時刻別の誤差（eo.slot_errors の戻り値から描く）
# ------------------------------------------------------------
SLOT_TICKS = np.arange(0, 97, 16)                                            # 4 時間ごと
SLOT_TICK_LABELS = [f"{(eo.SLOT_START_HOUR + int(t) // 4) % 24}:00" for t in SLOT_TICKS]


def _slot_axis(ax: Axes) -> None:
    """横軸を 04:00 始まりの時刻の目盛りにする"""
    ax.set_xticks(SLOT_TICKS, SLOT_TICK_LABELS)
    ax.set_xlim(-0.5, 95.5)


def curve_error_summary(se: eo.SlotErrors, rows: list[ModelRow] | None = None, title: str = "") -> Figure:
    """全国曲線の誤差を、活動ごとに 96 スロットの平均 |誤差| と最大 |誤差| の 2 枚のパネルで並べる

    白抜きの丸 = Pre-trained、塗りの丸 = Fine-tuned、矢印 = Pre → Fine、ひし形 = SA。値は 3.8 節の
    curve_mae_pt_*・curve_max_pt_* と同じ

    Args:
        se: eo.slot_errors の戻り値
        rows: 描くモデル。None なら default_rows()
        title: 図のタイトルの後ろに足す文字（例: 組の名前）

    Returns:
        Figure
    """
    acts = list(eo.sc.st.Common)
    models = _present(rows, se.national)
    stats: list[tuple[str, Callable[[npt.NDArray[np.float64]], float]]] = [
        ("平均 |誤差|（pt、96 スロット）", lambda e: float(np.nanmean(np.abs(e)))),
        ("最大 |誤差|（pt）", lambda e: float(np.nanmax(np.abs(e))))]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.5), sharey=True, layout="constrained")
    step = 0.8 / len(models)
    for ax, (xlabel, stat) in zip(axes, stats):
        for i, c in enumerate(acts):
            for j, model in enumerate(models):
                y = i - 0.4 + step * (j + 0.5)
                col = model.color
                pts = {stage: stat(se.national[key][int(c)]) for key, stage in model.keys if key in se.national}
                if "sa" in pts:
                    ax.scatter([pts["sa"]], [y], s=30, marker="D", color=col, edgecolors="white", zorder=4)
                    continue
                if "pre" in pts and "fine" in pts:
                    ax.annotate("", xy=(pts["fine"], y), xytext=(pts["pre"], y),
                                arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.2, "shrinkA": 3, "shrinkB": 3})
                if "pre" in pts:
                    ax.scatter([pts["pre"]], [y], s=30, facecolors="white", edgecolors=col, linewidths=1.5, zorder=3)
                if "fine" in pts:
                    ax.scatter([pts["fine"]], [y], s=30, color=col, edgecolors="white", zorder=4)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(acts)), [ge.ACT_JA[int(c)] for c in acts])
    axes[0].set_ylim(len(acts) - 0.5, -0.5)
    handles = [Line2D([], [], marker="D" if m.is_sa else "o", ls="", color=m.color, label=m.title) for m in models]
    handles += [Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.4, label="Pre-trained"),
                Line2D([], [], marker="o", ls="", color=INK, label="Fine-tuned")]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=10)
    fig.suptitle("全国の時刻別行動者率の A* との誤差" + title, fontsize=14)
    return fig


def curve_error_panels(se: eo.SlotErrors, rows: list[ModelRow] | None = None, title: str = "") -> Figure:
    """全国曲線の誤差（生成 − A*、pt）を、活動 1 つ = パネル 1 枚で時刻に沿って描く

    破線 = Pre-trained、実線 = Fine-tuned、色 = モデル。縦軸の範囲はパネルごとに違う

    Args:
        se: eo.slot_errors の戻り値
        rows: 描くモデル。None なら default_rows()
        title: 図のタイトルの後ろに足す文字（例: 組の名前）

    Returns:
        Figure
    """
    acts = list(eo.sc.st.Common)
    models = _present(rows, se.national)
    x = np.arange(se.national_truth.shape[1])
    fig, axes = plt.subplots(4, 3, figsize=(15, 13), sharex=True, layout="constrained")
    for ax, c in zip(axes.flat, acts):
        for model in models:
            for key, stage in model.keys:
                if key not in se.national:
                    continue
                ls, lw = ("--", 1.0) if stage == "pre" else ("-", 1.5)
                ax.plot(x, se.national[key][int(c)], color=model.color, ls=ls, lw=lw,
                        alpha=0.85 if stage == "pre" else 1.0)
        ax.axhline(0.0, color=INK, lw=0.7)
        ax.set_title(ge.ACT_JA[int(c)], fontsize=11, loc="left")
        _slot_axis(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("生成 − A*（pt）")
    handles = [Line2D([], [], color=m.color, lw=1.5, label=m.title) for m in models]
    handles += [Line2D([], [], color=INK, ls="--", lw=1.0, label="Pre-trained"),
                Line2D([], [], color=INK, lw=1.5, label="Fine-tuned")]
    ncol = len(handles) if rows is None else min(len(handles), 6)
    fig.legend(handles=handles, loc="outside lower center", ncol=ncol, frameon=False, fontsize=10)
    fig.suptitle("全国の時刻別行動者率の誤差（正 = 生成が多い）" + title, fontsize=14)
    return fig


def slot_wmape_panels(se: eo.SlotErrors, pop: npt.NDArray[np.float64], rows: list[ModelRow] | None = None,
                      title: str = "") -> Figure:
    """活動 1 つ = パネル 1 枚で、時刻別の wMAPE（eo.slot_wmape、28 群を人口で加重）を時刻に沿って描く

    破線 = Pre-trained、実線 = Fine-tuned、色 = モデル。縦軸は対数（A* の小さい時刻で値が桁違いに大きくなるため）。
    パネルの灰色の塗りは A* の全国曲線（右の軸、%）で、分母の大きさを示す

    Args:
        se: eo.slot_errors の戻り値
        pop: 28 群の日本の推定人口, (28,)
        rows: 描くモデル。None なら default_rows()
        title: 図のタイトルの後ろに足す文字（例: 組の名前）

    Returns:
        Figure
    """
    wm = eo.slot_wmape(se, pop)
    acts = list(eo.sc.st.Common)
    models = _present(rows, wm)
    x = np.arange(se.national_truth.shape[1])
    fig, axes = plt.subplots(4, 3, figsize=(15, 13), sharex=True, layout="constrained")
    for ax, c in zip(axes.flat, acts):
        twin = ax.twinx()
        twin.fill_between(x, 100.0 * se.national_truth[int(c)], color=ATUS_FILL, alpha=0.6, lw=0, zorder=0)
        twin.set_ylim(bottom=0.0)
        twin.tick_params(axis="y", labelsize=7, colors=ATUS_COLOR)
        twin.grid(visible=False)
        twin.spines["right"].set_visible(True)
        ax.set_zorder(twin.get_zorder() + 1)
        ax.patch.set_visible(False)
        for model in models:
            for key, stage in model.keys:
                if key not in wm:
                    continue
                ls, lw = ("--", 1.0) if stage == "pre" else ("-", 1.5)
                ax.plot(x, wm[key][int(c)], color=model.color, ls=ls, lw=lw,
                        alpha=0.85 if stage == "pre" else 1.0)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(ge.ACT_JA[int(c)], fontsize=11, loc="left")
        _slot_axis(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("wMAPE（対数）")
    handles = [Line2D([], [], color=m.color, lw=1.5, label=m.title) for m in models]
    handles += [Line2D([], [], color=INK, ls="--", lw=1.0, label="Pre-trained"),
                Line2D([], [], color=INK, lw=1.5, label="Fine-tuned"),
                Patch(color=ATUS_FILL, label="A* の全国曲線（右の軸、%）")]
    ncol = len(handles) if rows is None else min(len(handles), 6)
    fig.legend(handles=handles, loc="outside lower center", ncol=ncol, frameon=False, fontsize=10)
    fig.suptitle("時刻別の wMAPE（Σ_d π_d |生成 − A*| ÷ Σ_d π_d A*、28 群を日本の推定人口で加重）" + title, fontsize=14)
    return fig


def group_slot_heatmaps(se: eo.SlotErrors, activity: int, rows: list[ModelRow] | None = None,
                        title: str = "") -> Figure:
    """1 つの活動の群別の誤差（生成 − A*、pt）を、群 × スロットの色の表で描く

    行 = モデル、列 = Pre-trained / Fine-tuned、最後の行に SA。赤 = 生成が多い、青 = 少ない。色の目盛りは
    全パネルで共通（絶対値の最大で左右対称）。横線は男女の境目

    Args:
        se: eo.slot_errors の戻り値
        activity: 活動の番号（sc.st.Common の値）
        rows: 描くモデル。None なら default_rows()。SA の行があれば最後に SA を置く。Pre を持たない行は Fine だけ
        title: 図のタイトルの後ろに足す文字（例: 組の名前）

    Returns:
        Figure
    """
    present = _present(rows, se.group)
    models = [m for m in present if not m.is_sa]
    has_sa = any(m.is_sa for m in present)
    keys = [key for model in models for key, _ in model.keys if key in se.group] + (["sa"] if has_sa else [])
    lim = max(float(np.nanmax(np.abs(se.group[key][:, activity]))) for key in keys)
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
    nrows = len(models) + (1 if has_sa else 0)
    fig, axes = plt.subplots(nrows, 2, figsize=(14, 3.6 * nrows), sharex=True, sharey=True, squeeze=False,
                             layout="constrained")
    n_groups = se.a_star.shape[0]
    ylabels = [group_label(d) for d in range(n_groups)]
    im = None
    for r, model in enumerate(models):
        if model.key_of("pre") is None:          # Pre の無い行（P07 γ > 0 など）：左を消し、目盛りを右と上へ移す
            axes[r, 0].set_visible(False)
            axes[r, 1].tick_params(labelleft=True)
            if r > 0:
                axes[r - 1, 0].tick_params(labelbottom=True)
        for key, stage in model.keys:
            ax = axes[r, mp.STAGES.index(stage)]
            im = ax.imshow(se.group[key][:, activity], cmap="RdBu_r", norm=norm, aspect="auto",
                           interpolation="nearest")
            ax.set_title(f"{model.title} {ge.STAGE_LABELS[stage]}", fontsize=10, loc="left")
    if has_sa:
        ax = axes[-1, 0]
        im = ax.imshow(se.group["sa"][:, activity], cmap="RdBu_r", norm=norm, aspect="auto", interpolation="nearest")
        ax.set_title("SA", fontsize=10, loc="left")
        axes[-1, 1].set_visible(False)
        axes[-2, 1].tick_params(labelbottom=True)
    for ax in axes.flat:
        if not ax.get_visible():
            continue
        ax.set_yticks(range(n_groups), ylabels, fontsize=6)
        _slot_axis(ax)
        ax.axhline(n_groups / 2 - 0.5, color=INK, lw=0.8)   # 男女の境目（d = 0〜13 が男、14〜27 が女）
        ax.grid(visible=False)
    if im is not None:
        fig.colorbar(im, ax=axes, shrink=0.3, label="生成 − A*（pt）")
    fig.suptitle(f"群別の時刻別行動者率の誤差：{ge.ACT_JA[activity]}（赤 = 生成が多い、青 = 少ない）{title}", fontsize=13)
    return fig


# ------------------------------------------------------------
# Pre-trained → Fine-tuned の変化（eo.pre_fine_change の戻り値から描く）
# ------------------------------------------------------------
CHANGE_COLORS: dict[str, str] = {"良い向き": "#257de0", "悪い向き": "#ec4647", "同じ": "#c2c2c2"}


def pre_fine_count_bars(chg: pd.DataFrame) -> Figure:
    """分類ごとに、Fine − Pre が良い向き・悪い向き・同じだった指標の数を、モデルごとの積み上げ横棒にする

    向きの無い指標（向き = —）は数えない。棒の中の数字が指標の数

    Args:
        chg: eo.pre_fine_change の戻り値

    Returns:
        Figure
    """
    sub = chg.loc[chg["向き"] != "—"]
    cats = [c for c in eo.CATEGORIES if c in set(sub["分類"])]
    models = [ge.MODEL_LABELS[m] for m in mp.ARMS if ge.MODEL_LABELS[m] in set(sub["モデル"])]
    ncols = 2
    nrows = math.ceil(len(cats) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.6 * ncols, 2.6 * nrows), squeeze=False,
                             layout="constrained")
    for ax, cat in zip(axes.flat, cats):
        cnt = (sub.loc[sub["分類"] == cat].groupby(["モデル", "向き"]).size().unstack(fill_value=0)
               .reindex(index=models, columns=list(CHANGE_COLORS), fill_value=0))
        left = np.zeros(len(models))
        for kind, col in CHANGE_COLORS.items():
            v = cnt[kind].to_numpy(dtype=np.float64)
            ax.barh(range(len(models)), v, left=left, color=col, height=0.7)
            for i, (x0, w) in enumerate(zip(left, v, strict=True)):
                if w > 0:
                    ax.text(x0 + w / 2, i, f"{int(w)}", ha="center", va="center", fontsize=8,
                            color="#191919" if kind == "同じ" else "white")
            left += v
        ax.set_yticks(range(len(models)), models, fontsize=9)
        ax.set_ylim(len(models) - 0.5, -0.5)
        ax.set_title(textwrap.fill(cat, 30), fontsize=10, loc="left")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", visible=False)
    for ax in axes.flat[len(cats):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("指標の数")
    handles = [Patch(color=c, label=k) for k, c in CHANGE_COLORS.items()]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=10)
    fig.suptitle("Pre-trained → Fine-tuned で指標が動いた向き（向きの無い指標は除く）", fontsize=13)
    return fig


def pre_fine_heatmap(chg: pd.DataFrame, category: str, models: list[str] | None = None) -> Figure:
    """1 つの分類の指標 × モデルの Fine − Pre を色の表にする

    色 = 向きつきの相対変化 min(|Fine − Pre| ÷ |Pre − 理想|, 1)。理想は、小さいほど良い指標（lower・abs_lower）で 0、
    大きいほど良い指標（higher。今はルールを満たす日の割合だけ）で 1。「Pre と理想の距離のうち、どれだけ動いたか」
    を表す。青 = 良い向き、赤 = 悪い向き、灰色 = 向きの無い指標。セルの数字は Fine − Pre（指標の単位のまま）

    Note:
        Pre がもともと理想に近い指標（例：時刻が定まらない人の割合の差）は、小さな変化でも ±1 で頭打ちになる。
        絶対的な大きさはセルの数字で読む

    Args:
        chg: eo.pre_fine_change の戻り値
        category: 分類（eo.CATEGORIES のどれか）
        models: 列に並べるモデルの名前の順。None なら mp.ARMS の順（ge.MODEL_LABELS）

    Returns:
        Figure
    """
    sub = chg.loc[chg["分類"] == category]
    labels = [s.label for s in eo.METRICS if s.category == category and s.label in set(sub["指標"])]
    order = [ge.MODEL_LABELS[m] for m in mp.ARMS] if models is None else models
    models = [m for m in order if m in set(sub["モデル"])]
    diff = sub.pivot(index="指標", columns="モデル", values="Fine − Pre").reindex(index=labels, columns=models)
    pre = sub.pivot(index="指標", columns="モデル", values="Pre-trained").reindex(index=labels, columns=models)
    kind = sub.pivot(index="指標", columns="モデル", values="向き").reindex(index=labels, columns=models)
    ideal = np.array([1.0 if eo.metric_by_label(lab).direction == "higher" else 0.0 for lab in labels])
    d = diff.to_numpy(dtype=np.float64)
    gap = np.abs(pre.to_numpy(dtype=np.float64) - ideal[:, None])
    rel = np.minimum(np.divide(np.abs(d), gap, out=np.ones_like(d), where=gap > 0), 1.0)
    sign = np.where(kind.to_numpy() == "良い向き", 1.0, np.where(kind.to_numpy() == "悪い向き", -1.0, np.nan))
    score = rel * sign
    score[kind.to_numpy() == "同じ"] = 0.0

    fig, ax = plt.subplots(figsize=(1.3 * len(models) + 4.6, 0.42 * len(labels) + 1.8), layout="constrained")
    im = ax.imshow(score, cmap="RdBu", vmin=-1.0, vmax=1.0, aspect="auto")
    for i in range(score.shape[0]):
        for j in range(score.shape[1]):
            if math.isnan(d[i, j]):
                continue
            if math.isnan(score[i, j]):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, color="#ececec", zorder=0.5))
            dark = not math.isnan(score[i, j]) and abs(score[i, j]) > 0.6
            ax.text(j, i, f"{d[i, j]:+.3g}", ha="center", va="center", fontsize=8,
                    color="white" if dark else "#191919")
    ax.set_xticks(range(len(models)), models, fontsize=9)
    ax.set_yticks(range(len(labels)), [textwrap.shorten(s, 40, placeholder="…") for s in labels], fontsize=8.5)
    ax.tick_params(length=0)
    ax.grid(visible=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01, label="|Fine − Pre| ÷ |Pre − 理想|（青 = 良い、赤 = 悪い）")
    ax.set_title(f"{category}：Fine − Pre（灰色 = 向きの無い指標）", fontsize=12, loc="left")
    return fig
