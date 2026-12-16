"""
eval_candidates.py
==================
候補モデル P01〜P08 を、LSTM・GRU・SA と同じ評価（eval_overview の一覧表）で比べる（2026-12-06 のユーザー決定）。
notebooks/eval_candidates/eval_candidates.ipynb から呼ぶ。表は eval_overview.py の関数をそのまま使い、
ここには候補モデル用の図と、P07 の学習の記録・P06 の種の幅を読む関数だけを置く。

比べる手法は group_eval_data.CANDIDATE_METHODS（種 42）:
    LSTM・GRU の Pre-trained / Fine-tuned、SA、P01 RCGAN（critic の幅 64）、P02 C-RNN-GAN（= P07 の B）、
    P03 TimeGAN（教師ありの項なし・あり）、P06 Attention RNN（2 つの再帰の層 × 3 つの注意）、
    P04（BCE・WGAN × critic の幅 128・64）、
    P07（A：LSTM を写した生成器、C：adv、§3-C：fm、D：pf。γ = 0.001・0.01・0.1・1）、
    P08（Attn-LSTM additive に L_agg^ω と Gradient Norm Balancing α = 0.3、2026-12-08）

★Pre-trained が別の Arm と同じ手法（P03 の教師あり、P07 の γ > 0、P08）は、図の白抜きの丸に元の Arm の Pre-trained を
  描く（PRE_OF）。表では Fine-tuned の列だけが出る

データフロー:

```mermaid
flowchart TD
    CM["ge.CANDIDATE_METHODS"] --> BO["build(seed)<br/>= eo.build_overview(seed, methods=CANDIDATE_METHODS)"]
    BO --> TB["ov.table（縦持ち）"]
    TB --> CP["candidate_panels(table, keys, title)<br/>行 = 手法、白抜き = Pre、塗り = Fine"]
    TB --> GT["gamma_table(table, keys)<br/>P07 の γ ごとの値"]
    GT --> GC["gamma_curves(table, keys, title)"]
    HC["outputs/checkpoints/{stem}/history.csv"] --> LH["load_histories(seed)<br/>Arm のキー → 1 step ごとの記録"]
    LH --> GP["gradient_panels(histories)<br/>cos・勾配の大きさの比・rate_mse"]
    SC["data/processed/aggregates/{stem}.csv（種 42〜46）"] --> SS["seed_spread(names, seeds)<br/>model・seed・stage・metric・value"]
    SS --> SP["seed_panels(spread, keys)"]
    TB --> AH["method_activity_heatmap(table, methods, prefix, title)<br/>行 = 手法、列 = 12 活動"]
    TB --> G3["g3_share_bars(table, methods)"]
    TB --> PC["eo.pre_fine_change(table, model_labels=CANDIDATE_LABELS)"]
    PC --> PB["pre_fine_count_bars(chg)"]
    RW["rows()"] --> MR["model_rows(borrow_pre)<br/>eop.ModelRow の list"]
    MR --> GR["group_rows(name)<br/>PANEL_GROUPS の 1 組"]
    MR --> UM["us_jp_models()<br/>縮み率の行"]
    GR --> EOP["eop / ugp の図（rows=…）"]
    MR --> EOP
    SE["eo.slot_errors(...)<br/>se.national_truth・se.national"] --> NR["national_rate_panels(se, rows, title)<br/>全国の時刻別行動者率（%）"]
    GR --> NR
    RN["outputs/generated/{stem}_rates.npz（種 42〜46）"] --> SN["seed_national_rates(arm, stage, seeds)<br/>(種, 12, 96) %"]
    SN -- "帯" --> NR
```
"""
from __future__ import annotations

import dataclasses
import math
import textwrap
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator, NullFormatter

import eval_overview as eo
import eval_overview_plots as eop

ge = eo.ge
mp = ge.mp
sc = eo.sc
aa: Any = sc._load("stage2_adapter_adversarialft", sc.MODEL_ADAPTERS["advft_gan_adv"])

TABLE_NAME = "eval_candidates"          # outputs/eval_overview/eval_candidates_seed{種}.csv

# ------------------------------------------------------------
# 手法の並びと色
# ------------------------------------------------------------
# Pre-trained が別の Arm と同じ手法 → その Pre-trained の method key
PRE_OF: dict[str, str] = {
    "timegan_sup": "timegan_pre",
    "attn_lstm_omega_gnb0.3": "attn_lstm_pre",
    "tf_ar_omega_gnb0.3": "tf_ar_pre",
    **{k: "advft_gan_none_pre" for k in mp.CANDIDATE_ARMS if k.startswith(("advft_gan_adv_", "advft_gan_fm_"))},
    **{k: "advft_pf_none_pre" for k in mp.CANDIDATE_ARMS if k.startswith("advft_pf_pf_")},
}

# 系統の色。行の名前で手法を見分けるので、色は系統をまとめる補助（dataviz の参照パレットの 1〜3 は
# validate_palette.js --pairs all で合格、2026-12-06。P08 の 7 番の紫は未検証、2026-12-08。P09 の #d6336c も未検証、2026-12-12）。基準（LSTM・GRU・SA）は文字の色
FAMILY_COLORS: dict[str, str] = {"基準": "#191919", "GAN 系（P01〜P04）": "#f47230", "P06 Attention": "#00b894",
                                 "P07 敵対的損失": "#257de0", "P08 損失の改良": "#6a4ce2",
                                 "P09 Transformer": "#d6336c"}
INK = eop.INK
TRUTH_COLOR = "#a6a6a6"                 # A* の太線（LSTM の基準の黒い細線と、太さと色で分ける）
ATUS_COLOR = eop.ATUS_COLOR
BASE_COLOR = eop.BASE_COLOR
# P07 の 3 つの敵対的損失（参照パレットの 1〜3）と、γ の順序の色（参照パレットの青の段 250・400・550・650）
MODE_COLORS: dict[str, str] = {"adv": "#257de0", "fm": "#f47230", "pf": "#00b894"}
MODE_LABELS: dict[str, str] = {"adv": "C adv（識別器を更新）", "fm": "§3-C fm（識別器を固定）",
                               "pf": "D pf（隠れ状態の識別器）"}
GAMMAS: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0)
GAMMA_COLORS: tuple[str, ...] = ("#84b9f3", "#338ced", "#1b64be", "#0f4a96")


def family_of(arm: str) -> str:
    """Arm のキー（SA は "sa"）→ 系統の名前（FAMILY_COLORS のキー）"""
    if arm in ("lstm", "gru_minimal", "sa"):
        return "基準"
    if arm == "attn_lstm_omega_gnb0.3":
        return "P08 損失の改良"
    if arm.startswith("tf_ar"):
        return "P09 Transformer"
    if arm.startswith("attn_"):
        return "P06 Attention"
    if arm.startswith("advft_") and arm != "advft_gan_none":
        return "P07 敵対的損失"
    return "GAN 系（P01〜P04）"


def rows() -> list[tuple[str, str, str, str]]:
    """candidate_panels の行（上から）。(行の名前, Pre の method key, Fine の method key, 系統)

    Note:
        SA は Pre/Fine を持たないので、Pre・Fine の両方に "sa" を入れる（_draw_rows でひし形 1 つにする）
    """
    out: list[tuple[str, str, str, str]] = []
    for arm, label in ge.CANDIDATE_LABELS.items():
        pre = f"{arm}_pre" if "pre" in mp.arm_of(arm).stages else PRE_OF[arm]
        out.append((label, pre, f"{arm}_fine", family_of(arm)))
        if arm == "gru_minimal":
            out.append(("SA", "sa", "sa", "基準"))
    return out


def build(seed: int = sc.SEED, with_atus: bool = True) -> eo.Overview:
    """候補モデルの一覧表（eo.build_overview に CANDIDATE_METHODS を渡す）"""
    return eo.build_overview(seed, with_atus, methods=ge.CANDIDATE_METHODS)


def show_table(ov: eo.Overview, category: str) -> pd.DataFrame:
    """1 つの分類の 行 指標 × 列 手法 の表（列は CANDIDATE_METHODS の順）"""
    return eo.wide(ov.table, category, methods=ov.methods)


# ------------------------------------------------------------
# 図 1：指標ごとのパネル（行 = 手法）
# ------------------------------------------------------------
def _draw_rows(ax: Axes, values: eop.Values, key: str, log: bool, baseline: float | None) -> tuple[bool, bool]:
    """1 つの指標のパネル。行ごとに Pre（白抜き）→ Fine（塗り）の矢印、SA はひし形

    Returns:
        (ATUS の破線を引いたか, 基準の点線を引いたか)
    """
    rr = rows()
    for i, (_, pre, fine, fam) in enumerate(rr):
        c = FAMILY_COLORS[fam]
        if pre == "sa":
            ax.scatter([values.get(("sa", key), math.nan)], [i], s=40, marker="D", color=c,
                       edgecolors="white", linewidths=1.2, zorder=3)
            continue
        x0, x1 = values.get((pre, key), math.nan), values.get((fine, key), math.nan)
        if not (math.isnan(x0) or math.isnan(x1)) and x0 != x1:
            ax.annotate("", xy=(x1, i), xytext=(x0, i),
                        arrowprops={"arrowstyle": "-|>", "color": c, "lw": 1.0, "shrinkA": 3, "shrinkB": 3})
        ax.scatter([x0], [i], s=36, facecolors="white", edgecolors=c, linewidths=1.5, zorder=3)
        ax.scatter([x1], [i], s=36, color=c, edgecolors="white", linewidths=1.0, zorder=4)
    atus = values.get((eo.ATUS_KEY, key), math.nan)
    has_atus = not math.isnan(atus)
    if has_atus:
        ax.axvline(atus, color=ATUS_COLOR, ls="--", lw=1.0, zorder=1)
    has_base = baseline is not None
    if baseline is not None:
        ax.axvline(baseline, color=BASE_COLOR, ls=":", lw=1.0, zorder=1)
    if log:
        ax.set_xscale("log")
    ax.set_ylim(len(rr) - 0.5, -0.5)
    ax.grid(axis="x", color="#ececec", lw=0.6)
    ax.tick_params(axis="both", labelsize=7, colors=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return has_atus, has_base


def candidate_panels(table: pd.DataFrame, keys: list[str], title: str, ncols: int = 3,
                     log_keys: tuple[str, ...] = (), wrap: int = 22) -> Figure:
    """指標 1 つ = パネル 1 枚で、候補モデル（行）の値を並べる。値が全手法で同じ指標・値の無い指標は描かない

    Args:
        table: build(seed).table
        keys: 並べる指標の key（eo.METRICS の key）
        title: 図のタイトル
        ncols: 1 行のパネルの数
        log_keys: 横軸を対数にする指標
        wrap: パネルの見出しを折り返す文字数

    Returns:
        Figure
    """
    values = eop._value_lookup(table)
    rr = rows()
    method_keys = {k for _, pre, fine, _ in rr for k in (pre, fine)}
    shown = [k for k in keys
             if len({round(v, 12) for mk in method_keys if not math.isnan(v := values.get((mk, k), math.nan))}) > 1]
    nrows = max(1, math.ceil(len(shown) / ncols))
    height = 0.2 * len(rr) + 0.9
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols + 2.2, height * nrows + 0.8), layout="constrained",
                             squeeze=False, sharey=True)
    has_atus = has_base = False
    for ax, key in zip(axes.flat, shown, strict=False):
        a, b = _draw_rows(ax, values, key, log=key in log_keys, baseline=eop._default_baseline(key))
        has_atus, has_base = has_atus or a, has_base or b
        ax.set_title(textwrap.fill(eo.metric_by_key(key).label, wrap), fontsize=8.5, loc="left")
    for ax in list(axes.flat)[len(shown):]:
        ax.set_visible(False)
    for row_axes in axes:
        row_axes[0].set_yticks(range(len(rr)), [r[0] for r in rr], fontsize=7.5)
    handles: list[Line2D] = [
        Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK, markersize=6,
               markeredgewidth=1.5, label="Pre-trained"),
        Line2D([], [], marker="o", ls="", color=INK, markersize=6, label="Fine-tuned"),
        *[Line2D([], [], marker="s", ls="", color=c, markersize=6, label=f) for f, c in FAMILY_COLORS.items()],
    ]
    if has_atus:
        handles.append(Line2D([], [], color=ATUS_COLOR, ls="--", lw=1.0, label="ATUS 平日（目盛り）"))
    if has_base:
        handles.append(Line2D([], [], color=BASE_COLOR, ls=":", lw=1.0, label="基準（0 または 1）"))
    fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 5), frameon=False, fontsize=8.5)
    fig.suptitle(title, fontsize=12)
    return fig


# ------------------------------------------------------------
# 図 2：P07 の γ ごとの値
# ------------------------------------------------------------
def _p07_keys(mode: str) -> list[tuple[float, str]]:
    """敵対的損失 mode の (γ, Fine の method key)。γ = 0 は同じ始め方の none"""
    zero = "advft_pf_none_fine" if mode == "pf" else "advft_gan_none_fine"
    arm = {"adv": "advft_gan_adv", "fm": "advft_gan_fm", "pf": "advft_pf_pf"}[mode]
    return [(0.0, zero), *[(g, f"{arm}_gam{g:g}_fine") for g in GAMMAS]]


def gamma_table(table: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """P07 の γ ごとの値（列 敵対的損失・γ・指標・値。γ = 0 は同じ始め方の none の Fine-tuned）

    Args:
        table: build(seed).table
        keys: 指標の key

    Returns:
        縦持ちの DataFrame
    """
    values = eop._value_lookup(table)
    out = [{"敵対的損失": mode, "γ": g, "指標": key, "値": values.get((mk, key), math.nan)}
           for mode in MODE_COLORS for g, mk in _p07_keys(mode) for key in keys]
    return pd.DataFrame(out)


def gamma_curves(table: pd.DataFrame, keys: list[str], title: str, ncols: int = 3, wrap: int = 24) -> Figure:
    """指標 1 つ = パネル 1 枚で、P07 の 3 つの敵対的損失の値を γ に沿って描く

    Note:
        横軸は γ = 0・0.001・0.01・0.1・1 を等間隔に置く（0 以外は対数で等間隔なのと同じ）。
        破線は LSTM の Fine-tuned、点線は ATUS 平日（目盛り、値のある指標だけ）

    Args:
        table: build(seed).table
        keys: 指標の key
        title: 図のタイトル
        ncols: 1 行のパネルの数
        wrap: パネルの見出しを折り返す文字数

    Returns:
        Figure
    """
    values = eop._value_lookup(table)
    nrows = max(1, math.ceil(len(keys) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.5 * nrows + 0.8), layout="constrained",
                             squeeze=False)
    xs = np.arange(len(GAMMAS) + 1)
    for ax, key in zip(axes.flat, keys, strict=False):
        for mode, color in MODE_COLORS.items():
            ys = [values.get((mk, key), math.nan) for _, mk in _p07_keys(mode)]
            ax.plot(xs, ys, color=color, lw=2.0, marker="o", markersize=5, markeredgecolor="white", label=mode)
        lstm = values.get(("lstm_fine", key), math.nan)
        if not math.isnan(lstm):
            ax.axhline(lstm, color="#191919", ls="--", lw=1.0)
        atus = values.get((eo.ATUS_KEY, key), math.nan)
        if not math.isnan(atus):
            ax.axhline(atus, color=ATUS_COLOR, ls=":", lw=1.0)
        ax.set_xticks(xs, ["0", *[f"{g:g}" for g in GAMMAS]], fontsize=7.5)
        ax.set_xlabel("γ", fontsize=8, color=INK)
        ax.tick_params(axis="y", labelsize=7.5, colors=INK)
        ax.grid(axis="y", color="#ececec", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(textwrap.fill(eo.metric_by_key(key).label, wrap), fontsize=8.5, loc="left")
    for ax in list(axes.flat)[len(keys):]:
        ax.set_visible(False)
    handles = [Line2D([], [], color=c, lw=2.0, marker="o", label=MODE_LABELS[m]) for m, c in MODE_COLORS.items()]
    handles += [Line2D([], [], color="#191919", ls="--", lw=1.0, label="LSTM Fine-tuned"),
                Line2D([], [], color=ATUS_COLOR, ls=":", lw=1.0, label="ATUS 平日（目盛り）")]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=8.5)
    fig.suptitle(title, fontsize=12)
    return fig


# ------------------------------------------------------------
# 図 3：P07 の学習の記録（勾配の向きと大きさ）
# ------------------------------------------------------------
def history_path(arm: str, seed: int = sc.SEED) -> Path:
    """P07 の Arm の history.csv（stage2_common.run_dir と同じ名前。SQUID から写した場所）"""
    a = mp.arm_of(arm)
    model = mp.adapter_name(arm)
    start, _ = aa.CONFIGS[model]
    stem = f"{sc.STEM_HEAD}_{model}{aa.stage1_tag_of(start)}{a.settings.variant_tag(a.train_device)}_seed{seed}_all"
    return sc.CKPT_ROOT / stem / "history.csv"


def load_histories(seed: int = sc.SEED) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """P07 の Arm（γ = 0 の none を含む）の 1 step ごとの記録を読む

    Returns:
        (Arm のキー → 記録, 無くて飛ばした Arm のキー)
    """
    out: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    for arm in mp.CANDIDATE_ARMS:
        if not arm.startswith("advft_"):
            continue
        path = history_path(arm, seed)
        if path.exists():
            out[arm] = pd.read_csv(path)
        else:
            missing.append(arm)
    return out, missing


HISTORY_ROWS: tuple[tuple[str, str, bool], ...] = (
    ("cos_agg_adv", "cos(g_agg, γ·g_adv)", False),
    ("cos_agg_pre", "cos(g_agg, λ·g_pre)", False),
    ("adv_ratio", "‖γ·g_adv‖ ÷ ‖g_agg‖", True),
    ("rate_mse", "学習中のバッチの rate_mse", True),
)


def gradient_panels(histories: dict[str, pd.DataFrame], window: int = 25) -> Figure:
    """P07 の学習の記録。行 = 量（HISTORY_ROWS）、列 = 敵対的損失、線 = γ（薄い青 → 濃い青）

    Note:
        1 step ごとの値は揺れが大きいので、直前 window step の移動平均を描く。
        rate_mse の行だけ、γ = 0（none）を灰色の線で重ねる

    Args:
        histories: load_histories の 1 つ目の戻り値
        window: 移動平均の幅（step）

    Returns:
        Figure
    """
    fig, axes = plt.subplots(len(HISTORY_ROWS), len(MODE_COLORS), figsize=(11, 2.3 * len(HISTORY_ROWS) + 0.8),
                             layout="constrained", squeeze=False, sharex=True, sharey="row")
    zero_of = {"adv": "advft_gan_none", "fm": "advft_gan_none", "pf": "advft_pf_none"}
    arm_of = {"adv": "advft_gan_adv", "fm": "advft_gan_fm", "pf": "advft_pf_pf"}
    for j, mode in enumerate(MODE_COLORS):
        for i, (col, label, log) in enumerate(HISTORY_ROWS):
            ax = axes[i, j]
            if col == "rate_mse" and zero_of[mode] in histories:
                h = histories[zero_of[mode]]
                ax.plot(h["step"], h[col].rolling(window, min_periods=1).mean(), color=ATUS_COLOR, lw=1.5)
            for g, color in zip(GAMMAS, GAMMA_COLORS, strict=True):
                h = histories.get(f"{arm_of[mode]}_gam{g:g}")
                if h is None or col not in h:
                    continue
                ax.plot(h["step"], h[col].rolling(window, min_periods=1).mean(), color=color, lw=1.5)
            if not log:
                ax.axhline(0.0, color=BASE_COLOR, ls=":", lw=1.0)
            else:
                ax.set_yscale("log")
                ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(labelsize=7.5, colors=INK)
            ax.grid(color="#ececec", lw=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if j == 0:
                ax.set_ylabel(label, fontsize=8)
            if i == 0:
                ax.set_title(MODE_LABELS[mode], fontsize=9, loc="left")
            if i == len(HISTORY_ROWS) - 1:
                ax.set_xlabel("step", fontsize=8, color=INK)
    handles = [Line2D([], [], color=c, lw=1.5, label=f"γ={g:g}") for g, c in zip(GAMMAS, GAMMA_COLORS, strict=True)]
    handles.append(Line2D([], [], color=ATUS_COLOR, lw=1.5, label="γ=0（rate_mse の行だけ）"))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=8.5)
    fig.suptitle(f"P07 の学習の記録（直前 {window} step の移動平均）", fontsize=12)
    return fig


# ------------------------------------------------------------
# 図 3.11b：全国の時刻別行動者率（誤差でなく率そのもの、2026-12-08）
# ------------------------------------------------------------
BAND_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)


def seed_national_rates(arm: str, stage: str, seeds: tuple[int, ...] = BAND_SEEDS) -> np.ndarray | None:
    """種ごとの全国の時刻別行動者率（%）。保存済みの *_rates.npz を日本の推定人口で畳む

    Args:
        arm: Arm のキー
        stage: "pre" / "fine"
        seeds: 種

    Returns:
        (種, 12, 96) の %。どれかの種の *_rates.npz が手元に無ければ None（帯を描かない）
    """
    tgt = sc.st.load_stula_targets()
    adapter = sc.load_adapter(mp.adapter_name(arm), sc.SEED, "cpu")
    out = []
    for seed in seeds:
        path = sc.RATES_DIR / f"{mp.arm_stem(adapter, arm, stage, seed)}_rates.npz"
        if not path.exists():
            return None
        with np.load(path) as z:
            rates = np.asarray(z["rates"], dtype=np.float64)
        out.append(100.0 * np.asarray(sc.cur.weighted_slot_rates(rates, tgt), dtype=np.float64))
    return np.stack(out)


def national_rate_panels(se: eo.SlotErrors, rows: list[eop.ModelRow], title: str = "",
                         band_seeds: tuple[int, ...] = BAND_SEEDS) -> Figure:
    """全国の時刻別行動者率（%）を、教師 A* と重ねて活動 1 つ = パネル 1 枚で描く

    灰色の太線 = A*（モデルの線の下に描く）、破線 = Pre-trained、実線 = Fine-tuned（どちらも種 42）、色 = モデル。Fine-tuned の帯は
    band_seeds の最小〜最大で、全種の *_rates.npz が手元にあるモデルだけに描く

    Args:
        se: eo.slot_errors の戻り値（種 42 の誤差。率 = A* + 誤差 ÷ 100）
        rows: 描くモデル（group_rows(name) など）
        title: 図のタイトルの後ろに足す文字（例: 組の名前）
        band_seeds: 帯に使う種。空なら帯を描かない

    Returns:
        Figure
    """
    truth = 100.0 * se.national_truth                                         # (12, 96) %
    x = np.arange(truth.shape[1])
    bands: dict[str, np.ndarray] = {}
    if band_seeds:
        for row in rows:
            key = row.key_of("fine")
            if key is not None and key in se.national:
                band = seed_national_rates(row.name, "fine", band_seeds)
                if band is not None:
                    bands[row.name] = band
    fig, axes = plt.subplots(4, 3, figsize=(15, 13), sharex=True, layout="constrained")
    for c, ax in enumerate(axes.flat):
        ax.plot(x, truth[c], color=TRUTH_COLOR, lw=3.5, solid_capstyle="round", zorder=2)
        for row in rows:
            for key, stage in row.keys:
                if key not in se.national:
                    continue
                pre = stage == "pre"
                ax.plot(x, truth[c] + se.national[key][c], color=row.color, ls="--" if pre else "-",
                        lw=1.0 if pre else 1.5, alpha=0.85 if pre else 1.0, zorder=4)
            if row.name in bands:
                ax.fill_between(x, bands[row.name][:, c].min(0), bands[row.name][:, c].max(0), color=row.color,
                                alpha=0.15, lw=0, zorder=3)
        ax.set_title(ge.ACT_JA[c], fontsize=11, loc="left")
        ax.set_ylim(bottom=0)
        ax.set_xticks(eop.SLOT_TICKS, eop.SLOT_TICK_LABELS)
        ax.set_xlim(-0.5, 95.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("行動者率（%）")
    handles: list[Any] = [Line2D([], [], color=TRUTH_COLOR, lw=3.5, label="A*（日本の公表値）")]
    handles += [Line2D([], [], color=r.color, lw=1.5, label=r.title) for r in rows
                if any(k in se.national for k, _ in r.keys)]
    handles += [Line2D([], [], color=INK, ls="--", lw=1.0, label="Pre-trained"),
                Line2D([], [], color=INK, lw=1.5, label="Fine-tuned")]
    if bands:
        handles.append(Patch(color=INK, alpha=0.25, label=f"帯：種 {band_seeds[0]}〜{band_seeds[-1]} の最小〜最大"))
    fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 5), frameon=False, fontsize=10)
    fig.suptitle("全国の時刻別行動者率" + title, fontsize=14)
    return fig


# ------------------------------------------------------------
# 図 3.11c：全国の時刻別行動者率を 2 つの縦軸で（ATUS つき、2026-12-09）
# ------------------------------------------------------------
STULA_LINE_COLOR = "#191919"            # 社会生活基本調査（A*）の太い黒線
DUAL_AXIS_MODELS: tuple[str, ...] = ("lstm", "gru_minimal", "attn_lstm_omega_gnb0.3")
DUAL_AXIS_TITLES: dict[str, str] = {"attn_lstm_omega_gnb0.3": "新手法"}   # Pre = P06、Fine = P08
RIGHT_AXIS_ALPHA = 0.3                  # 右軸（0〜100%）に重ねる線の濃さ


def dual_axis_rows() -> list[eop.ModelRow]:
    """2 軸の図に描くモデルの行：LSTM・GRU・P06＋08（Pre = attn_lstm_pre、Fine = P08）

    Returns:
        行の list（色は GROUP_PALETTE の順）
    """
    rows = pick_rows(DUAL_AXIS_MODELS, borrow_pre=True)
    return [dataclasses.replace(r, title=DUAL_AXIS_TITLES.get(r.name, r.title)) for r in rows]


def national_rate_dual_axis_panels(se: eo.SlotErrors, rows: list[eop.ModelRow],
                                   atus_national: np.ndarray, title: str = "") -> Figure:
    """全国の時刻別行動者率（%）を、左右 2 つの縦軸で同じ線を 2 組ずつ描く（活動 1 つ = パネル 1 枚）

    左軸は活動ごとの目盛り（上限 = パネル内の全線の最大 × 1.05）、右軸は 0〜100% 固定。右軸の組は細く薄い線で、
    左軸の組の後ろに描く。線は下から 社会生活基本調査（A*、黒の太線）→ ATUS（灰の破線）→ Pre-trained（色の破線）
    → Fine-tuned（色の実線）の順に重ねる。モデルはすべて種 42。種の帯は描かない

    Args:
        se: eo.slot_errors の戻り値（率 = A* + 誤差 ÷ 100）
        rows: 描くモデル（dual_axis_rows() など）
        atus_national: ATUS の全国曲線（群内 TUFINLWGT・群間は日本の推定人口で加重）, (12, 96) の %
        title: 図のタイトルの後ろに足す文字

    Returns:
        Figure
    """
    truth = 100.0 * se.national_truth                                         # (12, 96) %
    x = np.arange(truth.shape[1])
    # 描く線：(率 (12, 96), 色, 線種, 左軸の太さ, 右軸の太さ, 左軸の zorder)
    lines: list[tuple[np.ndarray, str, str, float, float, int]] = [
        (truth, STULA_LINE_COLOR, "-", 3.5, 1.2, 2),
        (np.asarray(atus_national, dtype=np.float64), eop.ATUS_COLOR, "--", 1.5, 0.8, 3),
    ]
    for row in rows:
        for key, stage in row.keys:
            if key not in se.national:
                continue
            pre = stage == "pre"
            lines.append((truth + se.national[key], row.color, "--" if pre else "-",
                          1.0 if pre else 1.5, 0.6 if pre else 0.8, 4 if pre else 5))
    fig, axes = plt.subplots(4, 3, figsize=(15, 13), sharex=True, layout="constrained")
    for c, ax in enumerate(axes.flat):
        twin = ax.twinx()
        ax.set_zorder(twin.get_zorder() + 1)                                  # 左軸の線を右軸の線の前に出す
        ax.patch.set_visible(False)
        for rate, color, ls, lw_left, lw_right, z in lines:
            ax.plot(x, rate[c], color=color, ls=ls, lw=lw_left, solid_capstyle="round", zorder=z)
            twin.plot(x, rate[c], color=color, ls=ls, lw=lw_right, alpha=RIGHT_AXIS_ALPHA, zorder=z)
        top = max(float(np.nanmax(rate[c])) for rate, *_ in lines)
        ax.set_ylim(0, 1.05 * top if top > 0 else 1.0)
        twin.set_ylim(0, 100)
        twin.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(ge.ACT_JA[c], fontsize=11, loc="left")
        ax.set_xticks(eop.SLOT_TICKS, eop.SLOT_TICK_LABELS)
        ax.set_xlim(-0.5, 95.5)
        if c % axes.shape[1] == axes.shape[1] - 1:
            twin.set_ylabel("行動者率（%、0〜100）")
    for ax in axes[:, 0]:
        ax.set_ylabel("行動者率（%）")
    handles: list[Any] = [Line2D([], [], color=STULA_LINE_COLOR, lw=3.5, label="社会生活基本調査（A*）"),
                          Line2D([], [], color=eop.ATUS_COLOR, ls="--", lw=1.5, label="ATUS（日本の人口で加重）")]
    handles += [Line2D([], [], color=r.color, lw=1.5, label=r.title) for r in rows
                if any(k in se.national for k, _ in r.keys)]
    handles += [Line2D([], [], color=INK, ls="--", lw=1.0, label="Pre-trained"),
                Line2D([], [], color=INK, lw=1.5, label="Fine-tuned"),
                Line2D([], [], color=INK, lw=0.8, alpha=RIGHT_AXIS_ALPHA, label="薄い線：右軸（0〜100%）")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=10)
    fig.suptitle("全国の時刻別行動者率" + title, fontsize=14)
    return fig


# ------------------------------------------------------------
# 図 4：P06 の種の幅
# ------------------------------------------------------------
# 採点 CSV の名前の Stage 1 の印（adapter.stage1_tag と同じ。ckpt を読まずに CSV を引くため書いておく）
SEED_TAGS: dict[str, str] = {"lstm": "_time_learned_h64_wd0.01", "gru_minimal": "_time_learned_h64_wd0.01",
                             "attn_lstm": "_additive_h64_wd0.01", "attn_gru": "_additive_h64_wd0.01"}
SEED_LABELS: dict[str, str] = {"lstm": "LSTM", "gru_minimal": "GRU", "attn_lstm": "P06 Attn-LSTM additive",
                               "attn_gru": "P06 Attn-GRU additive"}


def seed_csv(name: str, seed: int, stage: str) -> Path:
    """種ごとの採点 CSV（stage は pre / fine。Fine は既定の設定 _lam0.01_cpu）"""
    variant = "" if stage == "pre" else sc.Stage2Settings().variant_tag("cpu")
    return sc.OUT_DIR / f"{sc.STEM_HEAD}_{name}{SEED_TAGS[name]}{variant}_seed{seed}_{mp.run_name(stage)}.csv"


def seed_spread(names: tuple[str, ...] = tuple(SEED_TAGS), seeds: tuple[int, ...] = (42, 43, 44, 45, 46)
                ) -> tuple[pd.DataFrame, list[str]]:
    """種ごとの採点 CSV の指標（source = csv と derived）を縦持ちで集める

    Returns:
        (列 model・seed・stage・metric・value の DataFrame, 無かった CSV の名前)
    """
    rows_: list[dict[str, Any]] = []
    missing: list[str] = []
    for name in names:
        for seed in seeds:
            for stage in mp.STAGES:
                path = seed_csv(name, seed, stage)
                if not path.exists():
                    missing.append(path.name)
                    continue
                vals = eo.csv_values(eo.load_scores(path))
                vals |= eo.derived_values(vals)
                rows_ += [{"model": name, "seed": seed, "stage": stage, "metric": k, "value": v}
                          for k, v in vals.items()]
    return pd.DataFrame(rows_), missing


def seed_summary(spread: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """モデル × 段 × 指標の、種の平均・最小・最大・本数"""
    sub = spread.loc[spread["metric"].isin(keys)]
    out = sub.groupby(["metric", "stage", "model"])["value"].agg(["mean", "min", "max", "count"]).reset_index()
    out["metric"] = pd.Categorical(out["metric"], categories=keys, ordered=True)
    out["model"] = pd.Categorical(out["model"], categories=list(SEED_LABELS), ordered=True)
    return out.sort_values(["metric", "stage", "model"]).reset_index(drop=True)


def seed_panels(spread: pd.DataFrame, keys: list[str], title: str, ncols: int = 3, wrap: int = 22) -> Figure:
    """指標 1 つ = パネル 1 枚。行 = モデル × 段、点 = 種、縦棒 = 種の平均

    Args:
        spread: seed_spread の 1 つ目の戻り値
        keys: 指標の key
        title: 図のタイトル
        ncols: 1 行のパネルの数
        wrap: パネルの見出しを折り返す文字数

    Returns:
        Figure
    """
    combos = [(m, s) for s in mp.STAGES for m in SEED_LABELS]
    nrows = max(1, math.ceil(len(keys) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols + 2.0, 2.6 * nrows + 0.8), layout="constrained",
                             squeeze=False, sharey=True)
    for ax, key in zip(axes.flat, keys, strict=False):
        for i, (model, stage) in enumerate(combos):
            v = spread.loc[(spread["model"] == model) & (spread["stage"] == stage) & (spread["metric"] == key),
                           "value"].to_numpy(dtype=np.float64)
            if len(v) == 0:
                continue
            color = FAMILY_COLORS[family_of(model)]
            face = "white" if stage == "pre" else color
            ax.scatter(v, np.full(len(v), i), s=30, facecolors=face, edgecolors=color, linewidths=1.3, zorder=3)
            ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=color, lw=2.0, zorder=2)
        ax.set_ylim(len(combos) - 0.5, -0.5)
        ax.grid(axis="x", color="#ececec", lw=0.6)
        ax.tick_params(labelsize=7.5, colors=INK)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(textwrap.fill(eo.metric_by_key(key).label, wrap), fontsize=8.5, loc="left")
    for ax in list(axes.flat)[len(keys):]:
        ax.set_visible(False)
    labels = [f"{SEED_LABELS[m]} {ge.STAGE_LABELS[s]}" for m, s in combos]
    for row_axes in axes:
        row_axes[0].set_yticks(range(len(combos)), labels, fontsize=7.5)
    handles = [Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK, markersize=6,
                      label="Pre-trained（種ごと）"),
               Line2D([], [], marker="o", ls="", color=INK, markersize=6, label="Fine-tuned（種ごと）"),
               Line2D([], [], color=INK, lw=2.0, label="種の平均")]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=8.5)
    fig.suptitle(title, fontsize=12)
    return fig


# ------------------------------------------------------------
# 図 5：手法 × 活動の色の表（活動ごとの指標）
# ------------------------------------------------------------
def _family_strip(ax: Axes, methods: list[ge.Method]) -> None:
    """色の表の左に置く、行ごとの系統の色の帯"""
    for i, m in enumerate(methods):
        ax.add_patch(Rectangle((0, i - 0.5), 1, 1, color=FAMILY_COLORS[family_of(m.model)], lw=0))
    ax.set_xlim(0, 1)
    ax.set_ylim(len(methods) - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks(range(len(methods)), [m.label for m in methods], fontsize=7)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def method_activity_heatmap(table: pd.DataFrame, methods: list[ge.Method], prefix: str, title: str,
                            diverging: bool = False, fmt: str = "{:.3f}", extra: tuple[tuple[str, str], ...] = (),
                            clip_quantile: float = 0.95) -> Figure:
    """活動ごとの指標（{prefix}{活動名}）を、行 手法 × 列 12 活動 の色の表にする（eop.activity_heatmap の行と列を
    入れ替え、48 手法が縦に並ぶようにしたもの）

    Note:
        値が 3 桁にわたる指標が多いので、1 色の濃淡は対数で塗る。符号つきの指標（diverging）は、|値| の
        clip_quantile 分位で色を頭打ちにする（TimeGAN などの大きな値で、ほかの手法の色が消えないように）。
        セルの数値はどちらも元の値

    Args:
        table: build(seed).table
        methods: 行に並べる手法（ov.methods）
        prefix: 指標の key の頭（例: "mae_"・"curve_bias_pt_"）
        title: 図のタイトル
        diverging: True なら 0 を中心に 2 色で塗る
        fmt: セルに書く数値の書式
        extra: 12 活動の右に足す列（(指標の key, 列の名前)、例: 全活動の wMAPE）
        clip_quantile: diverging のときの色の頭打ちの分位

    Returns:
        Figure
    """
    values = eop._value_lookup(table)
    acts = list(eo.sc.st.Common)
    cols = [(f"{prefix}{c.name}", ge.ACT_JA[int(c)]) for c in acts] + list(extra)
    mat = np.array([[values.get((m.key, k), math.nan) for k, _ in cols] for m in methods])
    finite = mat[np.isfinite(mat)]
    fig, (ax_s, ax) = plt.subplots(1, 2, figsize=(0.66 * len(cols) + 3.6, 0.24 * len(methods) + 1.8),
                                   width_ratios=[0.25, len(cols)], layout="constrained")
    _family_strip(ax_s, methods)
    if diverging:
        lim = float(np.quantile(np.abs(finite), clip_quantile))
        norm: Normalize = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
        cmap = "RdBu_r"
    else:
        positive = finite[finite > 0]
        norm = LogNorm(vmin=float(positive.min()), vmax=float(positive.max()))
        cmap = "Blues"
    im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, norm=norm, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if math.isnan(v):
                continue
            level = float(np.clip(norm(v), 0.0, 1.0))
            dark = abs(level - 0.5) > 0.32 if diverging else level > 0.6
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=5.8,
                    color="white" if dark else "#191919")
    for i in range(1, len(methods)):
        if family_of(methods[i].model) != family_of(methods[i - 1].model):
            ax.axhline(i - 0.5, color="white", lw=2.0)
            ax_s.axhline(i - 0.5, color="white", lw=2.0)
    ax.set_xticks(range(len(cols)), [textwrap.fill(name, 6) for _, name in cols], fontsize=7)
    ax.xaxis.tick_top()
    ax.set_yticks([])
    ax.tick_params(length=0)
    ax.grid(visible=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.5, pad=0.01, extend="both" if diverging else "neither")
    handles = [Line2D([], [], marker="s", ls="", color=c, markersize=7, label=f) for f, c in FAMILY_COLORS.items()]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=8.5)
    fig.suptitle(title, fontsize=12)
    return fig


# ------------------------------------------------------------
# 図 6：群別の誤差の分解（G3）の積み上げ棒
# ------------------------------------------------------------
def g3_share_bars(table: pd.DataFrame, methods: list[ge.Method]) -> Figure:
    """28 群の間のばらつきに占める項の割合を、応答ごとに手法（行）の積み上げ棒にする（eop.g3_share_bars の
    候補モデル版。残り（灰色）は 1 − 4 項の和で、3 次の交互作用と標本誤差の分）

    Args:
        table: build(seed).table
        methods: 行に並べる手法（ov.methods）

    Returns:
        Figure
    """
    values = eop._value_lookup(table)
    responses = list(eo.G3_RESPONSES.items())
    fig, axes = plt.subplots(1, len(responses), figsize=(2.6 * len(responses) + 2.4, 0.2 * len(methods) + 1.4),
                             layout="constrained", sharey=True, squeeze=False)
    ys = np.arange(len(methods))
    for ax, (resp, resp_ja) in zip(axes[0], responses, strict=True):
        left = np.zeros(len(methods))
        for term, color in eop.G3_TERM_COLORS.items():
            share = np.nan_to_num(np.array([values.get((m.key, f"g3_{resp}_{term}"), math.nan) for m in methods]))
            ax.barh(ys, share, left=left, color=color, edgecolor="white", linewidth=0.8, height=0.75)
            left += share
        ax.barh(ys, np.clip(1.0 - left, 0.0, None), left=left, color=eop.G3_REST_COLOR, edgecolor="white",
                linewidth=0.8, height=0.75)
        for i in range(1, len(methods)):
            if family_of(methods[i].model) != family_of(methods[i - 1].model):
                ax.axhline(i - 0.5, color=INK, lw=0.6)
        ax.set_title(textwrap.fill(resp_ja, 14), fontsize=9.5, loc="left")
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
        ax.grid(visible=False)
        ax.tick_params(labelsize=7.5, colors=INK)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0][0].set_yticks(ys, [m.label for m in methods], fontsize=7)
    axes[0][0].set_ylim(len(methods) - 0.5, -0.5)
    handles = [Patch(color=c, label=eo.G3_TERMS[t].removesuffix("の割合")) for t, c in eop.G3_TERM_COLORS.items()]
    handles.append(Patch(color=eop.G3_REST_COLOR, label="残り"))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=8.5)
    fig.suptitle("28 群の間のばらつきに占める項の割合", fontsize=12)
    return fig


# ------------------------------------------------------------
# 図 7：Pre-trained → Fine-tuned で指標が動いた向き
# ------------------------------------------------------------
def pre_fine_count_bars(chg: pd.DataFrame) -> Figure:
    """分類ごとに、Fine − Pre が良い向き・悪い向き・同じだった指標の数を、モデルの積み上げ横棒にする
    （eop.pre_fine_count_bars の候補モデル版。向きの無い指標は数えない。棒の中の数字が指標の数）

    Args:
        chg: eo.pre_fine_change(table, model_labels=ge.CANDIDATE_LABELS) の戻り値

    Returns:
        Figure
    """
    sub = chg.loc[chg["向き"] != "—"]
    cats = [c for c in eo.CATEGORIES if c in set(sub["分類"])]
    models = [lab for lab in ge.CANDIDATE_LABELS.values() if lab in set(sub["モデル"])]
    ncols = 3
    nrows = math.ceil(len(cats) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols + 1.6, (0.2 * len(models) + 0.9) * nrows + 0.6),
                             squeeze=False, sharey=True, layout="constrained")
    for ax, cat in zip(axes.flat, cats, strict=False):
        cnt = (sub.loc[sub["分類"] == cat].groupby(["モデル", "向き"]).size().unstack(fill_value=0)
               .reindex(index=models, columns=list(eop.CHANGE_COLORS), fill_value=0))
        left = np.zeros(len(models))
        for kind, col in eop.CHANGE_COLORS.items():
            v = cnt[kind].to_numpy(dtype=np.float64)
            ax.barh(range(len(models)), v, left=left, color=col, height=0.72, edgecolor="white", linewidth=0.8)
            for i, (x0, w) in enumerate(zip(left, v, strict=True)):
                if w > 0:
                    ax.text(x0 + w / 2, i, f"{int(w)}", ha="center", va="center", fontsize=6.5,
                            color="#191919" if kind == "同じ" else "white")
            left += v
        ax.set_ylim(len(models) - 0.5, -0.5)
        ax.set_title(textwrap.fill(cat, 22), fontsize=9, loc="left")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(visible=False)
        ax.tick_params(labelsize=7.5, colors=INK)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in list(axes.flat)[len(cats):]:
        ax.set_visible(False)
    for row_axes in axes:
        row_axes[0].set_yticks(range(len(models)), models, fontsize=7.5)
    handles = [Patch(color=c, label=k) for k, c in eop.CHANGE_COLORS.items()]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=9)
    fig.suptitle("Pre-trained → Fine-tuned で指標が動いた向き（向きの無い指標は除く）", fontsize=12)
    return fig


# ------------------------------------------------------------
# 行（eop.ModelRow）：プールから描く eval_overview の図に、候補モデルを渡す
# ------------------------------------------------------------
# 組の中の色（dataviz の参照パレットの 1〜7。validate_palette.js で隣どうしの CVD ΔE 11.8・通常 20.5、2026-12-07）。
# LSTM は基準として組のすべてに入れ、黒で描く（カテゴリの色ではなく基準の印）
GROUP_PALETTE: tuple[str, ...] = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
LSTM_REF_COLOR = "#191919"

# 1 つの軸に重ねる図を分ける組（組の名前 → (題, Arm のキー)）。1 組 = 1 枚、LSTM はどの組にも入れる
PANEL_GROUPS: dict[str, tuple[str, tuple[str, ...]]] = {
    "base": ("基準（LSTM・GRU・SA）", ("lstm", "gru_minimal", "sa")),
    "p01_p04": ("P01 RCGAN・P04 損失の比較", ("lstm", "rcgan_ch64", "rcgan_bce_ch128", "rcgan_bce_ch64",
                                             "rcgan_wgan_ch128", "rcgan_wgan_ch64")),
    "p02_p03": ("P02 C-RNN-GAN・P03 TimeGAN", ("lstm", "advft_gan_none", "timegan", "timegan_sup")),
    "p06": ("P06 Attention RNN", ("lstm", "attn_lstm", "attn_gru", "attn_lstm_dot", "attn_gru_dot",
                                  "attn_lstm_multihead", "attn_gru_multihead")),
    "p07_adv": ("P07 A と C adv", ("lstm", "advft_lstm_none", "advft_gan_none",
                                   *[f"advft_gan_adv_gam{g:g}" for g in GAMMAS])),
    "p07_fm": ("P07 §3-C fm", ("lstm", "advft_gan_none", *[f"advft_gan_fm_gam{g:g}" for g in GAMMAS])),
    "p07_pf": ("P07 D pf", ("lstm", "advft_pf_none", *[f"advft_pf_pf_gam{g:g}" for g in GAMMAS])),
    "p08": ("P08 L_agg^ω＋GNB", ("lstm", "attn_lstm", "attn_lstm_omega_gnb0.3")),
    "p09": ("P09 Transformer", ("lstm", "attn_lstm", "attn_lstm_omega_gnb0.3", "tf_ar", "tf_ar_omega_gnb0.3")),
}


def model_rows(borrow_pre: bool = False) -> list[eop.ModelRow]:
    """rows() の行を eop.ModelRow にする（色は系統の色）

    Args:
        borrow_pre: True なら、Pre-trained が別の Arm と同じ手法（P03 教師あり・P07 γ > 0）にも元の Arm の
            Pre-trained を付ける（日米差の縮み率・Pre → Fine の矢印に使う）。False なら Fine-tuned だけ
            （同じ Pre を何度も描かない）

    Returns:
        上から rows() の順の行。name は Arm のキー（SA は "sa"）
    """
    out: list[eop.ModelRow] = []
    for label, pre, fine, fam in rows():
        color = FAMILY_COLORS[fam]
        if pre == "sa":
            out.append(eop.ModelRow("sa", "SA", "SA", (("sa", "sa"),), color))
            continue
        arm = fine.removesuffix("_fine")
        own = pre == f"{arm}_pre"
        keys = ((pre, "pre"), (fine, "fine")) if own or borrow_pre else ((fine, "fine"),)
        out.append(eop.ModelRow(arm, label, label, keys, color))
    return out


def group_rows(name: str, borrow_pre: bool = False) -> list[eop.ModelRow]:
    """PANEL_GROUPS の 1 組の行。LSTM は黒、ほかは組の中で GROUP_PALETTE の順の色

    Args:
        name: PANEL_GROUPS の key
        borrow_pre: model_rows と同じ

    Returns:
        行の list
    """
    by_name = {r.name: r for r in model_rows(borrow_pre)}
    out: list[eop.ModelRow] = []
    colors = iter(GROUP_PALETTE)
    for arm in PANEL_GROUPS[name][1]:
        color = LSTM_REF_COLOR if arm == "lstm" else next(colors)
        out.append(dataclasses.replace(by_name[arm], color=color))
    return out


def pick_rows(names: tuple[str, ...], borrow_pre: bool = True) -> list[eop.ModelRow]:
    """名前を挙げたモデルの行（色は GROUP_PALETTE の順。日米差の散布図など、数モデルだけを描く図に使う）

    Args:
        names: Arm のキー（最大 len(GROUP_PALETTE) 個）
        borrow_pre: model_rows と同じ

    Returns:
        行の list
    """
    by_name = {r.name: r for r in model_rows(borrow_pre)}
    return [dataclasses.replace(by_name[n], color=c) for n, c in zip(names, GROUP_PALETTE, strict=False)]


def us_jp_models() -> list[tuple[str, str, str]]:
    """日米差の縮み率の行（モデルの名前, Pre の key, Fine の key）。Pre が別の Arm のものは元の Arm の Pre"""
    return [(r.label, r.keys[0][0], r.keys[1][0]) for r in model_rows(borrow_pre=True) if r.name != "sa"]


def model_labels(borrow_pre: bool = False) -> list[str]:
    """縮み率・Fine − Pre の表の列の順（モデルの名前）"""
    return [r.label for r in model_rows(borrow_pre) if r.name != "sa"]


# ------------------------------------------------------------
# 図 8：学習に使った量と使っていない量（eval_overview の 5 章）
# ------------------------------------------------------------
def trained_vs_untrained(table: pd.DataFrame, y_key: str, ylabel: str, ncols: int = 4) -> Figure:
    """横軸 A* との二乗誤差（学習に使った量、対数）× 縦軸 学習に使っていない量を、PANEL_GROUPS の組ごとのパネルに描く

    白抜き = Pre-trained、塗り = Fine-tuned、矢印 = Stage 2 の変化、ひし形 = SA。軸の範囲は全パネルで共通。
    rule_H_all のように ATUS の値がある指標は、灰色の破線で ATUS 平日（目盛り）を引く

    Args:
        table: build(seed).table
        y_key: 縦軸の指標の key（例: "exact_mae"・"rule_H_all"）
        ylabel: 縦軸の名前
        ncols: 1 行のパネルの数

    Returns:
        Figure
    """
    values = eop._value_lookup(table)
    names = list(PANEL_GROUPS)
    nrows = math.ceil(len(names) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.9 * ncols, 3.4 * nrows + 0.6), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    atus = values.get((eo.ATUS_KEY, y_key), math.nan)
    for ax, name in zip(axes.flat, names, strict=False):
        for r in group_rows(name, borrow_pre=True):
            pts = {stage: (values.get((k, "rate_mse"), math.nan), values.get((k, y_key), math.nan))
                   for k, stage in r.keys}
            if "sa" in pts:
                ax.scatter(*pts["sa"], s=48, marker="D", color=r.color, edgecolors="white", linewidths=1.2,
                           zorder=4, label=r.label)
                continue
            if "pre" in pts and pts["pre"] != pts["fine"]:
                ax.annotate("", xy=pts["fine"], xytext=pts["pre"],
                            arrowprops={"arrowstyle": "-|>", "color": r.color, "lw": 1.1, "shrinkA": 4, "shrinkB": 4})
                ax.scatter(*pts["pre"], s=40, facecolors="white", edgecolors=r.color, linewidths=1.5, zorder=3)
            ax.scatter(*pts["fine"], s=40, color=r.color, edgecolors="white", linewidths=1.0, zorder=4, label=r.label)
        if not math.isnan(atus):
            ax.axhline(atus, color=ATUS_COLOR, ls="--", lw=1.0, zorder=1)
        ax.set_xscale("log")
        ax.set_title(PANEL_GROUPS[name][0], fontsize=9.5, loc="left")
        ax.legend(fontsize=6.5, frameon=False, loc="best")
        ax.tick_params(labelsize=7.5, colors=INK)
        ax.grid(color="#ececec", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("A* との二乗誤差（学習に使った量）", fontsize=8, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, fontsize=8, color=INK)
    handles = [Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK, markersize=6,
                      markeredgewidth=1.5, label="Pre-trained（P07 γ > 0・P03 教師ありは元の Arm）"),
               Line2D([], [], marker="o", ls="", color=INK, markersize=6, label="Fine-tuned"),
               Line2D([], [], marker="D", ls="", color=INK, markersize=6, label="SA")]
    if not math.isnan(atus):
        handles.append(Line2D([], [], color=ATUS_COLOR, ls="--", lw=1.0, label="ATUS 平日（目盛り）"))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=8.5)
    fig.suptitle(f"学習に使った量と使っていない量：{ylabel}", fontsize=12)
    return fig
