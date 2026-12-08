"""
us_jp_gap.py
============
日米差（ATUS 平日 − 日本の公表表）と、Stage 2 がそのうちどれだけを埋めたかを測る（2026-12-03 の計画）。
計算はここに置き、eval_overview.ipynb の 6 章は呼び出しと表・図だけにする。

★正解は日本の公表表で、ATUS は「転移しなかったときの位置」として測る（2026-11-30 の「米国を正解にしない」と
  矛盾しない）。eval_overview の 1〜5 章の ATUS の列（目盛り）とは役割が違うので、表を混ぜない。

測るもの:
    1. ATUS を日本の群構成で比べる：群ごとの率は ATUS の調査ウェイトで、28 群は日本の推定人口で畳む
       （Stage 1 のモデルは群で条件付けるので、Pre-trained が再現すべき相手はこれ）
    2. 日米差の項目（GapItem）：1 日の割合・時刻の形・性の差・日次行動者率・起床就寝。値はすべて
       「その手法 − 日本の公表表」の差
    3. 縮み率 = 1 − |Fine の差| / |Pre の差|。床がある項目（起床・就寝）は床の外にはみ出た分で測る
    4. 起床・就寝の定義の床：取り出しは「睡眠・身の回りの用事」の塊を睡眠として扱うが、公表値は睡眠だけで
       定義されている。ATUS では行動コードで睡眠だけを分けて差を正確に測り、日本は 20 分類の時間帯の表から
       近似で推定して、ATUS で較正する。就寝から起床までの長さ（平均起床 − 平均就寝 + 24 時）の床は、
       起床の行から就寝の行を引いて作る（span_floor_row）
    5. 群構成の効果：ATUS の全国の割合を米国の群構成と日本の群構成で畳み、日米差を
       「群構成の差」と「群の中の行動の差」に分ける

データフロー:

```mermaid
flowchart TD
    LA["load_atus()<br/>atus（sched・d・w・case_id）"] --> BP["build_atus_pool(atus)<br/>atus_pool (28, M, 96)"]
    LA --> AR["atus_rates(atus)<br/>rates (28, 12, 96)"]
    POOLS["ge.load_pools()<br/>pools: key → (28, M, 96)"] --> GI["gap_items(pool, tgt, refs, rates)<br/>gaps: item → 差"]
    BP --> GI
    AR --> GI
    LA --> SF["sleep_definition_floor(atus, refs)<br/>floor（wake・bed・sleep_span）"]
    SF --> CT["closure_table(gaps, floors)<br/>縮み率と分類"]
    GI --> CT
    LA --> CE["composition_effect(atus, tgt)<br/>群構成の差・行動の差"]
```
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import group_eval_data as ge  # noqa: E402  # pyright: ignore[reportMissingImports]
import stage2_common as sc  # noqa: E402  # pyright: ignore[reportMissingImports]

IntArr = npt.NDArray[np.int64]
FloatArr = npt.NDArray[np.float64]

agr: Any = sc._load("us_jp_gap_atus_group_rates", sc.REPO_ROOT / "src" / "eval" / "atus_group_rates.py")
pre: Any = sc._load("us_jp_gap_atus_preprocess", sc.REPO_ROOT / "src" / "common" / "preprocess" / "atus" / "preprocess.py")
gb: Any = ge.gb
sdt: Any = gb.sdt

OUT_DIR = sc.REPO_ROOT / "outputs" / "eval_overview"
EPISODES_PATH = sc.REPO_ROOT / "data" / "processed" / "atus2024" / "atus2024_episodes.csv"
TIMEBAND_PATH = sc.REPO_ROOT / "data" / "processed" / "stula" / "timeband_weekday.csv"

ATUS_JP_KEY = "atus_jp"
ATUS_JP_LABEL = "ATUS 平日（日本の群構成）"
# 手法の key → 名前（eval_overview の 11 手法と候補モデルの 48 手法。同じ key は同じ名前）
METHOD_LABELS: dict[str, str] = {m.key: m.label for m in [*ge.METHODS, *ge.CANDIDATE_METHODS]}
# 縮み率の行：(モデルの名前, Pre-trained の key, Fine-tuned の key)
ModelSpec = tuple[str, str, str]


def default_models() -> list[ModelSpec]:
    """eval_overview の縮み率の行（mp.ARMS の順）"""
    return [(ge.MODEL_LABELS[m], f"{m}_pre", f"{m}_fine") for m in ge.mp.ARMS]
N_SEX, N_PER_SEX = 2, 14                  # d = 性 × 14 + 年齢 × 2 + 就業
SEX_JA: tuple[str, ...] = ("男", "女")
SP = int(sc.st.Common.SLEEP_PERSONAL)
OTHER_X = int(sc.st.Common.OTHER_X)
MEALS = int(sc.st.Common.MEALS)
ACT_NAMES: tuple[str, ...] = tuple(c.name for c in sc.st.Common)
SLOT_HOURS = 0.25

# 昼食の山：12:00〜12:15 のスロット（s0 = 04:00 なので (12 − 4) × 4）
LUNCH_SLOT = 32
# 起床・就寝の近似に使う窓（スロット番号、s0 = 04:00）
WAKE_SLOTS = slice(0, 32)                 # 04:00〜12:00
BED_FIRST_SLOT = 52                       # 17:00
LAST_SLOT = 95                            # 03:45〜04:00
ATUS_SLEEP_PREFIX = 101                   # trcode // 100 == 0101xx（Sleeping）
ATUS_PERSONAL_TIER1 = 1                   # tier1 = 01（Personal Care）
STULA_SLEEP, STULA_PERSONAL = "01", "02"  # 20 分類の 01_睡眠・02_身の回りの用事
SPAN_KEY = "sleep_span"                   # 就寝から起床までの長さ（平均起床 − 平均就寝 + 24 時）
TIME_KINDS: tuple[str, ...] = ("wake", "bed", SPAN_KEY)
# 床の表で、起床の行 − 就寝の行が長さの行になる列（どれも同じ重みの人口加重平均の差なので線形）
SPAN_LINEAR_COLS: tuple[str, ...] = ("atus_merged_bias", "atus_sleep_bias", "delta_us", "delta_us_rate",
                                     "delta_jp_rate", "delta_jp_cal", "jp_check")

# 項目の分類
F_SHARE = "1 日の割合（pt）"
F_SHAPE = "時刻の形（pt）"
F_SEX = "性の差：女 − 男の 1 日の割合（pt）"
F_PART = "日次行動者率（第 70-3 表）"
F_TIME = "起床・就寝（時）"
FAMILIES: tuple[str, ...] = (F_SHARE, F_SHAPE, F_SEX, F_PART, F_TIME)

# 縮み率で分ける線（結果を並べるための事後の線。事前に決めた基準ではない）
CLOSED_MIN, PARTIAL_MIN, STALL_MIN = 0.7, 0.3, -0.1
CLASS_ORDER: tuple[str, ...] = ("床の内", "埋まった", "一部", "埋まらない", "広がった", "もともと小さい")


@dataclasses.dataclass(frozen=True)
class AtusData:
    """ATUS 平日の個票

    Attributes:
        sched: 12 分類のスケジュール, (N, 96)
        d: 群の番号, (N,)
        w: 調査ウェイト TUFINLWGT, (N,)
        case_id: TUCASEID, (N,)
    """
    sched: IntArr
    d: IntArr
    w: FloatArr
    case_id: IntArr


@dataclasses.dataclass(frozen=True)
class GapItem:
    """日米差の項目 1 つ

    Attributes:
        key: 名前（gap_items の戻り値のキー）
        label: 表に出す日本語の名前
        family: FAMILIES のどれか
        trained: Stage 2 と SA が直接合わせる量（A* から決まる量）なら True
        signed: 差に符号があるなら True（時刻の形の MAE は False）
        min_gap: Pre の差がこれより小さければ「もともと小さい」とする（単位は項目と同じ、事後の線）
    """
    key: str
    label: str
    family: str
    trained: bool
    signed: bool
    min_gap: float


def _items() -> list[GapItem]:
    """日米差の項目の一覧（gap_items が返すキーと同じ順）"""
    items: list[GapItem] = []
    for c in sc.st.Common:
        items.append(GapItem(f"share_{c.name}", ge.ACT_JA[int(c)], F_SHARE, True, True, 0.3))
    items.append(GapItem("peak_lunch", "昼食の山（12:00〜12:15 の食事の行動者率）", F_SHAPE, True, True, 2.0))
    for c in sc.st.Common:
        items.append(GapItem(f"shape_{c.name}", f"{ge.ACT_JA[int(c)]}（全国曲線の MAE）", F_SHAPE, True, False, 0.3))
    for c in sc.st.Common:
        items.append(GapItem(f"sexgap_{c.name}", ge.ACT_JA[int(c)], F_SEX, True, True, 0.3))
    for c in ge.EXACT_ACTS:
        items.append(GapItem(f"part_{ACT_NAMES[c]}", ge.ACT_JA[c], F_PART, False, True, 0.02))
    for c in ge.EXACT_ACTS:
        for s in range(N_SEX):
            items.append(GapItem(f"part_{ACT_NAMES[c]}_{SEX_JA[s]}", f"{ge.ACT_JA[c]}（{SEX_JA[s]}）", F_PART,
                                 False, True, 0.02))
    items.append(GapItem("wake", "平均起床時刻", F_TIME, False, True, 0.1))
    items.append(GapItem("bed", "平均就寝時刻", F_TIME, False, True, 0.1))
    items.append(GapItem(SPAN_KEY, "就寝から起床までの長さ（平均起床 − 平均就寝 + 24）", F_TIME, False, True, 0.1))
    return items


ITEMS: list[GapItem] = _items()


def item_by_key(key: str) -> GapItem:
    """key から項目を引く

    Raises:
        KeyError: 無い key のとき
    """
    for item in ITEMS:
        if item.key == key:
            return item
    raise KeyError(f"項目 {key} は ITEMS に無い")


# ============================================================
# 1. ATUS を読む・引き直す
# ============================================================
def load_atus() -> AtusData:
    """ATUS 平日の個票を読む（群の割り当ては atus_group_rates.load_atus_weekday と同じ）

    Raises:
        ValueError: TUCASEID の列と load_atus_weekday の行が対応しないとき
    """
    sched, d, w = agr.load_atus_weekday()
    ids = pd.read_csv(agr.DATA_PATH, usecols=["TUCASEID", "TUFINLWGT", "day_of_week"])
    ids = ids.loc[ids["day_of_week"].isin(agr.WEEKDAY_CODES)]
    if len(ids) != len(d) or not np.allclose(ids["TUFINLWGT"].to_numpy(dtype=np.float64), w):
        raise ValueError("TUCASEID の行が load_atus_weekday の行と対応しない")
    return AtusData(np.asarray(sched, dtype=np.int64), np.asarray(d, dtype=np.int64),
                    np.asarray(w, dtype=np.float64), ids["TUCASEID"].to_numpy(dtype=np.int64))


def build_atus_pool(atus: AtusData, m: int = sc.EVAL_N, seed: int = sc.EVAL_SEED) -> IntArr:
    """群ごとに ATUS の個票を調査ウェイトに比例する確率で M 本引き直し、生成のプールと同じ形にする

    Note:
        個票を必要とする指標（日次行動者率・起床就寝）を、生成のプールと同じ関数に通すためのもの。
        時刻別行動者率から決まる指標は、引き直しの雑音を避けて atus_rates の正確な率で測る

    Args:
        atus: load_atus の戻り値
        m: 群あたりの本数（偶数）, default=sc.EVAL_N
        seed: 乱数の種, default=sc.EVAL_SEED

    Returns:
        プール, dtype=int64, (28, M, 96)
    """
    rng = np.random.default_rng(seed)
    pool = np.empty((gb.D_GROUPS, m, atus.sched.shape[1]), dtype=np.int64)
    for g in range(gb.D_GROUPS):
        idx = np.flatnonzero(atus.d == g)
        p = atus.w[idx] / atus.w[idx].sum()
        pool[g] = atus.sched[rng.choice(idx, size=m, replace=True, p=p)]
    return pool


def atus_rates(atus: AtusData) -> FloatArr:
    """ATUS の群別・時刻別行動者率（調査ウェイトで加重）, (28, 12, 96)"""
    return np.asarray(agr.group_rates(atus.sched, atus.d, atus.w), dtype=np.float64)


def resample_check(atus: AtusData, pool: IntArr) -> dict[str, float]:
    """引き直したプールの率と、加重の率の差

    Returns:
        max_abs_diff（全セルの最大差）・mean_abs_diff・binom_se_max（M 本の二項の標準誤差の最大 0.5/√M）
    """
    diff = np.abs(np.asarray(sc.cur.pool_to_slot_rates(pool), dtype=np.float64) - atus_rates(atus))
    m = pool.shape[1]
    return {"max_abs_diff": float(np.nanmax(diff)), "mean_abs_diff": float(np.nanmean(diff)),
            "binom_se_max": float(0.5 / np.sqrt(m))}


def group_size_table(atus: AtusData) -> pd.DataFrame:
    """群ごとの ATUS の人数と実効標本（Kish）"""
    n_d, wsum, n_eff = agr.group_counts(atus.d, atus.w)
    return gb.group_table().assign(n=n_d, n_eff=n_eff, us_weight_share=wsum / wsum.sum())


# ============================================================
# 2. 日米差の項目
# ============================================================
def _pop28(tgt: dict[str, Any]) -> FloatArr:
    """28 群の日本の推定人口"""
    return np.asarray(tgt["pop"], dtype=np.float64).reshape(gb.D_GROUPS)


def national_curve(rates: FloatArr, tgt: dict[str, Any]) -> FloatArr:
    """28 群を日本の推定人口で畳んだ全国の曲線, (12, 96)（national_curve_mse・curve_errors と同じ畳み方）"""
    return np.asarray(sc.cur.weighted_slot_rates(rates, tgt), dtype=np.float64)


def sex_share(rates: FloatArr, tgt: dict[str, Any]) -> FloatArr:
    """性別の 1 日の割合（性の中で日本の推定人口で加重）, (2, 12)"""
    pop = _pop28(tgt)
    daily = np.nanmean(np.asarray(rates, dtype=np.float64), axis=2)          # (28, 12)
    out = np.zeros((N_SEX, daily.shape[1]))
    for s in range(N_SEX):
        sl = slice(s * N_PER_SEX, (s + 1) * N_PER_SEX)
        out[s] = (daily[sl] * pop[sl, None]).sum(axis=0) / pop[sl].sum()
    return out


def curve_errors_from_rates(rates: FloatArr, tgt: dict[str, Any]) -> dict[str, float]:
    """eval_overview.curve_errors を時刻別行動者率から計算する（プールの代わりに率を受け取る版）

    Returns:
        curve_{bias_pt|mae_pt|max_pt|wmape}_{活動名} → 値、curve_wmape_all → 値
    """
    a_star = np.asarray(tgt["group_rates_tbl"], dtype=np.float64)
    truth = national_curve(a_star, tgt)
    err = 100.0 * (national_curve(rates, tgt) - truth)
    out: dict[str, float] = {}
    for c, name in enumerate(ACT_NAMES):
        out[f"curve_bias_pt_{name}"] = float(np.nanmean(err[c]))
        out[f"curve_mae_pt_{name}"] = float(np.nanmean(np.abs(err[c])))
        out[f"curve_max_pt_{name}"] = float(np.nanmax(np.abs(err[c])))
        out[f"curve_wmape_{name}"] = float(np.nansum(np.abs(err[c])) / (100.0 * np.nansum(truth[c])))
    out["curve_wmape_all"] = float(np.nansum(np.abs(err)) / (100.0 * np.nansum(truth)))
    return out


def participation_errors(pool: IntArr, refs: dict[str, Any]) -> tuple[FloatArr, FloatArr]:
    """日次行動者率の誤差（生成 − 第 70-3 表）を、全体と性別に日本の推定人口で畳む

    Returns:
        (overall (12,), by_sex (2, 12))。1 対 1 で対応しない活動は NaN
    """
    err, _ = gb.participation_error_by_group(pool, refs["pub"])               # (28, 12)
    pop = np.asarray(refs["pop"], dtype=np.float64)
    overall = np.full(err.shape[1], np.nan)
    by_sex = np.full((N_SEX, err.shape[1]), np.nan)
    for c in ge.EXACT_ACTS:
        overall[c] = gb.population_weighted_mean(err[:, c], pop)
        for s in range(N_SEX):
            sl = slice(s * N_PER_SEX, (s + 1) * N_PER_SEX)
            by_sex[s, c] = gb.population_weighted_mean(err[sl, c], pop[sl])
    return overall, by_sex


def _mt_pop(refs: dict[str, Any]) -> FloatArr:
    """平均時刻編の 28 群の推定人口（stage2_published.eval_derived_times と同じ重み）"""
    return np.asarray(refs["mt"]["pop"], dtype=np.float64)


def mean_time_bias(pool: IntArr, refs: dict[str, Any], kind: str) -> float:
    """起床・就寝の平均時刻のずれ（生成 − 公表、時、平均時刻編の推定人口で加重。eval_overview の wake_bias・bed_bias と同じ）"""
    err, _, _ = gb.mean_time_error_by_group(pool, refs["mt"], kind)
    return gb.population_weighted_mean(err, _mt_pop(refs))


def gap_items(pool: IntArr, tgt: dict[str, Any], refs: dict[str, Any], rates: FloatArr | None = None
              ) -> dict[str, float]:
    """1 つの手法の、日米差の項目ごとの差（手法 − 日本の公表表）

    Args:
        pool: 群別プール, (28, M, 96)。日次行動者率と起床・就寝に使う
        tgt: 教師（st.load_stula_targets()）
        refs: group_eval_data.load_refs()
        rates: 時刻別行動者率, (28, 12, 96)。None ならプールから作る（ATUS は正確な率を渡す）

    Returns:
        ITEMS の key → 差
    """
    r = np.asarray(sc.cur.pool_to_slot_rates(pool) if rates is None else rates, dtype=np.float64)
    a_star = np.asarray(tgt["group_rates_tbl"], dtype=np.float64)
    out: dict[str, float] = {}
    nat, nat_a = national_curve(r, tgt), national_curve(a_star, tgt)
    for c, name in enumerate(ACT_NAMES):
        out[f"share_{name}"] = 100.0 * float(np.nanmean(nat[c]) - np.nanmean(nat_a[c]))
    out["peak_lunch"] = 100.0 * float(nat[MEALS, LUNCH_SLOT] - nat_a[MEALS, LUNCH_SLOT])
    curve = curve_errors_from_rates(r, tgt)
    for name in ACT_NAMES:
        out[f"shape_{name}"] = curve[f"curve_mae_pt_{name}"]
    sx, sx_a = sex_share(r, tgt), sex_share(a_star, tgt)
    for c, name in enumerate(ACT_NAMES):
        out[f"sexgap_{name}"] = 100.0 * float((sx[1, c] - sx[0, c]) - (sx_a[1, c] - sx_a[0, c]))
    overall, by_sex = participation_errors(pool, refs)
    for c in ge.EXACT_ACTS:
        out[f"part_{ACT_NAMES[c]}"] = float(overall[c])
        for s in range(N_SEX):
            out[f"part_{ACT_NAMES[c]}_{SEX_JA[s]}"] = float(by_sex[s, c])
    for kind in ("wake", "bed"):
        out[kind] = mean_time_bias(pool, refs, kind)
    out[SPAN_KEY] = out["wake"] - out["bed"]       # 長さのずれ ＝ 起床のずれ − 就寝のずれ
    return {item.key: out[item.key] for item in ITEMS}


def truth_values(tgt: dict[str, Any], refs: dict[str, Any]) -> dict[str, float]:
    """日本の公表表の値（差の基準。表の「日本」の列）

    Returns:
        ITEMS の key → 公表の値（時刻の形は差だけの項目なので NaN）
    """
    a_star = np.asarray(tgt["group_rates_tbl"], dtype=np.float64)
    pop = np.asarray(refs["pop"], dtype=np.float64)
    nat = national_curve(a_star, tgt)
    sx = sex_share(a_star, tgt)
    lo, _ = gb._published().common12_bounds(refs["pub"]["part20"])
    out: dict[str, float] = {item.key: float("nan") for item in ITEMS}
    for c, name in enumerate(ACT_NAMES):
        out[f"share_{name}"] = 100.0 * float(np.nanmean(nat[c]))
        out[f"sexgap_{name}"] = 100.0 * float(sx[1, c] - sx[0, c])
    out["peak_lunch"] = 100.0 * float(nat[MEALS, LUNCH_SLOT])
    for c in ge.EXACT_ACTS:
        out[f"part_{ACT_NAMES[c]}"] = gb.population_weighted_mean(lo[:, c], pop)
        for s in range(N_SEX):
            sl = slice(s * N_PER_SEX, (s + 1) * N_PER_SEX)
            out[f"part_{ACT_NAMES[c]}_{SEX_JA[s]}"] = gb.population_weighted_mean(lo[sl, c], pop[sl])
    for kind in ("wake", "bed"):
        out[kind] = gb.population_weighted_mean(np.asarray(refs["mt"][f"{kind}_hour"], dtype=np.float64), _mt_pop(refs))
    out[SPAN_KEY] = out["wake"] - out["bed"] + 24.0   # 就寝は 0〜36 時の軸なので、翌朝の起床に 24 を足す
    return out


# ============================================================
# 3. 縮み率と分類
# ============================================================
def excess(gap: float, floor: tuple[float, float] | None) -> float:
    """床の区間の外にはみ出た分（区間の内なら 0）。床が無ければ差そのもの"""
    if floor is None:
        return gap
    lo, hi = min(floor), max(floor)
    return gap - hi if gap > hi else (gap - lo if gap < lo else 0.0)


def closure(pre_gap: float, fine_gap: float, floor: tuple[float, float] | None = None) -> float:
    """縮み率 = 1 − |Fine のはみ出し| / |Pre のはみ出し|（Pre のはみ出しが 0 なら NaN）"""
    p, f = abs(excess(pre_gap, floor)), abs(excess(fine_gap, floor))
    return float("nan") if p == 0 else 1.0 - f / p


def classify(pre_gap: float, fine_gap: float, min_gap: float, floor: tuple[float, float] | None = None) -> str:
    """縮み率で分類する（線は事後の線）

    Returns:
        CLASS_ORDER のどれか。Fine が床の内なら「床の内」。Pre のはみ出しが min_gap 未満のときは、
        Fine のはみ出しも min_gap 未満なら「もともと小さい」、min_gap 以上なら「広がった」
        （Pre が小さいと縮み率が大きく振れるので、縮み率は使わない）
    """
    if floor is not None and excess(fine_gap, floor) == 0.0:
        return "床の内"
    if abs(excess(pre_gap, floor)) < min_gap:
        return "広がった" if abs(excess(fine_gap, floor)) >= min_gap else "もともと小さい"
    r = closure(pre_gap, fine_gap, floor)
    if r >= CLOSED_MIN:
        return "埋まった"
    if r >= PARTIAL_MIN:
        return "一部"
    if r >= STALL_MIN:
        return "埋まらない"
    return "広がった"


def closure_table(gaps: dict[str, dict[str, float]], truth: dict[str, float],
                  floors: dict[str, tuple[float, float]] | None = None,
                  models: list[ModelSpec] | None = None) -> pd.DataFrame:
    """項目 × モデルの縮み率の表

    Args:
        gaps: 手法の key（lstm_pre・…・sa・atus_jp）→ gap_items の戻り値
        truth: truth_values の戻り値
        floors: 項目の key → 床の区間（起床・就寝だけ）
        models: 縮み率の行（モデルの名前, Pre の key, Fine の key）。None なら default_models()

    Returns:
        列 family・item・label・trained・truth・atus_gap・us_jp・model・pre_gap・fine_gap・sa_gap・closure・class。
        us_jp は「ATUS の差（床の外へのはみ出し）が min_gap 以上」＝日米差のある項目。False の項目で
        Pre の差が大きいのは、日米差ではなく Stage 1 の誤差
    """
    fl = floors or {}
    rows: list[dict[str, Any]] = []
    for item in ITEMS:
        floor = fl.get(item.key)
        atus_gap = gaps[ATUS_JP_KEY][item.key]
        us_jp = abs(excess(atus_gap, floor)) >= item.min_gap
        for model_label, pre_key, fine_key in default_models() if models is None else models:
            pre_gap, fine_gap = gaps[pre_key][item.key], gaps[fine_key][item.key]
            rows.append({"family": item.family, "item": item.key, "label": item.label, "trained": item.trained,
                         "truth": truth[item.key], "atus_gap": atus_gap, "us_jp": us_jp,
                         "model": model_label, "pre_gap": pre_gap, "fine_gap": fine_gap,
                         "sa_gap": gaps["sa"][item.key], "closure": closure(pre_gap, fine_gap, floor),
                         "class": classify(pre_gap, fine_gap, item.min_gap, floor)})
    return pd.DataFrame(rows)


# ============================================================
# 4. 群構成の効果
# ============================================================
def composition_effect(atus: AtusData, tgt: dict[str, Any]) -> pd.DataFrame:
    """日米の 1 日の割合の差を「群構成の差」と「群の中の行動の差」に分ける（pt）

    Note:
        atus_us   ATUS を米国の群構成（調査ウェイトの群ごとの和）で畳んだ全国の 1 日の割合
        atus_jp   同じ群ごとの率を日本の推定人口で畳んだもの（Pre-trained が再現すべき相手）
        japan     A* を日本の推定人口で畳んだもの
        composition = atus_jp − atus_us、behavior = japan − atus_jp、total = japan − atus_us（和が一致する）

    Returns:
        行が活動、列 activity・atus_us・atus_jp・japan・composition・behavior・total
    """
    rates = atus_rates(atus)
    _, wsum, _ = agr.group_counts(atus.d, atus.w)
    us_w = wsum / wsum.sum()
    daily = np.nanmean(rates, axis=2)                                       # (28, 12)
    atus_us = 100.0 * (daily * us_w[:, None]).sum(axis=0)
    atus_jp = 100.0 * np.nanmean(national_curve(rates, tgt), axis=1)
    japan = 100.0 * np.nanmean(national_curve(np.asarray(tgt["group_rates_tbl"], dtype=np.float64), tgt), axis=1)
    return pd.DataFrame({"activity": [ge.ACT_JA[c] for c in range(len(ACT_NAMES))], "atus_us": atus_us,
                         "atus_jp": atus_jp, "japan": japan, "composition": atus_jp - atus_us,
                         "behavior": japan - atus_jp, "total": japan - atus_us})


def sex_table(pools: dict[str, IntArr], atus: AtusData, atus_pool: IntArr, tgt: dict[str, Any],
              refs: dict[str, Any]) -> pd.DataFrame:
    """性別の 1 日の割合（pt）と日次行動者率を、日本・ATUS・各手法で並べる（縦持ち）

    Note:
        ATUS の 1 日の割合は正確な率（atus_rates）、日次行動者率は引き直したプール（atus_pool）から測る

    Returns:
        列 source・quantity（share / participation）・sex・activity・value
    """
    rows: list[dict[str, Any]] = []
    lo, _ = gb._published().common12_bounds(refs["pub"]["part20"])
    pop = np.asarray(refs["pop"], dtype=np.float64)
    a_star = np.asarray(tgt["group_rates_tbl"], dtype=np.float64)
    sources: dict[str, FloatArr] = {"japan": a_star, ATUS_JP_KEY: atus_rates(atus)}
    labels = {"japan": "日本（公表）", ATUS_JP_KEY: ATUS_JP_LABEL} | METHOD_LABELS
    for key, pool in pools.items():
        sources[key] = np.asarray(sc.cur.pool_to_slot_rates(pool), dtype=np.float64)
    for key, r in sources.items():
        sx = sex_share(r, tgt)
        for s in range(N_SEX):
            for c in range(len(ACT_NAMES)):
                rows.append({"source": labels[key], "quantity": "share", "sex": SEX_JA[s],
                             "activity": ge.ACT_JA[c], "value": 100.0 * float(sx[s, c])})
    for s in range(N_SEX):
        sl = slice(s * N_PER_SEX, (s + 1) * N_PER_SEX)
        for c in ge.EXACT_ACTS:
            rows.append({"source": labels["japan"], "quantity": "participation", "sex": SEX_JA[s],
                         "activity": ge.ACT_JA[c], "value": gb.population_weighted_mean(lo[sl, c], pop[sl])})
    for key, pool in {ATUS_JP_KEY: atus_pool, **pools}.items():
        _, by_sex = participation_errors(pool, refs)
        for s in range(N_SEX):
            sl = slice(s * N_PER_SEX, (s + 1) * N_PER_SEX)
            for c in ge.EXACT_ACTS:
                truth = gb.population_weighted_mean(lo[sl, c], pop[sl])
                rows.append({"source": labels[key], "quantity": "participation", "sex": SEX_JA[s],
                             "activity": ge.ACT_JA[c], "value": truth + float(by_sex[s, c])})
    return pd.DataFrame(rows)


# ============================================================
# 5. 起床・就寝の定義の床
# ============================================================
def _fill_uncodeable(flag: npt.NDArray[np.int8], tier1: IntArr) -> npt.NDArray[np.int8]:
    """tier1 = 50（コード不能）のエピソードを直前（先頭なら直後）の値で埋める（preprocess.clean_tier1 と同じ規則）"""
    unc = tier1 == pre.UNCODEABLE_TIER
    if not unc.any():
        return flag
    out = flag.copy()
    first_ok = int(np.flatnonzero(~unc)[0])
    for i in np.flatnonzero(unc):
        out[i] = out[i - 1] if i > 0 else out[first_ok]
    return out


def binary_schedules(atus: AtusData, episodes: pd.DataFrame, kind: str) -> IntArr:
    """ATUS のエピソードから、睡眠だけ／身の回りの用事込みの 2 値のスケジュールを作る

    Note:
        15 分の多数決は preprocess.slots_from_categories と同じ（2 値で数える）。値は stula_derived_times が
        読めるように、睡眠のスロットを SLEEP_PERSONAL、それ以外を OTHER_X にする

    Args:
        atus: load_atus の戻り値（この順にスケジュールを並べる）
        episodes: atus2024_episodes.csv（TUCASEID・TUACTIVITY_N・duration_min・tier1・trcode）
        kind: "sleep"（trcode 0101xx だけ）/ "personal"（tier1 = 01 すべて）

    Returns:
        スケジュール, dtype=int64, (N, 96)

    Raises:
        ValueError: kind が sleep / personal でないとき、または 1 日の合計が 1440 分でない日誌があるとき
    """
    if kind not in ("sleep", "personal"):
        raise ValueError(f"kind は sleep / personal: {kind}")
    ep = episodes.loc[episodes["TUCASEID"].isin(atus.case_id)].sort_values(["TUCASEID", "TUACTIVITY_N"])
    by_case: dict[int, IntArr] = {}
    for cid, g in ep.groupby("TUCASEID", sort=False):
        dur = g["duration_min"].to_numpy(dtype=np.int64)
        if int(dur.sum()) != pre.DAY_MIN:
            raise ValueError(f"TUCASEID {cid} の 1 日の合計が {dur.sum()} 分")
        tier1 = g["tier1"].to_numpy(dtype=np.int64)
        if kind == "sleep":
            flag = (g["trcode"].to_numpy(dtype=np.int64) // 100 == ATUS_SLEEP_PREFIX).astype(np.int8)
        else:
            flag = (tier1 == ATUS_PERSONAL_TIER1).astype(np.int8)
        slots, _ = pre.slots_from_categories(dur, _fill_uncodeable(flag, tier1), 2)
        by_case[int(cast(int, cid))] = np.where(np.asarray(slots) == 1, SP, OTHER_X).astype(np.int64)
    return np.stack([by_case[int(c)] for c in atus.case_id])


def derived_times_by_group(sched: IntArr, d: IntArr, w: FloatArr) -> dict[str, FloatArr]:
    """群ごとの起床・就寝の平均時刻（調査ウェイトで加重）

    Returns:
        wake・bed → (28,)
    """
    out = {"wake": np.full(gb.D_GROUPS, np.nan), "bed": np.full(gb.D_GROUPS, np.nan)}
    for g in range(gb.D_GROUPS):
        sel = d == g
        s = sdt.derived_time_summary(sched[sel], w[sel])
        out["wake"][g], out["bed"][g] = s["wake_mean"], s["bed_mean"]
    return out


def stula_activity_curve(codes: tuple[str, ...], path: Path = TIMEBAND_PATH) -> FloatArr:
    """社会生活基本調査 時間帯編（20 分類）の指定の活動の和を 28 群へ畳む, (28, 96)

    Note:
        畳み方は stage2_targets.load_stula_targets と同じ（5 歳区分の推定人口で加重して 10 歳 7 区分へ）。
        ("01", "02") を渡すと A* の睡眠・身の回りの用事と一致する（テストで確かめる）

    Args:
        codes: 20 分類の番号（例: ("01",) は睡眠）
        path: 時間帯編の CSV

    Returns:
        行動者率 [0, 1], (28, 96)
    """
    st = sc.st
    df = pd.read_csv(path)
    df = df.loc[df["region"] == "00_全国"]

    def axes(frame: pd.DataFrame) -> pd.DataFrame:
        a15 = frame["age_class"].astype(str).str[:2].map(
            lambda c: int(c) if c.isdigit() and c != "00" else np.nan)
        return frame.assign(g=st._map_codes(frame["gender"], {"1_男": 0, "2_女": 1}),
                            e=st._map_codes(frame["employment"], {"1_有業者": 1, "2_無業者": 0}),
                            a15=a15).dropna(subset=["g", "e", "a15"])

    acts = axes(df.loc[df["activity"].astype(str).str[:2].isin(codes)])
    vals = acts.groupby(["g", "a15", "e"])[st.SLOT_COLS].sum(min_count=1)
    pops = axes(df.loc[df["activity"].astype(str).str.startswith("00_")]).set_index(["g", "a15", "e"])["population_k"]
    acc = np.zeros((gb.D_GROUPS, len(st.SLOT_COLS)))
    wsum = np.zeros(gb.D_GROUPS)
    for key, row in vals.iterrows():
        g, a15, e = cast(tuple, key)
        dd = gb.d_index(int(g), int(st.AGE15_TO_7[int(a15)]), int(e))
        p = float(pops.loc[(g, a15, e)])
        acc[dd] += p * row.to_numpy(dtype=np.float64) / 100.0
        wsum[dd] += p
    return acc / wsum[:, None]


def rate_implied_wake(r: FloatArr) -> FloatArr:
    """睡眠の時刻別行動者率から平均起床時刻を近似する（時）, (28, 96) → (28,)

    Note:
        04:00 に眠っていた人が 12:00 までに 1 回だけ起きると仮定した生存関数の積分:
        起床 ≈ 4 + 0.25 × Σ_{04:00〜12:00} r(s) / r(04:00)。身の回りの用事を含めた曲線に当てると、
        起きたあとの身支度が睡眠に続く前提になるので、定義の差を大きめに見積もる
    """
    rr = np.asarray(r, dtype=np.float64)
    return 4.0 + SLOT_HOURS * np.sum(rr[:, WAKE_SLOTS] / rr[:, [0]], axis=1)


def rate_implied_bed(r: FloatArr) -> FloatArr:
    """睡眠の時刻別行動者率から平均就寝時刻を近似する（時、0〜36 時の軸）, (28, 96) → (28,)

    Note:
        17:00〜翌 04:00 の間に 1 回だけ床に就き、03:45 の率を「その夜に眠る人の全体」とみなす:
        就寝 ≈ 17 + 0.25 × Σ_{17:00〜04:00} (1 − r(s) / r(03:45))
    """
    rr = np.asarray(r, dtype=np.float64)
    share = np.clip(rr[:, BED_FIRST_SLOT:LAST_SLOT + 1] / rr[:, [LAST_SLOT]], 0.0, 1.0)
    return 17.0 + SLOT_HOURS * np.sum(1.0 - share, axis=1)


def sleep_definition_floor(atus: AtusData, refs: dict[str, Any], tgt: dict[str, Any],
                           episodes: pd.DataFrame | None = None) -> pd.DataFrame:
    """起床・就寝の定義の床（身の回りの用事を睡眠に含めたことで出るずれ）を測る

    Note:
        1. ATUS（正確）：12 分類の取り出し（今の評価と同じ）と、睡眠だけの取り出しの差 delta_us
        2. 近似の確かめ：同じ近似を ATUS の率に当てた差 delta_us_rate と delta_us の比 calib
        3. 日本（推定）：20 分類の 01_睡眠 と 01+02 の曲線に近似を当てた差 delta_jp_rate と、
           calib で較正した delta_jp_cal。近似の当てはまりは、睡眠だけの近似値と公表値の差 jp_check で見る
        どれも 28 群を平均時刻編の推定人口で加重する（eval_overview の wake_bias・bed_bias と同じ）

    Returns:
        行 wake・bed・sleep_span（就寝から起床までの長さ、span_floor_row）、列 atus_merged_bias・atus_sleep_bias・delta_us・delta_us_rate・calib・delta_jp_rate・
        delta_jp_cal・jp_check・floor_lo・floor_hi・atus_sleep_same_sign（睡眠だけで測った日米差が
        全体の符号と同じ群の数）
    """
    ep = pd.read_csv(EPISODES_PATH) if episodes is None else episodes
    pop = _mt_pop(refs)
    sleep_only = binary_schedules(atus, ep, "sleep")
    merged = derived_times_by_group(atus.sched, atus.d, atus.w)
    sleep = derived_times_by_group(sleep_only, atus.d, atus.w)
    r_merged = atus_rates(atus)[:, SP, :]
    r_sleep = np.asarray(agr.group_rates(sleep_only, atus.d, atus.w), dtype=np.float64)[:, SP, :]
    jp_sleep = stula_activity_curve((STULA_SLEEP,))
    jp_merged = np.asarray(tgt["group_rates_tbl"], dtype=np.float64)[:, SP, :]
    fns = {"wake": rate_implied_wake, "bed": rate_implied_bed}
    rows: list[dict[str, Any]] = []
    sleep_gaps: dict[str, FloatArr] = {}
    for kind, fn in fns.items():
        pub = np.asarray(refs["mt"][f"{kind}_hour"], dtype=np.float64)
        delta_us = gb.population_weighted_mean(merged[kind] - sleep[kind], pop)
        delta_us_rate = gb.population_weighted_mean(fn(r_merged) - fn(r_sleep), pop)
        calib = delta_us / delta_us_rate
        delta_jp_rate = gb.population_weighted_mean(fn(jp_merged) - fn(jp_sleep), pop)
        sleep_gap = sleep[kind] - pub
        sleep_gaps[kind] = sleep_gap
        overall_sign = np.sign(gb.population_weighted_mean(sleep_gap, pop))
        rows.append({"kind": kind,
                     "atus_merged_bias": gb.population_weighted_mean(merged[kind] - pub, pop),
                     "atus_sleep_bias": gb.population_weighted_mean(sleep_gap, pop),
                     "delta_us": delta_us, "delta_us_rate": delta_us_rate, "calib": calib,
                     "delta_jp_rate": delta_jp_rate, "delta_jp_cal": delta_jp_rate * calib,
                     "jp_check": gb.population_weighted_mean(fn(jp_sleep) - pub, pop),
                     "floor_lo": min(delta_us, delta_jp_rate * calib),
                     "floor_hi": max(delta_us, delta_jp_rate * calib),
                     "atus_sleep_same_sign": int((np.sign(sleep_gap) == overall_sign).sum())})
    tbl = pd.DataFrame(rows).set_index("kind")
    span_gap = sleep_gaps["wake"] - sleep_gaps["bed"]
    span_same_sign = int((np.sign(span_gap) == np.sign(gb.population_weighted_mean(span_gap, pop))).sum())
    tbl.loc[SPAN_KEY] = pd.Series(span_floor_row(tbl.loc["wake"], tbl.loc["bed"], span_same_sign))
    tbl["atus_sleep_same_sign"] = tbl["atus_sleep_same_sign"].astype(int)
    return tbl


def span_floor_row(wake: pd.Series, bed: pd.Series, same_sign: int) -> dict[str, float]:
    """起床の床の行と就寝の床の行から、就寝から起床までの長さの床の行を作る

    Note:
        長さのずれ ＝ 起床のずれ − 就寝のずれ。SPAN_LINEAR_COLS はどれも同じ重みの人口加重平均の差なので、
        行どうしの引き算がそのまま長さの値になる。delta_jp_cal は起床と就寝をそれぞれ較正してから引く
        （長さで較正し直さない）。calib は参考に delta_us / delta_us_rate を入れる

    Args:
        wake: sleep_definition_floor の起床の行
        bed: 同じく就寝の行
        same_sign: 睡眠だけで測った長さの日米差が、全体の符号と同じ群の数

    Returns:
        列名 → 値（sleep_definition_floor の列と同じ）
    """
    row = {col: float(wake[col]) - float(bed[col]) for col in SPAN_LINEAR_COLS}
    row["calib"] = row["delta_us"] / row["delta_us_rate"]
    row["floor_lo"] = min(row["delta_us"], row["delta_jp_cal"])
    row["floor_hi"] = max(row["delta_us"], row["delta_jp_cal"])
    row["atus_sleep_same_sign"] = float(same_sign)
    return row


def floors_from(floor_tbl: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """sleep_definition_floor の表から closure_table の floors を作る"""
    return {kind: (float(floor_tbl.loc[kind, "floor_lo"]), float(floor_tbl.loc[kind, "floor_hi"]))
            for kind in TIME_KINDS}


def floor_excess_table(result: GapResult) -> pd.DataFrame:
    """起床・就寝・長さのずれを、定義の床と並べる（6.6 の表）

    Args:
        result: build の戻り値

    Returns:
        行 = 手法（ATUS を含む）、列 = (項目, ずれ・床の外) の 2 段。床の外 = 床の区間からはみ出た分
        （区間の内なら 0、時）
    """
    floors = floors_from(result.floor)
    sub = result.gaps.loc[result.gaps["item"].isin(TIME_KINDS)]
    piv = sub.pivot_table(index="method", columns="item", values="gap", sort=False)
    labels = {k: item_by_key(k).label for k in TIME_KINDS}
    cols: dict[tuple[str, str], pd.Series] = {}
    for kind in TIME_KINDS:
        gap = piv[kind]
        cols[(labels[kind], "ずれ（時）")] = gap
        cols[(labels[kind], "床の外（時）")] = gap.map(lambda g, k=kind: excess(float(g), floors[k]))
    return pd.DataFrame(cols)


# ============================================================
# 6. まとめて作る・書き出す
# ============================================================
@dataclasses.dataclass
class GapResult:
    """日米差の計算結果

    Attributes:
        gaps: 縦持ち。列 method_key・method・family・item・label・gap
        truth: 日本の公表表の値（ITEMS の key → 値）
        closure: closure_table の戻り値
        floor: sleep_definition_floor の戻り値
        composition: composition_effect の戻り値
        sex: sex_table の戻り値
        atus_g3: ATUS の群ごとの差の分解（group_eval_data.anova_by の戻り値）
        groups: group_size_table の戻り値
        resample: resample_check の戻り値
        teacher: ATUS の正確な率で測った教師への適合（rate_mse・rate_mae・dev_rmse・dev_mae）
    """
    gaps: pd.DataFrame
    truth: dict[str, float]
    closure: pd.DataFrame
    floor: pd.DataFrame
    composition: pd.DataFrame
    sex: pd.DataFrame
    atus_g3: pd.DataFrame
    groups: pd.DataFrame
    resample: dict[str, float]
    teacher: dict[str, float]


def teacher_fit(rates: FloatArr, tgt: dict[str, Any]) -> dict[str, float]:
    """時刻別行動者率の教師への適合（stage2_targets.eval_against、12 活動、28 群すべて）"""
    mu = np.asarray(agr.to_act_major(rates), dtype=np.float64)
    res = sc.st.eval_against(mu, tgt, np.ones(len(ACT_NAMES), dtype=bool))
    return {k: float(res[k]) for k in ("rate_mse", "rate_mae", "dev_rmse", "dev_mae")}


def build(seed: int = sc.SEED, methods: list[Any] | None = None, models: list[ModelSpec] | None = None) -> GapResult:
    """手法（既定は 11 手法）と ATUS（日本の群構成）の日米差の表をまとめて作る

    Args:
        seed: 種
        methods: 差を測る手法（group_eval_data.Method の list）。None なら ge.METHODS。候補モデルは ge.CANDIDATE_METHODS
        models: 縮み率の行（closure_table の models）。None なら default_models()

    Raises:
        ValueError: プールが無い手法があるとき（縮み率には Pre・Fine・SA がすべて要る）
    """
    pools, missing = ge.load_pools(seed, methods)
    if missing:
        raise ValueError(f"プールが無い手法: {missing}")
    refs = ge.load_refs()
    tgt = sc.st.load_stula_targets()
    atus = load_atus()
    atus_pool = build_atus_pool(atus)
    rates = atus_rates(atus)

    gaps: dict[str, dict[str, float]] = {key: gap_items(pool, tgt, refs) for key, pool in pools.items()}
    gaps[ATUS_JP_KEY] = gap_items(atus_pool, tgt, refs, rates=rates)
    truth = truth_values(tgt, refs)
    floor = sleep_definition_floor(atus, refs, tgt)
    labels = METHOD_LABELS | {ATUS_JP_KEY: ATUS_JP_LABEL}
    long = pd.DataFrame([{"method_key": mk, "method": labels[mk], "family": item.family, "item": item.key,
                          "label": item.label, "gap": vals[item.key]}
                         for mk, vals in gaps.items() for item in ITEMS])
    resp = ge.all_responses({ATUS_JP_KEY: atus_pool}, refs)
    responses = ["part_absmean", "wake", "bed", *[f"part_{ge.ACT_JA[c]}" for c in ge.EXACT_ACTS]]
    return GapResult(gaps=long, truth=truth, closure=closure_table(gaps, truth, floors_from(floor), models), floor=floor,
                     composition=composition_effect(atus, tgt), sex=sex_table(pools, atus, atus_pool, tgt, refs),
                     atus_g3=ge.anova_by(resp, responses, [ATUS_JP_KEY]), groups=group_size_table(atus),
                     resample=resample_check(atus, atus_pool), teacher=teacher_fit(rates, tgt))


def wide_gaps(result: GapResult, family: str, methods: list[Any] | None = None) -> pd.DataFrame:
    """1 つの分類の差を、行 項目 × 列（日本・ATUS・手法）の表にする（methods が None なら 11 手法）"""
    sub = result.gaps.loc[result.gaps["family"] == family]
    piv = sub.pivot(index="label", columns="method", values="gap")
    order = [it.label for it in ITEMS if it.family == family]
    cols = [ATUS_JP_LABEL] + [m.label for m in (ge.METHODS if methods is None else methods)]
    piv = piv.reindex(index=order, columns=cols)
    truth = pd.Series({it.label: result.truth[it.key] for it in ITEMS if it.family == family}, name="日本（公表）")
    out = pd.concat([truth.reindex(order), piv], axis=1)
    out.columns.name = None
    return out


def class_counts(closure_tbl: pd.DataFrame, us_jp_only: bool = True, models: list[str] | None = None) -> pd.DataFrame:
    """分類 × モデルの項目数（行 family、列 (モデル, 分類)）

    Args:
        closure_tbl: closure_table の戻り値
        us_jp_only: True なら日米差のある項目（列 us_jp）だけを数える
        models: 列に並べるモデルの名前の順。None なら mp.ARMS の順
    """
    tbl = closure_tbl.loc[closure_tbl["us_jp"]] if us_jp_only else closure_tbl
    cnt = tbl.groupby(["family", "model", "class"]).size().unstack(["model", "class"], fill_value=0)
    models = [ge.MODEL_LABELS[m] for m in ge.mp.ARMS] if models is None else models
    cols = [(m, c) for m in models for c in CLASS_ORDER if (m, c) in cnt.columns]
    return cnt.reindex(index=[f for f in FAMILIES if f in cnt.index], columns=pd.MultiIndex.from_tuples(cols))


def actor_minutes(sex_tbl: pd.DataFrame) -> pd.DataFrame:
    """1 対 1 の 7 活動の、性別の「する人の割合」と「する人 1 人あたりの時間」

    Note:
        1 人あたりの時間（分）= 1 日の割合 × 1440 ÷ 日次行動者率。時刻別行動者率（A*）は割合 × 時間の積しか
        決めないので、同じ 1 日の割合でも「少ない人が長く」と「多い人が短く」を区別できない。第 70-3 表が
        この 2 つを分ける

    Returns:
        列 source・sex・activity・participation・share_pt・minutes_per_actor
    """
    piv = sex_tbl.pivot_table(index=["source", "sex", "activity"], columns="quantity", values="value").reset_index()
    piv = piv.dropna(subset=["participation"]).rename(columns={"share": "share_pt"})
    piv["minutes_per_actor"] = piv["share_pt"] / 100.0 * 1440.0 / piv["participation"]
    return piv[["source", "sex", "activity", "participation", "share_pt", "minutes_per_actor"]]


def save(result: GapResult, seed: int = sc.SEED, name: str = "us_jp") -> list[Path]:
    """表を outputs/eval_overview/ に書き出す

    Args:
        result: build の戻り値
        seed: 種
        name: ファイル名の頭（候補モデルの比較は eval_candidates_us_jp。eval_overview の CSV を上書きしない）

    Returns:
        書いたファイルのパス
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = {f"{name}_gap_seed{seed}.csv": result.gaps, f"{name}_closure_seed{seed}.csv": result.closure,
             f"{name}_sleep_floor.csv": result.floor.reset_index(), f"{name}_composition.csv": result.composition,
             f"{name}_sex_seed{seed}.csv": result.sex}
    out: list[Path] = []
    for name, frame in paths.items():
        p = OUT_DIR / name
        frame.to_csv(p, index=False)
        out.append(p)
    return out


def main() -> None:
    """表を作って書き出す（notebook を使わずに数値だけ出すとき）"""
    result = build()
    for p in save(result):
        print("書いた:", p.relative_to(sc.REPO_ROOT))


if __name__ == "__main__":
    main()
