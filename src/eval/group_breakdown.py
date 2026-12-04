"""
group_breakdown.py
==================
28 群（性 2 × 年齢 7 × 就業 2）ごとの評価と、群ごとの誤差を性・年齢・就業に分解する関数
（2026-11-30 の計画：G3 崩れる軸の分解・G4 ルール違反の群ごとの偏り）

群の番号は stage2_targets.d_index と同じ: d = 性 × 14 + 年齢 × 2 + 就業
（性 0 = 男・1 = 女、年齢 0 = 15〜24 歳 … 6 = 75 歳以上、就業 0 = 無業・1 = 有業）

G3 の分解：28 群は 2 × 7 × 2 の完全な格子で、各群に値が 1 つずつある。群を等しく扱う（群の単純平均）
直交な分散分析で、群の間のばらつき（総平方和）を次の項に分ける:

    y[s, a, e] = 全体の平均 + 性 + 年齢 + 就業 + 性×年齢 + 性×就業 + 年齢×就業 + 残り（3 次の交互作用）

残りの平均平方と、群ごとの床（標本誤差の分散）の平均を比べ、残りが雑音の大きさかを見る。

データフロー:

```mermaid
flowchart TD
    POOL["pool (28, M, 96)"] --> PE["participation_error_by_group(pool, pub)<br/>err (28, 12)・var (28, 12)"]
    PUB["sp.load_participation()<br/>part20・n_layer"] --> PE
    POOL --> TE["mean_time_error_by_group(pool, pub_mt)<br/>err (28,)・var (28,)"]
    MT["sp.load_mean_times()"] --> TE
    POOL --> RV["rule_violation_by_group(pool, rules)<br/>DataFrame（rule・d・rate・se）"]
    PE --> AN["three_way_anova(y, var)<br/>項ごとの平方和の割合・残りと床の比"]
    TE --> AN
    RV --> AN
```
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path) -> Any:
    """sys.modules に一意名で載せる（src/eval の他モジュールと同じ作法）"""
    cached = sys.modules.get(name)
    if cached is not None and getattr(cached, "__file__", None) == str(path):
        return cached
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sr: Any = _load("group_breakdown_schedule_rules", REPO_ROOT / "src" / "eval" / "schedule_rules.py")
sdt: Any = _load("group_breakdown_stula_derived_times", REPO_ROOT / "src" / "eval" / "stula_derived_times.py")

N_SEX, N_AGE, N_EMP = 2, 7, 2
D_GROUPS = N_SEX * N_AGE * N_EMP          # 28
SEX_LABELS = ("男", "女")
AGE_LABELS = ("15-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75+")
EMP_LABELS = ("無業", "有業")
TERMS: tuple[str, ...] = ("性", "年齢", "就業", "性×年齢", "性×就業", "年齢×就業", "残り")

FloatArr = npt.NDArray[np.float64]
IntArr = npt.NDArray[np.int64]


# ============================================================
# 1. 群の番号と軸
# ============================================================
def d_index(s: int, a: int, e: int) -> int:
    """(性, 年齢, 就業) → 群の番号（stage2_targets.d_index と同じ式）"""
    return s * (N_AGE * N_EMP) + a * N_EMP + e


def group_table() -> pd.DataFrame:
    """28 群の軸の表（d・sex・age・emp と、その日本語の名前）"""
    rows = []
    for s in range(N_SEX):
        for a in range(N_AGE):
            for e in range(N_EMP):
                rows.append({"d": d_index(s, a, e), "sex": s, "age": a, "emp": e,
                             "sex_label": SEX_LABELS[s], "age_label": AGE_LABELS[a], "emp_label": EMP_LABELS[e],
                             "label": f"{SEX_LABELS[s]}{AGE_LABELS[a]}{EMP_LABELS[e]}"})
    return pd.DataFrame(rows).sort_values("d").reset_index(drop=True)


def to_cube(y: FloatArr) -> FloatArr:
    """群の順の (28,) → (性 2, 年齢 7, 就業 2)"""
    v = np.asarray(y, dtype=np.float64)
    if v.shape != (D_GROUPS,):
        raise ValueError(f"y は ({D_GROUPS},) のはず: {v.shape}")
    return v.reshape(N_SEX, N_AGE, N_EMP)


# ============================================================
# 2. 群ごとの値と床
# ============================================================
def participation_error_by_group(pool: IntArr, pub: dict) -> tuple[FloatArr, FloatArr]:
    """日次行動者率の群ごとの誤差と、その標本誤差の分散

    Note:
        1. 1 対 1 の 7 活動（sp.EXACT_COMMON）は 生成 − 公表。分散は公表側 p(1−p)/n_layer と
           生成側 q(1−q)/M の和（どちらも二項。公表側は層化抽出の design effect を無視した下限）
        2. 和集合の 5 活動（sp.UNION_COMMON）は区間の外への外れ（区間の内なら 0、下に外れれば負）。
           区間の幅は標本誤差ではないので、分散は NaN

    Args:
        pool: 群別サンプルプール, dtype=int64, (28, M, 96)
        pub: stage2_published.load_participation() の戻り値

    Returns:
        (err, var)。どちらも (28, 12)
    """
    sp = _published()
    gen = np.asarray(sp.participation_from_pool(pool), dtype=np.float64)
    lo, hi = sp.common12_bounds(pub["part20"])
    m = np.asarray(pool).shape[1]
    n_layer = np.asarray(pub["n_layer"], dtype=np.float64)[:, None]
    err = np.full(gen.shape, np.nan)
    var = np.full(gen.shape, np.nan)
    ex = list(sp.EXACT_COMMON)
    err[:, ex] = gen[:, ex] - lo[:, ex]
    var[:, ex] = lo[:, ex] * (1 - lo[:, ex]) / n_layer + gen[:, ex] * (1 - gen[:, ex]) / m
    un = list(sp.UNION_COMMON)
    err[:, un] = np.where(gen[:, un] < lo[:, un], gen[:, un] - lo[:, un],
                          np.where(gen[:, un] > hi[:, un], gen[:, un] - hi[:, un], 0.0))
    return err, var


def mean_time_error_by_group(pool: IntArr, pub_mt: dict, kind: str) -> tuple[FloatArr, FloatArr, FloatArr]:
    """起床・就寝の平均時刻の群ごとのずれ（生成 − 公表、時）と、生成側の標本誤差の分散

    Note:
        公表の平均時刻の標本誤差は表に無いので、分散は生成側（sd² / 時刻が定まった人数）だけ。
        床としては下限になる

    Args:
        pool: 群別サンプルプール, dtype=int64, (28, M, 96)
        pub_mt: stage2_published.load_mean_times() の戻り値
        kind: "wake" / "bed"

    Returns:
        (err, var, undef_gap)。どれも (28,)。undef_gap は 生成の不詳率 − 公表の不詳率

    Raises:
        ValueError: kind が wake / bed でないとき
    """
    if kind not in ("wake", "bed"):
        raise ValueError(f"kind は wake / bed: {kind}")
    arr = np.asarray(pool)
    m = arr.shape[1]
    err = np.full(D_GROUPS, np.nan)
    var = np.full(D_GROUPS, np.nan)
    gap = np.full(D_GROUPS, np.nan)
    for d in range(D_GROUPS):
        s = sdt.derived_time_summary(arr[d])
        n_def = m * (1.0 - s[f"{kind}_undef_rate"])
        err[d] = s[f"{kind}_mean"] - float(pub_mt[f"{kind}_hour"][d])
        var[d] = s[f"{kind}_sd"] ** 2 / n_def if n_def > 0 else np.nan
        gap[d] = s[f"{kind}_undef_rate"] - (1.0 - float(pub_mt[f"{kind}_actor_rate"][d]))
    return err, var, gap


def rule_violation_by_group(pool: IntArr, rules: list | None = None) -> pd.DataFrame:
    """ルールごと・群ごとの違反の割合と、その二項の標準誤差

    Args:
        pool: 群別サンプルプール, dtype=int64, (28, M, 96)
        rules: schedule_rules.ScheduleRule の list。None なら sr.RULES 全部

    Returns:
        列 rule・kind・provisional・d・rate・n・se の DataFrame（群の軸の列も付ける）
    """
    rs = sr.RULES if rules is None else rules
    arr = np.asarray(pool, dtype=np.int64)
    m = arr.shape[1]
    rows = []
    for d in range(arr.shape[0]):
        vm = sr.violation_matrix(arr[d], rs)                # (M, R)
        rate = vm.mean(axis=0)
        for j, rule in enumerate(rs):
            p = float(rate[j])
            rows.append({"rule": rule.key, "kind": rule.kind, "provisional": rule.provisional, "d": d,
                         "rate": p, "n": m, "se": float(np.sqrt(p * (1 - p) / m))})
    return pd.DataFrame(rows).merge(group_table(), on="d")


def slot_rate_mse_by_group(rates: FloatArr, a_star: FloatArr) -> FloatArr:
    """群ごとの A* との二乗誤差（12 活動 × 96 スロットの平均）, (28, 12, 96) × 2 → (28,)

    Note:
        A* は Stage 2 の学習に使った量なので、この値は**診断用**（評価の根拠にはしない）
    """
    diff = np.asarray(rates, dtype=np.float64) - np.asarray(a_star, dtype=np.float64)
    return np.nanmean(diff ** 2, axis=(1, 2))


# ============================================================
# 3. G3：性・年齢・就業への分解
# ============================================================
def three_way_anova(y: FloatArr, var: FloatArr | None = None) -> dict[str, Any]:
    """群ごとの値 (28,) を、群を等しく扱う直交な分散分析で項に分ける

    Note:
        1. 2 × 7 × 2 の格子に値が 1 つずつなので、主効果と 2 次の交互作用まで当てはめ、
           3 次の交互作用を「残り」にする。格子が完全なので各項の平方和は順序によらない
        2. share は「群の間のばらつき（全体の平均の周りの平方和）」に占める割合。全体の平均（すべての群に
           共通のずれ）は share に入らないので、grand_mean として別に返す
        3. var を渡すと、残りの平均平方（自由度 6 × 1 × 1 = 6）と床の分散の平均の比 resid_to_floor を返す。
           1 前後なら、3 次の交互作用は標本誤差で説明できる

    Args:
        y: 群ごとの値, (28,)。NaN があってはいけない
        var: 群ごとの標本誤差の分散, (28,), default=None

    Returns:
        grand_mean・ss_total・ss（項 → 平方和）・share（項 → 割合）・df（項 → 自由度）・
        effects（主効果の配列）・resid_to_floor

    Raises:
        ValueError: y に NaN があるとき
    """
    cube = to_cube(y)
    if np.isnan(cube).any():
        raise ValueError("y に NaN がある（分解には 28 群すべての値が要る）")
    m = cube.mean()
    ms = cube.mean(axis=(1, 2))                # (2,)
    ma = cube.mean(axis=(0, 2))                # (7,)
    me = cube.mean(axis=(0, 1))                # (2,)
    msa = cube.mean(axis=2)                    # (2, 7)
    mse_ = cube.mean(axis=1)                   # (2, 2)
    mae = cube.mean(axis=0)                    # (7, 2)

    s_eff = ms - m
    a_eff = ma - m
    e_eff = me - m
    sa = msa - ms[:, None] - ma[None, :] + m
    se_ = mse_ - ms[:, None] - me[None, :] + m
    ae = mae - ma[:, None] - me[None, :] + m
    fitted = (m + s_eff[:, None, None] + a_eff[None, :, None] + e_eff[None, None, :]
              + sa[:, :, None] + se_[:, None, :] + ae[None, :, :])
    resid = cube - fitted

    ss = {
        "性": float(N_AGE * N_EMP * (s_eff ** 2).sum()),
        "年齢": float(N_SEX * N_EMP * (a_eff ** 2).sum()),
        "就業": float(N_SEX * N_AGE * (e_eff ** 2).sum()),
        "性×年齢": float(N_EMP * (sa ** 2).sum()),
        "性×就業": float(N_AGE * (se_ ** 2).sum()),
        "年齢×就業": float(N_SEX * (ae ** 2).sum()),
        "残り": float((resid ** 2).sum()),
    }
    df = {"性": 1, "年齢": 6, "就業": 1, "性×年齢": 6, "性×就業": 1, "年齢×就業": 6, "残り": 6}
    ss_total = float(((cube - m) ** 2).sum())
    share = {k: (v / ss_total if ss_total > 0 else float("nan")) for k, v in ss.items()}
    out: dict[str, Any] = {"grand_mean": float(m), "ss_total": ss_total, "ss": ss, "share": share, "df": df,
                           "effects": {"性": s_eff, "年齢": a_eff, "就業": e_eff}, "resid_to_floor": float("nan")}
    if var is not None:
        v = np.asarray(var, dtype=np.float64)
        out["resid_to_floor"] = float((ss["残り"] / df["残り"]) / np.nanmean(v))
    return out


def anova_table(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """three_way_anova の結果を、名前（手法など）× 項の割合の表にする

    Args:
        results: 名前 → three_way_anova の戻り値

    Returns:
        行が名前、列が grand_mean・各項の割合・resid_to_floor の DataFrame
    """
    rows = []
    for name, r in results.items():
        row: dict[str, Any] = {"name": name, "grand_mean": r["grand_mean"]}
        row.update({k: r["share"][k] for k in TERMS})
        row["resid_to_floor"] = r["resid_to_floor"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("name")


def population_weighted_mean(y: FloatArr, pop: FloatArr) -> float:
    """群ごとの値を日本の推定人口で加重平均する（NaN の群は除く）"""
    v = np.asarray(y, dtype=np.float64)
    w = np.asarray(pop, dtype=np.float64)
    ok = ~np.isnan(v)
    return float((v[ok] * w[ok]).sum() / w[ok].sum())


def _published() -> Any:
    """stage2_published を読む（重いので使うときだけ）"""
    return _load("group_breakdown_stage2_published",
                 REPO_ROOT / "src" / "models" / "DDPM_Aggregate_Simple" / "stage2_published.py")
