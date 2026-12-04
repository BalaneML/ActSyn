"""
group_eval_data.py
==================
群別の評価（G3 崩れる軸の分解・G4 ルール違反の偏り）の notebook が使うデータを集める
（2026-11-30 の計画の手順 2）。計算はここに置き、notebook は呼び出しと図だけにする。

比べる手法（METHODS の順）:
    LSTM・VAE・GAN（最終 epoch から）・DDPM（幅 32、Fine は学習率 1e-4）の Pre-trained / Fine-tuned と、
    比較 a の SA（ルールあり、K = 10⁵、群あたり 100 本）。
    DDPM のプールは SQUID で作る（jobs/ddpm_eval_pools.sh）。無ければ飛ばして、その旨を返す。

群ごとの応答（group_responses の response 列）:
    part_<活動>   日次行動者率の誤差（生成 − 第 70-3 表）。1 対 1 で対応する 7 活動だけ
    part_absmean  上の 7 活動の |誤差| の平均（群の当てはまりの総合）
    wake / bed    起床・就寝の平均時刻のずれ（生成 − 公表、時）
    astar_mse     A* との二乗誤差（★学習に使った量なので診断用）

データフロー:

```mermaid
flowchart TD
    MP["mp.pool_path(stem)<br/>outputs/generated/group_eval/*_pool.npz"] --> LP["load_pools()<br/>dict[key → pool (28, M, 96)]"]
    SA["outputs/generated/sa_aggregate/sa_rules_K100000_N100_seed42_pool.npz"] --> LP
    LP --> GR["group_responses(pool, refs)<br/>long DataFrame（d・response・value・var）"]
    REF["load_refs()<br/>pub・mt・a_star"] --> GR
    LP --> RV["gb.rule_violation_by_group(pool)"]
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
import make_eval_pools as mp  # noqa: E402  # pyright: ignore[reportMissingImports]
import stage2_common as sc  # noqa: E402  # pyright: ignore[reportMissingImports]

gb: Any = sc._load("group_eval_group_breakdown", sc.REPO_ROOT / "src" / "eval" / "group_breakdown.py")
sp: Any = gb._published()

SA_POOL = sc.REPO_ROOT / "outputs" / "generated" / "sa_aggregate" / "sa_rules_K100000_N100_seed42_pool.npz"
ACT_JA: tuple[str, ...] = ("睡眠・身の回りの用事", "食事", "仕事", "学業", "家事", "介護・看護／育児", "買い物",
                           "移動・通勤通学", "余暇・交際", "スポーツ", "ボランティア・社会参加", "その他")
EXACT_ACTS: tuple[int, ...] = tuple(int(c) for c in sp.EXACT_COMMON)

IntArr = npt.NDArray[np.int64]
FloatArr = npt.NDArray[np.float64]


@dataclasses.dataclass(frozen=True)
class Method:
    """比べる手法 1 つ

    Attributes:
        key: 短い名前（例: lstm_fine）
        label: 図と表に出す名前（例: LSTM Fine-tuned）
        model: make_eval_pools.ARMS のキー。SA は "sa"
        stage: "pre" / "fine" / "sa"
    """
    key: str
    label: str
    model: str
    stage: str


MODEL_LABELS: dict[str, str] = {"lstm": "LSTM", "vae_minimal": "VAE", "gan_minimal_final": "GAN",
                                "ddpm_minimal": "DDPM", "gru_minimal": "GRU"}
STAGE_LABELS: dict[str, str] = {"pre": "Pre-trained", "fine": "Fine-tuned"}
METHODS: list[Method] = [
    *[Method(f"{m}_{s}", f"{MODEL_LABELS[m]} {STAGE_LABELS[s]}", m, s) for m in mp.ARMS for s in mp.STAGES],
    Method("sa", "SA", "sa", "sa"),
]


def method_pool_path(method: Method, seed: int = sc.SEED) -> Path:
    """手法のプールのパス（Pre/Fine は make_eval_pools の保存先）

    Note:
        stem を作るのに adapter の stage1_tag が要るので、Pre-trained を CPU に読む（軽い）。
        DDPM も読み込みだけなら CPU でよい
    """
    if method.stage == "sa":
        return SA_POOL
    adapter = sc.load_adapter(method.model, seed, "cpu")
    return mp.pool_path(mp.arm_stem(adapter, method.model, method.stage, seed))


def load_pools(seed: int = sc.SEED) -> tuple[dict[str, IntArr], list[str]]:
    """全手法のプールを読む

    Returns:
        (key → pool (28, M, 96) int64, 無くて飛ばした手法の key の list)
    """
    pools: dict[str, IntArr] = {}
    missing: list[str] = []
    for m in METHODS:
        path = method_pool_path(m, seed)
        if not path.exists():
            missing.append(m.key)
            continue
        if m.stage == "sa":
            with np.load(path) as z:
                pools[m.key] = np.asarray(z["pool"], dtype=np.int64)
        else:
            pools[m.key] = mp.load_pool(path)
    return pools, missing


def load_refs() -> dict[str, Any]:
    """比べる相手：第 70-3 表（pub）・起床就寝（mt）・A*（a_star (28, 12, 96)）・日本の推定人口（pop）"""
    tgt = sc.st.load_stula_targets()
    pub = sp.load_participation()
    return {"pub": pub, "mt": sp.load_mean_times(), "pop": np.asarray(pub["pop"], dtype=np.float64),
            "a_star": np.asarray(tgt["group_rates_tbl"], dtype=np.float64)}


def group_responses(pool: IntArr, refs: dict[str, Any]) -> pd.DataFrame:
    """1 つの手法の、群ごとの応答を縦持ちで返す

    Args:
        pool: 群別サンプルプール (28, M, 96)
        refs: load_refs() の戻り値

    Returns:
        列 d・response・value・var の DataFrame（var は床の分散。無い応答は NaN）
    """
    rows: list[dict[str, Any]] = []
    err, var = gb.participation_error_by_group(pool, refs["pub"])
    for c in EXACT_ACTS:
        for d in range(gb.D_GROUPS):
            rows.append({"d": d, "response": f"part_{ACT_JA[c]}", "value": err[d, c], "var": var[d, c]})
    absmean = np.nanmean(np.abs(err[:, list(EXACT_ACTS)]), axis=1)
    for d in range(gb.D_GROUPS):
        rows.append({"d": d, "response": "part_absmean", "value": absmean[d], "var": np.nan})
    for kind in ("wake", "bed"):
        e, v, _ = gb.mean_time_error_by_group(pool, refs["mt"], kind)
        for d in range(gb.D_GROUPS):
            rows.append({"d": d, "response": kind, "value": e[d], "var": v[d]})
    rates = np.asarray(sc.cur.pool_to_slot_rates(pool), dtype=np.float64)
    mse = gb.slot_rate_mse_by_group(rates, refs["a_star"])
    for d in range(gb.D_GROUPS):
        rows.append({"d": d, "response": "astar_mse", "value": mse[d], "var": np.nan})
    return pd.DataFrame(rows)


def all_responses(pools: dict[str, IntArr], refs: dict[str, Any]) -> pd.DataFrame:
    """全手法の group_responses を縦に積む（列 method を足す）"""
    frames = [group_responses(pool, refs).assign(method=key) for key, pool in pools.items()]
    return pd.concat(frames, ignore_index=True).merge(gb.group_table(), on="d")


def anova_by(resp: pd.DataFrame, responses: list[str], methods: list[str]) -> pd.DataFrame:
    """手法 × 応答ごとに three_way_anova を当て、項の割合の表にする

    Args:
        resp: all_responses の戻り値（または Fine − Pre の差を同じ形にしたもの）
        responses: 分解する応答
        methods: 手法の key

    Returns:
        行 (method, response)、列 grand_mean・各項の割合・resid_to_floor の DataFrame
    """
    results: dict[str, dict[str, Any]] = {}
    for m in methods:
        for r in responses:
            sub = cast(pd.DataFrame, resp[(resp["method"] == m) & (resp["response"] == r)]).sort_values(by="d")
            if len(sub) != gb.D_GROUPS or bool(sub["value"].isna().any()):
                continue
            var = sub["var"].to_numpy(dtype=np.float64)
            out = gb.three_way_anova(sub["value"].to_numpy(dtype=np.float64),
                                     None if np.isnan(var).all() else var)
            results[f"{m}|{r}"] = out
    tbl = gb.anova_table(results)
    tbl.index = pd.MultiIndex.from_tuples([tuple(i.split("|")) for i in tbl.index], names=["method", "response"])
    return tbl


def fine_minus_pre(resp: pd.DataFrame) -> pd.DataFrame:
    """各モデルの Fine − Pre の差を、all_responses と同じ形（method = <model>_delta）で返す

    Note:
        分散は Pre と Fine の床の和（2 つのプールは別の重みで作るので独立とみなす）
    """
    frames = []
    for model in mp.ARMS:
        pre = resp[resp["method"] == f"{model}_pre"]
        fine = resp[resp["method"] == f"{model}_fine"]
        if pre.empty or fine.empty:
            continue
        mrg = pre.merge(fine, on=["d", "response"], suffixes=("_pre", "_fine"))
        frames.append(pd.DataFrame({"d": mrg["d"], "response": mrg["response"],
                                    "value": mrg["value_fine"] - mrg["value_pre"],
                                    "var": mrg["var_fine"] + mrg["var_pre"], "method": f"{model}_delta"}))
    if not frames:
        return pd.DataFrame(columns=["d", "response", "value", "var", "method"])
    return pd.concat(frames, ignore_index=True).merge(gb.group_table(), on="d")


def atus_rule_reference() -> pd.DataFrame:
    """ATUS 平日の実データ（12 分類）でのルールの違反の割合（調査ウェイト TUFINLWGT で加重）

    Note:
        ★正解ではない。12 分類にまとめたことで、文献の閾値が実データでどれだけ破られるかを見る
        「目盛りの確認」にだけ使う（2026-11-30 のユーザー決定：米国を正解にしない）。
        実データでも多く破られるルールは、H（ほぼ全員が満たす）としては成り立たない

    Returns:
        列 rule・atus_weighted の DataFrame
    """
    agr = sc._load("group_eval_atus_group_rates", sc.REPO_ROOT / "src" / "eval" / "atus_group_rates.py")
    sched, _, w = agr.load_atus_weekday()
    vm = gb.sr.violation_matrix(sched)
    wn = w / w.sum()
    return pd.DataFrame({"rule": [r.key for r in gb.sr.RULES], "atus_weighted": (wn[:, None] * vm).sum(axis=0)})
