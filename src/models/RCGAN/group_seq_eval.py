"""
group_seq_eval.py
=================
P01 RCGAN の評価のうち、既存の eval_overview に無い 2 つを計算する（2026-12-05 の計画）

    1. 群ごとの 1 日のつながり（P01 §7）: 28 群それぞれで、生成と ATUS 平日（調査ウェイトで加重）の
       切替回数の平均・切替回数の分布の EMD・活動遷移の JSD・活動ごとの 1 回の継続時間の誤差・最長の睡眠のまとまり・
       時刻別行動者率の MAE（pt）を出す。★ATUS は米国の目盛りで、日本への適合ではない（JP の個票は無い）
    2. Stage 1 の A・B・C の比較: 条件なしの RGAN（B）は群を持たないので、全体の比較は ATUS の val 分割（373 人、重みなし）と、
       val 分割の条件を K 回ずつ繰り返して引いたプールで行う。B は条件を使わないので同じ条件の列を渡しても条件は効かない

群ごとの時刻別行動者率の A* との誤差（JP の集計への適合）は eval_overview.group_rate_fit がすでに出すので、ここでは計算しない。

データフロー:

```mermaid
flowchart TD
    ATUS["sm.load_data()<br/>cond_idx・sched・weight"] --> GD["sm.cond_to_d → d_real"]
    POOL["pool (28, M, 96)<br/>rc.group_pool / adapter.group_pool"] --> GS["group_sequence_metrics(pool, sched_real, d_real, w_real)"]
    GD --> GS
    GS --> GDF["DataFrame d・metric・value"]
    VAL["gm.load_split() の val_part"] --> PS["sample_for_conds(kind, model, val_cond × K)"]
    PS --> PM["sequence_metrics(gen, val_sched)"]
    VAL --> PM
    PM --> PDF["DataFrame model・metric・value"]
```

使い方:
    .venv/bin/python src/models/RCGAN/group_seq_eval.py --seed 42            # Stage 1 の A・B・C を比べる

出力:
    outputs/rcgan/stage1_population_seed{種}.csv   全体の比較（model・metric・value）
    outputs/rcgan/stage1_by_group_seed{種}.csv     群ごとの比較（model・d・metric・value）
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]


def _load(name: str, path: Path) -> Any:
    """sys.modules に一意名で載せる（同じファイルが既に載っていればそれを返す）"""
    cached = sys.modules.get(name)
    cached_file = getattr(cached, "__file__", None)
    if cached is not None and cached_file is not None and Path(cached_file).resolve() == path.resolve():
        return cached
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


rc: Any = _load("rcgan_model", HERE / "model.py")
s2c: Any = _load("stage2_common", HERE.parent / "Stage2_Common" / "stage2_common.py")
im: Any = _load("individual_metrics", REPO_ROOT / "src" / "eval" / "individual_metrics.py")
spl: Any = _load("schedule_plausibility", REPO_ROOT / "src" / "eval" / "schedule_plausibility.py")
sm: Any = rc.sm
lm: Any = rc.lm
gm: Any = rc.gm

IntArr = npt.NDArray[np.int64]
FloatArr = npt.NDArray[np.float64]

OUT_DIR = REPO_ROOT / "outputs" / "rcgan"
SLOT_HOURS = 0.25
K_PER_PERSON = 10                     # 全体の比較で、val の 1 人の条件から引く本数
POP_SEED = 12345                      # 全体の比較の生成の種（EVAL_SEED と同じ値）
POOL_N = 256                          # 群ごとの比較の群あたりの本数（LSTM の POOL_N と同じ）


# ============================================================
# 1. 指標
# ============================================================
def _rates(sched: IntArr, w: FloatArr | None) -> FloatArr:
    """時刻別行動者率 (12, 96)。w が None なら重みなし"""
    wn = np.ones(len(sched)) if w is None else np.asarray(w, dtype=np.float64)
    onehot = np.eye(sm.NUM_ACT)[sched]                                              # (N, 96, 12)
    return np.einsum("n,nsa->as", wn, onehot) / wn.sum()


def sequence_metrics(gen: IntArr, real: IntArr, w_real: FloatArr | None) -> dict[str, float]:
    """生成（重みなし）と実データ（w_real で加重）の 1 日のつながりの比較

    Args:
        gen: 生成, (N_gen, 96)
        real: 実データ, (N_real, 96)
        w_real: 実データの重み (N_real,)。None なら重みなし

    Returns:
        {"switch_mean": 生成の切替回数の平均, "switch_mean_real": 実データの値, "switch_emd": 分布の EMD,
         "bigram_jsd": 遷移の JSD（対角を除く、行の出現で加重）, "dur_ep_mae_min": 活動ごとの 1 回の平均継続時間の
         |差| の平均（分。両方に出る活動だけ）, "sleep_block_h": 生成の最長の睡眠のまとまりの平均（時、日をまたいでつなぐ）,
         "sleep_block_h_real": 実データの値, "rate_mae_pt": 時刻別行動者率の |差| の平均（pt）}
    """
    wr = None if w_real is None else np.asarray(w_real, dtype=np.float64)
    sw_gen = im.n_switches(gen).astype(np.float64)
    sw_real = im.n_switches(real).astype(np.float64)
    names = list(sm.ACT_NAMES)
    dur_gen = im.duration_table(gen, sm.NUM_ACT, names).set_index("activity")["ep_mean_min"]
    dur_real = im.duration_table(real, sm.NUM_ACT, names, wr).set_index("activity")["ep_mean_min"]
    both = (dur_gen > 0) & (dur_real > 0)
    _, sleep_gen = spl.longest_circular_block(gen, spl.SLEEP_PERSONAL)
    _, sleep_real = spl.longest_circular_block(real, spl.SLEEP_PERSONAL)
    return {
        "switch_mean": float(sw_gen.mean()),
        "switch_mean_real": float(np.average(sw_real, weights=wr)),
        "switch_emd": float(im.switch_dist_compare(real, gen, wr, None)["emd"]),
        "bigram_jsd": float(im.bigram_jsd(real, gen, sm.NUM_ACT, wr, None)),
        "dur_ep_mae_min": float((dur_gen[both] - dur_real[both]).abs().mean()),
        "sleep_block_h": float(np.asarray(sleep_gen).mean() * SLOT_HOURS),
        "sleep_block_h_real": float(np.average(np.asarray(sleep_real, dtype=np.float64), weights=wr) * SLOT_HOURS),
        "rate_mae_pt": float(np.abs(_rates(gen, None) - _rates(real, wr)).mean() * 100),
    }


def group_sequence_metrics(pool: IntArr, sched_real: IntArr, d_real: IntArr, w_real: FloatArr) -> pd.DataFrame:
    """28 群それぞれの sequence_metrics（ATUS は調査ウェイトで加重）

    Args:
        pool: 群別サンプルプール (28, M, 96)。行 d は sm.cond_grid()[d] の条件
        sched_real: ATUS の活動 (N, 96)
        d_real: ATUS の群 (N,)
        w_real: ATUS の調査ウェイト (N,)

    Returns:
        列 d・metric・value の縦持ち。ATUS に個票の無い群は飛ばす
    """
    rows: list[dict[str, Any]] = []
    for d in range(sm.D_GROUPS):
        mask = d_real == d
        if not mask.any():
            continue
        for metric, value in sequence_metrics(pool[d], sched_real[mask], w_real[mask]).items():
            rows.append({"d": d, "metric": metric, "value": value})
    return pd.DataFrame(rows)


# ============================================================
# 2. 生成
# ============================================================
@torch.no_grad()
def sample_for_conds(kind: str, model: Any, cond_idx: IntArr, seed: int) -> IntArr:
    """条件の列に対して 1 本ずつ生成する（温度 1）

    Args:
        kind: "lstm"（lm.sample）か "rcgan"（RCGANGenerator.rollout。条件なしの RGAN もこちら）
        model: 学習済みのモデル（CPU）
        cond_idx: 条件 (N, 3)
        seed: 生成の乱数の種

    Returns:
        生成, (N, 96)

    Raises:
        ValueError: kind が未知のとき
    """
    cond = torch.as_tensor(cond_idx, dtype=torch.long)
    g = torch.Generator().manual_seed(seed)
    outs = []
    for i in range(0, cond.size(0), rc.GEN_BATCH):
        part = cond[i:i + rc.GEN_BATCH]
        if kind == "lstm":
            outs.append(lm.sample(model, part, g))
        elif kind == "rcgan":
            model.eval()
            outs.append(model.rollout(part, g).acts.cpu())
        else:
            raise ValueError(f"kind は lstm か rcgan: {kind}")
    return torch.cat(outs).numpy().astype(np.int64)


def load_stage1_models(seed: int) -> dict[str, tuple[str, Any]]:
    """比べる Stage 1 のモデル {表示名: (kind, model)}。ckpt の無いものは飛ばす

    Note:
        A は共通 Stage 2 の LSTM の Pre-trained（lstm adapter が読むもの）。B・C は最終 epoch の ckpt
    """
    models: dict[str, tuple[str, Any]] = {"A LSTM": ("lstm", s2c.load_adapter("lstm", seed, "cpu").model)}
    for label, cfg in (("B RGAN", rc.RCGANConfig(cond_mode="none")), ("C RCGAN", rc.RCGANConfig())):
        path = rc.ckpt_path(cfg, seed, "final")
        if path.exists():
            models[label] = ("rcgan", rc.load_ckpt(path)[0])
        else:
            print(f"[skip] {label}: {path} が無い")
    return models


# ============================================================
# 3. CLI
# ============================================================
def stage1_compare(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage 1 の A・B・C を、全体（ATUS の val 分割）と群ごと（ATUS 全体、調査ウェイトで加重）で比べる

    Returns:
        (全体の比較 model・metric・value, 群ごとの比較 model・d・metric・value)
    """
    _, val_part = gm.load_split()
    val_cond = np.repeat(np.asarray(val_part.cond_idx, dtype=np.int64), K_PER_PERSON, axis=0)
    val_sched = np.asarray(val_part.sched, dtype=np.int64)
    cond_all, sched_all, w_all, _ = sm.load_data()
    d_all = np.asarray(sm.cond_to_d(cond_all), dtype=np.int64)
    grid = np.asarray(sm.cond_grid(), dtype=np.int64)

    pop_rows: list[dict[str, Any]] = []
    grp: list[pd.DataFrame] = []
    for label, (kind, model) in load_stage1_models(seed).items():
        gen = sample_for_conds(kind, model, val_cond, POP_SEED)
        for metric, value in sequence_metrics(gen, val_sched, None).items():
            pop_rows.append({"model": label, "metric": metric, "value": value})
        pool = sample_for_conds(kind, model, np.repeat(grid, POOL_N, axis=0), POP_SEED)
        df = group_sequence_metrics(pool.reshape(sm.D_GROUPS, POOL_N, sm.NUM_SLOTS),
                                    np.asarray(sched_all, dtype=np.int64), d_all, np.asarray(w_all, dtype=np.float64))
        grp.append(df.assign(model=label))
        print(f"{label}: 完了", flush=True)
    return pd.DataFrame(pop_rows), pd.concat(grp, ignore_index=True)


def main() -> None:
    """CLI"""
    ap = argparse.ArgumentParser(description="P01: Stage 1 の A・B・C の比較（全体と群ごとの 1 日のつながり）")
    ap.add_argument("--seed", type=int, default=rc.SEED)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    pop, grp = stage1_compare(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pop.to_csv(OUT_DIR / f"stage1_population_seed{args.seed}.csv", index=False)
    grp.to_csv(OUT_DIR / f"stage1_by_group_seed{args.seed}.csv", index=False)
    print(pop.pivot(index="metric", columns="model", values="value").to_string())
    print(grp.pivot_table(index="metric", columns="model", values="value", aggfunc="mean").to_string())   # 28 群の単純平均


if __name__ == "__main__":
    main()
