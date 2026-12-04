"""
sa_score.py
===========
SA（比較 a）の生成プールを、共通 Stage 2 と同じ関数で採点する（SA_setup.md §1 の図の gs2.score_pool）

    .venv/bin/python src/models/SA_Aggregate/sa_score.py --variant rules --K 10000
    .venv/bin/python src/models/SA_Aggregate/sa_score.py --variant norules --K 10000

採点 CSV は共通 Stage 2 と同じ置き場所・同じ縦持ちの形で書く。そのため report_numbers.py compare で
Pre-trained・Fine-tuned と並べられる。

    data/processed/aggregates/stage2_common_{stem}_sa.csv      列 run = "sa"、step = 0、lam = NaN
    outputs/generated/stage2_common_{stem}_sa_rates.npz        時刻別行動者率 (28, 12, 96)

```mermaid
flowchart LR
    P["{stem}_pool.npz<br/>pool (28, N, 96) 12 分類"] --> S["gs2.score_pool(pool, tgt, masks, base)"]
    T["st.load_stula_targets()<br/>tgt"] --> S
    P --> J["sc.slot_jsd(rates, a_star, every)"]
    S --> CSV["stage2_common_{stem}_sa.csv"]
    J --> CSV
```

★モデルの学習はしないので torch の ckpt は無い。採点の関数だけを stage2_common から借りる。
"""
import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sa_run as run  # noqa: E402

sys.path.insert(0, str(run.tg.REPO_ROOT / "src" / "models" / "Stage2_Common"))
import stage2_common as sc  # noqa: E402

RUN_NAME = "sa"


def score(variant: str, cooling_interval: int, n_people: int, seed: int) -> Path:
    """1 つの生成プールを採点し、CSV と時刻別行動者率の npz を書く

    Args:
        variant: "rules" か "norules"
        cooling_interval: 冷却の間隔 K
        n_people: 群あたりの人数 N
        seed: SA の種

    Returns:
        書いた採点 CSV のパス

    Raises:
        FileNotFoundError: 28 群がそろった生成プールが無いとき
    """
    stem = run.stem_of(variant, cooling_interval, n_people, seed)
    pool_path = run.OUT_ROOT / f"{stem}_pool.npz"
    if not pool_path.exists():
        raise FileNotFoundError(f"{pool_path} が無い（28 群がそろっていない）")
    pool = np.load(pool_path)["pool"].astype(np.int64)
    tgt = sc.st.load_stula_targets()
    every = np.ones(sc.sm.D_GROUPS, dtype=bool)
    base: dict[str, Any] = {"model": stem, "seed": seed, "run": RUN_NAME, "lam": float("nan"), "tau": float("nan"),
                            "step": 0, "n_per_group": pool.shape[1], "pool_seed": seed, "device": "cpu"}
    rows = sc.gs2.score_pool(pool, tgt, {"all": every}, base)
    rates = np.asarray(sc.cur.pool_to_slot_rates(pool), dtype=np.float64)
    a_star = np.asarray(tgt["group_rates_tbl"], dtype=np.float64)
    rows.append({**base, "mask_name": "all", "eval_kind": "in-teacher", "reference": "teacher",
                 "statistic": "slot_rate", "mask": "12act", "weight_basis": "none",
                 "metric": "rate_jsd", "value": sc.slot_jsd(rates, a_star, every)})
    out = sc.OUT_DIR / f"{sc.STEM_HEAD}_{stem}_{RUN_NAME}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    rp = sc.RATES_DIR / f"{sc.STEM_HEAD}_{stem}_{RUN_NAME}_rates.npz"
    np.savez_compressed(rp, rates=rates)
    print(f"[sa_score] 書いた: {out}\n[sa_score] 書いた: {rp}", flush=True)
    return out


def main() -> None:
    """CLI"""
    ap = argparse.ArgumentParser(description="SA（比較 a）の生成プールを共通 Stage 2 と同じ関数で採点する")
    ap.add_argument("--variant", choices=("rules", "norules"), required=True)
    ap.add_argument("--K", type=int, required=True, help="冷却の間隔")
    ap.add_argument("--N", type=int, default=2000, help="群あたりの人数")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    score(args.variant, args.K, args.N, args.seed)


if __name__ == "__main__":
    main()
