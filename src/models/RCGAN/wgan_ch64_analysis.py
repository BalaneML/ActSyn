"""
wgan_ch64_analysis.py
=====================
P04 の WGAN ch64（重みの切り詰め ±WGAN_CLIP=0.01、critic の幅 64、種 42）が、教師 A* への適合で LSTM・GRU に
勝ち、1 日のつながりで負けた理由を確かめる。既存の評価表・学習の記録・ckpt・生成プールを読むだけで、
学習も既存の出力の上書きもしない。

確かめること（報告書 docs/P04_wgan_ch64_analysis.md の節と対応）:
    1. win_loss_table           どの指標で勝ち・負けたか（評価表の向きで比べる）
    2. independence_table       生成した個票が、時刻ごとに独立に引いたものと区別できるか
    3. critic_probe_table       critic が時刻ごとの行動者率（1 次の量）しか見ていないか
    4. participation_table      独立なら日次行動者率は 1 − Π_t (1 − p_t) になる、という予測と実測
    5. baseline_table           A* から時刻ごとに独立に引いた個票などを、評価表と同じ指標で採点
    6. anchor_table             Stage 2 の錨の勾配の強さと、教師への適合の改善の関係

データフロー:

```mermaid
flowchart LR
    TBL["EVAL_TABLE・CATALOG<br/>評価表（48 列）と指標の向き"] --> WL["win_loss_table"]
    POOL["POOLS<br/>生成プール (28, 2000, 96)"] --> IND["independence_table<br/>per_slot_shuffle を対照に"]
    ATUS["sc.sm.load_data()<br/>ATUS 平日 (3736, 96)"] --> IND
    CK["CRITICS<br/>Stage 1・Stage 2 の ckpt"] --> CP["critic_probe_table<br/>first_order_r2・標準化した差・勾配ノルム"]
    ATUS --> CP
    POOL --> PART["participation_table<br/>observed と independent の予測"]
    TGT["sc.st.load_stula_targets()<br/>a_star (28, 12, 96)"] --> BASE["independent_pool_from_a_star"]
    BASE --> SCORE["score_all_metrics<br/>score_pool＋eval_overview の関数"]
    POOL --> SCORE
    BASE --> PART
    HIST["ANCHOR_ARMS の history.csv"] --> ANC["anchor_table<br/>tug_ratio の中央値と改善率"]
    TBL --> ANC
    WL & IND & CP & PART & SCORE & ANC --> OUT["OUT_DIR の CSV・FIG_DIR の図"]
```

使い方:
    .venv/bin/python src/models/RCGAN/wgan_ch64_analysis.py                    # 全部（数分）
    .venv/bin/python src/models/RCGAN/wgan_ch64_analysis.py --only critic anchor
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]                       # src/models/RCGAN -> repo root
sys.path.insert(0, str(HERE.parent / "Stage2_Common"))
import eval_overview as eop  # noqa: E402  # pyright: ignore[reportMissingImports]
import group_eval_data as ge  # noqa: E402  # pyright: ignore[reportMissingImports]
import stage2_common as sc  # noqa: E402  # pyright: ignore[reportMissingImports]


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
arch: Any = _load("aggddpm_architecture", REPO_ROOT / "src" / "viz" / "aggddpm_architecture.py")
pb: Any = sc.gs2.sel.pb                           # 公表表（生活時間編 第 70-3 表）の読み込みと日次行動者率

IntArr = npt.NDArray[np.int64]
FloatArr = npt.NDArray[np.float64]
BoolArr = npt.NDArray[np.bool_]

# ============================================================
# 1. 設定
# ============================================================
SEED = 42
NUM_SLOTS: int = sc.sm.NUM_SLOTS                  # 96
NUM_ACT: int = sc.sm.NUM_ACT                      # 12
D_GROUPS: int = sc.sm.D_GROUPS                    # 28

EVAL_DIR = REPO_ROOT / "outputs" / "eval_overview"
EVAL_TABLE = EVAL_DIR / "eval_candidates_seed42.csv"
CATALOG = EVAL_DIR / "metric_catalog.csv"
POOL_DIR = REPO_ROOT / "outputs" / "generated" / "group_eval"
CKPT_DIR = REPO_ROOT / "outputs" / "checkpoints"
OUT_DIR = REPO_ROOT / "outputs" / "rcgan_wgan_ch64_analysis"
FIG_DIR = HERE / "figures"

TARGET_KEY = "rcgan_wgan_ch64_fine"                                  # 調べる手法（評価表の method_key）
RIVAL_KEYS: tuple[str, ...] = ("lstm_fine", "gru_minimal_fine", "sa")  # 比べる既存手法
ATUS_KEY: str = eop.ATUS_KEY                                         # 評価表の ATUS 平日（目盛り）の列

SHUFFLE_SEED = 0          # 時刻ごとの並べ替えの乱数
FAKE_SEED = 7             # critic を探るときの生成の乱数
SPLIT_SEED = 1            # 1 次の回帰の学習 / 評価の分け方の乱数
BASELINE_SEED = 12345     # A* から独立に引く個票の乱数（評価のプールの pool_seed と同じ値）
BASELINE_N = 2000         # 群あたりの本数（評価のプールと同じ）
RIDGE_ALPHA = 1.0         # 1 次の回帰の L2 の重み（特徴は 0/1、1 列あたり数百〜数千件なので弱い）
RASTER_N = 50             # 帯の図の 1 パネルあたりの日数

POOLS: dict[str, str] = {   # 表示名 → outputs/generated/group_eval/ のファイル
    "LSTM Fine-tuned": "stage2_common_lstm_time_learned_h64_wd0.01_lam0.01_cpu_seed42_all_pool.npz",
    "P01 WGAN-GP ch64 Fine-tuned": "stage2_common_rcgan_ch64_zs16_h64_ch64_lam0.01_cpu_seed42_all_pool.npz",
    "P04 WGAN ch64 Pre-trained": "stage2_common_rcgan_wgan_ch64_zs16_h64_ch64_wgan_seed42_zeroshot_pool.npz",
    "P04 WGAN ch64 Fine-tuned": "stage2_common_rcgan_wgan_ch64_zs16_h64_ch64_wgan_lam0.01_cpu_seed42_all_pool.npz",
    "P04 WGAN ch128 Fine-tuned": "stage2_common_rcgan_wgan_ch128_zs16_h64_ch128_wgan_lam0.01_cpu_seed42_all_pool.npz",
}
W64_FINE = "P04 WGAN ch64 Fine-tuned"
LSTM_FINE = "LSTM Fine-tuned"
A_STAR_INDEP = "A* から時刻ごとに独立"
LSTM_SHUFFLED = "LSTM Fine-tuned を時刻ごとに並べ替え"


@dataclasses.dataclass(frozen=True)
class AnchorArm:
    """Stage 2 の錨の強さを比べる 1 本

    Attributes:
        key: 評価表の method_key の頭（_pre・_fine を除いたもの）
        label: 表示名
        run: outputs/checkpoints/ の Stage 2 のディレクトリ（history.csv がある）
        anchor: 錨（リハーサルの損失）の種類
    """
    key: str
    label: str
    run: str
    anchor: str


ANCHOR_NLL = "ATUS の交差エントロピー"
ANCHOR_CRITIC = "−D(fake)（critic）"
ANCHOR_ARMS: tuple[AnchorArm, ...] = (
    AnchorArm("lstm", "LSTM", "stage2_common_lstm_time_learned_h64_wd0.01_lam0.01_cpu_seed42_all", ANCHOR_NLL),
    AnchorArm("gru_minimal", "GRU", "stage2_common_gru_minimal_time_learned_h64_wd0.01_lam0.01_cpu_seed42_all",
              ANCHOR_NLL),
    AnchorArm("advft_gan_none", "P02 C-RNN-GAN", "stage2_common_advft_gan_none_dh64x2_zs16_h64_lam0.01_cpu_seed42_all",
              ANCHOR_NLL),
    AnchorArm("rcgan_ch64", "P01 WGAN-GP ch64", "stage2_common_rcgan_ch64_zs16_h64_ch64_lam0.01_cpu_seed42_all",
              ANCHOR_CRITIC),
    AnchorArm("rcgan_bce_ch128", "P04 BCE ch128",
              "stage2_common_rcgan_bce_ch128_zs16_h64_ch128_bce_lam0.01_cpu_seed42_all", ANCHOR_CRITIC),
    AnchorArm("rcgan_bce_ch64", "P04 BCE ch64",
              "stage2_common_rcgan_bce_ch64_zs16_h64_ch64_bce_lam0.01_cpu_seed42_all", ANCHOR_CRITIC),
    AnchorArm("rcgan_wgan_ch128", "P04 WGAN ch128",
              "stage2_common_rcgan_wgan_ch128_zs16_h64_ch128_wgan_lam0.01_cpu_seed42_all", ANCHOR_CRITIC),
    AnchorArm("rcgan_wgan_ch64", "P04 WGAN ch64",
              "stage2_common_rcgan_wgan_ch64_zs16_h64_ch64_wgan_lam0.01_cpu_seed42_all", ANCHOR_CRITIC),
    AnchorArm("timegan", "P03 TimeGAN", "stage2_common_timegan_h64_lam0.01_cpu_seed42_all", "TimeGAN の生成器損失"),
)


@dataclasses.dataclass(frozen=True)
class CriticSpec:
    """中を探る critic の 1 つ

    Attributes:
        label: 表示名
        stage1_ckpt: Stage 1 の最終 epoch の ckpt（outputs/checkpoints/ のファイル名）
        stage2_run: Stage 2 のディレクトリ（stage2_step1000.pt の extra.critic を読む）
    """
    label: str
    stage1_ckpt: str
    stage2_run: str


CRITICS: tuple[CriticSpec, ...] = (
    CriticSpec("P04 WGAN ch64", "rcgan_zs16_h64_ch64_wgan_final.pt", ANCHOR_ARMS[7].run),
    CriticSpec("P04 WGAN ch128", "rcgan_zs16_h64_ch128_wgan_final.pt", ANCHOR_ARMS[6].run),
    CriticSpec("P01 WGAN-GP ch64", "rcgan_zs16_h64_ch64_final.pt", ANCHOR_ARMS[3].run),
    CriticSpec("P04 BCE ch128", "rcgan_zs16_h64_ch128_bce_final.pt", ANCHOR_ARMS[4].run),
)
STAGE2_FINAL = "stage2_step1000.pt"


# ============================================================
# 2. 勝ち負けの表
# ============================================================
def load_eval_wide() -> pd.DataFrame:
    """評価表を 行 指標 × 列 method_key の横持ちにする"""
    long = pd.read_csv(EVAL_TABLE)
    return long.pivot_table(index="metric", columns="method_key", values="value", aggfunc="first")


def load_catalog() -> pd.DataFrame:
    """指標の一覧（key ごとに 1 行。分類・向き・使い道・学習に使った量）"""
    return pd.read_csv(CATALOG).drop_duplicates(subset="key").set_index("key")


def badness(value: float, direction: str, atus: float) -> float:
    """小さいほど良い形に直した値

    Args:
        value: 指標の値
        direction: catalog の「向き」
        atus: ATUS 平日（目盛り）の値。向きなしの指標は ATUS との距離で比べる

    Returns:
        小さいほど良い値。向きなしで ATUS が無い指標は NaN（比べない）
    """
    if direction == "小さいほど良い":
        return value
    if direction == "大きいほど良い":
        return -value
    if direction == "0 に近いほど良い":
        return abs(value)
    return abs(value - atus) if np.isfinite(atus) else float("nan")


def win_loss_table(wide: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """指標ごとに TARGET_KEY と RIVAL_KEYS を比べた表

    Note:
        向きなしの指標は ATUS との距離が小さい方を良いとする。ATUS の値が無い向きなしの指標
        （分離の比・分散の比・群別の分解・暗記の距離）は比べない

    Returns:
        行 指標。列 分類・使い道・学習に使った量・向き、各手法と ATUS の値、beat_{rival}（True = TARGET の方が良い）
    """
    rows: list[dict[str, Any]] = []
    for metric in wide.index:
        if metric not in catalog.index:
            continue
        info = catalog.loc[metric]
        direction = str(info["向き"])
        atus = float(wide.loc[metric, ATUS_KEY]) if ATUS_KEY in wide.columns else float("nan")
        target = badness(float(wide.loc[metric, TARGET_KEY]), direction, atus)
        if not np.isfinite(target):
            continue
        row: dict[str, Any] = {"metric": metric, "分類": info["分類"], "使い道": info["使い道"],
                               "学習に使った量": bool(info["学習に使った量"]), "向き": direction,
                               TARGET_KEY: float(wide.loc[metric, TARGET_KEY])}
        for rival in RIVAL_KEYS:
            value = float(wide.loc[metric, rival])
            row[rival] = value
            row[f"beat_{rival}"] = bool(target < badness(value, direction, atus))
        row[ATUS_KEY] = atus
        rows.append(row)
    return pd.DataFrame(rows)


def win_loss_summary(table: pd.DataFrame) -> pd.DataFrame:
    """使い道 × 学習に使った量ごとの勝ち数と指標数"""
    beat = [f"beat_{r}" for r in RIVAL_KEYS]
    out = table.groupby(["使い道", "学習に使った量"])[beat].sum().astype(int)
    out["指標数"] = table.groupby(["使い道", "学習に使った量"]).size()
    return out.reset_index()


# ============================================================
# 3. 時刻の間の独立
# ============================================================
def pool_path(label: str) -> Path:
    """POOLS の表示名 → プールのパス"""
    return POOL_DIR / POOLS[label]


def load_pool(label: str) -> IntArr:
    """生成プール (28, n, 96)"""
    return np.asarray(np.load(pool_path(label))["pool"], dtype=np.int64)


def flatten_pool(pool: IntArr) -> tuple[IntArr, IntArr]:
    """(28, n, 96) → (個票 (28n, 96), 群の番号 (28n,))"""
    return pool.reshape(-1, pool.shape[2]), np.repeat(np.arange(pool.shape[0]), pool.shape[1])


def per_slot_shuffle(sched: IntArr, d: IntArr, rng: np.random.Generator) -> IntArr:
    """群の中で、時刻ごとに別々に人を並べ替える

    Note:
        群ごとの時刻別行動者率は変わらず、同じ人の時刻の間のつながりだけが壊れる
        （＝群の中で時刻ごとに独立に引いた個票と同じ分布になる）

    Args:
        sched: 個票 (N, 96)
        d: 群の番号 (N,)
        rng: 乱数

    Returns:
        並べ替えた個票 (N, 96)
    """
    out = sched.copy()
    for g in np.unique(d):
        idx = np.flatnonzero(d == g)
        order = np.argsort(rng.random((len(idx), sched.shape[1])), axis=0)   # 時刻ごとに別の並べ替え
        out[idx] = np.take_along_axis(sched[idx], order, axis=0)
    return out


def independence_stats(sched: IntArr, d: IntArr) -> dict[str, float]:
    """時刻の間のつながりの強さ（重みなし。群の人数で加重した平均）

    Args:
        sched: 個票 (N, 96)
        d: 群の番号 (N,)

    Returns:
        switch_mean: 1 日の切り替え回数の平均
        stay_prob: 次の時刻も同じ活動である確率
        stay_prob_if_independent: 時刻ごとに独立なら Σ_a p_t(a) p_{t+1}(a)
        lag1_mi: 隣の時刻の活動の相互情報量（nats、群 × 時刻の組の平均）
    """
    stay_ind, mi, weight = [], [], []
    for g in np.unique(d):
        s = sched[d == g]
        n = len(s)
        pair = s[:, :-1] * NUM_ACT + s[:, 1:]                                  # (n, 95)
        for t in range(NUM_SLOTS - 1):
            joint = np.bincount(pair[:, t], minlength=NUM_ACT * NUM_ACT).reshape(NUM_ACT, NUM_ACT) / n
            px, py = joint.sum(axis=1), joint.sum(axis=0)
            stay_ind.append(float((px * py).sum()))
            nz = joint > 0
            mi.append(float((joint[nz] * np.log(joint[nz] / np.outer(px, py)[nz])).sum()))
            weight.append(n)
    w = np.asarray(weight, dtype=np.float64)
    return {"switch_mean": float((sched[:, 1:] != sched[:, :-1]).sum(axis=1).mean()),
            "stay_prob": float((sched[:, 1:] == sched[:, :-1]).mean()),
            "stay_prob_if_independent": float(np.average(stay_ind, weights=w)),
            "lag1_mi": float(np.average(mi, weights=w))}


def atus_sched() -> tuple[IntArr, IntArr, FloatArr, IntArr]:
    """ATUS 平日（学習＋評価の分割すべて）の (cond_idx (N, 3), sched (N, 96), 調査ウェイト (N,), 群 (N,))"""
    cond_idx, sched, w, _ = sc.sm.load_data()
    cond = np.asarray(cond_idx, dtype=np.int64)
    return cond, np.asarray(sched, dtype=np.int64), np.asarray(w, dtype=np.float64), \
        np.asarray(sc.sm.cond_to_d(cond), dtype=np.int64)


def independence_table(extra: dict[str, IntArr]) -> pd.DataFrame:
    """ATUS・POOLS・extra の個票について、並べ替える前と後の independence_stats

    Args:
        extra: 表示名 → プール (28, n, 96)（A* から独立に引いた個票など）

    Returns:
        行 個票の出どころ。列 independence_stats の各値と、その shuffled_ 版
    """
    rng = np.random.default_rng(SHUFFLE_SEED)
    _, atus, _, atus_d = atus_sched()
    sources: dict[str, tuple[IntArr, IntArr]] = {"ATUS 平日（重みなし）": (atus, atus_d)}
    sources |= {label: flatten_pool(load_pool(label)) for label in POOLS}
    sources |= {label: flatten_pool(pool) for label, pool in extra.items()}
    rows: list[dict[str, Any]] = []
    for label, (sched, d) in sources.items():
        before = independence_stats(sched, d)
        after = independence_stats(per_slot_shuffle(sched, d, rng), d)
        rows.append({"source": label, **before, **{f"shuffled_{k}": v for k, v in after.items()}})
    return pd.DataFrame(rows)


# ============================================================
# 4. critic の中を探る
# ============================================================
def load_gen_critic(spec: CriticSpec, stage: str) -> tuple[Any, Any]:
    """生成器と critic を読む（critic は float64 にする。出力が 1e-5 程度と小さいため）

    Args:
        spec: 対象
        stage: "Stage 1" か "Stage 2"

    Returns:
        (生成器, critic)。どちらも eval モード
    """
    gen, critic, _ = rc.load_ckpt(CKPT_DIR / spec.stage1_ckpt, "cpu")
    if stage == "Stage 2":
        ckpt = torch.load(CKPT_DIR / spec.stage2_run / STAGE2_FINAL, map_location="cpu", weights_only=False)
        gen.load_state_dict(ckpt["model"])
        critic.load_state_dict(ckpt["extra"]["critic"])
    return gen.eval(), critic.double().eval()


@torch.no_grad()
def critic_values(critic: Any, sched: IntArr, cond: IntArr, batch: int = 1024) -> FloatArr:
    """D(one_hot(sched), cond), (N,)"""
    out = []
    for i in range(0, len(sched), batch):
        x = F.one_hot(torch.as_tensor(sched[i:i + batch]), NUM_ACT).double()
        out.append(critic(x, torch.as_tensor(cond[i:i + batch])).numpy())
    return np.concatenate(out).astype(np.float64)


def input_grad_norm(critic: Any, sched: IntArr, cond: IntArr, batch: int = 1024) -> FloatArr:
    """個票ごとの ‖∂D/∂x‖₂（x は one-hot (96, 12)）, (N,)"""
    out = []
    for i in range(0, len(sched), batch):
        x = F.one_hot(torch.as_tensor(sched[i:i + batch]), NUM_ACT).double().requires_grad_(True)
        (grad,) = torch.autograd.grad(critic(x, torch.as_tensor(cond[i:i + batch])).sum(), x)
        out.append(grad.flatten(1).norm(dim=1).numpy())
    return np.concatenate(out).astype(np.float64)


@torch.no_grad()
def generate(gen: Any, cond: IntArr, seed: int, batch: int = 1024) -> IntArr:
    """生成器から条件 cond の個票を引く, (N, 96)"""
    g = torch.Generator().manual_seed(seed)
    acts = [gen.rollout(torch.as_tensor(cond[i:i + batch]), g).acts for i in range(0, len(cond), batch)]
    return torch.cat(acts).numpy().astype(np.int64)


def first_order_features(sched: IntArr, cond: IntArr) -> FloatArr:
    """1 次の特徴：時刻 × 活動の one-hot (96·12) と、3 つの条件の one-hot, (N, 1152 + 条件の水準の数)"""
    x = np.eye(NUM_ACT)[sched].reshape(len(sched), -1)
    conds = [np.eye(int(cond[:, j].max()) + 1)[cond[:, j]] for j in range(cond.shape[1])]
    return np.concatenate([x, *conds], axis=1)


def first_order_r2(features: FloatArr, y: FloatArr, rng: np.random.Generator) -> tuple[float, float]:
    """D を 1 次の特徴でリッジ回帰したときの R²（学習の半分と、残りの半分）

    Note:
        D が時刻ごとの活動の線形和（＋条件）で書けるなら、残りの半分の R² も 1 に近い。
        2 次以上（時刻の間のつながり）に反応する critic では下がる

    Returns:
        (学習の半分の R², 残りの半分の R²)
    """
    idx = rng.permutation(len(y))
    tr, te = idx[: len(y) // 2], idx[len(y) // 2:]
    x_mean, y_mean = features[tr].mean(axis=0), y[tr].mean()
    xc = features - x_mean
    gram = xc[tr].T @ xc[tr] + RIDGE_ALPHA * np.eye(features.shape[1])
    beta = np.linalg.solve(gram, xc[tr].T @ (y[tr] - y_mean))
    pred = xc @ beta + y_mean

    def r2(part: IntArr) -> float:
        resid = y[part] - pred[part]
        return float(1.0 - (resid ** 2).sum() / ((y[part] - y[part].mean()) ** 2).sum())
    return r2(tr), r2(te)


def critic_probe(spec: CriticSpec, stage: str, real: tuple[IntArr, IntArr, IntArr]) -> dict[str, Any]:
    """critic 1 つの中を探る

    Args:
        spec: 対象
        stage: "Stage 1" か "Stage 2"
        real: ATUS の (cond_idx (N, 3), sched (N, 96), 群 (N,))

    Returns:
        d_real_std: ATUS の個票の D の標準偏差（D の目盛り）
        gap_shuffled_std: (mean D(実) − mean D(時刻ごとに並べ替えた実)) ÷ d_real_std
        gap_fake_std: (mean D(実) − mean D(自分の生成器の個票)) ÷ d_real_std
        r2_first_order_train・r2_first_order_test: first_order_r2（実・並べ替えた実・生成の 3 つを合わせて回帰）
        grad_norm_median: ATUS の個票での ‖∂D/∂x‖₂ の中央値
        weight_abs_max: critic の重みの絶対値の最大
    """
    cond, sched, d = real
    gen, critic = load_gen_critic(spec, stage)
    shuffled = per_slot_shuffle(sched, d, np.random.default_rng(SHUFFLE_SEED))
    fake = generate(gen, cond, FAKE_SEED)
    d_real, d_shuf, d_fake = (critic_values(critic, s, cond) for s in (sched, shuffled, fake))
    scale = float(d_real.std())
    all_sched = np.concatenate([sched, shuffled, fake])
    all_cond = np.concatenate([cond, cond, cond])
    r2_tr, r2_te = first_order_r2(first_order_features(all_sched, all_cond),
                                  np.concatenate([d_real, d_shuf, d_fake]), np.random.default_rng(SPLIT_SEED))
    weight_max = max(float(p.detach().abs().max()) for p in critic.parameters())
    return {"critic": spec.label, "stage": stage, "d_real_std": scale,
            "gap_shuffled_std": float(d_real.mean() - d_shuf.mean()) / scale,
            "gap_fake_std": float(d_real.mean() - d_fake.mean()) / scale,
            "r2_first_order_train": r2_tr, "r2_first_order_test": r2_te,
            "grad_norm_median": float(np.median(input_grad_norm(critic, sched, cond))),
            "weight_abs_max": weight_max}


def critic_probe_table() -> pd.DataFrame:
    """CRITICS の Stage 1 と Stage 2 最終の critic_probe"""
    cond, sched, _, d = atus_sched()
    return pd.DataFrame([critic_probe(spec, stage, (cond, sched, d))
                         for spec in CRITICS for stage in ("Stage 1", "Stage 2")])


# ============================================================
# 5. 日次行動者率：独立なら 1 − Π_t (1 − p_t)
# ============================================================
def participation_if_independent(slot_rates: FloatArr) -> FloatArr:
    """時刻ごとに独立に引いたときの日次行動者率, (28, 12, 96) → (28, 12)"""
    return 1.0 - np.prod(1.0 - np.clip(slot_rates, 0.0, 1.0), axis=2)


def participation_table(extra: dict[str, IntArr], a_star: FloatArr) -> pd.DataFrame:
    """活動ごとの日次行動者率（日本の推定人口で加重した 28 群の平均）

    Note:
        公表値は 1 対 1 の 7 活動だけ 1 つの値（lo = hi）。残り 5 活動は社基調の分類の和集合なので区間 [lo, hi]

    Args:
        extra: 表示名 → プール（A* から独立に引いた個票）
        a_star: 教師 (28, 12, 96)

    Returns:
        行 12 活動。列 公表の下限・上限、各個票の実測（observed）と、その時刻別行動者率からの独立の予測
        （if_independent）、A* そのものからの独立の予測
    """
    pub = pb.load_participation()
    lo, hi = pb.common12_bounds(pub["part20"])
    pop = np.asarray(pub["pop"], dtype=np.float64)
    w = pop / pop.sum()

    def wmean(x: FloatArr) -> FloatArr:
        return np.einsum("g,gc->c", w, np.asarray(x, dtype=np.float64))

    out = pd.DataFrame({"activity": [ge.ACT_JA[c] for c in range(NUM_ACT)],
                        "published_lo": wmean(lo), "published_hi": wmean(hi)})
    out["exact"] = [c in pb.EXACT_COMMON for c in range(NUM_ACT)]
    pools = {label: load_pool(label) for label in (LSTM_FINE, W64_FINE)} | extra
    for label, pool in pools.items():
        rates = np.asarray(sc.cur.pool_to_slot_rates(pool), dtype=np.float64)
        out[f"{label}｜observed"] = wmean(pb.participation_from_pool(pool))
        out[f"{label}｜if_independent"] = wmean(participation_if_independent(rates))
    out["A* そのもの｜if_independent"] = wmean(participation_if_independent(a_star))
    return out


# ============================================================
# 6. 基準線の個票を評価表と同じ指標で採点
# ============================================================
def independent_pool_from_a_star(a_star: FloatArr, n: int, seed: int) -> IntArr:
    """A* の時刻別行動者率から、群・時刻ごとに独立に活動を引く

    Args:
        a_star: 教師 (28, 12, 96)。時刻ごとに 12 活動の和が 1（±3e-4）なので、負を 0 にして正規化する
        n: 群あたりの本数
        seed: 乱数の種

    Returns:
        個票 (28, n, 96)
    """
    p = np.clip(np.asarray(a_star, dtype=np.float64), 0.0, None)
    cum = np.cumsum(p / p.sum(axis=1, keepdims=True), axis=1)                 # (28, 12, 96)
    u = np.random.default_rng(seed).random((p.shape[0], n, p.shape[2]))      # (28, n, 96)
    acts = (u[:, :, None, :] > cum[:, None, :, :]).sum(axis=2)               # u を超えた累積の数 = 活動の番号
    return np.minimum(acts, NUM_ACT - 1).astype(np.int64)


def score_all_metrics(pool: IntArr, key: str, tgt: dict[str, Any], refs: dict[str, Any]) -> dict[str, float]:
    """評価表（eval_overview.build_overview）と同じ指標を、ckpt の無い個票にも計算する

    Note:
        stage2_common.evaluate と同じく score_pool の行に rate_jsd を足し、build_overview と同じ関数で
        採点 CSV 由来・派生・ルール・全国の曲線・ハミング距離・G3 の値を作る

    Args:
        pool: 個票 (28, n, 96)。n は偶数
        key: G3 の表で使う名前
        tgt: 教師（sc.st.load_stula_targets()）
        refs: ge.load_refs()

    Returns:
        指標の key → 値
    """
    every = np.ones(D_GROUPS, dtype=bool)
    base: dict[str, Any] = {"model": key, "seed": SEED, "run": "baseline", "n_per_group": int(pool.shape[1])}
    rows = sc.gs2.score_pool(pool, tgt, {"all": every}, base, True)
    rates = np.asarray(sc.cur.pool_to_slot_rates(pool), dtype=np.float64)
    a_star = np.asarray(tgt["group_rates_tbl"], dtype=np.float64)
    rows.append({**base, "mask_name": "all", "eval_kind": "in-teacher", "reference": "teacher",
                 "statistic": "slot_rate", "mask": "12act", "weight_basis": "none",
                 "metric": "rate_jsd", "value": sc.slot_jsd(rates, a_star, every)})
    scores = pd.DataFrame(rows)
    scores = scores.loc[scores["mask_name"] == "all"].reset_index(drop=True)
    pop = np.asarray(refs["pop"], dtype=np.float64)
    csv_vals = eop.csv_values(scores)
    g3 = eop.g3_values({key: pool}, refs).get(key, {})
    g3_vals = {s.key: g3.get(s.key, float("nan")) for s in eop.METRICS if s.source == "g3"}
    return {**csv_vals, **eop.derived_values(csv_vals), **eop.rule_rates(pool, pop),
            **eop.curve_errors(pool, tgt), **eop.pool_pair_values(pool), **g3_vals}


def baseline_table(extra: dict[str, IntArr], wide: pd.DataFrame, catalog: pd.DataFrame,
                   tgt: dict[str, Any], refs: dict[str, Any]) -> tuple[pd.DataFrame, float]:
    """基準線の個票の全指標を、評価表の WGAN ch64・LSTM・ATUS と並べる

    Args:
        extra: 表示名 → 基準線の個票
        wide: load_eval_wide()
        catalog: load_catalog()
        tgt: 教師
        refs: ge.load_refs()

    Returns:
        (行 指標の表, 自前の採点で評価表の LSTM Fine-tuned を再現したときの最大絶対誤差)
    """
    check = score_all_metrics(load_pool(LSTM_FINE), "lstm_check", tgt, refs)
    max_diff = max(abs(v - float(wide.loc[k, "lstm_fine"])) for k, v in check.items()
                   if k in wide.index and np.isfinite(v) and np.isfinite(float(wide.loc[k, "lstm_fine"])))
    scored = {label: score_all_metrics(pool, f"baseline_{i}", tgt, refs) for i, (label, pool) in enumerate(extra.items())}
    wide = wide.reindex([s.key for s in eop.METRICS])         # 全手法で NaN の指標は横持ちで落ちているので戻す
    rows: list[dict[str, Any]] = []
    for spec in eop.METRICS:
        info = catalog.loc[spec.key] if spec.key in catalog.index else None
        row: dict[str, Any] = {"metric": spec.key, "label": spec.label,
                               "分類": spec.category, "使い道": None if info is None else info["使い道"],
                               "向き": None if info is None else info["向き"],
                               "学習に使った量": None if info is None else bool(info["学習に使った量"]),
                               W64_FINE: float(wide.loc[spec.key, TARGET_KEY]),
                               LSTM_FINE: float(wide.loc[spec.key, "lstm_fine"])}
        row |= {label: vals.get(spec.key, float("nan")) for label, vals in scored.items()}
        row["ATUS 平日（目盛り）"] = float(wide.loc[spec.key, ATUS_KEY])
        rows.append(row)
    return pd.DataFrame(rows), float(max_diff)


def baseline_summary(table: pd.DataFrame) -> pd.DataFrame:
    """A* 独立と WGAN ch64 の近さを使い道ごとにまとめる

    Returns:
        行 使い道 × 学習に使った量。列
        n_compared: 比べた指標の数（向きなしで ATUS が無いものは除く）
        a_star_beats_w64: A* 独立の方が良い指標の数
        median_closeness: 指標ごとの |A* 独立 − WGAN ch64| ÷ |LSTM − WGAN ch64| の中央値
            （0 なら A* 独立は WGAN ch64 と同じ値、1 なら LSTM と同じくらい離れている）
    """
    rows: list[dict[str, Any]] = []
    for (use, trained), sub in table.dropna(subset=["使い道"]).groupby(["使い道", "学習に使った量"]):
        wins, close = 0, []
        n = 0
        for _, r in sub.iterrows():
            atus = float(r["ATUS 平日（目盛り）"])
            b_a = badness(float(r[A_STAR_INDEP]), str(r["向き"]), atus)
            b_w = badness(float(r[W64_FINE]), str(r["向き"]), atus)
            if not (np.isfinite(b_a) and np.isfinite(b_w)):
                continue
            n += 1
            wins += int(b_a < b_w)
            denom = abs(float(r[LSTM_FINE]) - float(r[W64_FINE]))
            if denom > 0:
                close.append(abs(float(r[A_STAR_INDEP]) - float(r[W64_FINE])) / denom)
        rows.append({"使い道": use, "学習に使った量": trained, "n_compared": n, "a_star_beats_w64": wins,
                     "median_closeness": float(np.median(close)) if close else float("nan")})
    return pd.DataFrame(rows)


# ============================================================
# 7. Stage 2 の錨の強さ
# ============================================================
def anchor_table(wide: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """ANCHOR_ARMS の Stage 2 の記録と評価表を並べる

    Note:
        tug_ratio は Stage 2 の各更新での ‖λ·∇錨‖ ÷ ‖∇L_agg‖（stage2_common の記録）。1,000 step の中央値を使う

    Returns:
        (行 1 本の表, tug_ratio の中央値と rate_mse の変化率の Spearman の順位相関)
    """
    rows: list[dict[str, Any]] = []
    for arm in ANCHOR_ARMS:
        h = pd.read_csv(CKPT_DIR / arm.run / "history.csv")
        gp = float(h["critic_gp"].median()) if "critic_gp" in h.columns and h["critic_gp"].notna().any() \
            else float("nan")
        pre, fine = (float(wide.loc["rate_mse", f"{arm.key}_{s}"]) for s in ("pre", "fine"))
        rows.append({"arm": arm.label, "anchor": arm.anchor,
                     "tug_ratio_median": float(h["tug_ratio"].median()),
                     "tug_cos_median": float(h["tug_cos"].median()), "critic_gp_median": gp,
                     "rate_mse_pre": pre, "rate_mse_fine": fine, "rate_mse_change": fine / pre - 1.0,
                     "switch_pre": float(wide.loc["switch_mean", f"{arm.key}_pre"]),
                     "switch_fine": float(wide.loc["switch_mean", f"{arm.key}_fine"])})
    table = pd.DataFrame(rows).sort_values("tug_ratio_median").reset_index(drop=True)
    rho = float(table["tug_ratio_median"].rank().corr(table["rate_mse_change"].rank()))
    return table, rho


# ============================================================
# 8. 図
# ============================================================
def setup_fonts() -> None:
    """日本語フォントを使う（見つからなければ文字化けするので止める）

    Raises:
        RuntimeError: 日本語フォントが無いとき
    """
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    names = {f.name for f in font_manager.fontManager.ttflist}
    jp = [f for f in ("Hiragino Sans", "Hiragino Maru Gothic Pro", "YuGothic", "IPAexGothic", "Noto Sans CJK JP")
          if f in names]
    if not jp:
        raise RuntimeError("日本語フォントが見つからない")
    plt.rcParams["font.family"] = jp[0]
    plt.rcParams["axes.unicode_minus"] = False


def day_start_order(sched: IntArr) -> IntArr:
    """睡眠・身の回りの用事以外を最初に始めた時刻が早い順の並び（GRU_Aggregate/plot_schedules.py と同じ）"""
    sleep = int(sc.st.Common.SLEEP_PERSONAL)
    active = sched != sleep
    any_active = active.any(axis=1)
    start = np.where(any_active, active.argmax(axis=1), NUM_SLOTS)
    end = np.where(any_active, NUM_SLOTS - 1 - active[:, ::-1].argmax(axis=1), -1)
    return np.lexsort((end, start))


def plot_rasters(a_star_pool: IntArr, out: Path) -> Path:
    """同じ群の 50 日分の帯（ATUS・LSTM Fine・WGAN ch64 Fine・A* 独立）

    Note:
        群は ATUS の人数が最も多い群。ATUS は調査ウェイトに比例して重複なしで引く

    Returns:
        書いた図のパス
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    setup_fonts()
    cond, sched, w, d = atus_sched()
    del cond
    group = int(np.bincount(d, minlength=D_GROUPS).argmax())
    rng = np.random.default_rng(SHUFFLE_SEED)
    m = np.flatnonzero(d == group)
    real = sched[rng.choice(m, RASTER_N, replace=False, p=w[m] / w[m].sum())]
    panels = {"ATUS 平日": real,
              LSTM_FINE: load_pool(LSTM_FINE)[group, :RASTER_N],
              "WGAN ch64 Fine-tuned": load_pool(W64_FINE)[group, :RASTER_N],
              A_STAR_INDEP: a_star_pool[group, :RASTER_N]}
    fig, axes = plt.subplots(1, len(panels), figsize=(16, 5.2), sharey=True)
    ticks = np.arange(0, NUM_SLOTS + 1, 16)
    for ax, (title, s) in zip(axes, panels.items()):
        ax.imshow(s[day_start_order(s)], aspect="auto", cmap=arch.ACT_CMAP, vmin=0, vmax=NUM_ACT - 1,
                  interpolation="nearest")
        ax.set_title(title, fontsize=12)
        ax.set_xticks(ticks - 0.5, [f"{(4 + t // 4) % 24}:00" for t in ticks], fontsize=9)
        ax.set_yticks([])
        ax.set_xlabel("時刻", fontsize=10)
    axes[0].set_ylabel(f"{RASTER_N} 日（活動を始めた時刻の早い順）", fontsize=10)
    handles = [Patch(color=arch.ACT_COLORS[c], label=ge.ACT_JA[c]) for c in range(NUM_ACT)]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=10)
    fig.suptitle(f"個票の帯（{eop.group_label(group)}）", fontsize=14)
    fig.tight_layout(rect=(0, 0.1, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


LABEL_OFFSETS: dict[str, tuple[int, int, str]] = {   # 点が混む 5 本のラベルの位置（点からのずれ dx, dy と揃え）
    "GRU": (-8, 6, "right"), "LSTM": (-8, -12, "right"), "P02 C-RNN-GAN": (6, 6, "left"),
    "P04 BCE ch64": (6, -2, "left"), "P04 WGAN ch128": (6, -14, "left"),
}


def plot_anchor_scatter(table: pd.DataFrame, out: Path) -> Path:
    """tug_ratio の中央値と rate_mse の変化率の散布図（錨の種類で印を分ける）

    Returns:
        書いた図のパス
    """
    import matplotlib.pyplot as plt

    setup_fonts()
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    markers = {ANCHOR_NLL: "o", ANCHOR_CRITIC: "s"}
    for anchor, sub in table.groupby("anchor"):
        ax.scatter(sub["tug_ratio_median"], 100 * sub["rate_mse_change"], s=60,
                   marker=markers.get(str(anchor), "^"), label=str(anchor), color="#2a78d6" if anchor == ANCHOR_NLL
                   else "#eb6834" if anchor == ANCHOR_CRITIC else "#4a3aa7")
    for _, r in table.iterrows():
        arm = str(r["arm"])
        dx, dy, ha = LABEL_OFFSETS.get(arm, (6, 4, "left"))
        ax.annotate(arm, (float(r["tug_ratio_median"]), 100 * float(r["rate_mse_change"])),
                    textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("tug_ratio の中央値（錨の勾配 ÷ 集計の勾配）", fontsize=10)
    ax.set_ylabel("rate_mse の変化率（%、Fine ÷ Pre − 1）", fontsize=10)
    ax.set_title("錨の強さと教師への適合の改善", fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# ============================================================
# 9. 実行
# ============================================================
STEPS: tuple[str, ...] = ("winloss", "independence", "critic", "participation", "baselines", "anchor", "figures")


def save(df: pd.DataFrame, name: str) -> Path:
    """OUT_DIR に CSV を書いてパスを返す"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"[wgan_ch64_analysis] 書いた: {path.relative_to(REPO_ROOT)}", flush=True)
    return path


def main() -> None:
    """STEPS のうち --only で選んだもの（既定は全部）を順に回し、CSV と図を書く"""
    ap = argparse.ArgumentParser(description="P04 WGAN ch64 の勝ち負けと仕組みの調査")
    ap.add_argument("--only", nargs="+", choices=STEPS, default=list(STEPS))
    args = ap.parse_args()
    steps = set(args.only)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    wide, catalog = load_eval_wide(), load_catalog()
    tgt = sc.st.load_stula_targets()
    a_star = np.asarray(tgt["group_rates_tbl"], dtype=np.float64)
    a_star_pool = independent_pool_from_a_star(a_star, BASELINE_N, BASELINE_SEED)
    lstm_pool = load_pool(LSTM_FINE)
    lstm_shuffled = per_slot_shuffle(*flatten_pool(lstm_pool), np.random.default_rng(SHUFFLE_SEED)).reshape(
        lstm_pool.shape)
    extra = {A_STAR_INDEP: a_star_pool, LSTM_SHUFFLED: lstm_shuffled}

    if "winloss" in steps:
        table = win_loss_table(wide, catalog)
        save(table, "win_loss_by_metric")
        summary = win_loss_summary(table)
        save(summary, "win_loss_summary")
        print(summary.to_string(index=False))
    if "independence" in steps:
        ind = independence_table({A_STAR_INDEP: a_star_pool})
        save(ind, "independence")
        print(ind.round(4).to_string(index=False))
    if "critic" in steps:
        probe = critic_probe_table()
        save(probe, "critic_probe")
        print(probe.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if "participation" in steps:
        part = participation_table({A_STAR_INDEP: a_star_pool}, a_star)
        save(part, "daily_participation")
        print(part.round(3).to_string(index=False))
    if "baselines" in steps:
        base, max_diff = baseline_table(extra, wide, catalog, tgt, ge.load_refs())
        save(base, "baselines_all_metrics")
        summary = baseline_summary(base)
        save(summary, "baselines_summary")
        print(f"自前の採点と評価表の LSTM Fine-tuned の最大絶対誤差: {max_diff:.3g}")
        print(summary.to_string(index=False))
    if "anchor" in steps or "figures" in steps:
        anchor, rho = anchor_table(wide)
        if "anchor" in steps:
            save(anchor, "anchor_strength")
            print(anchor.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
            print(f"tug_ratio の中央値と rate_mse の変化率の Spearman の順位相関: {rho:.3f}")
        if "figures" in steps:
            for path in (plot_rasters(a_star_pool, FIG_DIR / "p04_wgan_ch64_rasters.png"),
                         plot_anchor_scatter(anchor, FIG_DIR / "p04_anchor_strength_vs_fit.png")):
                print(f"[wgan_ch64_analysis] 書いた: {path.relative_to(REPO_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
