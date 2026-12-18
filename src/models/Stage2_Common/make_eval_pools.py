"""
make_eval_pools.py
==================
共通 Stage 2 の評価のプール（個票）を作り直して保存する。2026-11-30 の群別の評価の計画（手順 1）で新設

stage2_common.py の evaluate は、評価のプールから時刻別行動者率（*_rates.npz）だけを保存し、個票は捨てる。
群別の評価（G3 崩れる軸の分解・G4 ルール違反の偏り）は 1 人の 1 日のつながりを見るので、個票が要る。
ここでは evaluate と同じ手順（adapter.group_pool(EVAL_N, EVAL_SEED)）でプールを作り直し、個票ごと保存する。

★生成プールの取り違えを防ぐため、元にした ckpt のパス（リポジトリからの相対パス）と中身の SHA-256 を
  npz に一緒に書く。読む側は `check_fresh` で、いまの ckpt の SHA-256 と一致するかを確かめる。
  更新時刻ではなくハッシュで照合するのは、SQUID で作ったプールを手元に写しても照合できるようにするため。

データフロー:

```mermaid
flowchart TD
    ARM["ARMS[name]<br/>(settings, train_device)"] --> LA["sc.load_adapter(name, seed, device)<br/>adapter（Pre-trained）"]
    LA -- "stage = fine" --> LW["sc.load_weights(stage2_ckpt, adapter)<br/>stage2_ckpt = run_dir / stage2_step{steps}.pt"]
    LA -- "stage = pre" --> GP
    LW --> GP["adapter.group_pool(sc.EVAL_N, sc.EVAL_SEED)<br/>pool (28, 2000, 96) int64"]
    GP --> SAVE["np.savez_compressed(pool_path)<br/>pool int8・ckpt の相対パスと SHA-256"]
    GP --> RT["sc.cur.pool_to_slot_rates(pool)<br/>rates (28, 12, 96)"]
    SAVED["sc.rates_path(...)<br/>保存済みの *_rates.npz"] --> CMP["max |rates − saved|"]
    RT --> CMP
```

使い方:
    .venv/bin/python src/models/Stage2_Common/make_eval_pools.py --model lstm --stage both --device cpu
    .venv/bin/python src/models/Stage2_Common/make_eval_pools.py --model all_cpu --stage both --device cpu --threads 4
    .venv/bin/python src/models/Stage2_Common/make_eval_pools.py --model ddpm_minimal --stage both --device cuda

    フラグ:
        --model M      ARMS・CANDIDATE_ARMS・ABLATION_ARMS・RETIRED_ARMS のキー、または all_cpu（LSTM・VAE・GAN・GRU をまとめて）・
                       candidates（CANDIDATE_ARMS をまとめて。各 Arm の stages だけ作る）・
                       ablation（ABLATION_ARMS をまとめて、第二段階のアブレーション）
        --stage S      pre（Pre-trained）/ fine（Fine-tuned）/ both
        --seed S       種（既定 42）
        --device D     生成の計算場所。★保存済みの率と完全一致させるには、元の採点と同じ計算場所にする
                       （LSTM・VAE・GAN・GRU は cpu、DDPM は cuda）
        --threads T    CPU の計算のスレッド数（0 は torch の既定）
        --overwrite    既にあるプールを作り直す（無ければ、ckpt の SHA-256 が合うプールは飛ばす）

出力:
    outputs/generated/group_eval/{stem}_pool.npz
        pool            int8 (28, EVAL_N, 96)。行 d は sm.cond_grid()[d] の条件
        stage           "pre" / "fine"
        stage1_ckpt     Pre-trained の ckpt のリポジトリからの相対パス、stage1_sha256 はその中身のハッシュ
        stage2_ckpt     Fine-tuned の ckpt の相対パス（pre では空文字）、stage2_sha256 はそのハッシュ（pre では空文字）
        device・n_per_group・pool_seed
    {stem} は stage2_common.py の stem と同じ（保存済みの *_rates.npz と 1 対 1 で対応する）
"""
import argparse
import dataclasses
import hashlib
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage2_common as sc  # noqa: E402  # pyright: ignore[reportMissingImports]

POOL_DIR = sc.REPO_ROOT / "outputs" / "generated" / "group_eval"
STAGES: tuple[str, ...] = ("pre", "fine")

IntArr = npt.NDArray[np.int64]
FloatArr = npt.NDArray[np.float64]


@dataclasses.dataclass(frozen=True)
class Arm:
    """1 つのモデルの Fine-tuned を作ったときの設定

    Attributes:
        settings: Stage 2 の設定（保存名の変種の印をここから作る）
        train_device: Stage 2 を学習した計算場所（保存名に入っている）
        model: 共通 Stage 2 の登録名（sc.MODEL_ADAPTERS のキー）。空ならこの Arm のキーと同じ。
            同じ登録名を γ だけ変えて回した P07 の Arm を、別のキーで並べるために使う
        stages: プールを作る段。Pre-trained が別の Arm と同じもの（P07 の γ の Arm など）は ("fine",)
    """
    settings: sc.Stage2Settings
    train_device: str
    model: str = ""
    stages: tuple[str, ...] = ("pre", "fine")


# 比べる 4 モデル（共通 Stage 2 の採用版）。eval_overview・group_eval はこの辞書のキーの順に手法を並べる。
# GAN は 2026-12-18 のユーザー決定で、Stage 1 をほかの手法と同じ AdamW で回し直したもの（最終 epoch から、
# GAN_adamw_results.md）。DDPM（幅 32）は学習率 1e-4 のもの（Stage2_common_results.md §8）
ARMS: dict[str, Arm] = {
    "lstm": Arm(sc.Stage2Settings(), "cpu"),
    "vae_minimal": Arm(sc.Stage2Settings(), "cpu"),
    "gan_minimal_adamw_final": Arm(sc.Stage2Settings(), "cpu"),
    "ddpm_minimal": Arm(sc.Stage2Settings(lr=1e-4), "cuda"),
    # 補足（2026-12-04 のユーザー決定）：LSTM と同じ条件の GRU。比較モデルではなく、LSTM の結果が
    # セル特有でないことの確認に使う。Stage 2 は 2026-11-04 に回したもの（LSTM と同じ設定）
    "gru_minimal": Arm(sc.Stage2Settings(), "cpu"),
}
CPU_MODELS: tuple[str, ...] = ("lstm", "vae_minimal", "gan_minimal_adamw_final", "gru_minimal")

# 一覧に並べないが、プールを作り直せるように残す Arm。gan_minimal_final は AdamW で回し直す前の GAN
# （Stage 1 は Adam・lr 1e-4・β (0, 0.9)、種 42 だけ）、gan_minimal_adamw_wgangp_final は AdamW が崩れたときの代わり
# （学習率と β だけ WGAN-GP の値。崩れなかったので回していない）
RETIRED_ARMS: dict[str, Arm] = {
    "gan_minimal_final": Arm(sc.Stage2Settings(), "cpu"),
    "gan_minimal_adamw_wgangp_final": Arm(sc.Stage2Settings(), "cpu"),
}

# 候補モデル P01〜P08 の比較（2026-12-06 のユーザー決定：LSTM・GRU・SA と並べて eval_overview と同じ評価をする）。
# 種 42。比べる相手の LSTM・GRU は ARMS のもの。P04 は Stage 2 が未決なので、決まったら足す
_P07_GAMMAS: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0)
CANDIDATE_ARMS: dict[str, Arm] = {
    "rcgan_ch64": Arm(sc.Stage2Settings(), "cpu"),                          # P01 RCGAN（critic の幅 64）
    **{f"rcgan_{loss}_ch{w}": Arm(sc.Stage2Settings(), "cpu")               # P04 損失の比較（WGAN-GP は P01）
       for loss in ("bce", "wgan") for w in (128, 64)},
    "advft_gan_none": Arm(sc.Stage2Settings(), "cpu"),                      # P02 C-RNN-GAN ＋ 今の Stage 2（= P07 の B）
    "timegan": Arm(sc.Stage2Settings(), "cpu"),                             # P03 TimeGAN（比較 D、教師ありの項なし）
    "timegan_sup": Arm(sc.Stage2Settings(), "cpu", stages=("fine",)),       # P03 比較 E（Pre-trained は timegan と同じ）
    **{name: Arm(sc.Stage2Settings(), "cpu")                                # P06 Attention RNN
       for name in ("attn_lstm", "attn_gru", "attn_lstm_dot", "attn_gru_dot", "attn_lstm_multihead",
                    "attn_gru_multihead")},
    "advft_lstm_none": Arm(sc.Stage2Settings(), "cpu"),                     # P07 A（生成器の形をそろえた対照）
    **{f"advft_gan_{mode}_gam{g:g}": Arm(sc.Stage2Settings(gamma=g), "cpu", model=f"advft_gan_{mode}",
                                         stages=("fine",))
       for mode in ("adv", "fm") for g in _P07_GAMMAS},                     # P07 C（adv）・§3-C（fm）
    "advft_pf_none": Arm(sc.Stage2Settings(), "cpu"),                       # P07 D の γ = 0
    **{f"advft_pf_pf_gam{g:g}": Arm(sc.Stage2Settings(gamma=g), "cpu", model="advft_pf_pf", stages=("fine",))
       for g in _P07_GAMMAS},                                               # P07 D
    # P08（2026-12-08 のユーザー決定）：Attn-LSTM additive に L_agg^ω と Gradient Norm Balancing（α = 0.3）。
    # Pre-trained は attn_lstm と同じ
    "attn_lstm_omega_gnb0.3": Arm(sc.Stage2Settings(agg_weight="var", agg_rate="prob", gnb_alpha=0.3), "cpu",
                                  model="attn_lstm", stages=("fine",)),
}

# 第二段階のアブレーション（2026-12-18、docs/Stage2_ablation_plan.md）。P08 から要素を 1 つだけ変える。
# CANDIDATE_ARMS と分けるのは、--model candidates と eval_candidates の一覧に入れないため。
# Pre-trained は attn_lstm・lstm のものと同じ、A4 は Pre-trained が無いので fine だけ
ABLATION_ARMS: dict[str, Arm] = {
    "abl_a1_onehot": Arm(sc.Stage2Settings(agg_weight="var", gnb_alpha=0.3), "cpu",
                         model="attn_lstm", stages=("fine",)),                     # A1 集計量を式 7 に
    "abl_a2_omega1": Arm(sc.Stage2Settings(agg_rate="prob", gnb_alpha=0.3), "cpu",
                         model="attn_lstm", stages=("fine",)),                     # A2 ω = 1
    "abl_a3_lam0": Arm(sc.Stage2Settings(lam=0.0, agg_weight="var", agg_rate="prob"), "cpu",
                       model="attn_lstm", stages=("fine",)),                       # A3 λ = 0
    "abl_a4_scratch": Arm(sc.Stage2Settings(agg_weight="var", agg_rate="prob", gnb_alpha=0.3), "cpu",
                          model="attn_lstm_scratch", stages=("fine",)),            # A4 第一段階なし
    "abl_a5_lstm": Arm(sc.Stage2Settings(agg_weight="var", agg_rate="prob", gnb_alpha=0.3), "cpu",
                       model="lstm", stages=("fine",)),                            # A5 注意なし
}


def arm_of(name: str) -> Arm:
    """ARMS・CANDIDATE_ARMS・ABLATION_ARMS・RETIRED_ARMS のどれかの Arm

    Raises:
        KeyError: どれにも無いとき
    """
    if name in ARMS:
        return ARMS[name]
    if name in CANDIDATE_ARMS:
        return CANDIDATE_ARMS[name]
    if name in ABLATION_ARMS:
        return ABLATION_ARMS[name]
    if name in RETIRED_ARMS:
        return RETIRED_ARMS[name]
    raise KeyError(f"Arm が無い: {name}")


def adapter_name(name: str) -> str:
    """Arm のキー → 共通 Stage 2 の登録名（sc.load_adapter に渡す名前）"""
    return arm_of(name).model or name


def run_name(stage: str) -> str:
    """stage → stem の実行の名前（pre は "zeroshot"、fine は "all"。stage2_common.run と同じ）

    Args:
        stage: "pre" / "fine"

    Returns:
        実行の名前

    Raises:
        ValueError: stage が STAGES に無いとき
    """
    if stage not in STAGES:
        raise ValueError(f"stage は {STAGES} のどれか: {stage}")
    return "zeroshot" if stage == "pre" else "all"


def arm_stem(adapter: sc.Stage2Adapter, name: str, stage: str, seed: int) -> str:
    """保存済みの *_rates.npz と同じ stem（例: stage2_common_lstm_time_learned_h64_wd0.01_lam0.01_cpu_seed42_all）"""
    run_ = run_name(stage)
    arm = arm_of(name)
    variant = "" if stage == "pre" else arm.settings.variant_tag(arm.train_device)
    return sc.stem(adapter, variant, seed, run_)


def pool_path(stem_: str) -> Path:
    """プールの保存先"""
    return POOL_DIR / f"{stem_}_pool.npz"


def stage1_ckpt_path(adapter: sc.Stage2Adapter) -> Path | None:
    """Pre-trained の ckpt のパス（adapter.config() の stage1_ckpt は名前だけなので、CKPT_ROOT に付ける）

    Returns:
        ckpt のパス。Stage 1 を通さず乱数の初期値から始めた adapter（stage1_ckpt = "none"、
        アブレーション A4 の attn_lstm_scratch）では None

    Raises:
        FileNotFoundError: ckpt が無いとき
    """
    name = str(adapter.config()["stage1_ckpt"])
    if name == "none":
        return None
    path = sc.CKPT_ROOT / name
    if not path.exists():
        raise FileNotFoundError(f"Pre-trained の ckpt が無い: {path}")
    return path


def stage2_ckpt_path(adapter: sc.Stage2Adapter, name: str, seed: int) -> Path:
    """Fine-tuned の最終 step の ckpt のパス

    Raises:
        FileNotFoundError: ckpt が無いとき
    """
    arm = arm_of(name)
    run_dir = sc.run_dir(adapter, arm.settings.variant_tag(arm.train_device), seed, "all")
    path = run_dir / f"stage2_step{arm.settings.steps}.pt"
    if not path.exists():
        raise FileNotFoundError(f"Fine-tuned の ckpt が無い: {path}")
    return path


def sha256_of(path: Path) -> str:
    """ファイルの中身の SHA-256（16 進）"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel_to_repo(path: Path) -> str:
    """リポジトリからの相対パス（手元と SQUID で同じ文字列になる）"""
    return str(path.resolve().relative_to(sc.REPO_ROOT.resolve()))


def check_fresh(path: Path) -> bool:
    """保存したプールの元の ckpt が、いまも同じ中身かを確かめる

    Args:
        path: プールの npz

    Returns:
        元の ckpt（Pre-trained と、fine なら Fine-tuned）の SHA-256 がすべて保存時と同じなら True。
        ckpt が手元に無ければ False。Pre-trained の ckpt が空文字（乱数の初期値から始めた Arm）なら照合しない
    """
    with np.load(path) as z:
        pairs = [(str(z["stage1_ckpt"]), str(z["stage1_sha256"]))]
        if str(z["stage"]) == "fine":
            pairs.append((str(z["stage2_ckpt"]), str(z["stage2_sha256"])))
    for rel, digest in pairs:
        if rel == "":
            continue
        ckpt = sc.REPO_ROOT / rel
        if not ckpt.exists() or sha256_of(ckpt) != digest:
            return False
    return True


def load_pool(path: Path) -> IntArr:
    """保存したプールを int64 で読む（元の ckpt が差し替わっていたら止める）

    Raises:
        RuntimeError: 元の ckpt の更新時刻が保存時と違うとき
    """
    if not check_fresh(path):
        raise RuntimeError(f"{path} の元の ckpt が無いか、保存後に中身が変わっている。--overwrite で作り直す")
    with np.load(path) as z:
        return z["pool"].astype(np.int64)


def compare_with_saved_rates(pool: IntArr, rates_file: Path) -> float:
    """プールの時刻別行動者率と、保存済みの *_rates.npz の最大の絶対差

    Args:
        pool: 群別サンプルプール (28, N, 96)
        rates_file: 保存済みの率

    Returns:
        最大の絶対差。保存済みの率が無ければ NaN
    """
    if not rates_file.exists():
        return float("nan")
    rates = np.asarray(sc.cur.pool_to_slot_rates(pool), dtype=np.float64)
    with np.load(rates_file) as z:
        saved = np.asarray(z["rates"], dtype=np.float64)
    return float(np.abs(rates - saved).max())


def make_pool(name: str, stage: str, seed: int, device: str, overwrite: bool = False) -> Path:
    """1 つのモデル・1 つの段の評価のプールを作り、保存する

    Args:
        name: ARMS か CANDIDATE_ARMS のキー
        stage: "pre" / "fine"
        seed: 種
        device: 生成の計算場所
        overwrite: True なら既にあっても作り直す

    Returns:
        保存したプールのパス
    """
    adapter = sc.load_adapter(adapter_name(name), seed, device)
    stem_ = arm_stem(adapter, name, stage, seed)
    out = pool_path(stem_)
    if out.exists() and not overwrite and check_fresh(out):
        print(f"[pool] 飛ばす（ckpt の SHA-256 が合うプールがある）: {out.name}", flush=True)
        return out

    s1 = stage1_ckpt_path(adapter)
    s2: Path | None = None
    if stage == "fine":
        s2 = stage2_ckpt_path(adapter, name, seed)
        sc.load_weights(s2, adapter)

    t0 = time.time()
    adapter.model.eval()
    with torch.no_grad():
        pool = np.asarray(adapter.group_pool(sc.EVAL_N, sc.EVAL_SEED), dtype=np.int64)
    elapsed = time.time() - t0
    expected = (sc.sm.D_GROUPS, sc.EVAL_N, sc.sm.NUM_SLOTS)
    if pool.shape != expected:
        raise ValueError(f"プールの形が {expected} でない: {pool.shape}")

    meta: dict[str, Any] = {
        "stage": stage, "model": name, "seed": seed, "device": device,
        "n_per_group": sc.EVAL_N, "pool_seed": sc.EVAL_SEED,
        "stage1_ckpt": "" if s1 is None else rel_to_repo(s1),
        "stage1_sha256": "" if s1 is None else sha256_of(s1),
        "stage2_ckpt": "" if s2 is None else rel_to_repo(s2),
        "stage2_sha256": "" if s2 is None else sha256_of(s2),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, pool=pool.astype(np.int8), **meta)

    diff = compare_with_saved_rates(pool, sc.RATES_DIR / f"{stem_}_rates.npz")
    print(f"[pool] 書いた: {out.name}（{elapsed:.0f} 秒、保存済みの率との最大差 {diff:.3g}）", flush=True)
    return out


def build_parser() -> argparse.ArgumentParser:
    """CLI の引数の定義"""
    ap = argparse.ArgumentParser(description="共通 Stage 2 の評価のプール（個票）を作り直して保存する")
    ap.add_argument("--model", choices=(*ARMS, *CANDIDATE_ARMS, *ABLATION_ARMS, *RETIRED_ARMS, "all_cpu", "candidates", "ablation"),
                    required=True)
    ap.add_argument("--stage", choices=(*STAGES, "both"), default="both")
    ap.add_argument("--seed", type=int, default=sc.SEED)
    ap.add_argument("--device", choices=sc.DEVICES, default="cpu")
    ap.add_argument("--threads", type=int, default=0, help="CPU の計算のスレッド数。0 なら torch の既定")
    ap.add_argument("--overwrite", action="store_true")
    return ap


def main() -> None:
    """CLI"""
    ap = build_parser()
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("--device cuda: この計算機では CUDA が使えない")
    if args.threads < 0:
        ap.error(f"--threads は 0 以上: {args.threads}")
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if args.model == "all_cpu":
        models: tuple[str, ...] = CPU_MODELS
    elif args.model == "candidates":
        models = tuple(CANDIDATE_ARMS)
    elif args.model == "ablation":
        models = tuple(ABLATION_ARMS)
    else:
        models = (args.model,)
    stages = STAGES if args.stage == "both" else (args.stage,)
    for name in models:
        for stage in stages:
            if stage in arm_of(name).stages:
                make_pool(name, stage, args.seed, args.device, args.overwrite)


if __name__ == "__main__":
    main()
