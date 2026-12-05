"""
model.py
========
P02: C-RNN-GAN（Mogren 2016, arXiv 1611.09904）を活動系列に広げた条件付き GAN の Stage 1

Stage 1 は 2 段に分ける（P02 の「Stage 1：最尤の事前学習」と「Stage 2：敵対的学習」）。
共通の約束事では Stage 2 は JP への適合を指すので、ここでは 2 段をまとめて Stage 1 と呼ぶ。

    Stage 1a 最尤: LSTM_Aggregate の Pre-trained（H=64・1 層・学習型の時刻埋め込み・種ごと）をそのまま使う。学習し直さない
    Stage 1b 敵対的: 1a の重みを生成器に写し（雑音の層 z_proj は 0 で始める）、双方向 LSTM の識別器と交互に更新する
    Stage 2  JP 適合: 共通の Stage 2（stage2_adapter.py）。リハーサルは最尤の交差エントロピーで、識別器の勾配は使わない

```mermaid
flowchart LR
    subgraph G["生成器 rc.RCGANGenerator（P01 と同じ形、43,284）"]
        Z["z (B, 96, 16)"] --> ZP["z_proj"]
        P["前のスロットで引いた y_{s-1} @ act_embed"] --> SUM["+ time_embed + embed_cond(c)"]
        ZP --> SUM --> L["LSTM H=64"] --> O["out_proj → logits"] --> GS["gumbel_parts → y_s（硬い one-hot）"]
        GS --> P
    end
    GS -- "critic_input(roll, fake_input)" --> X["x_fake (B, 96, 12)"]
    R["sched → one-hot (B, 96, 12)"] --> D
    X --> D["BiLSTMDiscriminator<br/>in_proj + time_embed + cond → BiLSTM 2 層 → decision"]
    D --> LG["logits (B, 96)"] --> DP["log D = log mean_s σ(logit_s)"]
    D --> F["feats (B, 96, 2H_d)"]
    DP --> LD["d_loss = −log D(x_real) − log(1 − D(x_fake))"]
    DP --> LGN["g_loss（ns）= −log D(x_fake)"]
    F --> LFM["g_loss（fm）= mean (E feats_real − E feats_fake)²"]
```

原著との違い（離散系列への広げ方。RCGAN_setup.md の P01 と同じ書き方で報告書に載せる）:
    1. 原著の出力は音の 4 つの連続値（線形の出力層）。ここは 12 活動の logits を出し、straight-through Gumbel で
       硬い one-hot を引いて次のスロットに戻す（原著も前の出力を戻す）
    2. 原著の識別器は連続値を読む。ここは real を one-hot、fake を硬い one-hot（st、既定）にそろえる
    3. 原著の最尤の事前学習は次の音の二乗誤差を 6 epoch。ここは LSTM の交差エントロピーで学習済みの重みを使う
    4. 原著の G の損失は特徴の一致（論文 §3）で、凍結の規則は「片方の損失がもう片方の 70% 未満なら止める」。
       ここは G の損失を ns（−log D(G(z))、公式実装の既定）と fm（Salimans らのバッチ平均の特徴の一致）で切り替える。
       凍結は d_loss を real・fake の 2 項の平均（d_loss / 2）にして g_adv と比べる。
       d_loss は 2 項の和なので、そのまま比べると釣り合いの点（2 log 2 対 log 2）で G が常に止まるため
    5. 原著は SGD（学習率 0.1）・L2 正則化・dropout 0.5。ここは Adam（学習率 1e-4、β=(0.5, 0.999)）・勾配のノルムの上限 5
    6. 原著の識別器は 2 層・幅 350（公式実装の既定は 2 層・幅 100）。ここは 2 層・片方向あたり幅 64
    7. 識別器には個人属性（性・年齢・就業）も入れる（P02 §2 の D(X, C)）

使い方:
    .venv/bin/python src/models/CRNNGAN/model.py --smoke
    .venv/bin/python src/models/CRNNGAN/model.py --seed 42 --threads 4                    # 既定（ns・st・凍結あり）
    .venv/bin/python src/models/CRNNGAN/model.py --seed 42 --device cuda                  # SQUID の GPU
    .venv/bin/python src/models/CRNNGAN/model.py --seed 42 --g-loss fm --no-freeze        # 切り替え
    .venv/bin/python src/models/CRNNGAN/model.py --measure --device cuda                  # 1 epoch の時間だけ測る

出力:
    outputs/checkpoints/crnngan{構成}{場所}{接尾辞}/latest.pt       途中保存（SAVE_EVERY epoch ごと、--resume で続きから）
    outputs/checkpoints/crnngan{構成}{場所}_ep{n}{接尾辞}.pt        SNAPSHOT_EPOCHS の各 epoch
    outputs/checkpoints/crnngan{構成}{場所}_final{接尾辞}.pt        最終 epoch（Stage 2 はこれから始める）
        {構成} は CRNNGANConfig.tag()（既定 _dh64x2）、{場所} は CPU なら空・GPU なら _cuda、
        {接尾辞} は種 42 なら空、それ以外は _s{seed}
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import math
import sys
import time
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[3]   # src/models/CRNNGAN -> repo root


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


# 生成器・Gumbel・群別プール・切替回数の確認は P01 RCGAN のものを使う。Stage 1a は LSTM_Aggregate の Pre-trained
rc: Any = _load("rcgan_model", REPO_ROOT / "src" / "models" / "RCGAN" / "model.py")
s2: Any = _load("lstm_stage2_agg", REPO_ROOT / "src" / "models" / "LSTM_Aggregate" / "stage2_agg.py")
lm: Any = rc.lm
gm: Any = rc.gm
sm: Any = rc.sm

# ============================================================
# 1. 設定
# ============================================================
CKPT_DIR = REPO_ROOT / "outputs" / "checkpoints"
NUM_SLOTS: int = rc.NUM_SLOTS        # 96
NUM_ACT: int = rc.NUM_ACT            # 12

GLoss = Literal["ns", "fm"]
FakeInput = Literal["st", "softmax"]
G_LOSSES: tuple[str, ...] = get_args(GLoss)
FAKE_INPUTS: tuple[str, ...] = get_args(FakeInput)

GEN_CFG = rc.RCGANConfig()           # 条件は各スロットの入力に足す・z 16 次元・H=64（P01 の C と同じ生成器）
LR = 1e-4
BETAS = (0.5, 0.999)                 # 標準の GAN でよく使う値（WGAN-GP の (0, 0.9) ではない）
GRAD_CLIP = 5.0                      # 公式実装の max_grad_norm
FREEZE_RATIO = 0.7                   # 論文 §3 の凍結の規則
TAU = 1.0
EPOCHS = 1000                        # P01・GAN_Minimal と同じ（1 epoch = 学習分割 14 ミニバッチ = 生成器 14 更新）
SAVE_EVERY = 10
SNAPSHOT_EPOCHS: tuple[int, ...] = (100, 250, 500)
SEED = 42
DEVICE = "cpu"


@dataclasses.dataclass(frozen=True)
class CRNNGANConfig:
    """Stage 1b（敵対的学習）の構成。保存名の印と ckpt の読み戻しに使う

    Attributes:
        g_loss: 生成器の損失。ns = −log D(G(z))（既定）、fm = 識別器の特徴のバッチ平均の一致
        fake_input: 識別器に渡す生成物。st = 硬い one-hot（既定、real と同じ表現）、softmax = softmax(logits)
        freeze: 論文 §3 の凍結の規則を使うか
        d_hidden: 識別器の LSTM の片方向あたりの幅
        d_layers: 識別器の LSTM の層数
    """
    g_loss: GLoss = "ns"
    fake_input: FakeInput = "st"
    freeze: bool = True
    d_hidden: int = 64
    d_layers: int = 2

    def __post_init__(self) -> None:
        """値の範囲を確かめる

        Raises:
            ValueError: g_loss か fake_input が未知のとき
        """
        if self.g_loss not in G_LOSSES:
            raise ValueError(f"g_loss は {G_LOSSES} のどれか: {self.g_loss}")
        if self.fake_input not in FAKE_INPUTS:
            raise ValueError(f"fake_input は {FAKE_INPUTS} のどれか: {self.fake_input}")

    def tag(self) -> str:
        """保存名の構成の印（既定は _dh64x2。切り替えると _fm・_fake_softmax・_nofreeze が付く）"""
        tag = f"_dh{self.d_hidden}x{self.d_layers}"
        if self.g_loss != "ns":
            tag += f"_{self.g_loss}"
        if self.fake_input != "st":
            tag += f"_fake_{self.fake_input}"
        if not self.freeze:
            tag += "_nofreeze"
        return tag


# ============================================================
# 2. モデル
# ============================================================
class BiLSTMDiscriminator(nn.Module):
    """双方向 LSTM の識別器。スロットごとの判定を出し、σ を通してスロットで平均したものを D(x) とする（論文 §3）

    Attributes:
        in_proj: one-hot（か確率）(12) → H_d
        time_embed: スロットの時刻の埋め込み (96, H_d)
        cond_embeds, cond_proj: 属性の埋め込み（LSTM・GAN_Minimal と同じ COND_SPEC）
        lstm: 双方向 LSTM（d_layers 層）
        decision: スロットごとの判定 2H_d → 1（全スロットで重みを共有）
    """

    def __init__(self, cfg: CRNNGANConfig = CRNNGANConfig()) -> None:
        """部品を作る

        Args:
            cfg: 構成, default=CRNNGANConfig()
        """
        super().__init__()
        h = cfg.d_hidden
        self.in_proj = nn.Linear(NUM_ACT, h)
        self.time_embed = nn.Embedding(NUM_SLOTS, h)
        self.cond_embeds, self.cond_proj = rc.make_cond_encoder(h)
        self.lstm = nn.LSTM(h, h, num_layers=cfg.d_layers, batch_first=True, bidirectional=True)
        self.decision = nn.Linear(2 * h, 1)

    def forward(self, x: torch.Tensor, cond_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """スロットごとの判定の logits と、判定の直前の特徴を返す

        Args:
            x: one-hot か確率, (B, 96, 12)
            cond_idx: 条件インデックス, dtype=int64, (B, 3)

        Returns:
            (logits (B, 96), feats (B, 96, 2H_d))
        """
        c = torch.cat([emb(cond_idx[:, i]) for i, emb in enumerate(self.cond_embeds)], dim=1)
        inp = self.in_proj(x) + self.time_embed.weight[None, :, :] + self.cond_proj(c)[:, None, :]
        feats, _ = self.lstm(inp)
        return self.decision(feats).squeeze(2), feats


def log_d(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """D(x) = mean_s σ(logit_s) の log D と log(1 − D)（数値的に安定な形）

    Note:
        1 − mean_s σ(l_s) = mean_s σ(−l_s) なので、どちらも log mean exp(logsigmoid(·)) で計算できる

    Args:
        logits: (B, 96)

    Returns:
        (log D (B,), log(1 − D) (B,))
    """
    log_n = math.log(logits.size(1))
    return (torch.logsumexp(F.logsigmoid(logits), dim=1) - log_n,
            torch.logsumexp(F.logsigmoid(-logits), dim=1) - log_n)


def teacher_forced_logits(gen: Any, cond_idx: torch.Tensor, sched: torch.Tensor,
                          generator: torch.Generator) -> torch.Tensor:
    """実データの直前の活動を入れた各スロットの logits（最尤のリハーサルと val の交差エントロピー用）

    Note:
        rollout と同じ入力の足し方（act_embed + z_proj(z) + time_embed + embed_cond）で、戻す活動だけ実データにする。
        z_proj が 0 なら LSTMScheduler.forward と同じ値になる（test_model.py の a）

    Args:
        gen: rc.RCGANGenerator（cond_mode=input）
        cond_idx: 条件インデックス, dtype=int64, (B, 3)
        sched: 実データの活動, dtype=int64, (B, 96)
        generator: 雑音 z を引く CPU の torch.Generator

    Returns:
        logits, (B, 96, 12)
    """
    dev = cond_idx.device
    z = torch.randn((cond_idx.size(0), NUM_SLOTS, gen.cfg.z_step_dim), generator=generator).to(dev)
    x = (gen.act_embed(gm.shift_right(sched)) + gen.z_proj(z) + gen.time_embed.weight[None, :, :]
         + gen.embed_cond(cond_idx)[:, None, :])
    h, _ = gen.lstm(x)
    return gen.out_proj(h)


def nll(gen: Any, cond_idx: torch.Tensor, sched: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """teacher forcing の交差エントロピー（重みなし、1 スロットあたりの nats。LSTM の lm.batch_loss と同じ足し方）"""
    logits = teacher_forced_logits(gen, cond_idx, sched, generator)
    return F.cross_entropy(logits.reshape(-1, NUM_ACT), sched.reshape(-1))


def generator_from_lstm(seed: int, device: str = DEVICE) -> Any:
    """Stage 1a: LSTM_Aggregate の Pre-trained の重みを生成器に写す。z_proj は重み・バイアスとも 0

    Args:
        seed: LSTM の Pre-trained の種
        device: 載せる計算場所

    Returns:
        rc.RCGANGenerator（学習モード）
    """
    lstm_model = s2.load_pretrained(seed, device="cpu")
    src = lstm_model.state_dict()
    gen = rc.RCGANGenerator(GEN_CFG)
    state = gen.state_dict()
    for key in state:
        if key.startswith("z_proj."):
            state[key] = torch.zeros_like(state[key])
        elif key == "time_embed.weight":
            state[key] = src["time_input.time_embed.weight"].clone()
        else:
            state[key] = src[key].clone()
    gen.load_state_dict(state)
    return gen.to(device).train()


# ============================================================
# 3. 学習の 1 更新
# ============================================================
def freeze_decision(d_loss: float, g_adv: float, ratio: float = FREEZE_RATIO) -> tuple[bool, bool]:
    """論文 §3 の凍結の規則。d_loss は 2 項の和なので 2 で割って g_adv（ns の値）と比べる

    Args:
        d_loss: 直前の更新の識別器の損失（2 項の和）
        g_adv: 直前の更新の −log D(G(z))
        ratio: 比の閾値, default=FREEZE_RATIO=0.7

    Returns:
        (識別器を止めるか, 生成器を止めるか)。両方が止まることはない
    """
    d_half = d_loss / 2.0
    if d_half < ratio * g_adv:
        return True, False
    if g_adv < ratio * d_half:
        return False, True
    return False, False


def train_step(gen: Any, disc: BiLSTMDiscriminator, opt_g: torch.optim.Optimizer, opt_d: torch.optim.Optimizer,
               cfg: CRNNGANConfig, cond_idx: torch.Tensor, sched: torch.Tensor, rng: torch.Generator,
               freeze_d: bool, freeze_g: bool) -> dict[str, float]:
    """1 ミニバッチで識別器 → 生成器の順に 1 回ずつ更新する（止める側は損失だけ計算する）

    Args:
        gen: 生成器
        disc: 識別器
        opt_g: 生成器の Adam
        opt_d: 識別器の Adam
        cfg: 構成
        cond_idx: 実データの条件, (B, 3)
        sched: 実データの活動, (B, 96)
        rng: 生成の乱数の CPU の torch.Generator
        freeze_d: 識別器を更新しない
        freeze_g: 生成器を更新しない

    Returns:
        記録 {"d_loss", "g_adv", "g_fm", "d_real", "d_fake", "freeze_d", "freeze_g"}
    """
    x_real = F.one_hot(sched, NUM_ACT).float()
    roll = gen.rollout(cond_idx, rng, TAU)
    x_fake = rc.critic_input(roll, "st" if cfg.fake_input == "st" else "softmax")

    # 識別器
    logits_r, _ = disc(x_real, cond_idx)
    logits_f, _ = disc(x_fake.detach(), cond_idx)
    ld_r, _ = log_d(logits_r)
    _, l1md_f = log_d(logits_f)
    d_loss = -(ld_r.mean() + l1md_f.mean())
    if not freeze_d:
        opt_d.zero_grad(set_to_none=True)
        d_loss.backward()
        nn.utils.clip_grad_norm_(disc.parameters(), GRAD_CLIP)
        opt_d.step()

    # 生成器（更新後の識別器で測る）
    for p in disc.parameters():
        p.requires_grad_(False)
    logits_f, feats_f = disc(x_fake, cond_idx)
    ld_f, _ = log_d(logits_f)
    g_adv = -ld_f.mean()
    with torch.no_grad():
        _, feats_r = disc(x_real, cond_idx)
    g_fm = (feats_r.mean(dim=0) - feats_f.mean(dim=0)).pow(2).mean()
    if not freeze_g:
        opt_g.zero_grad(set_to_none=True)
        (g_adv if cfg.g_loss == "ns" else g_fm).backward()
        nn.utils.clip_grad_norm_(gen.parameters(), GRAD_CLIP)
        opt_g.step()
    for p in disc.parameters():
        p.requires_grad_(True)
    return {"d_loss": d_loss.item(), "g_adv": g_adv.item(), "g_fm": g_fm.item(),
            "d_real": float(ld_r.exp().mean()), "d_fake": float(ld_f.exp().mean()),
            "freeze_d": float(freeze_d), "freeze_g": float(freeze_g)}


@torch.no_grad()
def val_nll(gen: Any, loader: DataLoader, seed: int = SEED) -> float:
    """val 分割の teacher forcing の交差エントロピー（人数の加重平均、z は固定の種）。最尤から離れた量を見る"""
    was_training = gen.training
    gen.eval()
    dev = next(gen.parameters()).device
    rng = torch.Generator().manual_seed(seed)
    total, n = 0.0, 0
    for cond_idx, sched, _ in loader:
        loss = nll(gen, cond_idx.to(dev), sched.to(dev), rng)
        total += loss.item() * cond_idx.size(0)
        n += cond_idx.size(0)
    gen.train(was_training)
    return total / n


# ============================================================
# 4. 保存と読み戻し
# ============================================================
def device_tag(device: str) -> str:
    """計算場所の保存名の印。cpu は空、cuda は _cuda、mps は _mps

    Note:
        計算場所が違うと浮動小数の丸めが違い、同じ種でも 1,000 epoch の経過がずれる。
        SQUID の CPU と GPU で同じ構成を同時に回しても、互いの ckpt を上書きしないようにする
    """
    return "" if device == "cpu" else f"_{device}"


def run_dir(cfg: CRNNGANConfig, seed: int, device: str = DEVICE) -> Path:
    """途中保存の置き場所"""
    return CKPT_DIR / f"crnngan{cfg.tag()}{device_tag(device)}{lm.run_suffix(seed)}"


def ckpt_path(cfg: CRNNGANConfig, seed: int, variant: str, device: str = DEVICE) -> Path:
    """ckpt のパス。variant は final か ep{n}（例: 既定・種 42・CPU の最終 epoch は crnngan_dh64x2_final.pt）"""
    return CKPT_DIR / f"crnngan{cfg.tag()}{device_tag(device)}_{variant}{lm.run_suffix(seed)}.pt"


def save_state(path: Path, gen: Any, disc: BiLSTMDiscriminator, opt_g: torch.optim.Optimizer,
               opt_d: torch.optim.Optimizer, rng: torch.Generator, cfg: CRNNGANConfig, seed: int, epoch: int,
               history: dict[str, list[float]], last: dict[str, float]) -> None:
    """生成器・識別器・2 つの optimizer・乱数・構成・学習曲線を保存する（一時ファイルに書いてから置き換える）"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"gen": gen.state_dict(), "disc": disc.state_dict(), "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(), "rng": rng.get_state(), "torch_rng": torch.get_rng_state(),
                "config": {"crnngan_cfg": dataclasses.asdict(cfg), "gen_cfg": dataclasses.asdict(GEN_CFG),
                           "seed": seed, "epoch": epoch, "stage1a_ckpt": s2.stage1_ckpt(seed).name},
                "history": history, "last": last}, tmp)
    tmp.replace(path)


def load_generator(path: Path, device: str = DEVICE) -> tuple[Any, dict[str, Any]]:
    """保存した ckpt から生成器を読み戻す

    Returns:
        (生成器（eval モード）, ckpt の中身)
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    gen = rc.RCGANGenerator(rc.RCGANConfig(**ckpt["config"]["gen_cfg"]))
    gen.load_state_dict(ckpt["gen"])
    return gen.to(device).eval(), ckpt


# ============================================================
# 5. 学習
# ============================================================
def train(cfg: CRNNGANConfig = CRNNGANConfig(), epochs: int = EPOCHS, seed: int = SEED, device: str = DEVICE,
          save: bool = True, resume: bool = False, max_batches: int = 0) -> tuple[Any, BiLSTMDiscriminator,
                                                                                   dict[str, list[float]]]:
    """Stage 1b: LSTM の Pre-trained から始めて、識別器と交互に固定の epoch 数だけ学習する

    Args:
        cfg: 構成, default=CRNNGANConfig()
        epochs: epoch 数（固定。早期終了なし）, default=EPOCHS=1000
        seed: LSTM の Pre-trained の種と学習の乱数の種, default=SEED=42
        device: 学習する計算場所, default=DEVICE="cpu"
        save: False なら何も保存しない
        resume: True なら run_dir の latest.pt から続ける
        max_batches: 0 より大きければ 1 epoch をこの数のミニバッチで打ち切る（テスト用）

    Returns:
        (生成器, 識別器, 学習曲線)
    """
    torch.manual_seed(seed)
    train_part, val_part = gm.load_split()
    gen = generator_from_lstm(seed, device)
    disc = BiLSTMDiscriminator(cfg).to(device)
    opt_g = torch.optim.Adam(gen.parameters(), lr=LR, betas=BETAS)
    opt_d = torch.optim.Adam(disc.parameters(), lr=LR, betas=BETAS)
    rng = torch.Generator().manual_seed(seed + 1)
    loader = gm.make_loader(train_part, shuffle=True)
    val_loader = gm.make_loader(val_part, shuffle=False)
    keys = ("epoch", "d_loss", "g_adv", "g_fm", "d_real", "d_fake", "freeze_d", "freeze_g", "val_nll", "switch",
            "sec")
    history: dict[str, list[float]] = {k: [] for k in keys}
    last = {"d_loss": 2 * math.log(2), "g_adv": math.log(2)}
    start = 1
    latest = run_dir(cfg, seed, device) / "latest.pt"
    if resume and latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        gen.load_state_dict(ck["gen"])
        disc.load_state_dict(ck["disc"])
        opt_g.load_state_dict(ck["opt_g"])
        opt_d.load_state_dict(ck["opt_d"])
        rng.set_state(ck["rng"])
        torch.set_rng_state(ck["torch_rng"])
        history, last = ck["history"], ck["last"]
        start = ck["config"]["epoch"] + 1
        print(f"[resume] {latest} の epoch {start - 1} から続ける", flush=True)
    print(f"device={device}  cfg={cfg}  生成器 {rc.count_params(gen):,}  識別器 {rc.count_params(disc):,}  "
          f"Stage 1a={s2.stage1_ckpt(seed).name}", flush=True)
    if start == 1:
        print(f"epoch    0 | val_nll {val_nll(gen, val_loader):.4f} | switch {rc.switch_probe(gen):.2f}（Stage 1a）",
              flush=True)

    for ep in range(start, epochs + 1):
        t0 = time.perf_counter()
        logs: list[dict[str, float]] = []
        for b, (cond_idx, sched, _) in enumerate(loader):
            if max_batches and b >= max_batches:
                break
            fd, fg = freeze_decision(last["d_loss"], last["g_adv"]) if cfg.freeze else (False, False)
            last = train_step(gen, disc, opt_g, opt_d, cfg, cond_idx.to(device), sched.to(device), rng, fd, fg)
            logs.append(last)
        mean = {k: float(np.mean([r[k] for r in logs])) for k in logs[0]}
        show = ep == 1 or ep % SAVE_EVERY == 0 or ep == epochs
        vn = val_nll(gen, val_loader) if show else math.nan
        sw = rc.switch_probe(gen) if show else math.nan
        sec = time.perf_counter() - t0
        for key, val in (("epoch", ep), *mean.items(), ("val_nll", vn), ("switch", sw), ("sec", sec)):
            history[key].append(float(val))
        if show:
            print(f"epoch {ep:4d} | d_loss {mean['d_loss']:.4f} | g_adv {mean['g_adv']:.4f} | g_fm {mean['g_fm']:.2e} | "
                  f"D(real) {mean['d_real']:.3f} | D(fake) {mean['d_fake']:.3f} | 止めた D {mean['freeze_d']:.2f} "
                  f"G {mean['freeze_g']:.2f} | val_nll {vn:.4f} | switch {sw:.2f} | {sec:.2f}s", flush=True)
        if save and (ep % SAVE_EVERY == 0 or ep == epochs):
            save_state(latest, gen, disc, opt_g, opt_d, rng, cfg, seed, ep, history, last)
        if save and ep in SNAPSHOT_EPOCHS:
            save_state(ckpt_path(cfg, seed, f"ep{ep}", device), gen, disc, opt_g, opt_d, rng, cfg, seed, ep, history, last)
    if save:
        final = ckpt_path(cfg, seed, "final", device)
        save_state(final, gen, disc, opt_g, opt_d, rng, cfg, seed, epochs, history, last)
        print(f"saved {final}", flush=True)
    return gen.eval(), disc, history


def measure(cfg: CRNNGANConfig, device: str, epochs: int = 2) -> None:
    """保存せずに数 epoch 回し、1 epoch の時間を出す（SQUID の CPU と GPU の比較用）"""
    _, _, hist = train(cfg, epochs=epochs, device=device, save=False)
    print(f"[measure] device={device} threads={torch.get_num_threads()} 1 epoch {np.mean(hist['sec']):.2f} 秒 "
          f"→ {EPOCHS} epoch で {np.mean(hist['sec']) * EPOCHS / 3600:.2f} 時間", flush=True)


def smoke(device: str = DEVICE) -> None:
    """2 ミニバッチ × 2 epoch を回し、損失が有限であることを確かめる（保存しない）"""
    _, _, hist = train(epochs=2, device=device, save=False, max_batches=2)
    assert all(np.isfinite(hist[k]).all() for k in ("d_loss", "g_adv", "g_fm")), hist
    print("smoke OK", flush=True)


def main() -> None:
    """CLI"""
    ap = argparse.ArgumentParser(description="P02: C-RNN-GAN の Stage 1b（LSTM の Pre-trained から敵対的学習）")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--g-loss", choices=G_LOSSES, default="ns")
    ap.add_argument("--fake-input", choices=FAKE_INPUTS, default="st")
    ap.add_argument("--no-freeze", action="store_true", help="論文 §3 の凍結の規則を使わない")
    ap.add_argument("--d-hidden", type=int, default=64)
    ap.add_argument("--d-layers", type=int, default=2)
    ap.add_argument("--device", choices=("cpu", "mps", "cuda"), default=DEVICE)
    ap.add_argument("--threads", type=int, default=0, help="CPU の計算のスレッド数。0 なら torch の既定")
    ap.add_argument("--resume", action="store_true", help="途中保存（latest.pt）から続ける")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--measure", action="store_true", help="保存せずに 2 epoch 回して時間だけ測る")
    args = ap.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if args.smoke:
        smoke(args.device)
        return
    cfg = CRNNGANConfig(g_loss=args.g_loss, fake_input=args.fake_input, freeze=not args.no_freeze,
                        d_hidden=args.d_hidden, d_layers=args.d_layers)
    if args.measure:
        measure(cfg, args.device)
        return
    print(f"[config] seed={args.seed} epochs={args.epochs} device={args.device} cfg={cfg}", flush=True)
    train(cfg, epochs=args.epochs, seed=args.seed, device=args.device, resume=args.resume)


if __name__ == "__main__":
    main()
