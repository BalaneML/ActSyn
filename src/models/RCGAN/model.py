"""
model.py
========
P01: RCGAN（Recurrent Conditional GAN, Esteban et al. 2017）を活動系列に広げた条件付き WGAN-GP の Stage 1

生成器も critic も再帰型（LSTM）。生成器は 96 スロットを 04:00 から順に 1 つずつ引き、引いた活動を次のスロットの入力に戻す。
critic は 1 日の one-hot の列を LSTM で読み、各スロットの出力をスロットで平均して 1 つの値にする。

決定事項（2026-12-05 ユーザー）と原著との違い:
    - 損失は WGAN-GP（GAN_Minimal と同じ: Adam 1e-4・β = (0, 0.9)・critic 5 回に生成器 1 回・GP 10）。
      ★原著は標準 GAN（交差エントロピー）。GAN_Minimal との違いを「再帰型にしたこと」だけにするため WGAN-GP にした
    - ★原著は実数値の系列で、生成器は z_t と条件だけを入力し、前の出力を戻さない。
      活動は離散なので、スロットごとに straight-through Gumbel-softmax（τ = 1）で 1 つ引き、
      引いた活動の one-hot を act_embed の行列に掛けて次のスロットの入力に戻す（自己回帰。LSTM と同じ形）
    - ★原著の判別器は各時刻に real / fake を出し、時刻ごとの交差エントロピーを平均する。
      ここでは各スロットの線形の出力をスロットで平均し、WGAN の critic の値として使う
    - critic に渡す生成物は、既定は硬い one-hot（実データと同じ表現）。fake_input で soft な表現にも切り替えられるが、
      実データ（硬い one-hot）と表現が違うので、critic が中身ではなく表現の違いで見分けられる（本番では使わない）
    - 条件は COND_SPEC（性 2・年齢 7・就業 2 の埋め込み → 連結 → 線形）。既定は各スロットの入力に足す（LSTM と同じ）。
      cond_mode="init" で LSTM の初期の隠れ状態 h_0 に入れる。cond_mode="none" が比較 B（条件なしの RGAN）
    - 時刻は学習型の埋め込み Embedding(96, ·)（共通の約束事）。生成器・critic とも自分の時刻埋め込みを持つ
    - 生成器の大きさは LSTM（H = 64・1 層、42,196）＋ z_proj（1,088）= 43,284。critic は数えない（GAN_Minimal と同じ扱い）
    - 1 epoch = 生成器の更新 14 回（GAN_Minimal と同じ定義）。1,000 epoch 固定。最終 epoch と val 最良の 2 つの ckpt を残す

P04（WGAN-GP-RNN、2026-12-06）で足した切り替え。既定値のままなら P01 と同じ動きで、保存名も変わらない:
    - loss: "wgan_gp"（既定）・"wgan"（重みの切り詰め ±WGAN_CLIP、RMSprop 5e-5、critic 5 回）・
      "bce"（標準 GAN、critic の出力を logit として BCE、生成器は非飽和の softplus(−D)、Adam 1e-4・β = (0.5, 0.999)、critic 1 回）
    - critic の出力は sigmoid を通さないスカラー（bce は損失の側で BCE-with-logits を使う）
    - critic に BatchNorm は入れない。critic_norm="layer" で LSTM の前後に LayerNorm を入れられる。critic_bidir で双方向 LSTM
    - n_critic・gp_weight・lr_g・lr_d は設定で上書きできる（None なら loss ごとの既定 LOSS_DEFAULTS）
    - 勾配ペナルティの値は、どの loss でも計算して記録する（wgan・bce では損失に入れず、記録だけ）
    - ★勾配ペナルティは、実データの one-hot と生成物を連続の表現の中で混ぜた点で計算する。
      混ぜた点は one-hot ではないので、離散のデータの上には乗らない（P04 が求める限界の明記）
    - Fine-tuning は共通の Stage 2 の L_agg + λ·L_pre（L_pre は生成器の GAN 損失）。critic は ATUS だけで学習を続け、
      JP の個票を判別器に使うことはしない

生成器の構造（スロット s の 1 歩）:

```mermaid
flowchart LR
    YP["y_prev (B, 12)<br/>前のスロットで引いた one-hot<br/>（s = 0 は BOS の埋め込み）"] --> EA["e_prev = y_prev @ act_embed.weight[:12]"]
    Z["z[:, s] (B, Z_STEP_DIM)<br/>z ~ N(0, I)"] --> ZP["z_proj"]
    COND["cond_idx (B, 3)"] --> EC["embed_cond<br/>cond_embeds → cond_proj"]
    SLOT["s"] --> TE["time_embed(s)"]
    EA --> X["x = e_prev + z_proj(z) + time_embed(s)<br/>（cond_mode=input なら + c_emb）"]
    ZP --> X
    TE --> X
    EC -- "cond_mode=input" --> X
    EC -- "cond_mode=init" --> H0["h_0 = c_emb"]
    X --> LSTM["lstm（1 層、H = HIDDEN）"]
    H0 --> LSTM
    LSTM --> OUT["out_proj → logits (B, 12)"]
    OUT --> ST["gumbel_parts → y_s（硬い one-hot、後ろ向きは soft）"]
    ST -- "次のスロットの y_prev" --> YP
```

critic の構造:

```mermaid
flowchart LR
    XIN["x (B, 96, 12)<br/>実データの one-hot / 生成物"] --> IP["in_proj"]
    TEc["time_embed.weight (96, CH)"] --> S["和 (B, 96, CH)"]
    IP --> S
    CC["cond_idx → cond_proj（cond_mode=none なら無し）"] --> S
    S --> L["lstm（1 層、CH = CRITIC_HIDDEN）"]
    L --> O["out_proj (B, 96, 1)"]
    O --> M["スロットで平均 → D(x, c) (B,)"]
```

学習の流れ（1 回の生成器の更新。GAN_Minimal と同じ）:

```mermaid
flowchart TD
    RS["real_batches()<br/>ATUS の学習分割のミニバッチ"] --> CR["critic_step × cfg.critic_steps（wgan_gp・wgan は 5、bce は 1）<br/>real = one_hot(sched)、fake = critic_input(rollout(gen, cond)).detach()<br/>wgan_gp: D(fake) − D(real) + cfg.gp_weight · gp<br/>wgan: D(fake) − D(real) の後に重みを ±WGAN_CLIP に切り詰め<br/>bce: BCE(D(real), 1) + BCE(D(fake), 0)"]
    CR --> GS["generator_loss<br/>cond = 直前の実データの条件<br/>wgan_gp・wgan: −D(fake)、bce: softplus(−D(fake))"]
    GS --> VAL["epoch の終わりに val_wasserstein（雑音を固定）<br/>最小なら val 最良として保存"]
```

使い方:
    .venv/bin/python src/models/RCGAN/model.py --smoke
    .venv/bin/python src/models/RCGAN/model.py --seed 42 --threads 4                      # C: RCGAN
    .venv/bin/python src/models/RCGAN/model.py --seed 42 --threads 4 --cond-mode none     # B: RGAN（条件なし）
    .venv/bin/python src/models/RCGAN/model.py --seed 42 --threads 8 --loss bce --resume   # P04: BCE-GAN-RNN
    .venv/bin/python src/models/RCGAN/model.py --seed 42 --threads 8 --loss wgan --resume  # P04: WGAN-RNN

出力:
    outputs/checkpoints/{頭}{構成}_final{接尾辞}.pt     最終 epoch（生成器・critic・critic の optimizer・設定・学習曲線）
    outputs/checkpoints/{頭}{構成}_valbest{接尾辞}.pt   val 最良
        {頭} は rcgan（cond_mode=none なら rgan）、{構成} は RCGANConfig.tag()（既定 _zs16_h64_ch128）、
        {接尾辞} は種 42 なら空、それ以外は _s{seed}
    outputs/checkpoints/{頭}{構成}{_ep}{接尾辞}_run/latest.pt   10 epoch ごとの途中保存（--resume で続きから）
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import importlib.util
import math
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal, NamedTuple, get_args

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[3]   # src/models/RCGAN -> repo root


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


# WGAN-GP の設定・optimizer・実データの並び・勾配ペナルティは GAN_Minimal のものを使う（G と D の形に依らない部分）
gg: Any = _load("gan_minimal_model", REPO_ROOT / "src" / "models" / "GAN_Minimal" / "model.py")
lm: Any = gg.lm
gm: Any = gg.gm
sm: Any = gg.sm

IntArr = npt.NDArray[np.int64]
LSTMState = tuple[torch.Tensor, torch.Tensor]   # (h, c)。どちらも (1, B, H)

# ============================================================
# 1. 設定
# ============================================================
CKPT_DIR = REPO_ROOT / "outputs" / "checkpoints"

NUM_SLOTS: int = sm.NUM_SLOTS        # 96
NUM_ACT: int = sm.NUM_ACT            # 12
D_GROUPS: int = sm.D_GROUPS          # 28
BOS: int = lm.BOS                    # 12

CondMode = Literal["input", "init", "none"]
FakeInput = Literal["st", "soft_gumbel", "softmax"]
COND_MODES: tuple[str, ...] = get_args(CondMode)
FAKE_INPUTS: tuple[str, ...] = get_args(FakeInput)
ZMode = Literal["step", "first"]
Z_MODES: tuple[str, ...] = get_args(ZMode)
# P04（2026-12-06）: 敵対的損失の種類。wgan_gp が P01 の既定、wgan は重みの切り詰め（Arjovsky et al. 2017）、bce は標準の GAN
GanLoss = Literal["wgan_gp", "wgan", "bce"]
GAN_LOSSES: tuple[str, ...] = get_args(GanLoss)
CriticNorm = Literal["none", "layer"]
CRITIC_NORMS: tuple[str, ...] = get_args(CriticNorm)


@dataclasses.dataclass(frozen=True)
class LossDefaults:
    """損失ごとの既定の optimizer と critic の更新回数

    Attributes:
        optimizer: adam / rmsprop
        lr: 学習率（生成器・critic とも）
        betas: Adam の β（rmsprop では使わない）
        n_critic: 生成器 1 回あたりの critic の更新回数
    """
    optimizer: str
    lr: float
    betas: tuple[float, float]
    n_critic: int


LOSS_DEFAULTS: dict[str, LossDefaults] = {
    "wgan_gp": LossDefaults("adam", 1e-4, (0.0, 0.9), 5),       # Gulrajani et al. 2017（GAN_Minimal と同じ）
    "wgan": LossDefaults("rmsprop", 5e-5, (0.0, 0.0), 5),       # Arjovsky et al. 2017 の既定（RMSprop・5e-5・n_critic 5）
    "bce": LossDefaults("adam", 1e-4, (0.5, 0.999), 1),        # 標準の GAN（DCGAN の β）。学習率は P01 と同じ 1e-4
}
WGAN_CLIP = 0.01                     # wgan の critic の重みの切り詰めの幅（Arjovsky et al. 2017）

# 生成器（LSTM_Aggregate と同じ幅・層数）
HIDDEN: int = lm.HIDDEN              # 64
Z_STEP_DIM = 16                      # スロットごとの雑音 z_s の次元（GAN_Minimal の Z_DIM と同じ値）
# critic
CRITIC_HIDDEN = 128

# WGAN-GP の標準（GAN_Minimal と同じ値）
LR: float = gg.LR                    # 1e-4
BETAS: tuple[float, float] = gg.BETAS  # (0, 0.9)
N_CRITIC: int = gg.N_CRITIC          # 5
GP_WEIGHT: float = gg.GP_WEIGHT      # 10
GP_WEIGHT_DEFAULT: float = GP_WEIGHT
TAU = 1.0                            # straight-through Gumbel の温度
EPOCHS: int = gg.EPOCHS              # 1000
SAVE_EVERY = 10                      # 途中保存の間隔（epoch）
G_STEPS_PER_EPOCH: int = gg.G_STEPS_PER_EPOCH  # 14
SEED: int = gg.SEED                  # 42
VAL_NOISE_SEED: int = gg.VAL_NOISE_SEED        # 0
GEN_BATCH: int = gg.GEN_BATCH        # 1024
DEVICE = "cpu"                       # ★critic の LSTM の 2 階微分（勾配ペナルティ）は cuDNN では計算できない


@dataclasses.dataclass(frozen=True)
class RCGANConfig:
    """RCGAN の構成。保存名の印と ckpt の読み戻しに使う

    Attributes:
        cond_mode: 条件の入れ方。input = 各スロットの入力に足す（既定）、init = h_0 に入れる、none = 条件なし（比較 B）
        fake_input: critic に渡す生成物の表現。st = 硬い one-hot（既定）、soft_gumbel = softmax((logits + g) / τ)、
            softmax = softmax(logits)
        z_step_dim: スロットごとの雑音の次元
        hidden: 生成器の LSTM の幅
        critic_hidden: critic の LSTM の幅
        z_mode: 雑音の入れ方。step = 全スロットに z_t（既定）、first = スロット 0 にだけ z_0（以降は 0。切り分けの実験用）
        loss: 敵対的損失。wgan_gp（既定）・wgan（重みの切り詰め）・bce（標準の GAN）。P04 の比較用
        critic_bidir: critic の LSTM を双方向にするか
        critic_norm: critic の LSTM の入力と出力に掛ける正規化。none（既定）か layer（LayerNorm）。BatchNorm は使わない
        n_critic: 生成器 1 回あたりの critic の更新回数。None なら損失の既定（LOSS_DEFAULTS）
        gp_weight: 勾配ペナルティの重み（wgan_gp だけで使う）
        lr_g: 生成器の学習率。None なら損失の既定
        lr_d: critic の学習率。None なら損失の既定
    """
    cond_mode: CondMode = "input"
    fake_input: FakeInput = "st"
    z_step_dim: int = Z_STEP_DIM
    hidden: int = HIDDEN
    critic_hidden: int = CRITIC_HIDDEN
    z_mode: ZMode = "step"
    loss: GanLoss = "wgan_gp"
    critic_bidir: bool = False
    critic_norm: CriticNorm = "none"
    n_critic: int | None = None
    gp_weight: float = GP_WEIGHT_DEFAULT
    lr_g: float | None = None
    lr_d: float | None = None

    def __post_init__(self) -> None:
        """値の範囲を確かめる

        Raises:
            ValueError: cond_mode か fake_input が未知のとき
        """
        if self.cond_mode not in COND_MODES:
            raise ValueError(f"cond_mode は {COND_MODES} のどれか: {self.cond_mode}")
        if self.fake_input not in FAKE_INPUTS:
            raise ValueError(f"fake_input は {FAKE_INPUTS} のどれか: {self.fake_input}")
        if self.z_mode not in Z_MODES:
            raise ValueError(f"z_mode は {Z_MODES} のどれか: {self.z_mode}")
        if self.loss not in GAN_LOSSES:
            raise ValueError(f"loss は {GAN_LOSSES} のどれか: {self.loss}")
        if self.critic_norm not in CRITIC_NORMS:
            raise ValueError(f"critic_norm は {CRITIC_NORMS} のどれか: {self.critic_norm}")

    @property
    def defaults(self) -> LossDefaults:
        """損失の既定"""
        return LOSS_DEFAULTS[self.loss]

    @property
    def critic_steps(self) -> int:
        """生成器 1 回あたりの critic の更新回数"""
        return self.n_critic if self.n_critic is not None else self.defaults.n_critic

    @property
    def lr_gen(self) -> float:
        """生成器の学習率"""
        return self.lr_g if self.lr_g is not None else self.defaults.lr

    @property
    def lr_critic(self) -> float:
        """critic の学習率"""
        return self.lr_d if self.lr_d is not None else self.defaults.lr

    @property
    def conditional(self) -> bool:
        """条件を使うか（cond_mode が none 以外）"""
        return self.cond_mode != "none"

    def head(self) -> str:
        """保存名の頭。条件ありは rcgan、条件なしは rgan"""
        return "rcgan" if self.conditional else "rgan"

    def tag(self) -> str:
        """保存名の構成の印（例: _zs16_h64_ch128、h_0 に条件を入れるなら _zs16_h64_ch128_condinit）"""
        tag = f"_zs{self.z_step_dim}_h{self.hidden}_ch{self.critic_hidden}"
        if self.cond_mode == "init":
            tag += "_condinit"
        if self.fake_input != "st":
            tag += f"_fake_{self.fake_input}"
        if self.z_mode != "step":
            tag += f"_z{self.z_mode}"
        if self.loss != "wgan_gp":
            tag += f"_{self.loss}"
        if self.critic_bidir:
            tag += "_bidir"
        if self.critic_norm != "none":
            tag += f"_{self.critic_norm}norm"
        if self.n_critic is not None:
            tag += f"_nc{self.n_critic}"
        if self.gp_weight != GP_WEIGHT_DEFAULT:
            tag += f"_gp{self.gp_weight:g}"
        if self.lr_g is not None:
            tag += f"_lrg{self.lr_g:g}"
        if self.lr_d is not None:
            tag += f"_lrd{self.lr_d:g}"
        return tag


# ============================================================
# 2. モデル
# ============================================================
def make_cond_encoder(out_dim: int) -> tuple[nn.ModuleList, nn.Linear]:
    """COND_SPEC の属性ごとの埋め込みと、連結を out_dim へ写す線形層（LSTM・GAN_Minimal と同じ形）"""
    embeds = nn.ModuleList([nn.Embedding(card, dim) for _, card, dim, _ in sm.COND_SPEC])
    return embeds, nn.Linear(sum(sm.EMB_DIMS), out_dim)


class Rollout(NamedTuple):
    """生成器が 96 スロットを順に引いた結果

    Attributes:
        y: 勾配の通る硬い one-hot, (B, 96, 12)。前向きは引いた活動、後ろ向きは soft の微分
        soft: softmax((logits + g) / τ), (B, 96, 12)
        logits: 各スロットの logits, (B, 96, 12)
        acts: 引いた活動, dtype=int64, (B, 96)
    """
    y: torch.Tensor
    soft: torch.Tensor
    logits: torch.Tensor
    acts: torch.Tensor


def gumbel_parts(logits: torch.Tensor, generator: torch.Generator,
                 tau: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """straight-through Gumbel-softmax の部品。s2c.straight_through_gumbel と同じ乱数・同じ計算で、soft も返す

    Args:
        logits: (B, K)
        generator: CPU の torch.Generator
        tau: 温度

    Returns:
        (y: 勾配の通る one-hot (B, K), soft: softmax((logits + g) / τ) (B, K), a: 引いたカテゴリ (B,))
    """
    u = torch.rand(logits.shape, generator=generator, dtype=torch.float64).clamp_(1e-12, 1.0 - 1e-12)
    z = logits + (-torch.log(-torch.log(u))).to(logits)
    a = z.argmax(dim=-1)
    soft = F.softmax(z / tau, dim=-1)
    hard = F.one_hot(a, logits.shape[-1]).to(soft)
    return hard + (soft - soft.detach()), soft, a


class RCGANGenerator(nn.Module):
    """生成器 G(z_{1:96}, c)。LSTM_Aggregate の LSTMScheduler にスロットごとの雑音の入力 z_proj を足した形

    Attributes:
        cfg: 構成
        act_embed: 直前の活動の埋め込み Embedding(13, H)（12 活動 + BOS）
        cond_embeds / cond_proj: 属性の埋め込み（cond_mode=none では持たない）
        z_proj: 雑音の線形写像 Linear(Z_STEP_DIM, H)
        time_embed: 学習型の時刻埋め込み Embedding(96, H)
        lstm: LSTM(H, H, 1 層)
        out_proj: Linear(H, 12)
    """

    cond_embeds: nn.ModuleList
    cond_proj: nn.Linear

    def __init__(self, cfg: RCGANConfig = RCGANConfig()) -> None:
        """部品を作る（初期値は PyTorch の既定）

        Args:
            cfg: 構成, default=RCGANConfig()
        """
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        self.act_embed = nn.Embedding(NUM_ACT + 1, h)
        if cfg.conditional:
            self.cond_embeds, self.cond_proj = make_cond_encoder(h)
        self.z_proj = nn.Linear(cfg.z_step_dim, h)
        self.time_embed = nn.Embedding(NUM_SLOTS, h)
        self.lstm = nn.LSTM(h, h, num_layers=1, batch_first=True)
        self.out_proj = nn.Linear(h, NUM_ACT)

    def embed_cond(self, cond_idx: torch.Tensor) -> torch.Tensor | None:
        """属性を埋め込む, (B, 3) -> (B, H)。cond_mode=none なら None"""
        if not self.cfg.conditional:
            return None
        return self.cond_proj(torch.cat([emb(cond_idx[:, i]) for i, emb in enumerate(self.cond_embeds)], dim=1))

    def rollout(self, cond_idx: torch.Tensor, generator: torch.Generator, tau: float = TAU) -> Rollout:
        """z ~ N(0, I) を引き、s = 0..95 の順に 1 スロットずつ引いて 1 日を作る

        Note:
            1. 乱数はすべて CPU の generator から引く: 先に z (B, 96, Z_STEP_DIM)、次にスロットごとの Gumbel 雑音
            2. スロット s の入力は y_{s−1} @ act_embed.weight[:12]（s = 0 は BOS の埋め込み）。
               y は厳密な one-hot なので前向きの値は act_embed(a_{s−1}) と同じで、後ろ向きは引いた標本を通って戻る

        Args:
            cond_idx: 条件インデックス, dtype=int64, (B, 3)。生成器と同じデバイス
            generator: CPU の torch.Generator
            tau: Gumbel-softmax の温度, default=TAU=1.0

        Returns:
            Rollout（y・soft・logits は (B, 96, 12)、acts は (B, 96)）
        """
        dev = cond_idx.device
        batch = cond_idx.size(0)
        z = torch.randn((batch, NUM_SLOTS, self.cfg.z_step_dim), generator=generator).to(dev)
        if self.cfg.z_mode == "first":
            z[:, 1:] = 0.0  # 乱数の消費は step と同じにして、後の Gumbel の乱数をそろえる
        z_in = self.z_proj(z) + self.time_embed.weight[None, :, :]                  # (B, 96, H)
        c_emb = self.embed_cond(cond_idx)
        state: LSTMState | None = None
        if c_emb is not None and self.cfg.cond_mode == "input":
            z_in = z_in + c_emb[:, None, :]
        elif c_emb is not None and self.cfg.cond_mode == "init":
            state = (c_emb[None].contiguous(), torch.zeros_like(c_emb)[None])
        act_table = self.act_embed.weight[:NUM_ACT]                                 # (12, H)
        e_prev = self.act_embed.weight[BOS].expand(batch, -1)                       # (B, H)
        ys, softs, logits_all, acts = [], [], [], []
        for s in range(NUM_SLOTS):
            h, state = self.lstm((e_prev + z_in[:, s])[:, None, :], state)          # h: (B, 1, H)
            logits = self.out_proj(h[:, 0])                                         # (B, 12)
            y, soft, a = gumbel_parts(logits, generator, tau)
            ys.append(y)
            softs.append(soft)
            logits_all.append(logits)
            acts.append(a)
            e_prev = y @ act_table
        return Rollout(torch.stack(ys, 1), torch.stack(softs, 1), torch.stack(logits_all, 1), torch.stack(acts, 1))


class RCGANCritic(nn.Module):
    """critic D(x, c)。各スロットの [in_proj(x_s) + time_embed(s) + 条件] を LSTM で読み、出力をスロットで平均する

    Attributes:
        cfg: 構成
        in_proj: Linear(12, CH)。実データにも生成物にも同じものを掛ける
        time_embed: Embedding(96, CH)
        cond_embeds / cond_proj: 属性の埋め込み（cond_mode=none では持たない）
        lstm: LSTM(CH, CH, 1 層)
        out_proj: Linear(CH, 1)
    """

    cond_embeds: nn.ModuleList
    cond_proj: nn.Linear

    def __init__(self, cfg: RCGANConfig = RCGANConfig()) -> None:
        """部品を作る

        Args:
            cfg: 構成, default=RCGANConfig()
        """
        super().__init__()
        self.cfg = cfg
        ch = cfg.critic_hidden
        self.in_proj = nn.Linear(NUM_ACT, ch)
        self.time_embed = nn.Embedding(NUM_SLOTS, ch)
        if cfg.conditional:
            self.cond_embeds, self.cond_proj = make_cond_encoder(ch)
        self.lstm = nn.LSTM(ch, ch, num_layers=1, batch_first=True, bidirectional=cfg.critic_bidir)
        out_dim = 2 * ch if cfg.critic_bidir else ch
        self.norm_in: nn.Module = nn.LayerNorm(ch) if cfg.critic_norm == "layer" else nn.Identity()
        self.norm_out: nn.Module = nn.LayerNorm(out_dim) if cfg.critic_norm == "layer" else nn.Identity()
        self.out_proj = nn.Linear(out_dim, 1)

    def forward(self, x: torch.Tensor, cond_idx: torch.Tensor) -> torch.Tensor:
        """critic の値

        Args:
            x: 1 日の表現, (B, 96, 12)（勾配ペナルティでは実データと生成物の混合）
            cond_idx: 条件インデックス, dtype=int64, (B, 3)。cond_mode=none では使わない

        Returns:
            critic の値, (B,)
        """
        inp = self.in_proj(x) + self.time_embed.weight[None, :, :]                  # (B, 96, CH)
        if self.cfg.conditional:
            c = self.cond_proj(torch.cat([emb(cond_idx[:, i]) for i, emb in enumerate(self.cond_embeds)], dim=1))
            inp = inp + c[:, None, :]
        h, _ = self.lstm(self.norm_in(inp))                                         # (B, 96, CH) か (B, 96, 2CH)
        return self.out_proj(self.norm_out(h)).squeeze(2).mean(dim=1)


# ============================================================
# 3. 生成と損失
# ============================================================
def _resolve(generator: torch.Generator | None) -> torch.Generator:
    """None なら大域の CPU の乱数から種を 1 つ引いて generator を作る（GAN_Minimal の generate_hard と同じ扱い）"""
    if generator is not None:
        return generator
    return torch.Generator().manual_seed(int(torch.randint(0, 2 ** 62, (1,)).item()))


def critic_input(roll: Rollout, fake_input: FakeInput) -> torch.Tensor:
    """critic に渡す生成物の表現, (B, 96, 12)

    Args:
        roll: 生成器の rollout
        fake_input: st = 硬い one-hot（勾配は soft の微分）、soft_gumbel = soft、softmax = softmax(logits)

    Returns:
        critic の入力
    """
    if fake_input == "st":
        return roll.y
    if fake_input == "soft_gumbel":
        return roll.soft
    return F.softmax(roll.logits, dim=-1)


def generate(gen: RCGANGenerator, cond_idx: torch.Tensor, generator: torch.Generator | None,
             tau: float = TAU) -> Rollout:
    """1 日を作る（勾配あり）。generator が None なら大域の乱数から種を引く"""
    return gen.rollout(cond_idx, _resolve(generator), tau)


def critic_step(gen: RCGANGenerator, critic: RCGANCritic, opt_d: torch.optim.Optimizer, cond_idx: torch.Tensor,
                sched: torch.Tensor) -> dict[str, float]:
    """critic を 1 回更新する。式は critic.cfg.loss で決まる

    Note:
        wgan_gp: loss_d = mean D(fake) − mean D(real) + gp_weight · GP（GAN_Minimal と同じ式）
        wgan:    loss_d = mean D(fake) − mean D(real)。更新の後に critic の重みを [−WGAN_CLIP, WGAN_CLIP] に切り詰める
        bce:     D の値を logit とみなし、loss_d = BCE(D(real), 1) + BCE(D(fake), 0)
        GP は wgan・bce でも計算して記録する（損失には入れない。critic の滑らかさを 3 つで比べるため）。
        補間 ε·real + (1 − ε)·fake は one-hot の間の連続な点で、離散の実データが取りうる点とは限らない

    Args:
        gen: 生成器（更新しない）
        critic: critic
        opt_d: critic の optimizer
        cond_idx: 実データの条件, dtype=int64, (B, 3)
        sched: 実データの活動, dtype=int64, (B, 96)

    Returns:
        記録 {"loss_d", "w_est", "gp"}。w_est = mean D(real) − mean D(fake)（Wasserstein 推定）
    """
    for p in critic.parameters():
        p.requires_grad_(True)
    real = F.one_hot(sched, NUM_ACT).float()
    with torch.no_grad():
        fake = critic_input(generate(gen, cond_idx, None), critic.cfg.fake_input)
    cfg = critic.cfg
    out_real, out_fake = critic(real, cond_idx), critic(fake, cond_idx)
    d_real, d_fake = out_real.mean(), out_fake.mean()
    if cfg.loss == "wgan_gp":
        gp = gg.gradient_penalty(critic, real, fake, cond_idx)
        loss_d = d_fake - d_real + cfg.gp_weight * gp
    else:
        gp = gg.gradient_penalty(critic, real, fake, cond_idx).detach()
        if cfg.loss == "wgan":
            loss_d = d_fake - d_real
        else:
            loss_d = (F.binary_cross_entropy_with_logits(out_real, torch.ones_like(out_real))
                      + F.binary_cross_entropy_with_logits(out_fake, torch.zeros_like(out_fake)))
    opt_d.zero_grad(set_to_none=True)
    loss_d.backward()
    opt_d.step()
    if cfg.loss == "wgan":
        with torch.no_grad():
            for p in critic.parameters():
                p.clamp_(-WGAN_CLIP, WGAN_CLIP)
    return {"loss_d": loss_d.item(), "w_est": (d_real - d_fake).item(), "gp": gp.item()}


def generator_loss(gen: RCGANGenerator, critic: RCGANCritic, cond_idx: torch.Tensor) -> torch.Tensor:
    """生成器の損失。wgan_gp・wgan は −mean D(G(z, c))、bce は −mean log σ(D(G(z, c)))。critic には勾配を溜めない

    Args:
        gen: 生成器
        critic: critic（更新しない）
        cond_idx: 条件インデックス, dtype=int64, (B, 3)

    Returns:
        損失（スカラー）。生成器のパラメータに勾配が届く
    """
    for p in critic.parameters():
        p.requires_grad_(False)
    fake = critic_input(generate(gen, cond_idx, None), critic.cfg.fake_input)
    out = critic(fake, cond_idx)
    if critic.cfg.loss == "bce":
        return F.softplus(-out).mean()
    return -out.mean()


def val_wasserstein(gen: RCGANGenerator, critic: RCGANCritic, loader: DataLoader) -> float:
    """val 分割の Wasserstein 推定 mean D(real) − mean D(fake)（人数の加重平均）。雑音を VAL_NOISE_SEED で固定

    Args:
        gen: 生成器
        critic: critic
        loader: val 分割の DataLoader（shuffle なし）

    Returns:
        Wasserstein 推定（小さいほど生成物が実データに近いと critic が判断している）
    """
    gen.eval()
    critic.eval()
    dev = next(gen.parameters()).device
    noise = torch.Generator().manual_seed(VAL_NOISE_SEED)
    total, count = 0.0, 0.0
    with torch.no_grad():
        for cond_idx, sched, _ in loader:
            cond_idx, sched = cond_idx.to(dev), sched.to(dev)
            real = F.one_hot(sched, NUM_ACT).float()
            fake = critic_input(gen.rollout(cond_idx, noise), critic.cfg.fake_input)
            w = (critic(real, cond_idx).mean() - critic(fake, cond_idx).mean()).item()
            total += w * sched.size(0)
            count += sched.size(0)
    return total / count


# ============================================================
# 4. 学習と読み込み
# ============================================================
def make_optimizer(params: Iterator[nn.Parameter], cfg: RCGANConfig | None = None,
                   role: Literal["gen", "critic"] = "critic") -> torch.optim.Optimizer:
    """optimizer。cfg が None か既定の構成なら WGAN-GP の標準の Adam（GAN_Minimal と同じ）

    Args:
        params: 更新するパラメータ
        cfg: 構成。損失の既定（LOSS_DEFAULTS）と lr_g・lr_d を使う
        role: gen なら lr_gen、critic なら lr_critic

    Returns:
        Adam か RMSprop
    """
    if cfg is None:
        return gg.make_optimizer(params)
    lr = cfg.lr_gen if role == "gen" else cfg.lr_critic
    if cfg.defaults.optimizer == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr)
    return torch.optim.Adam(params, lr=lr, betas=cfg.defaults.betas)


@torch.no_grad()
def switch_probe(gen: RCGANGenerator, per_group: int = 8) -> float:
    """学習の途中で見る 1 日の切替回数の平均（28 群 × per_group 人、乱数の種は VAL_NOISE_SEED で固定、重みなし）

    Args:
        gen: 生成器
        per_group: 群ごとの人数, default=8

    Returns:
        1 人あたりの切替回数の平均（ATUS は約 12.8）
    """
    was_training = gen.training
    gen.eval()
    dev = next(gen.parameters()).device
    cond = torch.as_tensor(sm.cond_grid(), dtype=torch.long).repeat(per_group, 1).to(dev)
    acts = gen.rollout(cond, torch.Generator().manual_seed(VAL_NOISE_SEED)).acts
    gen.train(was_training)
    return float((acts[:, 1:] != acts[:, :-1]).sum(dim=1).float().mean())


def train(cfg: RCGANConfig = RCGANConfig(), epochs: int = EPOCHS, seed: int = SEED, device: str = DEVICE,
          save: bool = True, resume: bool = False) -> tuple[RCGANGenerator, RCGANCritic, dict[str, list[float]]]:
    """敵対的学習を固定の epoch 数だけ行い、最終 epoch と val 最良の 2 つの ckpt を保存する

    Args:
        cfg: 構成, default=RCGANConfig()
        epochs: epoch 数（固定。早期終了なし）, default=EPOCHS=1000
        seed: 学習の乱数の種, default=SEED=42
        device: 学習するデバイス, default=DEVICE="cpu"
        save: False なら何も保存しない
        resume: True なら run_dir の latest.pt から続ける（SAVE_EVERY epoch ごとに保存。SQUID の時間切れに備える）

    Returns:
        (最終 epoch の生成器, 最終 epoch の critic, 学習曲線 {"epoch", "loss_d", "w_est", "gp", "loss_g", "val_w", "sec"})

    Note:
        再開はビット単位では一致しない（実データのミニバッチの並びを epoch の途中から再現しないため）

    Raises:
        ValueError: epochs < 1 のとき
    """
    if epochs < 1:
        raise ValueError(f"epochs は 1 以上: {epochs}")
    torch.manual_seed(seed)
    train_part, val_part = gm.load_split()
    gen, critic = RCGANGenerator(cfg).to(device), RCGANCritic(cfg).to(device)
    opt_g, opt_d = make_optimizer(gen.parameters(), cfg, "gen"), make_optimizer(critic.parameters(), cfg, "critic")
    reals = gg.real_batches(gm.make_loader(train_part, shuffle=True))
    val_loader = gm.make_loader(val_part, shuffle=False)
    print(f"device={device}  cfg={cfg}  train={len(train_part.sched)}  val={len(val_part.sched)}  "
          f"生成器 {count_params(gen):,}  critic {count_params(critic):,}", flush=True)

    history: dict[str, list[float]] = {k: [] for k in ("epoch", "loss_d", "w_est", "gp", "loss_g", "val_w", "sec")}
    best_val, best_epoch = math.inf, 0
    best: dict[str, Any] | None = None
    start = 1
    latest = run_dir(cfg, seed, epochs) / "latest.pt"
    if resume and latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        gen.load_state_dict(ck["gen"])
        critic.load_state_dict(ck["critic"])
        opt_g.load_state_dict(ck["opt_g"])
        opt_d.load_state_dict(ck["opt_d"])
        torch.set_rng_state(ck["torch_rng"])
        history, best, best_val, best_epoch = ck["history"], ck["best"], ck["best_val"], ck["best_epoch"]
        start = ck["epoch"] + 1
        print(f"[resume] {latest} の epoch {start - 1} から続ける", flush=True)
    for ep in range(start, epochs + 1):
        t0 = time.perf_counter()
        gen.train()
        critic.train()
        logs: list[dict[str, float]] = []
        for _ in range(G_STEPS_PER_EPOCH):
            cond_idx = torch.empty(0)
            log: dict[str, float] = {}
            for _ in range(cfg.critic_steps):
                cond_idx, sched, _ = next(reals)
                cond_idx, sched = cond_idx.to(device), sched.to(device)
                log = critic_step(gen, critic, opt_d, cond_idx, sched)
            loss_g = generator_loss(gen, critic, cond_idx)
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()
            logs.append({**log, "loss_g": loss_g.item()})
        val_w = val_wasserstein(gen, critic, val_loader)
        sec = time.perf_counter() - t0
        mean = {k: float(np.mean([r[k] for r in logs])) for k in ("loss_d", "w_est", "gp", "loss_g")}
        for key, val in (("epoch", ep), *mean.items(), ("val_w", val_w), ("sec", sec)):
            history[key].append(float(val))
        if ep == 1 or ep % 10 == 0:
            sw = switch_probe(gen)
            print(f"epoch {ep:4d} | loss_d {mean['loss_d']:+.4f} | W {mean['w_est']:.4f} | gp {mean['gp']:.4f} | "
                  f"loss_g {mean['loss_g']:+.4f} | val W {val_w:.4f} | switch {sw:.2f} | {sec:.2f}s", flush=True)
        if val_w < best_val:
            best_val, best_epoch = val_w, ep
            best = snapshot(gen, critic, opt_d)
        if save and (ep % SAVE_EVERY == 0 or ep == epochs):
            latest.parent.mkdir(parents=True, exist_ok=True)
            tmp = latest.with_suffix(".tmp")
            torch.save({"gen": gen.state_dict(), "critic": critic.state_dict(), "opt_g": opt_g.state_dict(),
                        "opt_d": opt_d.state_dict(), "torch_rng": torch.get_rng_state(), "history": history,
                        "best": best, "best_val": best_val, "best_epoch": best_epoch, "epoch": ep}, tmp)
            tmp.replace(latest)
    print(f"val 最良: epoch {best_epoch}（val W {best_val:.4f}）", flush=True)
    if save:
        assert best is not None
        extra = {"epochs": epochs, "history": history, "best_epoch": best_epoch, "best_val": best_val}
        final_path, best_path = ckpt_path(cfg, seed, "final", epochs), ckpt_path(cfg, seed, "valbest", epochs)
        save_ckpt(snapshot(gen, critic, opt_d), final_path, cfg, seed, {**extra, "epoch": epochs})
        save_ckpt(best, best_path, cfg, seed, {**extra, "epoch": best_epoch})
        print(f"saved {final_path} と {best_path}")
    gen.eval()
    critic.eval()
    return gen, critic, history


def count_params(module: nn.Module) -> int:
    """パラメータの個数"""
    return sum(p.numel() for p in module.parameters())


def snapshot(gen: RCGANGenerator, critic: RCGANCritic, opt_d: torch.optim.Optimizer) -> dict[str, Any]:
    """生成器・critic・critic の optimizer の状態の複製（Stage 2 で critic の学習を続けるため optimizer も残す）"""
    return {"generator": copy.deepcopy(gen.state_dict()), "critic": copy.deepcopy(critic.state_dict()),
            "critic_optimizer": copy.deepcopy(opt_d.state_dict())}


def save_ckpt(state: dict[str, Any], path: Path, cfg: RCGANConfig, seed: int,
              extra: dict[str, Any] | None = None) -> None:
    """snapshot の状態と出所の記録（config。構成 rcgan_cfg を含む）を保存する"""
    path.parent.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {"rcgan_cfg": dataclasses.asdict(cfg), "n_critic": cfg.critic_steps, "gp_weight": cfg.gp_weight,
                              "lr": LR, "betas": BETAS, "tau": TAU, "seed": seed}
    if extra is not None:
        config.update(extra)
    torch.save({**state, "config": config}, path)


def load_ckpt(path: Path, device: str = DEVICE) -> tuple[RCGANGenerator, RCGANCritic, dict[str, Any]]:
    """save_ckpt の逆。(生成器, critic, critic の optimizer の state_dict) を返す（どちらも eval モード）"""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = RCGANConfig(**ckpt["config"]["rcgan_cfg"])
    gen, critic = RCGANGenerator(cfg).to(device), RCGANCritic(cfg).to(device)
    gen.load_state_dict(ckpt["generator"])
    critic.load_state_dict(ckpt["critic"])
    return gen.eval(), critic.eval(), ckpt["critic_optimizer"]


def run_dir(cfg: RCGANConfig, seed: int, epochs: int = EPOCHS) -> Path:
    """途中保存（latest.pt）の置き場所"""
    ep_tag = "" if epochs == EPOCHS else f"_ep{epochs}"
    return CKPT_DIR / f"{cfg.head()}{cfg.tag()}{ep_tag}{lm.run_suffix(seed)}_run"


def ckpt_path(cfg: RCGANConfig, seed: int, variant: str, epochs: int = EPOCHS) -> Path:
    """ckpt のパス（例: 既定の構成・種 42 の最終 epoch は rcgan_zs16_h64_ch128_final.pt）

    Args:
        cfg: 構成
        seed: 種（42 以外は _s{seed} を付ける）
        variant: final / valbest
        epochs: 学習の epoch 数。EPOCHS=1000 以外なら _ep{epochs} を付ける（短い切り分けの実験で本番を上書きしない）

    Raises:
        ValueError: variant が gg.VARIANTS（final / valbest）に無いとき
    """
    if variant not in gg.VARIANTS:
        raise ValueError(f"variant は {gg.VARIANTS} のどれか: {variant}")
    ep_tag = "" if epochs == EPOCHS else f"_ep{epochs}"
    return CKPT_DIR / f"{cfg.head()}{cfg.tag()}{ep_tag}_{variant}{lm.run_suffix(seed)}.pt"


# ============================================================
# 5. 評価のプール
# ============================================================
@torch.no_grad()
def group_pool(gen: RCGANGenerator, n_per_group: int, seed: int) -> IntArr:
    """群別サンプルプール (28, n_per_group, 96)。行 d は sm.cond_grid()[d] の条件（温度 1 の祖先サンプリング）

    Note:
        cond_mode=none（比較 B）では条件を使わないので、28 行はすべて同じ分布からの標本になる
    """
    gen.eval()
    dev = next(gen.parameters()).device
    flat = torch.as_tensor(sm.cond_grid(), dtype=torch.long).repeat_interleave(n_per_group, dim=0)
    g = torch.Generator().manual_seed(seed)
    outs = [gen.rollout(flat[i:i + GEN_BATCH].to(dev), g).acts.cpu() for i in range(0, flat.size(0), GEN_BATCH)]
    return torch.cat(outs).numpy().astype(np.int64).reshape(D_GROUPS, n_per_group, NUM_SLOTS)


# ============================================================
# 6. CLI
# ============================================================
def smoke(cfg: RCGANConfig, device: str = DEVICE) -> None:
    """2 epoch 学習し、生成の形を確かめる（何も保存しない）"""
    gen, _, history = train(cfg, epochs=2, device=device, save=False)
    assert len(history["val_w"]) == 2 and all(math.isfinite(v) for v in history["val_w"])
    pool = group_pool(gen, 2, seed=0)
    assert pool.shape == (D_GROUPS, 2, NUM_SLOTS) and 0 <= pool.min() and pool.max() < NUM_ACT
    print(f"smoke: OK（生成器 {count_params(gen):,}、1 epoch 平均 {np.mean(history['sec']):.1f} 秒）")


def main() -> None:
    """CLI"""
    ap = argparse.ArgumentParser(description="P01: RCGAN（再帰型の条件付き WGAN-GP）の Stage 1")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--cond-mode", choices=COND_MODES, default="input")
    ap.add_argument("--fake-input", choices=FAKE_INPUTS, default="st")
    ap.add_argument("--critic-hidden", type=int, default=CRITIC_HIDDEN)
    ap.add_argument("--z-mode", choices=Z_MODES, default="step")
    ap.add_argument("--loss", choices=GAN_LOSSES, default="wgan_gp", help="P04: 敵対的損失の種類")
    ap.add_argument("--critic-bidir", action="store_true", help="critic の LSTM を双方向にする")
    ap.add_argument("--critic-norm", choices=CRITIC_NORMS, default="none", help="critic の LayerNorm")
    ap.add_argument("--n-critic", type=int, default=None, help="critic の更新回数。省略すると損失の既定")
    ap.add_argument("--gp-weight", type=float, default=GP_WEIGHT_DEFAULT)
    ap.add_argument("--lr-g", type=float, default=None, help="生成器の学習率。省略すると損失の既定")
    ap.add_argument("--lr-d", type=float, default=None, help="critic の学習率。省略すると損失の既定")
    ap.add_argument("--resume", action="store_true", help="途中保存（latest.pt）から続ける")
    ap.add_argument("--device", choices=("cpu", "mps", "cuda"), default=DEVICE)
    ap.add_argument("--threads", type=int, default=0, help="CPU の計算のスレッド数。0 なら torch の既定")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    cfg = RCGANConfig(cond_mode=args.cond_mode, fake_input=args.fake_input, critic_hidden=args.critic_hidden,
                      z_mode=args.z_mode, loss=args.loss, critic_bidir=args.critic_bidir, critic_norm=args.critic_norm,
                      n_critic=args.n_critic, gp_weight=args.gp_weight, lr_g=args.lr_g, lr_d=args.lr_d)
    if args.smoke:
        smoke(cfg, args.device)
        return
    print(f"[config] seed={args.seed} epochs={args.epochs} device={args.device} cfg={cfg}")
    train(cfg, epochs=args.epochs, seed=args.seed, device=args.device, resume=args.resume)


if __name__ == "__main__":
    main()
