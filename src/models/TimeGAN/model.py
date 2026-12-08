"""
model.py
========
P03: TimeGAN（Yoon, Jarrett, van der Schaar, NeurIPS 2019）を活動系列に広げた条件付き TimeGAN の Stage 1

5 つのネットワーク（Embedder・Recovery・Generator・Supervisor・Discriminator）を、公式実装（jsyoon0823/TimeGAN）
と同じ 3 段で学習する。

    段 1 埋め込み: Embedder・Recovery を再構成の損失だけで学習する
    段 2 教師あり: 実データの潜在系列 H の 1 スロット先の予測（G_loss_S）だけで学習する。optimizer は公式実装と同じく
             Generator・Supervisor を持つが、G_loss_S は Supervisor(H) しか使わないので、実際に動くのは Supervisor だけ
    段 3 同時: 1 ミニバッチごとに「Generator・Supervisor → Embedder・Recovery」を 2 回、Discriminator を 1 回
             （D_loss > 0.15 のときだけ）更新する

```mermaid
flowchart LR
    X["x 実データの one-hot (B, 96, 12)"] --> EMB["Embedder<br/>in_proj + time + cond → LSTM → sigmoid"]
    EMB --> H["h (B, 96, H)"]
    H --> REC["Recovery<br/>LSTM → logits"] --> XT["x_tilde の logits"]
    Z["z (B, 96, 16)"] --> GEN["Generator<br/>z_proj + time + cond → LSTM → sigmoid"] --> EH["e_hat"]
    EH --> SUP["Supervisor<br/>LSTM → sigmoid"] --> HH["h_hat"]
    H --> SUP2["Supervisor"] --> HS["h_hat_supervise（1 スロット先の予測）"]
    HH --> REC2["Recovery"] --> XH["x_hat の logits → gumbel_parts → 硬い one-hot"]
    H --> DIS["Discriminator<br/>in_proj + cond → LSTM → スロットごとの logits"]
    HH --> DIS
    EH --> DIS
```

原著との違い（離散系列への広げ方。報告書にも載せる）:
    1. 原著のデータは MinMax で [0, 1] にした連続値で、Recovery の出力は sigmoid、再構成の損失は 10·√MSE。
       ここは 12 活動の one-hot で、Recovery は logits を出し、再構成の損失はカテゴリの交差エントロピー（√ も 10 倍もしない）
    2. 原著の moment の損失 G_loss_V は x_hat と x の平均・標準偏差の差。ここは x_hat に softmax の確率を使い、
       実データの one-hot と比べる
    3. 生成した 1 日は、Recovery の logits から各スロットを独立に引く（straight-through Gumbel、τ=1）。
       スロットのつながりは潜在系列 h_hat が持つ
    4. 原著は GRU 3 層（Supervisor は 2 層）・幅 24・雑音の次元はデータと同じ。ここは LSTM_Aggregate と同じ LSTM 1 層・
       幅 64（Supervisor も 1 層）、雑音は 16 次元の標準正規分布
    5. 個人属性（性・年齢・就業）を Embedder・Generator・Discriminator の入力に足す（原著は条件なし）。
       時刻の埋め込みも Embedder と Generator に足す
    6. 原著は 1 段 50,000 反復（ミニバッチ 128）。ここは epoch で数え（1 epoch = 学習分割 14 ミニバッチ・256 人）、
       段 1・段 2 は 500 epoch、段 3 は 1,000 epoch（P01・P02 と同じ）

使い方:
    .venv/bin/python src/models/TimeGAN/model.py --smoke
    .venv/bin/python src/models/TimeGAN/model.py --seed 42 --threads 8
    .venv/bin/python src/models/TimeGAN/model.py --seed 42 --device cuda
    .venv/bin/python src/models/TimeGAN/model.py --measure --device cuda          # 各段 1 epoch の時間だけ測る

出力:
    outputs/checkpoints/timegan{構成}{場所}{接尾辞}/latest.pt   途中保存（SAVE_EVERY epoch ごと、--resume で続きから）
    outputs/checkpoints/timegan{構成}{場所}_final{接尾辞}.pt    段 3 の最終 epoch（Stage 2 はこれから始める）
        {構成} は _h64、{場所} は CPU なら空・GPU なら _cuda、{接尾辞} は種 42 なら空、それ以外は _s{seed}
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[3]   # src/models/TimeGAN -> repo root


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


# 属性の埋め込み・Gumbel・データの読み込みは P01 RCGAN（その先の GAN_Minimal・LSTM_Aggregate）のものを使う
rc: Any = _load("rcgan_model", REPO_ROOT / "src" / "models" / "RCGAN" / "model.py")
lm: Any = rc.lm
gm: Any = rc.gm
sm: Any = rc.sm

IntArr = npt.NDArray[np.int64]

# ============================================================
# 1. 設定
# ============================================================
CKPT_DIR = REPO_ROOT / "outputs" / "checkpoints"
NUM_SLOTS: int = rc.NUM_SLOTS        # 96
NUM_ACT: int = rc.NUM_ACT            # 12
D_GROUPS: int = rc.D_GROUPS          # 28

HIDDEN = 64                          # 潜在系列の幅（LSTM_Aggregate の H と同じ）
Z_DIM = 16                           # スロットごとの雑音の次元（P01・P02 と同じ）
LR = 1e-3                            # 公式実装は tf.train.AdamOptimizer() の既定（学習率 0.001）
GAMMA = 1.0                          # e_hat への敵対的損失の重み（公式実装と同じ）
W_SUP = 100.0                        # G_loss の √G_loss_S の重み（公式実装と同じ）
W_MOMENT = 100.0                     # G_loss の G_loss_V の重み（公式実装と同じ）
W_E_SUP = 0.1                        # E_loss の G_loss_S の重み（公式実装と同じ）
D_THRESHOLD = 0.15                   # D_loss がこれを超えたときだけ Discriminator を更新する（公式実装と同じ）
TAU = 1.0
EMB_EPOCHS = 500
SUP_EPOCHS = 500
JOINT_EPOCHS = 1000
SAVE_EVERY = 10
LOG_EVERY = 10
SEED = 42
DEVICE = "cpu"
GEN_BATCH = 1024


# ============================================================
# 2. モデル
# ============================================================
class CondTime(nn.Module):
    """属性の埋め込みと時刻の埋め込みを足す部品, (B, 3) → (B, 96, width)

    Attributes:
        cond_embeds, cond_proj: 属性の埋め込み（LSTM・GAN_Minimal と同じ COND_SPEC）
        time_embed: スロットの時刻の埋め込み (96, width)。use_time=False なら None
    """

    def __init__(self, width: int, use_time: bool = True) -> None:
        """
        Args:
            width: 出力の幅
            use_time: 時刻の埋め込みを足すか
        """
        super().__init__()
        self.cond_embeds, self.cond_proj = rc.make_cond_encoder(width)
        self.time_embed = nn.Embedding(NUM_SLOTS, width) if use_time else None

    def forward(self, cond_idx: torch.Tensor) -> torch.Tensor:
        """属性（と時刻）の埋め込み, (B, 96, width)。時刻なしなら (B, 1, width)"""
        c = torch.cat([emb(cond_idx[:, i]) for i, emb in enumerate(self.cond_embeds)], dim=1)
        out = self.cond_proj(c)[:, None, :]
        if self.time_embed is not None:
            out = out + self.time_embed.weight[None, :, :]
        return out


class SeqNet(nn.Module):
    """入力の線形写像 → (属性・時刻を足す) → LSTM → 出力の線形写像 の 1 本。5 つのネットワークはすべてこの形

    Attributes:
        in_proj: 入力の幅 → HIDDEN
        extra: 属性・時刻の埋め込み。使わないなら None
        lstm: 1 層の LSTM
        out_proj: HIDDEN → 出力の幅
        sigmoid: 出力に σ を掛けるか（潜在系列を出すネットワーク）
    """

    def __init__(self, in_dim: int, out_dim: int, cond: bool, time: bool, sigmoid: bool) -> None:
        """
        Args:
            in_dim: 入力の幅
            out_dim: 出力の幅
            cond: 属性の埋め込みを足すか
            time: 時刻の埋め込みを足すか（cond=True のときだけ）
            sigmoid: 出力に σ を掛けるか
        """
        super().__init__()
        self.in_proj = nn.Linear(in_dim, HIDDEN)
        self.extra = CondTime(HIDDEN, use_time=time) if cond else None
        self.lstm = nn.LSTM(HIDDEN, HIDDEN, num_layers=1, batch_first=True)
        self.out_proj = nn.Linear(HIDDEN, out_dim)
        self.sigmoid = sigmoid

    def forward(self, x: torch.Tensor, cond_idx: torch.Tensor | None = None) -> torch.Tensor:
        """(B, 96, in_dim) → (B, 96, out_dim)"""
        inp = self.in_proj(x)
        if self.extra is not None:
            assert cond_idx is not None
            inp = inp + self.extra(cond_idx)
        h, _ = self.lstm(inp)
        out = self.out_proj(h)
        return torch.sigmoid(out) if self.sigmoid else out


class TimeGAN(nn.Module):
    """5 つのネットワークをまとめたもの

    Attributes:
        embedder: one-hot (12) → h (H)。属性・時刻あり、σ
        recovery: h (H) → logits (12)
        generator: z (16) → e_hat (H)。属性・時刻あり、σ
        supervisor: h (H) → 1 スロット先の h (H)、σ
        discriminator: h (H) → スロットごとの logits (1)。属性あり
    """

    def __init__(self) -> None:
        super().__init__()
        self.embedder = SeqNet(NUM_ACT, HIDDEN, cond=True, time=True, sigmoid=True)
        self.recovery = SeqNet(HIDDEN, NUM_ACT, cond=False, time=False, sigmoid=False)
        self.generator = SeqNet(Z_DIM, HIDDEN, cond=True, time=True, sigmoid=True)
        self.supervisor = SeqNet(HIDDEN, HIDDEN, cond=False, time=False, sigmoid=True)
        self.discriminator = SeqNet(HIDDEN, 1, cond=True, time=False, sigmoid=False)

    def noise(self, batch: int, generator: torch.Generator) -> torch.Tensor:
        """雑音 z, (B, 96, Z_DIM)。CPU の generator から引いてモデルのデバイスへ"""
        dev = self.recovery.out_proj.weight.device
        return torch.randn((batch, NUM_SLOTS, Z_DIM), generator=generator).to(dev)

    def generate_logits(self, cond_idx: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor,
                                                                                torch.Tensor]:
        """z → e_hat → h_hat → x_hat の logits（計算グラフは切らない）

        Returns:
            (e_hat (B, 96, H), h_hat (B, 96, H), x_hat の logits (B, 96, 12))
        """
        e_hat = self.generator(z, cond_idx)
        h_hat = self.supervisor(e_hat)
        return e_hat, h_hat, self.recovery(h_hat)

    def sample(self, cond_idx: torch.Tensor, generator: torch.Generator, tau: float = TAU) -> torch.Tensor:
        """勾配の通る硬い one-hot の 1 日, (B, 96, 12)。z と Gumbel の乱数はすべて generator から引く"""
        _, _, logits = self.generate_logits(cond_idx, self.noise(cond_idx.size(0), generator))
        y, _, _ = rc.gumbel_parts(logits.reshape(-1, NUM_ACT), generator, tau)
        return y.reshape(logits.shape)

    def disc(self, h: torch.Tensor, cond_idx: torch.Tensor) -> torch.Tensor:
        """スロットごとの判定の logits, (B, 96)"""
        return self.discriminator(h, cond_idx).squeeze(2)


# ============================================================
# 3. 損失（公式実装 timegan.py と同じ名前）
# ============================================================
def bce(logits: torch.Tensor, target: float) -> torch.Tensor:
    """スロットごとの判定の BCE（全要素の平均。tf.losses.sigmoid_cross_entropy と同じ）"""
    return F.binary_cross_entropy_with_logits(logits, torch.full_like(logits, target))


def recon_loss(model: TimeGAN, x: torch.Tensor, sched: torch.Tensor, cond_idx: torch.Tensor) -> torch.Tensor:
    """E_loss_T0: Recovery(Embedder(x)) のカテゴリの交差エントロピー（原著は MSE）"""
    logits = model.recovery(model.embedder(x, cond_idx))
    return F.cross_entropy(logits.reshape(-1, NUM_ACT), sched.reshape(-1))


def supervised_loss(model: TimeGAN, h: torch.Tensor) -> torch.Tensor:
    """G_loss_S: 実データの h の 1 スロット先を Supervisor が当てる二乗誤差"""
    return F.mse_loss(model.supervisor(h)[:, :-1], h[:, 1:])


def moment_loss(x_hat_prob: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """G_loss_V: バッチ方向の標準偏差と平均の差（スロット × 活動の各要素で、その平均）"""
    v1 = (torch.sqrt(x_hat_prob.var(dim=0, unbiased=False) + 1e-6) - torch.sqrt(x.var(dim=0, unbiased=False) + 1e-6))
    v2 = x_hat_prob.mean(dim=0) - x.mean(dim=0)
    return v1.abs().mean() + v2.abs().mean()


def generator_losses(model: TimeGAN, x: torch.Tensor, cond_idx: torch.Tensor, z: torch.Tensor,
                     use_sup: bool = True) -> dict[str, torch.Tensor]:
    """G_loss とその内訳

    Args:
        model: TimeGAN
        x: 実データの one-hot（moment と G_loss_S の基準）, (B, 96, 12)
        cond_idx: 条件, (B, 3)
        z: 雑音, (B, 96, Z_DIM)
        use_sup: G_loss に 100·√G_loss_S を入れるか

    Returns:
        {"g_loss", "g_u", "g_u_e", "g_s", "g_v"}
    """
    h = model.embedder(x, cond_idx)
    e_hat, h_hat, logits = model.generate_logits(cond_idx, z)
    g_u = bce(model.disc(h_hat, cond_idx), 1.0)
    g_u_e = bce(model.disc(e_hat, cond_idx), 1.0)
    g_s = supervised_loss(model, h)
    g_v = moment_loss(F.softmax(logits, dim=-1), x)
    g_loss = g_u + GAMMA * g_u_e + W_MOMENT * g_v
    if use_sup:
        g_loss = g_loss + W_SUP * torch.sqrt(g_s)
    return {"g_loss": g_loss, "g_u": g_u, "g_u_e": g_u_e, "g_s": g_s, "g_v": g_v}


def discriminator_loss(model: TimeGAN, x: torch.Tensor, cond_idx: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """D_loss = 実データの h を 1・h_hat を 0・e_hat を 0 と判定する BCE の和（生成側は勾配を切る）"""
    with torch.no_grad():
        h = model.embedder(x, cond_idx)
        e_hat, h_hat, _ = model.generate_logits(cond_idx, z)
    return (bce(model.disc(h, cond_idx), 1.0) + bce(model.disc(h_hat, cond_idx), 0.0)
            + GAMMA * bce(model.disc(e_hat, cond_idx), 0.0))


# ============================================================
# 4. 学習
# ============================================================
class Optimizers:
    """公式実装と同じ 5 つの Adam（E0・E・D・G・GS）"""

    def __init__(self, model: TimeGAN) -> None:
        er = list(model.embedder.parameters()) + list(model.recovery.parameters())
        gs = list(model.generator.parameters()) + list(model.supervisor.parameters())
        self.e0 = torch.optim.Adam(er, lr=LR)
        self.e = torch.optim.Adam(er, lr=LR)
        self.d = torch.optim.Adam(model.discriminator.parameters(), lr=LR)
        self.g = torch.optim.Adam(gs, lr=LR)
        self.gs = torch.optim.Adam(gs, lr=LR)

    def state_dict(self) -> dict[str, Any]:
        """5 つの state_dict"""
        return {k: getattr(self, k).state_dict() for k in ("e0", "e", "d", "g", "gs")}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """state_dict の逆"""
        for k, v in state.items():
            getattr(self, k).load_state_dict(v)


def _step(opt: torch.optim.Optimizer, loss: torch.Tensor) -> None:
    """1 回の更新"""
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


def phase_of(epoch: int) -> str:
    """通しの epoch 番号（1 から）が属する段: emb / sup / joint"""
    if epoch <= EMB_EPOCHS:
        return "emb"
    if epoch <= EMB_EPOCHS + SUP_EPOCHS:
        return "sup"
    return "joint"


def train_batch(model: TimeGAN, opts: Optimizers, phase: str, next_batch: Any, rng: torch.Generator,
                device: str) -> dict[str, float]:
    """1 反復（公式実装の 1 itt）

    Args:
        model: TimeGAN
        opts: 5 つの Adam
        phase: emb / sup / joint
        next_batch: ATUS の学習分割の次のミニバッチ (cond_idx, sched, weight) を返す関数
        rng: 雑音の CPU の torch.Generator
        device: 計算場所

    Returns:
        記録
    """
    def batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cond_idx, sched, _ = next_batch()
        cond_idx, sched = cond_idx.to(device), sched.to(device)
        return cond_idx, sched, F.one_hot(sched, NUM_ACT).float()

    if phase == "emb":
        cond_idx, sched, x = batch()
        loss = recon_loss(model, x, sched, cond_idx)
        _step(opts.e0, loss)
        return {"e_recon": loss.item()}
    if phase == "sup":
        cond_idx, _, x = batch()
        with torch.no_grad():
            h = model.embedder(x, cond_idx)
        loss = supervised_loss(model, h)
        _step(opts.gs, loss)
        return {"g_s": loss.item()}
    log: dict[str, float] = {}
    for _ in range(2):   # 生成側を識別器の 2 倍更新する（公式実装の kk ループ）
        cond_idx, sched, x = batch()
        losses = generator_losses(model, x, cond_idx, model.noise(x.size(0), rng))
        for p in model.discriminator.parameters():
            p.requires_grad_(False)
        _step(opts.g, losses["g_loss"])
        for p in model.discriminator.parameters():
            p.requires_grad_(True)
        h = model.embedder(x, cond_idx)
        e_recon = F.cross_entropy(model.recovery(h).reshape(-1, NUM_ACT), sched.reshape(-1))
        _step(opts.e, e_recon + W_E_SUP * supervised_loss(model, h))
        log = {k: v.item() for k, v in losses.items()} | {"e_recon": e_recon.item()}
    cond_idx, _, x = batch()
    d_loss = discriminator_loss(model, x, cond_idx, model.noise(x.size(0), rng))
    trained = d_loss.item() > D_THRESHOLD
    if trained:
        _step(opts.d, d_loss)
    return log | {"d_loss": d_loss.item(), "d_trained": float(trained)}


@torch.no_grad()
def switch_probe(model: TimeGAN, per_group: int = 8) -> float:
    """1 日の切替回数の平均（28 群 × per_group 人、乱数の種は固定、重みなし。ATUS は約 12.8）"""
    was = model.training
    model.eval()
    dev = model.recovery.out_proj.weight.device
    cond = torch.as_tensor(sm.cond_grid(), dtype=torch.long).repeat(per_group, 1).to(dev)
    acts = model.sample(cond, torch.Generator().manual_seed(rc.VAL_NOISE_SEED)).argmax(dim=2)
    model.train(was)
    return float((acts[:, 1:] != acts[:, :-1]).sum(dim=1).float().mean())


@torch.no_grad()
def val_recon(model: TimeGAN, loader: DataLoader) -> float:
    """val 分割の再構成の交差エントロピー（人数の加重平均）"""
    was = model.training
    model.eval()
    dev = model.recovery.out_proj.weight.device
    total, n = 0.0, 0
    for cond_idx, sched, _ in loader:
        cond_idx, sched = cond_idx.to(dev), sched.to(dev)
        total += recon_loss(model, F.one_hot(sched, NUM_ACT).float(), sched, cond_idx).item() * cond_idx.size(0)
        n += cond_idx.size(0)
    model.train(was)
    return total / n


def device_tag(device: str) -> str:
    """計算場所の保存名の印。cpu は空、それ以外は _{device}"""
    return "" if device == "cpu" else f"_{device}"


def run_dir(seed: int, device: str = DEVICE) -> Path:
    """途中保存の置き場所"""
    return CKPT_DIR / f"timegan_h{HIDDEN}{device_tag(device)}{lm.run_suffix(seed)}"


def ckpt_path(seed: int, variant: str = "final", device: str = DEVICE) -> Path:
    """ckpt のパス（例: 種 42・CPU の最終 epoch は timegan_h64_final.pt）"""
    return CKPT_DIR / f"timegan_h{HIDDEN}{device_tag(device)}_{variant}{lm.run_suffix(seed)}.pt"


def save_state(path: Path, model: TimeGAN, opts: Optimizers, rng: torch.Generator, seed: int, epoch: int,
               history: dict[str, list[float]]) -> None:
    """5 つのネットワーク・5 つの Adam・乱数・学習曲線を保存する（一時ファイルに書いてから置き換える）"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "opts": opts.state_dict(), "rng": rng.get_state(),
                "torch_rng": torch.get_rng_state(),
                "config": {"seed": seed, "epoch": epoch, "hidden": HIDDEN, "z_dim": Z_DIM,
                           "epochs": (EMB_EPOCHS, SUP_EPOCHS, JOINT_EPOCHS)},
                "history": history}, tmp)
    tmp.replace(path)


def load_model(path: Path, device: str = DEVICE) -> tuple[TimeGAN, dict[str, Any]]:
    """保存した ckpt から TimeGAN を読み戻す（eval モード）"""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = TimeGAN()
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


def train(seed: int = SEED, device: str = DEVICE, save: bool = True, resume: bool = False,
          max_batches: int = 0, stop_after: int = 0) -> tuple[TimeGAN, dict[str, list[float]]]:
    """3 段を通しで学習する（通しの epoch は 1 … EMB_EPOCHS + SUP_EPOCHS + JOINT_EPOCHS）

    Args:
        seed: 学習の乱数の種, default=SEED=42
        device: 計算場所, default=DEVICE="cpu"
        save: False なら何も保存しない
        resume: True なら run_dir の latest.pt から続ける
        max_batches: 0 より大きければ 1 epoch をこの数の反復で打ち切る（テスト用）
        stop_after: 0 より大きければこの通しの epoch で止める（テスト・時間の測定用）

    Returns:
        (TimeGAN, 学習曲線)
    """
    torch.manual_seed(seed)
    train_part, val_part = gm.load_split()
    model = TimeGAN().to(device)
    opts = Optimizers(model)
    rng = torch.Generator().manual_seed(seed + 1)
    loader = gm.make_loader(train_part, shuffle=True)
    val_loader = gm.make_loader(val_part, shuffle=False)
    total = EMB_EPOCHS + SUP_EPOCHS + JOINT_EPOCHS
    keys = ("epoch", "e_recon", "g_s", "g_loss", "g_u", "g_u_e", "g_v", "d_loss", "d_trained", "val_recon", "switch",
            "sec")
    history: dict[str, list[float]] = {k: [] for k in keys}
    start = 1
    latest = run_dir(seed, device) / "latest.pt"
    if resume and latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opts.load_state_dict(ck["opts"])
        rng.set_state(ck["rng"])
        torch.set_rng_state(ck["torch_rng"])
        history = ck["history"]
        start = ck["config"]["epoch"] + 1
        print(f"[resume] {latest} の epoch {start - 1} から続ける", flush=True)
    n_params = {k: rc.count_params(getattr(model, k))
                for k in ("embedder", "recovery", "generator", "supervisor", "discriminator")}
    print(f"device={device}  seed={seed}  段 {EMB_EPOCHS}/{SUP_EPOCHS}/{JOINT_EPOCHS} epoch  大きさ {n_params}", flush=True)

    end = stop_after if stop_after else total
    for ep in range(start, end + 1):
        phase = phase_of(ep)
        t0 = time.perf_counter()
        n_iter = max_batches if max_batches else len(loader)
        # ミニバッチの並びは epoch ごとに作り直す（epoch の境目の乱数の状態だけで再開できるように）。
        # 段 3 は 1 反復で 5 ミニバッチを使うので、並びは学習分割を何周もする
        reals = rc.gg.real_batches(loader)
        logs = [train_batch(model, opts, phase, lambda: next(reals), rng, device) for _ in range(n_iter)]
        mean = {k: float(np.mean([r[k] for r in logs])) for k in logs[0]}
        last_of_phase = ep in (EMB_EPOCHS, EMB_EPOCHS + SUP_EPOCHS, total)
        show = ep == 1 or ep % LOG_EVERY == 0 or last_of_phase or ep == end
        vr = val_recon(model, val_loader) if show else math.nan
        sw = switch_probe(model) if show and phase == "joint" else math.nan
        sec = time.perf_counter() - t0
        row = {k: math.nan for k in keys} | mean | {"epoch": ep, "val_recon": vr, "switch": sw, "sec": sec}
        for k in keys:
            history[k].append(float(row[k]))
        if show:
            body = " | ".join(f"{k} {v:.4f}" for k, v in mean.items())
            print(f"epoch {ep:4d} [{phase}] | {body} | val_recon {vr:.4f} | switch {sw:.2f} | {sec:.2f}s", flush=True)
        if save and (ep % SAVE_EVERY == 0 or ep == end):
            save_state(latest, model, opts, rng, seed, ep, history)
    if save and end == total:
        final = ckpt_path(seed, "final", device)
        save_state(final, model, opts, rng, seed, total, history)
        print(f"saved {final}", flush=True)
    return model.eval(), history


@torch.no_grad()
def group_pool(model: TimeGAN, n_per_group: int, seed: int) -> IntArr:
    """群別サンプルプール (28, n_per_group, 96)。行 d は sm.cond_grid()[d] の条件"""
    model.eval()
    dev = model.recovery.out_proj.weight.device
    flat = torch.as_tensor(sm.cond_grid(), dtype=torch.long).repeat_interleave(n_per_group, dim=0)
    g = torch.Generator().manual_seed(seed)
    outs = [model.sample(flat[i:i + GEN_BATCH].to(dev), g).argmax(dim=2).cpu()
            for i in range(0, flat.size(0), GEN_BATCH)]
    return torch.cat(outs).numpy().astype(np.int64).reshape(D_GROUPS, n_per_group, NUM_SLOTS)


def measure(device: str) -> None:
    """各段を 2 epoch ずつ回し（保存しない）、1 epoch の時間と全体の見込みを出す"""
    global EMB_EPOCHS, SUP_EPOCHS, JOINT_EPOCHS
    full = (EMB_EPOCHS, SUP_EPOCHS, JOINT_EPOCHS)
    EMB_EPOCHS, SUP_EPOCHS, JOINT_EPOCHS = 2, 2, 2
    try:
        _, hist = train(device=device, save=False)
    finally:
        EMB_EPOCHS, SUP_EPOCHS, JOINT_EPOCHS = full
    sec = np.asarray(hist["sec"])
    per = (sec[0:2].mean(), sec[2:4].mean(), sec[4:6].mean())
    hours = sum(p * n for p, n in zip(per, full)) / 3600
    print(f"[measure] device={device} threads={torch.get_num_threads()} 1 epoch 段1 {per[0]:.2f} 秒・段2 {per[1]:.2f} 秒・"
          f"段3 {per[2]:.2f} 秒 → 全体 {hours:.2f} 時間", flush=True)


def smoke(device: str = DEVICE) -> None:
    """各段 2 反復 × 1 epoch を回し、損失が有限であることを確かめる（保存しない）"""
    global EMB_EPOCHS, SUP_EPOCHS, JOINT_EPOCHS
    full = (EMB_EPOCHS, SUP_EPOCHS, JOINT_EPOCHS)
    EMB_EPOCHS, SUP_EPOCHS, JOINT_EPOCHS = 1, 1, 1
    try:
        _, hist = train(device=device, save=False, max_batches=2)
    finally:
        EMB_EPOCHS, SUP_EPOCHS, JOINT_EPOCHS = full
    assert np.isfinite(hist["g_loss"][-1]) and np.isfinite(hist["e_recon"][0]), hist
    print("smoke OK", flush=True)


def main() -> None:
    """CLI"""
    ap = argparse.ArgumentParser(description="P03: TimeGAN の Stage 1（埋め込み → 教師あり → 同時の 3 段）")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--device", choices=("cpu", "mps", "cuda"), default=DEVICE)
    ap.add_argument("--threads", type=int, default=0, help="CPU の計算のスレッド数。0 なら torch の既定")
    ap.add_argument("--resume", action="store_true", help="途中保存（latest.pt）から続ける")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--measure", action="store_true", help="保存せずに各段 2 epoch 回して時間だけ測る")
    args = ap.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if args.smoke:
        smoke(args.device)
    elif args.measure:
        measure(args.device)
    else:
        train(seed=args.seed, device=args.device, resume=args.resume)


if __name__ == "__main__":
    main()
