"""
model.py
========
P07: 敵対的損失つきの Fine-tuning の、Professor Forcing（Lamb et al. 2016, NeurIPS）の事前学習

P07 の 3 段の学習を、共通の呼び名（Stage 1 = ATUS、Stage 2 = JP の集計への適合）に合わせて次のように読み替える。

    P07 Stage 1（ATUS の事前学習）       LSTM_Aggregate の Pre-trained。学習し直さない
    P07 Stage 2（敵対的な事前学習）       始め方ごとに 1 つ
        gan: P02 C-RNN-GAN の Stage 1b（src/models/CRNNGAN/model.py、出来上がった ckpt をそのまま使う）
        pf : Professor Forcing（このファイル）。最尤の交差エントロピー ＋ 隠れ状態の系列を見分ける識別器の損失
    P07 Stage 3（JP の集計への適合）     共通の Stage 2 に γ·L_adv を足したもの（stage2_adapter.py）

Professor Forcing は、teacher forcing（実データの直前の活動を入れる）で走らせたときと、自分の標本を戻して走らせた
ときの隠れ状態の系列を、識別器が見分けられないように生成器を学習する。real と fake はどちらも ATUS の条件で作るので、
日本の個票は使わない（P07 §3）。

```mermaid
flowchart LR
    subgraph G["生成器 rc.RCGANGenerator（P01・P02 と同じ形、43,284）"]
        TF["teacher_forced_hidden(gen, cond_idx, sched, rng)<br/>実データの直前の活動を入れる"] --> HTF["h_tf (B, 96, 64)・logits"]
        FR["rollout_with_hidden(gen, cond_idx, rng)<br/>引いた y_{s-1} を戻す"] --> HFR["h_fr (B, 96, 64)"]
    end
    HTF --> NLL["nll = CE(logits, sched)"]
    HTF -- "detach（real）" --> D["PFDiscriminator<br/>in_proj + time_embed + cond → BiLSTM 2 層 → decision"]
    HFR -- "detach（fake）" --> D
    D --> LD["d_loss = −log D(h_tf) − log(1 − D(h_fr))"]
    HFR --> D2["PFDiscriminator（更新後）"] --> LG["g_pf = −log D(h_fr)"]
    NLL --> GL["g_loss = nll + cfg.pf_weight · g_pf"]
    LG --> GL
```

原著との違い（報告書に載せる）:
    1. 原著は生成器を最初から学習する。ここは LSTM の Pre-trained を写した生成器（cg.generator_from_lstm、z_proj = 0）から始める
    2. 原著の行動の系列は隠れ状態（と出力）。ここは LSTM の隠れ状態 h だけを使う
    3. 原著の生成器の損失は「free-running を teacher forcing に似せる」と「teacher forcing を free-running に似せる」の 2 つ。
       ここは前者だけ（P07 の比較 D の「実行モードの識別を敵対的損失にする」に当たる部分）
    4. 識別器に個人属性（性・年齢・就業）も入れる（P02 の識別器と同じ）。自分の標本を戻す経路の勾配は straight-through Gumbel
    5. 最適化は P02 と同じ（Adam・学習率 1e-4・β=(0.5, 0.999)・勾配のノルムの上限 5・1,000 epoch）

使い方:
    .venv/bin/python src/models/AdversarialFT/model.py --smoke
    .venv/bin/python src/models/AdversarialFT/model.py --seed 42 --threads 8 --resume
    .venv/bin/python src/models/AdversarialFT/model.py --measure

出力:
    outputs/checkpoints/professor_forcing{構成}{接尾辞}/latest.pt     途中保存（SAVE_EVERY epoch ごと、--resume で続きから）
    outputs/checkpoints/professor_forcing{構成}_final{接尾辞}.pt      最終 epoch（P07 の始め方 pf はこれから始める）
        {構成} は PFConfig.tag()（既定 _dh64x2）、{接尾辞} は種 42 なら空、それ以外は _s{seed}
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[3]   # src/models/AdversarialFT -> repo root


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


# 生成器・LSTM からの写し・最尤の損失・識別器の log D は P02 C-RNN-GAN のものを使う
cg: Any = _load("crnngan_model", REPO_ROOT / "src" / "models" / "CRNNGAN" / "model.py")
rc: Any = cg.rc
lm: Any = cg.lm
gm: Any = cg.gm
s2: Any = cg.s2

# ============================================================
# 1. 設定
# ============================================================
CKPT_DIR = REPO_ROOT / "outputs" / "checkpoints"
NUM_SLOTS: int = cg.NUM_SLOTS        # 96
NUM_ACT: int = cg.NUM_ACT            # 12
LR: float = cg.LR                    # 1e-4
BETAS: tuple[float, float] = cg.BETAS
GRAD_CLIP: float = cg.GRAD_CLIP      # 5.0
TAU: float = cg.TAU                  # 1.0
EPOCHS: int = cg.EPOCHS              # 1000（P02 の敵対的学習と同じ）
SAVE_EVERY = 10
SEED = 42
DEVICE = "cpu"


@dataclasses.dataclass(frozen=True)
class PFConfig:
    """Professor Forcing の構成。保存名の印と ckpt の読み戻しに使う

    Attributes:
        d_hidden: 識別器の LSTM の片方向あたりの幅
        d_layers: 識別器の LSTM の層数
        pf_weight: 生成器の損失の g_pf の重み（g_loss = nll + pf_weight · g_pf）
    """
    d_hidden: int = 64
    d_layers: int = 2
    pf_weight: float = 1.0

    def tag(self) -> str:
        """保存名の構成の印（既定 _dh64x2。pf_weight が 1 でなければ _w{値} が付く）"""
        tag = f"_dh{self.d_hidden}x{self.d_layers}"
        if self.pf_weight != 1.0:
            tag += f"_w{self.pf_weight:g}"
        return tag


# ============================================================
# 2. 隠れ状態を返す 2 つの走らせ方
# ============================================================
def _check_generator(gen: Any) -> None:
    """このファイルの走らせ方が前提とする生成器の構成（条件は入力に足す・雑音は全スロット = z_mode step）か確かめる

    Raises:
        ValueError: 構成が違うとき
    """
    if gen.cfg.cond_mode != "input" or gen.cfg.z_mode != "step":
        raise ValueError(f"cond_mode=input・z_mode=step の生成器だけ扱う: {gen.cfg}")


def teacher_forced_hidden(gen: Any, cond_idx: torch.Tensor, sched: torch.Tensor,
                          generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """teacher forcing（実データの直前の活動を入れる）で走らせた隠れ状態と logits

    Note:
        cg.teacher_forced_logits と同じ計算・同じ乱数の消費（test_model.py の b）。隠れ状態も返すところだけが違う

    Args:
        gen: rc.RCGANGenerator
        cond_idx: 条件インデックス, dtype=int64, (B, 3)
        sched: 実データの活動, dtype=int64, (B, 96)
        generator: 雑音 z を引く CPU の torch.Generator

    Returns:
        (h_tf (B, 96, H), logits (B, 96, 12))
    """
    _check_generator(gen)
    dev = cond_idx.device
    z = torch.randn((cond_idx.size(0), NUM_SLOTS, gen.cfg.z_step_dim), generator=generator).to(dev)
    x = (gen.act_embed(gm.shift_right(sched)) + gen.z_proj(z) + gen.time_embed.weight[None, :, :]
         + gen.embed_cond(cond_idx)[:, None, :])
    h, _ = gen.lstm(x)
    return h, gen.out_proj(h)


def rollout_with_hidden(gen: Any, cond_idx: torch.Tensor, generator: torch.Generator,
                        tau: float = TAU) -> tuple[Any, torch.Tensor]:
    """自分の標本を戻して走らせた（free-running）1 日と、その隠れ状態

    Note:
        gen.rollout と同じ計算・同じ乱数の消費（test_model.py の a）。隠れ状態も返すところだけが違う。
        戻す y は straight-through Gumbel の硬い one-hot なので、h の勾配は引いた標本の履歴を通る

    Args:
        gen: rc.RCGANGenerator（cond_mode=input・z_mode=step）
        cond_idx: 条件インデックス, dtype=int64, (B, 3)
        generator: CPU の torch.Generator
        tau: Gumbel-softmax の温度, default=TAU=1.0

    Returns:
        (rc.Rollout, h_fr (B, 96, H))
    """
    _check_generator(gen)
    dev = cond_idx.device
    batch = cond_idx.size(0)
    z = torch.randn((batch, NUM_SLOTS, gen.cfg.z_step_dim), generator=generator).to(dev)
    z_in = gen.z_proj(z) + gen.time_embed.weight[None, :, :] + gen.embed_cond(cond_idx)[:, None, :]
    act_table = gen.act_embed.weight[:NUM_ACT]
    e_prev = gen.act_embed.weight[rc.BOS].expand(batch, -1)
    state = None
    ys, softs, logits_all, acts, hs = [], [], [], [], []
    for s in range(NUM_SLOTS):
        h, state = gen.lstm((e_prev + z_in[:, s])[:, None, :], state)
        logits = gen.out_proj(h[:, 0])
        y, soft, a = rc.gumbel_parts(logits, generator, tau)
        ys.append(y)
        softs.append(soft)
        logits_all.append(logits)
        acts.append(a)
        hs.append(h[:, 0])
        e_prev = y @ act_table
    roll = rc.Rollout(torch.stack(ys, 1), torch.stack(softs, 1), torch.stack(logits_all, 1), torch.stack(acts, 1))
    return roll, torch.stack(hs, 1)


# ============================================================
# 3. 識別器と損失
# ============================================================
class PFDiscriminator(nn.Module):
    """隠れ状態の系列を読み、teacher forcing（real）か free-running（fake）かを見分ける双方向 LSTM

    Note:
        cg.BiLSTMDiscriminator と同じ形で、入力だけが one-hot (12) ではなく生成器の隠れ状態 (H)

    Attributes:
        in_proj: 隠れ状態 (H) → H_d
        time_embed: スロットの時刻の埋め込み (96, H_d)
        cond_embeds, cond_proj: 属性の埋め込み（COND_SPEC）
        lstm: 双方向 LSTM（d_layers 層）
        decision: スロットごとの判定 2H_d → 1
    """

    def __init__(self, in_dim: int, cfg: PFConfig = PFConfig()) -> None:
        """部品を作る

        Args:
            in_dim: 生成器の隠れ状態の次元
            cfg: 構成, default=PFConfig()
        """
        super().__init__()
        h = cfg.d_hidden
        self.in_proj = nn.Linear(in_dim, h)
        self.time_embed = nn.Embedding(NUM_SLOTS, h)
        self.cond_embeds, self.cond_proj = rc.make_cond_encoder(h)
        self.lstm = nn.LSTM(h, h, num_layers=cfg.d_layers, batch_first=True, bidirectional=True)
        self.decision = nn.Linear(2 * h, 1)

    def forward(self, hid: torch.Tensor, cond_idx: torch.Tensor) -> torch.Tensor:
        """スロットごとの判定の logits

        Args:
            hid: 生成器の隠れ状態, (B, 96, H)
            cond_idx: 条件インデックス, dtype=int64, (B, 3)

        Returns:
            logits, (B, 96)
        """
        c = torch.cat([emb(cond_idx[:, i]) for i, emb in enumerate(self.cond_embeds)], dim=1)
        inp = self.in_proj(hid) + self.time_embed.weight[None, :, :] + self.cond_proj(c)[:, None, :]
        feats, _ = self.lstm(inp)
        return self.decision(feats).squeeze(2)


def pf_d_loss(disc: PFDiscriminator, h_tf: torch.Tensor, h_fr: torch.Tensor,
              cond_idx: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """識別器の損失 −log D(h_tf) − log(1 − D(h_fr))（D は cg.log_d の mean_s σ）。h は detach して渡す

    Returns:
        (d_loss, D(h_tf) の平均, D(h_fr) の平均)
    """
    ld_r, _ = cg.log_d(disc(h_tf, cond_idx))
    ld_f, l1md_f = cg.log_d(disc(h_fr, cond_idx))
    return -(ld_r.mean() + l1md_f.mean()), float(ld_r.detach().exp().mean()), float(ld_f.detach().exp().mean())


def pf_g_loss(disc: PFDiscriminator, h_fr: torch.Tensor, cond_idx: torch.Tensor) -> torch.Tensor:
    """生成器の敵対的損失 g_pf = −log D(h_fr)（free-running の隠れ状態を teacher forcing に似せる）"""
    ld_f, _ = cg.log_d(disc(h_fr, cond_idx))
    return -ld_f.mean()


def train_step(gen: Any, disc: PFDiscriminator, opt_g: torch.optim.Optimizer, opt_d: torch.optim.Optimizer,
               cfg: PFConfig, cond_idx: torch.Tensor, sched: torch.Tensor,
               rng: torch.Generator) -> dict[str, float]:
    """1 ミニバッチで識別器 → 生成器の順に 1 回ずつ更新する

    Args:
        gen: 生成器
        disc: 識別器
        opt_g: 生成器の Adam
        opt_d: 識別器の Adam
        cfg: 構成
        cond_idx: 実データの条件, (B, 3)
        sched: 実データの活動, (B, 96)
        rng: 雑音と Gumbel の CPU の torch.Generator（teacher forcing の z → free-running の z と Gumbel の順に引く）

    Returns:
        記録 {"nll", "d_loss", "g_pf", "d_tf", "d_fr"}
    """
    h_tf, logits = teacher_forced_hidden(gen, cond_idx, sched, rng)
    _, h_fr = rollout_with_hidden(gen, cond_idx, rng)

    # 識別器
    d_loss, d_tf, d_fr = pf_d_loss(disc, h_tf.detach(), h_fr.detach(), cond_idx)
    opt_d.zero_grad(set_to_none=True)
    d_loss.backward()
    nn.utils.clip_grad_norm_(disc.parameters(), GRAD_CLIP)
    opt_d.step()

    # 生成器（更新後の識別器で測る。識別器の勾配は溜めない）
    for p in disc.parameters():
        p.requires_grad_(False)
    nll = F.cross_entropy(logits.reshape(-1, NUM_ACT), sched.reshape(-1))
    g_pf = pf_g_loss(disc, h_fr, cond_idx)
    opt_g.zero_grad(set_to_none=True)
    (nll + cfg.pf_weight * g_pf).backward()
    nn.utils.clip_grad_norm_(gen.parameters(), GRAD_CLIP)
    opt_g.step()
    for p in disc.parameters():
        p.requires_grad_(True)
    return {"nll": nll.item(), "d_loss": d_loss.item(), "g_pf": g_pf.item(), "d_tf": d_tf, "d_fr": d_fr}


# ============================================================
# 4. 保存と読み戻し
# ============================================================
def run_dir(cfg: PFConfig, seed: int) -> Path:
    """途中保存の置き場所"""
    return CKPT_DIR / f"professor_forcing{cfg.tag()}{lm.run_suffix(seed)}"


def ckpt_path(cfg: PFConfig, seed: int, variant: str = "final") -> Path:
    """ckpt のパス（既定・種 42 の最終 epoch は professor_forcing_dh64x2_final.pt）"""
    return CKPT_DIR / f"professor_forcing{cfg.tag()}_{variant}{lm.run_suffix(seed)}.pt"


def save_state(path: Path, gen: Any, disc: PFDiscriminator, opt_g: torch.optim.Optimizer,
               opt_d: torch.optim.Optimizer, rng: torch.Generator, cfg: PFConfig, seed: int, epoch: int,
               history: dict[str, list[float]]) -> None:
    """生成器・識別器・2 つの optimizer・乱数・構成・学習曲線を保存する（一時ファイルに書いてから置き換える）"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"gen": gen.state_dict(), "disc": disc.state_dict(), "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(), "rng": rng.get_state(), "torch_rng": torch.get_rng_state(),
                "config": {"pf_cfg": dataclasses.asdict(cfg), "gen_cfg": dataclasses.asdict(cg.GEN_CFG),
                           "seed": seed, "epoch": epoch, "stage1a_ckpt": s2.stage1_ckpt(seed).name},
                "history": history}, tmp)
    tmp.replace(path)


def load_pf(path: Path, device: str = DEVICE) -> tuple[Any, PFDiscriminator, dict[str, Any]]:
    """保存した ckpt から生成器と識別器を読み戻す

    Returns:
        (生成器（eval モード）, 識別器（eval モード）, ckpt の中身)
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    gen = rc.RCGANGenerator(rc.RCGANConfig(**ckpt["config"]["gen_cfg"]))
    gen.load_state_dict(ckpt["gen"])
    disc = PFDiscriminator(gen.cfg.hidden, PFConfig(**ckpt["config"]["pf_cfg"]))
    disc.load_state_dict(ckpt["disc"])
    return gen.to(device).eval(), disc.to(device).eval(), ckpt


# ============================================================
# 5. 学習
# ============================================================
def train(cfg: PFConfig = PFConfig(), epochs: int = EPOCHS, seed: int = SEED, device: str = DEVICE,
          save: bool = True, resume: bool = False, max_batches: int = 0) -> tuple[Any, PFDiscriminator,
                                                                                   dict[str, list[float]]]:
    """LSTM の Pre-trained から始めて、Professor Forcing で固定の epoch 数だけ学習する

    Args:
        cfg: 構成, default=PFConfig()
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
    gen = cg.generator_from_lstm(seed, device)
    disc = PFDiscriminator(gen.cfg.hidden, cfg).to(device)
    opt_g = torch.optim.Adam(gen.parameters(), lr=LR, betas=BETAS)
    opt_d = torch.optim.Adam(disc.parameters(), lr=LR, betas=BETAS)
    rng = torch.Generator().manual_seed(seed + 1)
    loader = gm.make_loader(train_part, shuffle=True)
    val_loader = gm.make_loader(val_part, shuffle=False)
    keys = ("epoch", "nll", "d_loss", "g_pf", "d_tf", "d_fr", "val_nll", "switch", "sec")
    history: dict[str, list[float]] = {k: [] for k in keys}
    start = 1
    latest = run_dir(cfg, seed) / "latest.pt"
    if resume and latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        gen.load_state_dict(ck["gen"])
        disc.load_state_dict(ck["disc"])
        opt_g.load_state_dict(ck["opt_g"])
        opt_d.load_state_dict(ck["opt_d"])
        rng.set_state(ck["rng"])
        torch.set_rng_state(ck["torch_rng"])
        history = ck["history"]
        start = ck["config"]["epoch"] + 1
        print(f"[resume] {latest} の epoch {start - 1} から続ける", flush=True)
    print(f"device={device}  cfg={cfg}  生成器 {rc.count_params(gen):,}  識別器 {rc.count_params(disc):,}  "
          f"Stage 1a={s2.stage1_ckpt(seed).name}", flush=True)
    if start == 1:
        print(f"epoch    0 | val_nll {cg.val_nll(gen, val_loader):.4f} | switch {rc.switch_probe(gen):.2f}（出発点）",
              flush=True)

    for ep in range(start, epochs + 1):
        t0 = time.perf_counter()
        logs: list[dict[str, float]] = []
        for b, (cond_idx, sched, _) in enumerate(loader):
            if max_batches and b >= max_batches:
                break
            logs.append(train_step(gen, disc, opt_g, opt_d, cfg, cond_idx.to(device), sched.to(device), rng))
        mean = {k: float(np.mean([r[k] for r in logs])) for k in logs[0]}
        show = ep == 1 or ep % SAVE_EVERY == 0 or ep == epochs
        vn = cg.val_nll(gen, val_loader) if show else math.nan
        sw = rc.switch_probe(gen) if show else math.nan
        sec = time.perf_counter() - t0
        for key, val in (("epoch", ep), *mean.items(), ("val_nll", vn), ("switch", sw), ("sec", sec)):
            history[key].append(float(val))
        if show:
            print(f"epoch {ep:4d} | nll {mean['nll']:.4f} | d_loss {mean['d_loss']:.4f} | g_pf {mean['g_pf']:.4f} | "
                  f"D(tf) {mean['d_tf']:.3f} | D(fr) {mean['d_fr']:.3f} | val_nll {vn:.4f} | switch {sw:.2f} | "
                  f"{sec:.2f}s", flush=True)
        if save and (ep % SAVE_EVERY == 0 or ep == epochs):
            save_state(latest, gen, disc, opt_g, opt_d, rng, cfg, seed, ep, history)
    if save:
        final = ckpt_path(cfg, seed)
        save_state(final, gen, disc, opt_g, opt_d, rng, cfg, seed, epochs, history)
        print(f"saved {final}", flush=True)
    return gen.eval(), disc, history


def measure(cfg: PFConfig, device: str, epochs: int = 2) -> None:
    """保存せずに数 epoch 回し、1 epoch の時間を出す"""
    _, _, hist = train(cfg, epochs=epochs, device=device, save=False)
    print(f"[measure] device={device} threads={torch.get_num_threads()} 1 epoch {np.mean(hist['sec']):.2f} 秒 "
          f"→ {EPOCHS} epoch で {np.mean(hist['sec']) * EPOCHS / 3600:.2f} 時間", flush=True)


def smoke(device: str = DEVICE) -> None:
    """2 ミニバッチ × 2 epoch を回し、損失が有限であることを確かめる（保存しない）"""
    _, _, hist = train(epochs=2, device=device, save=False, max_batches=2)
    assert all(np.isfinite(hist[k]).all() for k in ("nll", "d_loss", "g_pf")), hist
    print("smoke OK", flush=True)


def main() -> None:
    """CLI"""
    ap = argparse.ArgumentParser(description="P07 Professor Forcing の事前学習")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--pf-weight", type=float, default=PFConfig.pf_weight)
    ap.add_argument("--device", choices=("cpu", "cuda", "mps"), default=DEVICE)
    ap.add_argument("--threads", type=int, default=0, help="CPU の計算のスレッド数。0 なら torch の既定")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--measure", action="store_true")
    args = ap.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    cfg = PFConfig(pf_weight=args.pf_weight)
    if args.smoke:
        smoke(args.device)
    elif args.measure:
        measure(cfg, args.device)
    else:
        train(cfg, epochs=args.epochs, seed=args.seed, device=args.device, resume=args.resume)


if __name__ == "__main__":
    main()
