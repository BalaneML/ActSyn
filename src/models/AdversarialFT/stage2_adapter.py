"""
stage2_adapter.py
=================
P07 敵対的損失つきの Fine-tuning を共通の Stage 2（src/models/Stage2_Common/stage2_common.py）に載せる Stage2Adapter

生成器の損失は L_G = L_agg + λ·L_pre + γ·L_adv。L_pre（共通の Stage 2 の L_reh）は全構成で最尤の交差エントロピー。
登録名は advft_{始め方}_{敵対的損失}:

| 登録名 | 始め方（P07 Stage 2 の出口） | L_adv | 識別器の更新 | P07 の比較 |
| --- | --- | --- | --- | --- |
| advft_lstm_none | LSTM の Pre-trained を写した生成器（z_proj = 0） | なし | なし | A（現在の Fine-tuning、生成器の形だけそろえた対照） |
| advft_gan_none | P02 の敵対的学習の最終 epoch | なし | なし | B（§3 の A） |
| advft_gan_adv | 同上 | −log D(G(z, c))（P02 の識別器） | ATUS の実データと生成物で続ける | C（§3 の B） |
| advft_gan_fm | 同上 | 識別器の特徴のバッチ平均の差の 2 乗 | 止める（固定） | §3 の C |
| advft_pf_none | Professor Forcing の最終 epoch | なし | なし | D の γ = 0 |
| advft_pf_pf | 同上 | −log D(h_fr)（隠れ状態の識別器） | teacher forcing と free-running で続ける | D（§3 の D） |

★識別器の real は ATUS の実データ（adv・fm）か、ATUS の実データで teacher forcing した隠れ状態（pf）だけ。
  日本の個票は使わない（P07 §3）。生成物の条件はリハーサルと同じ ATUS のミニバッチの条件
★γ > 0 は L_adv を持つ 3 つ（adv・fm・pf）だけ、γ = 0 は none の 3 つだけで回せる（共通の Stage 2 が確かめる）

```mermaid
flowchart LR
    B["build(name, seed, device)"] --> ST{"CONFIGS[name] の始め方"}
    ST -- lstm --> G1["cg.generator_from_lstm(seed)"]
    ST -- gan --> G2["cg.load_generator(cg.ckpt_path(CRNNGANConfig(), seed, 'final'))<br/>＋ cg.BiLSTMDiscriminator"]
    ST -- pf --> G3["am.load_pf(am.ckpt_path(PFConfig(), seed))<br/>＋ am.PFDiscriminator"]
    G1 --> A["AdversarialFTAdapter"]
    G2 --> A
    G3 --> A
    A -- "rehearsal_loss" --> R["cg.nll(gen, cond, sched, z_rng)"]
    A -- "auxiliary_step（adv・pf）" --> D["識別器を 1 回更新（ATUS の次のミニバッチ）"]
    A -- "adversarial_loss（adv・fm・pf）" --> L["L_adv（リハーサルと同じミニバッチ）"]
```

使い方:
    .venv/bin/python src/models/Stage2_Common/stage2_common.py --model advft_gan_none --seed 42 --resume
    .venv/bin/python src/models/Stage2_Common/stage2_common.py --model advft_gan_adv --gamma 0.01 --seed 42 --resume
"""
import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent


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


s2c: Any = _load("stage2_common", HERE.parent / "Stage2_Common" / "stage2_common.py")
am: Any = _load("adversarial_ft_model", HERE / "model.py")
cg: Any = am.cg

IntArr = npt.NDArray[np.int64]
Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
Start = Literal["lstm", "gan", "pf"]
Mode = Literal["none", "adv", "fm", "pf"]
# 登録名 → (始め方, 敵対的損失)
CONFIGS: dict[str, tuple[Start, Mode]] = {
    "advft_lstm_none": ("lstm", "none"),
    "advft_gan_none": ("gan", "none"),
    "advft_gan_adv": ("gan", "adv"),
    "advft_gan_fm": ("gan", "fm"),
    "advft_pf_none": ("pf", "none"),
    "advft_pf_pf": ("pf", "pf"),
}
NAMES: tuple[str, ...] = tuple(CONFIGS)


def stage1_ckpt(start: Start, seed: int) -> Path | None:
    """始め方ごとの P07 Stage 2（敵対的な事前学習）の ckpt。lstm は LSTM の Pre-trained を写すので None"""
    if start == "gan":
        return cg.ckpt_path(cg.CRNNGANConfig(), seed, "final")
    if start == "pf":
        return am.ckpt_path(am.PFConfig(), seed)
    return None


def stage1_tag_of(start: Start) -> str:
    """始め方の構成の印（保存名に入る。lstm は _zs16_h64、gan は _dh64x2_zs16_h64、pf は _pfdh64x2_zs16_h64）"""
    gen_tag = f"_zs{cg.GEN_CFG.z_step_dim}_h{cg.GEN_CFG.hidden}"
    if start == "gan":
        return f"{cg.CRNNGANConfig().tag()}{gen_tag}"
    if start == "pf":
        return f"_pf{am.PFConfig().tag().lstrip('_')}{gen_tag}"
    return gen_tag


class AdversarialFTAdapter(s2c.Stage2Adapter):
    """P07 の Stage2Adapter（6 つの登録名で共通）

    Attributes:
        name: 登録名（CONFIGS のキー）
        model: 生成器 rc.RCGANGenerator
        start: 始め方 lstm / gan / pf
        mode: 敵対的損失 none / adv / fm / pf
        disc: 識別器（adv・fm は cg.BiLSTMDiscriminator、pf は am.PFDiscriminator、none は None）
        opt_d: 識別器の Adam（adv・pf だけ。事前学習の状態から続ける）
        seed: Pre-trained の種
        z_rng: リハーサル（最尤）の雑音 z の CPU の torch.Generator
        adv_rng: 敵対的損失と識別器の更新で使う生成の乱数の CPU の torch.Generator
    """

    def __init__(self, name: str, gen: Any, disc: nn.Module | None, opt_d_state: dict[str, Any] | None,
                 seed: int) -> None:
        """
        Args:
            name: 登録名（CONFIGS のキー）
            gen: 生成器
            disc: 識別器（mode が none なら None でよい）
            opt_d_state: 事前学習の識別器の optimizer の state_dict（None なら新しく作った状態のまま）
            seed: Pre-trained の種

        Raises:
            ValueError: name が CONFIGS に無いとき、L_adv に要る識別器が無いとき
        """
        if name not in CONFIGS:
            raise ValueError(f"name は {NAMES} のどれか: {name}")
        self.name = name
        start, mode = CONFIGS[name]
        self.start: Start = start
        self.mode: Mode = mode
        self.uses_adversarial = self.mode != "none"
        self.model = gen
        self.seed = seed
        self.z_rng = torch.Generator().manual_seed(seed + 2)
        self.adv_rng = torch.Generator().manual_seed(seed + 3)
        self.disc = disc if self.uses_adversarial else None
        self.opt_d: torch.optim.Optimizer | None = None
        if self.uses_adversarial and self.disc is None:
            raise ValueError(f"{name} は識別器が要る")
        if self.disc is not None and self.mode in ("adv", "pf"):
            self.disc.train()
            self.opt_d = torch.optim.Adam(self.disc.parameters(), lr=am.LR, betas=am.BETAS)
            if opt_d_state is not None:
                self.opt_d.load_state_dict(opt_d_state)
        elif self.disc is not None:                      # fm: 識別器を固定する（dropout が無いので train のままでよい。
            self.disc.train()                            # cuDNN の LSTM は eval のままだと逆伝播できない）
            self.disc.requires_grad_(False)

    def stage1_tag(self) -> str:
        """始め方の構成の印（stage1_tag_of）"""
        return stage1_tag_of(self.start)

    def sample_relaxed(self, cond_idx: torch.Tensor, generator: torch.Generator, tau: float) -> torch.Tensor:
        """96 スロットを順に引く（前向きは硬い one-hot、後ろ向きは Gumbel-softmax の微分）, (B, 12, 96)"""
        return self.model.rollout(cond_idx, generator, tau).y.permute(0, 2, 1)

    def rehearsal_loss(self, cond_idx: torch.Tensor, sched: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """L_pre: teacher forcing の交差エントロピー（重みなし、1 スロットあたりの nats）"""
        del weight
        return cg.nll(self.model, cond_idx, sched, self.z_rng)

    def _disc(self) -> nn.Module:
        """識別器（None でないことを型の上でも確かめる）"""
        assert self.disc is not None
        return self.disc

    def auxiliary_step(self, next_batch: Callable[[], Batch]) -> dict[str, float]:
        """識別器を 1 回更新する（adv・pf だけ。実データは ATUS の次のミニバッチ）

        Note:
            1. adv: real = 実データの one-hot、fake = その条件で引いた 1 日の硬い one-hot（P02 の識別器の損失）
            2. pf: real = 実データで teacher forcing した隠れ状態、fake = free-running の隠れ状態
            3. 生成器の値は勾配なしで作る。識別器の勾配は先に消す（前の生成器の更新で溜まった分を含む）

        Returns:
            {"L_D", "d_real", "d_fake"}（none・fm は空）
        """
        if self.opt_d is None:
            return {}
        disc = self._disc()
        dev = next(self.model.parameters()).device
        cond_idx, sched, _ = next_batch()
        cond_idx, sched = cond_idx.to(dev), sched.to(dev)
        with torch.no_grad():
            if self.mode == "adv":
                real = F.one_hot(sched, am.NUM_ACT).float()
                fake = self.model.rollout(cond_idx, self.adv_rng, am.TAU).y
            else:
                real, _ = am.teacher_forced_hidden(self.model, cond_idx, sched, self.adv_rng)
                _, fake = am.rollout_with_hidden(self.model, cond_idx, self.adv_rng)
        if self.mode == "adv":
            ld_r, _ = cg.log_d(disc(real, cond_idx)[0])
            ld_f, l1md_f = cg.log_d(disc(fake, cond_idx)[0])
            d_loss = -(ld_r.mean() + l1md_f.mean())
            d_real, d_fake = float(ld_r.detach().exp().mean()), float(ld_f.detach().exp().mean())
        else:
            d_loss, d_real, d_fake = am.pf_d_loss(disc, real, fake, cond_idx)
        self.opt_d.zero_grad(set_to_none=True)
        d_loss.backward()
        nn.utils.clip_grad_norm_(disc.parameters(), am.GRAD_CLIP)
        self.opt_d.step()
        return {"L_D": float(d_loss.detach()), "d_real": d_real, "d_fake": d_fake}

    def adversarial_loss(self, cond_idx: torch.Tensor, sched: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        """L_adv（γ を掛ける前）。生成物はリハーサルと同じミニバッチの条件で引く

        Returns:
            (L_adv, {"d_fake_g": 生成器の更新の前の D(fake) の平均}（fm は {}）)

        Raises:
            ValueError: mode が none のとき
        """
        disc = self._disc()
        if self.mode == "adv":
            roll = self.model.rollout(cond_idx, self.adv_rng, am.TAU)
            ld_f, _ = cg.log_d(disc(roll.y, cond_idx)[0])
            return -ld_f.mean(), {"d_fake_g": float(ld_f.detach().exp().mean())}
        if self.mode == "fm":
            roll = self.model.rollout(cond_idx, self.adv_rng, am.TAU)
            with torch.no_grad():
                _, feats_r = disc(F.one_hot(sched, am.NUM_ACT).float(), cond_idx)
            _, feats_f = disc(roll.y, cond_idx)
            return (feats_r.mean(dim=0) - feats_f.mean(dim=0)).pow(2).mean(), {}
        if self.mode == "pf":
            _, h_fr = am.rollout_with_hidden(self.model, cond_idx, self.adv_rng)
            ld_f, _ = cg.log_d(disc(h_fr, cond_idx))
            return -ld_f.mean(), {"d_fake_g": float(ld_f.detach().exp().mean())}
        raise ValueError(f"{self.name} は敵対的損失を持たない")

    def val_loss(self, loader: DataLoader) -> float:
        """val の交差エントロピー（z は固定の種。cg.val_nll と同じ）"""
        return cg.val_nll(self.model, loader)

    def group_pool(self, n_per_group: int, seed: int) -> IntArr:
        """評価のプール (28, n_per_group, 96)（温度 1 の祖先サンプリング）"""
        return cg.rc.group_pool(self.model, n_per_group, seed)

    def extra_state_dict(self) -> dict[str, Any]:
        """再開に要る乱数・識別器・その optimizer"""
        state: dict[str, Any] = {"z_rng": self.z_rng.get_state(), "adv_rng": self.adv_rng.get_state()}
        if self.disc is not None:
            state["disc"] = self.disc.state_dict()
        if self.opt_d is not None:
            state["opt_d"] = self.opt_d.state_dict()
        return state

    def load_extra_state_dict(self, state: dict[str, Any]) -> None:
        """extra_state_dict の逆"""
        self.z_rng.set_state(state["z_rng"])
        self.adv_rng.set_state(state["adv_rng"])
        if self.disc is not None:
            self.disc.load_state_dict(state["disc"])
        if self.opt_d is not None:
            self.opt_d.load_state_dict(state["opt_d"])

    def config(self) -> dict[str, Any]:
        """ckpt の config に書く情報（始め方・敵対的損失・事前学習の ckpt の名前）"""
        path = stage1_ckpt(self.start, self.seed)
        return {"start": self.start, "adversarial": self.mode, "rehearsal": "nll",
                "stage1_ckpt": path.name if path is not None else cg.s2.stage1_ckpt(self.seed).name}


def build(name: str, seed: int, device: str) -> AdversarialFTAdapter:
    """始め方の ckpt を載せた adapter を作る

    Raises:
        ValueError: name が NAMES に無いとき
        FileNotFoundError: 事前学習の ckpt が無いとき
    """
    if name not in NAMES:
        raise ValueError(f"name は {NAMES} のどれか: {name}")
    start, mode = CONFIGS[name]
    if start == "lstm":
        return AdversarialFTAdapter(name, cg.generator_from_lstm(seed, device), None, None, seed)
    path = stage1_ckpt(start, seed)
    assert path is not None
    if not path.exists():
        how = (f"src/models/CRNNGAN/model.py --seed {seed}" if start == "gan"
               else f"src/models/AdversarialFT/model.py --seed {seed}")
        raise FileNotFoundError(f"{path} が無い。先に {how} で学習する")
    if start == "gan":
        gen, ck = cg.load_generator(path, device)
        if mode == "none":
            return AdversarialFTAdapter(name, gen, None, None, seed)
        disc = cg.BiLSTMDiscriminator(cg.CRNNGANConfig(**ck["config"]["crnngan_cfg"]))
        disc.load_state_dict(ck["disc"])
        return AdversarialFTAdapter(name, gen, disc.to(device), ck["opt_d"], seed)
    gen, pf_disc, ck = am.load_pf(path, device)
    if mode == "none":
        return AdversarialFTAdapter(name, gen, None, None, seed)
    return AdversarialFTAdapter(name, gen, pf_disc, ck["opt_d"], seed)
