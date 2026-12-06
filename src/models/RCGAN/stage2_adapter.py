"""
stage2_adapter.py
=================
P01 RCGAN を共通の Stage 2（src/models/Stage2_Common/stage2_common.py）に載せる Stage2Adapter

GAN_Minimal/stage2_adapter.py と同じ形。違いは生成器と critic が再帰型（model.py）であることだけ。
更新するのは生成器だけで、critic は auxiliary_step で自分の optimizer が ATUS で学習を続ける（2026-10-29 の決定と同じ）。
登録するのは条件ありの RCGAN（比較 C）だけ。条件なしの RGAN（比較 B）は群ごとの A* に合わせられないので Stage 2 に載せない
（2026-12-05 ユーザー決定）。

```mermaid
flowchart LR
    B["build(name, seed, device)"] --> L["rc.load_ckpt(rc.ckpt_path(RCGANConfig(), seed, variant))"]
    L --> A["RCGANAdapter(gen, critic, critic_optimizer)"]
    A -- "sample_relaxed" --> Y["rc.generate(gen, cond, gumbel).y → (B, 12, 96)"]
    A -- "rehearsal_loss" --> R["rc.generator_loss = −mean D(G(z, c))"]
    A -- "auxiliary_step" --> C["rc.critic_step × N_CRITIC（ATUS の次のミニバッチ）"]
```

使い方:
    .venv/bin/python src/models/Stage2_Common/stage2_common.py --model rcgan_final --seed 42
"""
import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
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
rc: Any = _load("rcgan_model", HERE / "model.py")

IntArr = npt.NDArray[np.int64]
Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
NAME_HEAD = "rcgan"
# 登録名 → (Stage 1 の構成, ckpt の種類)。rcgan_ch64 は critic の幅 64 の最終 epoch（2026-12-06 ユーザー決定。
# 既定の幅 128 は切替 52.8 回に崩れ、幅 64 は 15.1 回に収まった）。
# P04 の損失の比較（bce・wgan）は critic の幅 128・64 の 4 本とも最終 epoch から Stage 2 を回す（2026-12-06 ユーザー決定）
P04_LOSSES: tuple[str, ...] = ("bce", "wgan")
P04_WIDTHS: tuple[int, ...] = (128, 64)
CONFIGS: dict[str, tuple[Any, str]] = {
    **{f"{NAME_HEAD}_{v}": (rc.RCGANConfig(), v) for v in rc.gg.VARIANTS},
    f"{NAME_HEAD}_ch64": (rc.RCGANConfig(critic_hidden=64), "final"),
    **{f"{NAME_HEAD}_{loss}_ch{w}": (rc.RCGANConfig(critic_hidden=w, loss=loss), "final")
       for loss in P04_LOSSES for w in P04_WIDTHS},
}
# rcgan_final / rcgan_valbest / rcgan_ch64 / rcgan_{bce,wgan}_ch{128,64}
NAMES: tuple[str, ...] = tuple(CONFIGS)


class RCGANAdapter(s2c.Stage2Adapter):
    """RCGAN の Stage2Adapter

    Attributes:
        name: NAMES のどれか（rcgan_final / rcgan_valbest / rcgan_ch64 / rcgan_{bce,wgan}_ch{128,64}）
        model: 生成器 rc.RCGANGenerator
        critic: rc.RCGANCritic
        opt_d: critic の Adam（Stage 1 の状態から続ける）
        seed: Pre-trained の種
        variant: final / valbest
    """

    def __init__(self, gen: Any, critic: Any, critic_optimizer: dict[str, Any], variant: str, seed: int,
                 name: str = "") -> None:
        """
        Args:
            gen: Pre-trained の生成器
            critic: Pre-trained の critic
            critic_optimizer: Stage 1 の critic の optimizer の state_dict
            variant: final / valbest
            seed: Pre-trained の種
        """
        self.name = name or f"{NAME_HEAD}_{variant}"
        self.model = gen
        self.critic = critic
        self.opt_d = rc.make_optimizer(critic.parameters(), critic.cfg, "critic")
        self.opt_d.load_state_dict(critic_optimizer)
        self.variant = variant
        self.seed = seed

    def stage1_tag(self) -> str:
        """Pre-trained の構成の印（_zs16_h64_ch128）"""
        return self.model.cfg.tag()

    def sample_relaxed(self, cond_idx: torch.Tensor, generator: torch.Generator, tau: float) -> torch.Tensor:
        """96 スロットを順に引く。前向きは硬い one-hot、勾配は引いた標本の履歴を通る, (B, 12, 96)"""
        return rc.generate(self.model, cond_idx, generator, tau).y.permute(0, 2, 1).contiguous()

    def rehearsal_loss(self, cond_idx: torch.Tensor, sched: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """生成器の損失 −mean D(G(z, c))（Stage 1 と同じ。sched・weight は使わない）"""
        del sched, weight
        return rc.generator_loss(self.model, self.critic, cond_idx)

    def auxiliary_step(self, next_batch: Callable[[], Batch]) -> dict[str, float]:
        """critic を N_CRITIC 回更新する（実データはリハーサルと同じ並びから取る）

        Returns:
            最後の更新の記録 {"critic_loss_d", "critic_w_est", "critic_gp"}
        """
        dev = next(self.model.parameters()).device
        self.critic.train()
        log: dict[str, float] = {}
        for _ in range(self.critic.cfg.critic_steps):
            cond_idx, sched, _ = next_batch()
            log = rc.critic_step(self.model, self.critic, self.opt_d, cond_idx.to(dev), sched.to(dev))
        return {f"critic_{k}": v for k, v in log.items()}

    def extra_state_dict(self) -> dict[str, Any]:
        """critic の重みと optimizer（再開に要る）"""
        return {"critic": self.critic.state_dict(), "critic_optimizer": self.opt_d.state_dict()}

    def load_extra_state_dict(self, state: dict[str, Any]) -> None:
        """extra_state_dict の逆"""
        self.critic.load_state_dict(state["critic"])
        self.opt_d.load_state_dict(state["critic_optimizer"])

    def val_loss(self, loader: DataLoader) -> float:
        """val の Wasserstein 推定（雑音を固定。Stage 1 の val と同じ定義）"""
        return rc.val_wasserstein(self.model, self.critic, loader)

    def group_pool(self, n_per_group: int, seed: int) -> IntArr:
        """評価のプール (28, n_per_group, 96)"""
        return rc.group_pool(self.model, n_per_group, seed)

    def config(self) -> dict[str, Any]:
        """ckpt の config に書く情報（Pre-trained の ckpt の名前と critic の更新回数）"""
        path = rc.ckpt_path(self.model.cfg, self.seed, self.variant)
        return {"stage1_ckpt": path.name, "n_critic": self.critic.cfg.critic_steps}


def build(name: str, seed: int, device: str) -> RCGANAdapter:
    """Pre-trained を載せた adapter を作る（構成は CONFIGS[name]。損失の種類は ckpt の構成から復元される）

    Raises:
        ValueError: name が NAMES に無いとき
        FileNotFoundError: Pre-trained の ckpt が無いとき
    """
    if name not in NAMES:
        raise ValueError(f"name は {NAMES} のどれか: {name}")
    cfg, variant = CONFIGS[name]
    path = rc.ckpt_path(cfg, seed, variant)
    if not path.exists():
        raise FileNotFoundError(f"{path} が無い。先に src/models/RCGAN/model.py --seed {seed} で Stage 1 を学習する")
    gen, critic, critic_optimizer = rc.load_ckpt(path, device)
    return RCGANAdapter(gen, critic, critic_optimizer, variant, seed, name)
