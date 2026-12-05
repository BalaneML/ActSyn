"""
stage2_adapter.py
=================
P02 C-RNN-GAN を共通の Stage 2（src/models/Stage2_Common/stage2_common.py）に載せる Stage2Adapter

P02 §3 の基本設定どおり、Stage 2 では識別器の勾配を生成器に流さない。リハーサルは最尤の交差エントロピー
（LSTM の lm.batch_loss と同じ足し方）で、識別器は読み込まず更新もしない。
雑音 z はアダプタが持つ torch.Generator から引き、その状態を ckpt に入れて再開でも同じ z を引く。

```mermaid
flowchart LR
    B["build(name, seed, device)"] --> L["cg.load_generator(cg.ckpt_path(CRNNGANConfig(), seed, 'final'))"]
    L --> A["CRNNGANAdapter(gen, seed)"]
    A -- "sample_relaxed" --> Y["gen.rollout(cond, generator, tau).y → (B, 12, 96)"]
    A -- "rehearsal_loss" --> R["cg.nll(gen, cond, sched, z_rng)"]
```

使い方:
    .venv/bin/python src/models/Stage2_Common/stage2_common.py --model crnngan --seed 42
"""
import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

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
cg: Any = _load("crnngan_model", HERE / "model.py")

IntArr = npt.NDArray[np.int64]
NAMES: tuple[str, ...] = ("crnngan",)


class CRNNGANAdapter(s2c.Stage2Adapter):
    """C-RNN-GAN の Stage2Adapter

    Attributes:
        name: crnngan
        model: 生成器 rc.RCGANGenerator（Stage 1b の最終 epoch）
        seed: Pre-trained の種
        z_rng: リハーサルの雑音 z を引く CPU の torch.Generator
    """

    def __init__(self, gen: Any, seed: int) -> None:
        """
        Args:
            gen: Stage 1b の最終 epoch の生成器
            seed: Pre-trained の種
        """
        self.name = "crnngan"
        self.model = gen
        self.seed = seed
        self.z_rng = torch.Generator().manual_seed(seed + 2)

    def stage1_tag(self) -> str:
        """Pre-trained の構成の印（既定 _dh64x2_zs16_h64）"""
        return f"{cg.CRNNGANConfig().tag()}_zs{cg.GEN_CFG.z_step_dim}_h{cg.GEN_CFG.hidden}"

    def sample_relaxed(self, cond_idx: torch.Tensor, generator: torch.Generator, tau: float) -> torch.Tensor:
        """96 スロットを順に引く（前向きは硬い one-hot、後ろ向きは Gumbel-softmax の微分）"""
        return self.model.rollout(cond_idx, generator, tau).y.permute(0, 2, 1)

    def rehearsal_loss(self, cond_idx: torch.Tensor, sched: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """teacher forcing の交差エントロピー（重みなし、1 スロットあたりの nats）。識別器は使わない"""
        del weight
        return cg.nll(self.model, cond_idx, sched, self.z_rng)

    def group_pool(self, n_per_group: int, seed: int) -> IntArr:
        """評価のプール (28, n_per_group, 96)（温度 1 の祖先サンプリング）"""
        return cg.rc.group_pool(self.model, n_per_group, seed)

    def extra_state_dict(self) -> dict[str, Any]:
        """再開に要る z_rng の状態"""
        return {"z_rng": self.z_rng.get_state()}

    def load_extra_state_dict(self, state: dict[str, Any]) -> None:
        """extra_state_dict の逆"""
        self.z_rng.set_state(state["z_rng"])

    def config(self) -> dict[str, Any]:
        """ckpt の config に書く情報（Stage 1b の ckpt の名前）"""
        return {"stage1_ckpt": cg.ckpt_path(cg.CRNNGANConfig(), self.seed, "final").name,
                "rehearsal": "nll"}


def build(name: str, seed: int, device: str) -> CRNNGANAdapter:
    """Stage 1b の最終 epoch を載せた adapter を作る

    Raises:
        ValueError: name が NAMES に無いとき
        FileNotFoundError: Stage 1b の ckpt が無いとき
    """
    if name not in NAMES:
        raise ValueError(f"name は {NAMES} のどれか: {name}")
    path = cg.ckpt_path(cg.CRNNGANConfig(), seed, "final")
    if not path.exists():
        raise FileNotFoundError(f"{path} が無い。先に src/models/CRNNGAN/model.py --seed {seed} で Stage 1b を学習する")
    gen, _ = cg.load_generator(path, device)
    return CRNNGANAdapter(gen, seed)
