"""
stage2_adapter.py
=================
P03 TimeGAN を共通の Stage 2（src/models/Stage2_Common/stage2_common.py）に載せる Stage2Adapter

P03 §5 の比較 D・E を、登録名 2 つで分ける（C は Stage 1 のまま、E0 の採点で読む）。

| 登録名 | 比較 | リハーサル L_pretraining |
| --- | --- | --- |
| timegan | D. TimeGAN + Aggregate Loss | G_loss_U + γ·G_loss_U_e + 100·G_loss_V（Stage 1 段 3 の G_loss から教師ありの項を除いたもの） |
| timegan_sup | E. TimeGAN + Aggregate Loss + Supervised Loss | 上に 100·√G_loss_S を足したもの（Stage 1 段 3 の G_loss そのもの） |

- 更新するのは Generator・Supervisor だけ。Embedder・Recovery・Discriminator は Stage 2 の optimizer に入れない。
  集計は Recovery の出力から引いた硬い one-hot で、勾配は Recovery を通って Supervisor・Generator に届く（計算グラフは切らない）
- Discriminator は auxiliary_step で自分の Adam が ATUS の学習分割で学習を続ける（GAN・RCGAN の adapter と同じ扱い）。
  更新するのは Stage 1 と同じく D_loss > 0.15 のときだけ
- 雑音 z はアダプタが持つ torch.Generator から引き、その状態を ckpt に入れて再開でも同じ z を引く

```mermaid
flowchart LR
    B["build(name, seed, device)"] --> L["tg.load_model(tg.ckpt_path(seed))"]
    L --> A["TimeGANAdapter(model, opt_d, use_sup)"]
    A -- "sample_relaxed" --> Y["model.sample: z → generator → supervisor → recovery → gumbel_parts → (B, 12, 96)"]
    A -- "rehearsal_loss" --> R["tg.generator_losses(…, use_sup)['g_loss']"]
    A -- "auxiliary_step" --> D["tg.discriminator_loss → opt_d（D_loss > 0.15 のとき）"]
```

使い方:
    .venv/bin/python src/models/Stage2_Common/stage2_common.py --model timegan --seed 42
    .venv/bin/python src/models/Stage2_Common/stage2_common.py --model timegan_sup --seed 42
"""
import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
import torch.nn.functional as F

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
tg: Any = _load("timegan_model", HERE / "model.py")

IntArr = npt.NDArray[np.int64]
Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
USE_SUP: dict[str, bool] = {"timegan": False, "timegan_sup": True}
NAMES: tuple[str, ...] = tuple(USE_SUP)


class TimeGANAdapter(s2c.Stage2Adapter):
    """TimeGAN の Stage2Adapter

    Attributes:
        name: timegan / timegan_sup
        model: TimeGAN（5 つのネットワーク）
        seed: Pre-trained の種
        use_sup: リハーサルに 100·√G_loss_S を入れるか
        opt_d: Discriminator の Adam（Stage 1 の状態から続ける）
        z_rng: リハーサル・Discriminator の雑音 z を引く CPU の torch.Generator
    """

    def __init__(self, name: str, model: Any, opt_d_state: dict[str, Any] | None, seed: int) -> None:
        """
        Args:
            name: timegan / timegan_sup
            model: Stage 1 の最終 epoch の TimeGAN
            opt_d_state: Stage 1 の Discriminator の Adam の state_dict。None なら新しく作る
            seed: Pre-trained の種
        """
        self.name = name
        self.model = model
        self.seed = seed
        self.use_sup = USE_SUP[name]
        self.opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=tg.LR)
        if opt_d_state is not None:
            self.opt_d.load_state_dict(opt_d_state)
        self.z_rng = torch.Generator().manual_seed(seed + 2)

    def stage1_tag(self) -> str:
        """Pre-trained の構成の印（_h64）"""
        return f"_h{tg.HIDDEN}"

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Generator と Supervisor だけ（Embedder・Recovery・Discriminator は動かさない）"""
        return list(self.model.generator.parameters()) + list(self.model.supervisor.parameters())

    def sample_relaxed(self, cond_idx: torch.Tensor, generator: torch.Generator, tau: float) -> torch.Tensor:
        """z → Generator → Supervisor → Recovery → 硬い one-hot（後ろ向きは Gumbel-softmax の微分）, (B, 12, 96)"""
        return self.model.sample(cond_idx, generator, tau).permute(0, 2, 1)

    def rehearsal_loss(self, cond_idx: torch.Tensor, sched: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Stage 1 段 3 の G_loss（timegan は教師ありの項なし、timegan_sup はあり）。Discriminator に勾配を溜めない"""
        del weight
        x = F.one_hot(sched, tg.NUM_ACT).float()
        for p in self.model.discriminator.parameters():
            p.requires_grad_(False)
        try:
            z = self.model.noise(cond_idx.size(0), self.z_rng)
            return tg.generator_losses(self.model, x, cond_idx, z, use_sup=self.use_sup)["g_loss"]
        finally:
            for p in self.model.discriminator.parameters():
                p.requires_grad_(True)

    def auxiliary_step(self, next_batch: Callable[[], Batch]) -> dict[str, float]:
        """Discriminator を ATUS の次のミニバッチで 1 回（D_loss > 0.15 のとき）更新する"""
        cond_idx, sched, _ = next_batch()
        dev = self.model.recovery.out_proj.weight.device
        cond_idx, sched = cond_idx.to(dev), sched.to(dev)
        x = F.one_hot(sched, tg.NUM_ACT).float()
        d_loss = tg.discriminator_loss(self.model, x, cond_idx, self.model.noise(x.size(0), self.z_rng))
        trained = d_loss.item() > tg.D_THRESHOLD
        if trained:
            self.opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            self.opt_d.step()
        return {"d_loss": d_loss.item(), "d_trained": float(trained)}

    def group_pool(self, n_per_group: int, seed: int) -> IntArr:
        """評価のプール (28, n_per_group, 96)"""
        return tg.group_pool(self.model, n_per_group, seed)

    def extra_state_dict(self) -> dict[str, Any]:
        """再開に要る Discriminator・その Adam・z_rng（Embedder・Recovery は動かないが、そろえて保存する）"""
        return {"model_full": self.model.state_dict(), "opt_d": self.opt_d.state_dict(),
                "z_rng": self.z_rng.get_state()}

    def load_extra_state_dict(self, state: dict[str, Any]) -> None:
        """extra_state_dict の逆"""
        self.model.load_state_dict(state["model_full"])
        self.opt_d.load_state_dict(state["opt_d"])
        self.z_rng.set_state(state["z_rng"])

    def config(self) -> dict[str, Any]:
        """ckpt の config に書く情報"""
        return {"stage1_ckpt": tg.ckpt_path(self.seed).name, "use_sup": self.use_sup}


def build(name: str, seed: int, device: str) -> TimeGANAdapter:
    """Stage 1 の最終 epoch を載せた adapter を作る

    Raises:
        ValueError: name が NAMES に無いとき
        FileNotFoundError: Stage 1 の ckpt が無いとき
    """
    if name not in NAMES:
        raise ValueError(f"name は {NAMES} のどれか: {name}")
    path = tg.ckpt_path(seed)
    if not path.exists():
        raise FileNotFoundError(f"{path} が無い。先に src/models/TimeGAN/model.py --seed {seed} で Stage 1 を学習する")
    model, ckpt = tg.load_model(path, device)
    return TimeGANAdapter(name, model, ckpt["opts"]["d"], seed)
