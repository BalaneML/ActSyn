"""
stage2_adapter.py
=================
P06 Attention RNN を共通の Stage 2（src/models/Stage2_Common/stage2_common.py）に載せる Stage2Adapter

LSTM・GRU の adapter（LSTM_Aggregate/stage2_adapter.py）と同じ関数で、L_fine = L_agg + λ·L_pretraining を回す。

    sample_relaxed = s2.sample_soft（96 スロットを順に straight-through Gumbel で引く。注意の keys にも勾配が通る）
    sample_relaxed_probs = 同じ標本と softmax(logits)（--agg-rate prob 用、2026-12-07）
    rehearsal_loss = lm.batch_loss（teacher forcing の交差エントロピー、重みなし。Stage 1 と同じ損失）
    group_pool     = lm.group_pool（評価のプール。温度 1 の祖先サンプリング）

| 登録名 | 再帰の層 | 注意 |
| --- | --- | --- |
| attn_lstm / attn_gru | LSTM / GRU | additive（既定） |
| attn_lstm_dot / attn_gru_dot | LSTM / GRU | dot |
| attn_lstm_multihead / attn_gru_multihead | LSTM / GRU | multihead（4 頭） |

```mermaid
flowchart LR
    B["build(name, seed, device)"] --> L["am.load_model(am.ckpt_path(config_of(name), seed))"]
    L --> A["AttentionAdapter(name, model, seed)"]
    A -- "sample_relaxed" --> S["s2.sample_soft(model, cond_idx, generator, tau, 0)<br/>y (B, 12, 96)"]
    A -- "sample_relaxed_probs" --> SP["s2.sample_soft(...) の y と softmax(logits)<br/>(y, probs) どちらも (B, 12, 96)"]
    A -- "rehearsal_loss" --> R["lm.batch_loss(model, cond_idx, sched, weight)"]
    A -- "group_pool" --> G["lm.group_pool(model, n_per_group, seed)"]
```
"""
import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

HERE = Path(__file__).resolve().parent
COMMON_PATH = HERE.parents[0] / "Stage2_Common" / "stage2_common.py"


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


s2c: Any = _load("stage2_common", COMMON_PATH)
am: Any = _load("attention_rnn_model", HERE / "model.py")
s2: Any = _load("lstm_stage2_agg", HERE.parents[0] / "LSTM_Aggregate" / "stage2_agg.py")
lm: Any = am.lm

IntArr = npt.NDArray[np.int64]
NAMES: tuple[str, ...] = tuple(f"attn_{cell}{'' if att == 'additive' else '_' + att}"
                               for att in am.ATTENTIONS for cell in am.CELLS)
BPTT = 0                                         # 履歴の勾配を切らない（LSTM・GRU と同じ）


def config_of(name: str) -> Any:
    """登録名から構成 am.AttnConfig を作る

    Raises:
        ValueError: name が NAMES に無いとき
    """
    if name not in NAMES:
        raise ValueError(f"name は {NAMES} のどれか: {name}")
    parts = name.split("_")
    return am.AttnConfig(cell=parts[1], attention=parts[2] if len(parts) > 2 else "additive")


class AttentionAdapter(s2c.Stage2Adapter):
    """Attention-LSTM / Attention-GRU の Stage2Adapter

    Attributes:
        name: 登録名
        model: am.AttentionScheduler
        seed: Pre-trained の種
    """

    def __init__(self, name: str, model: Any, seed: int) -> None:
        """
        Args:
            name: 登録名
            model: Pre-trained のモデル
            seed: Pre-trained の種
        """
        self.name = name
        self.model = model
        self.seed = seed

    def stage1_tag(self) -> str:
        """Pre-trained の構成の印（例: _additive_h64_wd0.01）"""
        return self.model.cfg.tag()

    def sample_relaxed(self, cond_idx: torch.Tensor, generator: torch.Generator, tau: float) -> torch.Tensor:
        """96 スロットを順に引く。勾配は再帰の層の状態と注意の keys の両方を通る"""
        y, _, _ = s2.sample_soft(self.model, cond_idx, generator, tau, BPTT)
        return y

    def sample_relaxed_probs(self, cond_idx: torch.Tensor, generator: torch.Generator,
                             tau: float) -> tuple[torch.Tensor, torch.Tensor]:
        """sample_relaxed と同じ標本と、その履歴の上の予測確率 softmax(logits)（agg_rate = prob 用）

        Returns:
            (y (B, 12, 96), probs (B, 12, 96))。probs の勾配は logits と、それまでに引いた履歴の両方を通る
        """
        y, _, logits = s2.sample_soft(self.model, cond_idx, generator, tau, BPTT)      # logits (B, 96, 12)
        return y, torch.softmax(logits, dim=-1).permute(0, 2, 1)

    def rehearsal_loss(self, cond_idx: torch.Tensor, sched: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """teacher forcing の交差エントロピー（重みなし、1 スロットあたりの nats）"""
        return lm.batch_loss(self.model, cond_idx, sched, weight)

    def group_pool(self, n_per_group: int, seed: int) -> IntArr:
        """評価のプール (28, n_per_group, 96)"""
        return lm.group_pool(self.model, n_per_group, seed=seed)

    def config(self) -> dict[str, Any]:
        """ckpt の config に書く情報"""
        return {"stage1_ckpt": am.ckpt_path(self.model.cfg, self.seed).name, "bptt": BPTT,
                "params": am.count_params(self.model)}


def build(name: str, seed: int, device: str) -> AttentionAdapter:
    """Pre-trained を載せた adapter を作る

    Args:
        name: 登録名（NAMES のどれか）
        seed: Pre-trained の種
        device: 載せる計算場所

    Returns:
        adapter
    """
    model = am.load_model(am.ckpt_path(config_of(name), seed), device)
    return AttentionAdapter(name, model, seed)
