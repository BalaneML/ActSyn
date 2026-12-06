"""
plot_attention.py
=================
P06 Attention RNN の注意の重みを保存し、図にする

学習済みのモデルで 28 群 × n 本を生成し（model.sample_with_attention）、注意の重み α_{t,j} を群ごとに平均して保存する。
図は、全群の平均（頭も平均）の 96 × 96 の行列（色の上限は対角より下の値の 99% 点）と、各スロット t が平均して何スロット前を見ているか（Σ_j α_{t,j}·(t − j)）の 2 枚。

★注意の重みは、出力を作るときにどのスロットの隠れ状態を混ぜたかの記録である。どの過去の活動が原因で今の活動が
  決まったか（因果的な重要度）を表すものではない（P06 §7）。図の読み方もその範囲にとどめる。

```mermaid
flowchart LR
    CK["am.load_model(am.ckpt_path(cfg, seed))"] --> SA["am.sample_with_attention(model, cond, generator)<br/>acts (B, 96)・att (B, heads, 96, 96)"]
    SA --> MEAN["群ごとに平均 → alpha_mean (28, heads, 96, 96)"]
    MEAN --> NPZ["outputs/generated/attn_{cell}{tag}{suffix}_attention.npz"]
    MEAN --> FIG["figures/attention_{cell}{tag}{suffix}.png"]
```

使い方:
    .venv/bin/python src/models/AttentionRNN/plot_attention.py --cell lstm --seed 42
    .venv/bin/python src/models/AttentionRNN/plot_attention.py --cell gru --attention dot --n 64
"""
import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
OUT_DIR = REPO_ROOT / "outputs" / "generated"
FIG_DIR = HERE / "figures"


def _load(name: str, path: Path) -> Any:
    """sys.modules に一意名で載せる"""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


am: Any = _load("attention_rnn_model", HERE / "model.py")
sm: Any = am.sm


def group_attention(model: Any, n_per_group: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """28 群 × n_per_group 本を生成し、群ごとの注意の重みの平均を返す

    Args:
        model: 学習済みの am.AttentionScheduler
        n_per_group: 群あたりの本数
        seed: 生成の乱数の種

    Returns:
        (alpha_mean (28, heads, 96, 96), acts (28, n_per_group, 96))
    """
    grid = torch.as_tensor(sm.cond_grid(), dtype=torch.long)
    gen = torch.Generator().manual_seed(seed)
    means, acts = [], []
    for d in range(sm.D_GROUPS):
        cond = grid[d].repeat(n_per_group, 1)
        a, att = am.sample_with_attention(model, cond, gen)
        means.append(att.mean(0).numpy())
        acts.append(a.numpy())
    return np.stack(means), np.stack(acts)


def plot(alpha_mean: np.ndarray, title: str, path: Path) -> None:
    """全群・全頭の平均の注意の行列と、平均の参照距離を 1 枚に描く

    Args:
        alpha_mean: (28, heads, 96, 96)
        title: 図の題
        path: 保存先
    """
    mat = alpha_mean.mean(axis=(0, 1))                                          # (96, 96)
    t = np.arange(mat.shape[0])
    lag = (mat * (t[:, None] - t[None, :])).sum(1) / 4.0                        # 時間
    hours = [f"{(4 + h) % 24:02d}" for h in range(0, 24, 4)]
    ticks = np.arange(0, 96, 16)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    lower = mat[np.tril_indices_from(mat, k=-1)]
    vmax = float(np.quantile(lower, 0.99))            # スロット 0 付近の大きな値で色が潰れないように、上限を 99% 点にする
    im = axes[0].imshow(mat, cmap="viridis", origin="upper", vmin=0.0, vmax=vmax)
    axes[0].set_xticks(ticks, hours)
    axes[0].set_yticks(ticks, hours)
    axes[0].set_xlabel("参照されたスロット j（時刻）")
    axes[0].set_ylabel("出力するスロット t（時刻）")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    axes[1].plot(t, lag)
    axes[1].set_xticks(ticks, hours)
    axes[1].set_xlabel("出力するスロット t（時刻）")
    axes[1].set_ylabel("平均の参照距離（時間）")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """CLI"""
    ap = argparse.ArgumentParser(description="P06 Attention RNN の注意の重みの保存と図")
    ap.add_argument("--cell", choices=am.CELLS, default="lstm")
    ap.add_argument("--attention", choices=am.ATTENTIONS, default="additive")
    ap.add_argument("--seed", type=int, default=am.SEED)
    ap.add_argument("--n", type=int, default=32, help="群あたりの本数")
    ap.add_argument("--pool-seed", type=int, default=12345)
    args = ap.parse_args()
    plt.rcParams["font.family"] = ["Hiragino Sans", "Noto Sans CJK JP", "DejaVu Sans"]
    cfg = am.AttnConfig(cell=args.cell, attention=args.attention)
    model = am.load_model(am.ckpt_path(cfg, args.seed))
    alpha_mean, acts = group_attention(model, args.n, args.pool_seed)
    stem = am.ckpt_path(cfg, args.seed).stem
    npz = OUT_DIR / f"{stem}_attention.npz"
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, alpha_mean=alpha_mean, acts=acts, cond_grid=sm.cond_grid())
    print(f"saved {npz}")
    fig = FIG_DIR / f"attention_{stem.removeprefix('attn_')}.png"
    plot(alpha_mean, f"Attention-{args.cell.upper()}（{args.attention}）", fig)
    print(f"saved {fig}")


if __name__ == "__main__":
    main()
