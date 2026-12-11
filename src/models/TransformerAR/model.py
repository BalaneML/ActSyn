"""
model.py
========
P09: 自己回帰 Transformer（decoder-only、因果マスクつきの自己注意で次のスロットの活動を予測する条件付きモデル）の Stage 1

P06（AttentionRNN/model.py）と同じく、LSTM_Aggregate の学習・生成の関数（lm.train・lm.batch_loss・lm.sample・
lm.group_pool）と共通の Stage 2 の sample_soft をそのまま使い、網だけを Transformer に替えた。
目的は、提案手法 P08（Attn-LSTM ＋ L_agg^ω ＋ GNB α=0.3）の生成器を Transformer に置き換えられるかを確かめること。

構成（共通の約束事に合わせた決定事項）:
    - 入力: x_s = act_embed(a_{s−1}) + c_emb + time_input(s)。LSTMScheduler・AttentionScheduler の入力と同じ。
      位置の情報は学習型の時刻埋め込み（Embedding(96, H)）だけで、別の位置符号は足さない
    - 本体: Pre-LN の Transformer の層を layers 個。各層は
        x = x + attn(ln1(x))     因果的な多頭自己注意（スロット s は 0..s だけを見る）
        x = x + ffn(ln2(x))      Linear(H, ffn) → GELU → Linear(ffn, H)
    - 出力: logits = out_proj(final_ln(x))
    - dropout なし（共通の約束事）。学習は lm.train（重みなしの交差エントロピー・AdamW lr 1e-3・weight decay 0.01 は
      2 次元以上の重みだけ・早期終了 patience 30・val 最良）
    - 既定の大きさ: H = 64・2 層・4 頭・ffn 128（約 7.6 万パラメータ。LSTM 42,196・Attn-LSTM 54,612）

構造（teacher forcing の forward）:

```mermaid
flowchart LR
    PREV["a_prev (B, S)<br/>直前の活動（s=0 は BOS=12）"] --> EA["act_embed"]
    COND["cond_idx (B, 3)"] --> EC["embed_cond → c_emb (B, H)"]
    SLOT["slots = arange(S)"] --> TI["time_input（learned）"]
    EA --> X["x = 和 (B, S, H)"]
    EC --> X
    TI --> X
    X --> BL["blocks[0..layers−1]<br/>x + attn(ln1(x))（因果マスク）<br/>x + ffn(ln2(x))"]
    BL --> LN["final_ln"]
    LN --> OUT["out_proj → logits (B, S, 12)"]
```

生成（step_embedded、1 スロットずつ）では、各層の key・value を状態 KVState = (k_0, v_0, k_1, v_1, …)
（どれも (B, heads, s, d_head)）に貯め、新しいスロットの query がそれまでの全スロットを見る。
forward の同じスロットと同じ値になる（test_model.py で確かめる）。
★状態を 1 つのテンソルに積むと、1 歩ごとにキャッシュ全体の写しが 3 回できて Stage 2 が約 5 倍遅くなった（2026-12-12 の
計測）。tuple にして写しを torch.cat の 1 回にしている。

使い方:
    .venv/bin/python src/models/TransformerAR/model.py --smoke
    .venv/bin/python src/models/TransformerAR/model.py --seed 42 --threads 6
    .venv/bin/python src/models/TransformerAR/model.py --params            # パラメータ数の表

出力:
    outputs/checkpoints/tf_ar{構成}{接尾辞}.pt   val 最良の ckpt（config に学習曲線と構成）
        {構成} は TfConfig.tag()（既定は _d64_l2_h4_ff128_wd0.01）、{接尾辞} は種 42 なら空、それ以外は _s{seed}
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, TypeAlias

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[3]   # src/models/TransformerAR -> repo root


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


# 学習・生成の関数と値は LSTM のものを使う（比較の相手と条件を揃えるため。写し書きしない）
lm: Any = _load("lstm_aggregate_model", REPO_ROOT / "src" / "models" / "LSTM_Aggregate" / "model.py")
gm: Any = lm.gm
sm: Any = lm.sm

# ============================================================
# 1. 設定
# ============================================================
CKPT_DIR = REPO_ROOT / "outputs" / "checkpoints"
NUM_SLOTS: int = lm.NUM_SLOTS        # 96
NUM_ACT: int = lm.NUM_ACT            # 12
BOS: int = lm.BOS                    # 12
D_MODEL: int = lm.HIDDEN             # 64（LSTM・GRU・Attn-LSTM の隠れ状態の幅と同じ）
LAYERS = 2                           # Transformer の層の数
HEADS = 4                            # 注意の頭の数（D_MODEL を割り切る）
FFN = 128                            # FFN の中間の幅（D_MODEL の 2 倍）
WEIGHT_DECAY = 0.01                  # 比較の相手（共通の Stage 2 の LSTM・GRU・Attn-LSTM の Pre-trained）と同じ
TIME_ENC = "learned"                 # 比較の相手と同じ（共通の約束事）
SEED: int = lm.SEED                  # 42
DEVICE = "cpu"

# 生成の状態: 層ごとの key・value を並べた tuple (k_0, v_0, k_1, v_1, …)。どれも (B, heads, s, d_head)。
# tuple なので s2.detach_state（切り詰めた BPTT）がそのまま効く
KVState: TypeAlias = tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class TfConfig:
    """TransformerScheduler の構成

    Attributes:
        d_model: 埋め込みと各層の幅 H
        layers: Transformer の層の数
        heads: 注意の頭の数（d_model を割り切る）
        ffn: FFN の中間の幅
        weight_decay: AdamW の weight decay（2 次元以上の重みだけ）
    """

    d_model: int = D_MODEL
    layers: int = LAYERS
    heads: int = HEADS
    ffn: int = FFN
    weight_decay: float = WEIGHT_DECAY

    def tag(self) -> str:
        """保存名の構成の印（例: _d64_l2_h4_ff128_wd0.01）"""
        return f"_d{self.d_model}_l{self.layers}_h{self.heads}_ff{self.ffn}_wd{self.weight_decay:g}"


# ============================================================
# 2. Transformer の層
# ============================================================
class CausalSelfAttention(nn.Module):
    """因果的な多頭自己注意。スロット s の query は、スロット 0..s の key・value だけを見る

    Attributes:
        heads: 頭の数
        d_head: 1 つの頭の幅 = d_model / heads
        qkv: x を query・key・value に写す Linear(H, 3H)
        proj: 頭を連結した出力を H に戻す Linear(H, H)
    """

    def __init__(self, d_model: int, heads: int) -> None:
        """部品を作る

        Args:
            d_model: 幅 H
            heads: 頭の数。d_model を割り切ること

        Raises:
            ValueError: d_model が heads で割り切れないとき
        """
        super().__init__()
        if d_model % heads != 0:
            raise ValueError(f"d_model {d_model} は heads {heads} で割り切れること")
        self.heads = heads
        self.d_head = d_model // heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def _split_heads(self, t: torch.Tensor) -> torch.Tensor:
        """(B, S, H) -> (B, heads, S, d_head)"""
        b, s, _ = t.shape
        return t.view(b, s, self.heads, self.d_head).transpose(1, 2)

    def forward(self, x: torch.Tensor, past: tuple[torch.Tensor, torch.Tensor] | None = None
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """注意の出力と、この層の key・value（過去の分を含む）を返す

        Note:
            1. past = None（teacher forcing）: x の S スロットどうしに因果マスクを掛ける
            2. past あり（生成の 1 歩、x は 1 スロット）: query は過去の key・value と自分の分の全部を見る。
               過去のスロットは自分より前なので、マスクは要らない

        Args:
            x: (B, S, H)
            past: これまでのスロットの (key, value)、どちらも (B, heads, s, d_head)。None なら過去なし

        Returns:
            (出力 (B, S, H), key (B, heads, s + S, d_head), value (B, heads, s + S, d_head))
        """
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = self._split_heads(q), self._split_heads(k), self._split_heads(v)    # (B, heads, S, d_head)
        if past is None:
            ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
            ctx = F.scaled_dot_product_attention(q, k, v)
        b, _, s, _ = ctx.shape
        out = self.proj(ctx.transpose(1, 2).reshape(b, s, self.heads * self.d_head))
        return out, k, v


class TransformerBlock(nn.Module):
    """Pre-LN の Transformer の層: x + attn(ln1(x)) → x + ffn(ln2(x))

    Attributes:
        ln1: 注意の前の LayerNorm
        attn: 因果的な多頭自己注意
        ln2: FFN の前の LayerNorm
        ffn: Linear(H, ffn) → GELU → Linear(ffn, H)
    """

    def __init__(self, d_model: int, heads: int, ffn: int) -> None:
        """部品を作る

        Args:
            d_model: 幅 H
            heads: 頭の数
            ffn: FFN の中間の幅
        """
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, ffn), nn.GELU(), nn.Linear(ffn, d_model))

    def forward(self, x: torch.Tensor, past: tuple[torch.Tensor, torch.Tensor] | None = None
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """1 層ぶん進める

        Args:
            x: (B, S, H)
            past: この層のこれまでの (key, value)、どちらも (B, heads, s, d_head)。None なら過去なし

        Returns:
            (出力 (B, S, H), この層の key, value。どちらも (B, heads, s + S, d_head))
        """
        a, k, v = self.attn(self.ln1(x), past)
        x = x + a
        return x + self.ffn(self.ln2(x)), k, v


# ============================================================
# 3. モデル
# ============================================================
class TransformerScheduler(nn.Module):
    """条件付きの自己回帰モデル p_θ(a_s | a_<s, c, s)。因果マスクつきの Transformer（decoder-only）

    Note:
        1. 部品の作る順は act_embed・cond_embeds・cond_proj（LSTMScheduler と同じ）の後に blocks・final_ln・out_proj・
           time_input
        2. lm.train・lm.batch_loss・lm.sample・lm.group_pool と、共通の Stage 2 の sample_soft がそのまま使えるように、
           属性 hidden・num_layers・time_enc・act_embed と、メソッド forward・step・step_embedded・embed_cond を
           LSTMScheduler と同じ形で持つ
        3. 生成の状態は各層の key・value を並べた tuple（KVState）。s2.detach_state（切り詰めた BPTT）もそのまま効く
        4. 出力の層の名前は out_proj（GNB の scope "out" が同じ名前の頭で拾う）

    Attributes:
        cfg: 構成
        hidden: H（= cfg.d_model）
        num_layers: Transformer の層の数（= cfg.layers）
        time_enc: "learned"
    """

    def __init__(self, cfg: TfConfig = TfConfig()) -> None:
        """部品を作る

        Args:
            cfg: 構成, default=TfConfig()
        """
        super().__init__()
        self.cfg = cfg
        self.hidden = cfg.d_model
        self.num_layers = cfg.layers
        self.time_enc = TIME_ENC
        h = cfg.d_model
        self.act_embed = nn.Embedding(NUM_ACT + 1, h)                           # 12 活動 + BOS
        self.cond_embeds = nn.ModuleList([nn.Embedding(card, dim) for _, card, dim, _ in sm.COND_SPEC])
        self.cond_proj = nn.Linear(sum(sm.EMB_DIMS), h)
        self.blocks = nn.ModuleList([TransformerBlock(h, cfg.heads, cfg.ffn) for _ in range(cfg.layers)])
        self.final_ln = nn.LayerNorm(h)
        self.out_proj = nn.Linear(h, NUM_ACT)
        self.time_input = lm.TimeInput(TIME_ENC, h)

    def embed_cond(self, cond_idx: torch.Tensor) -> torch.Tensor:
        """属性（性・年齢・就業）を埋め込む, (B, 3) -> (B, H)"""
        c = torch.cat([emb(cond_idx[:, i]) for i, emb in enumerate(self.cond_embeds)], dim=1)
        return self.cond_proj(c)

    def token_input(self, e_prev: torch.Tensor, c_emb: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """各スロットの入力 = 直前の活動の埋め込み + 属性の埋め込み + 時刻の埋め込み

        Args:
            e_prev: (B, S, H) または (B, H)
            c_emb: (B, H)
            slots: (S,) または 0 次元
        """
        c = c_emb[:, None, :] if e_prev.dim() == 3 else c_emb
        return e_prev + c + self.time_input(slots)

    def forward(self, a_prev: torch.Tensor, cond_idx: torch.Tensor) -> torch.Tensor:
        """teacher forcing の logits（lm.batch_loss が呼ぶ）

        Args:
            a_prev: 直前の活動, dtype=int64, (B, S)。gm.shift_right(sched) の形
            cond_idx: (B, 3)

        Returns:
            logits (B, S, 12)。スロット s の値は a_prev[:, :s+1] だけに依存する
        """
        c_emb = self.embed_cond(cond_idx)
        x = self.token_input(self.act_embed(a_prev), c_emb, torch.arange(a_prev.size(1), device=a_prev.device))
        for block in self.blocks:
            x, _, _ = block(x)
        return self.out_proj(self.final_ln(x))

    def step(self, a_prev: torch.Tensor, c_emb: torch.Tensor,
             state: KVState | None, slot: int) -> tuple[torch.Tensor, KVState]:
        """1 スロット分だけ進める（lm.sample が呼ぶ）"""
        return self.step_embedded(self.act_embed(a_prev), c_emb, state, slot)

    def step_embedded(self, e_prev: torch.Tensor, c_emb: torch.Tensor,
                      state: KVState | None, slot: int) -> tuple[torch.Tensor, KVState]:
        """直前の活動の埋め込みから 1 スロット分だけ進める（共通の Stage 2 の sample_soft が呼ぶ）

        Args:
            e_prev: 直前の活動の埋め込み, (B, H)。Stage 2 は y @ act_embed.weight[:12]
            c_emb: embed_cond の出力, (B, H)
            state: これまでの key・value (k_0, v_0, k_1, v_1, …)、どれも (B, heads, s, d_head)。s = 0 では None
            slot: 生成するスロット s

        Returns:
            (logits (B, 12), 次の状態。どれも (B, heads, s + 1, d_head))
        """
        x = self.token_input(e_prev, c_emb, torch.tensor(slot, device=e_prev.device))[:, None, :]   # (B, 1, H)
        next_state: list[torch.Tensor] = []
        for i, block in enumerate(self.blocks):
            past = None if state is None else (state[2 * i], state[2 * i + 1])
            x, k, v = block(x, past)
            next_state += [k, v]
        logits = self.out_proj(self.final_ln(x))[:, 0]
        return logits, tuple(next_state)


# ============================================================
# 4. 学習・保存・読み込み
# ============================================================
def build_model(cfg: TfConfig, hidden: int, num_layers: int, time_enc: str) -> TransformerScheduler:
    """lm.train の build_model に渡す関数（hidden・num_layers・time_enc は cfg と一致していること）

    Raises:
        ValueError: lm.train から来た値が cfg と違うとき
    """
    if (hidden, num_layers, time_enc) != (cfg.d_model, cfg.layers, TIME_ENC):
        raise ValueError(f"lm.train の値 {(hidden, num_layers, time_enc)} が cfg と違う")
    return TransformerScheduler(cfg)


def ckpt_path(cfg: TfConfig, seed: int) -> Path:
    """val 最良の ckpt のパス（例: tf_ar_d64_l2_h4_ff128_wd0.01.pt）"""
    return CKPT_DIR / f"tf_ar{cfg.tag()}{lm.run_suffix(seed)}.pt"


def best_epoch(history: dict[str, list[float]]) -> tuple[int, float]:
    """lm.train と同じ規則（min_delta を超えて下がったときだけ更新）で、val 最良の epoch と値を学習曲線から求める"""
    best_val, best_ep = math.inf, 0
    for ep, va in zip(history["epoch"], history["val"]):
        if va < best_val - lm.EARLY_STOP_MIN_DELTA:
            best_val, best_ep = va, int(ep)
    return best_ep, best_val


def train(cfg: TfConfig, epochs: int = lm.EPOCHS, seed: int = SEED, device: str = DEVICE,
          save: bool = True) -> tuple[TransformerScheduler, dict[str, list[float]]]:
    """lm.train（交差エントロピー・AdamW・早期終了）で学習し、val 最良のモデルを返す

    Args:
        cfg: 構成
        epochs: epoch の上限, default=lm.EPOCHS=1000
        seed: 学習の乱数の種, default=42
        device: 学習する計算場所, default="cpu"
        save: True なら ckpt_path(cfg, seed) に保存する

    Returns:
        (val 最良のモデル, 学習曲線)
    """
    model, history = lm.train(epochs=epochs, seed=seed, save_path=None, device=device,
                              build_model=partial(build_model, cfg), time_enc=TIME_ENC,
                              hidden=cfg.d_model, num_layers=cfg.layers, weight_decay=cfg.weight_decay)
    if save:
        ep, val = best_epoch(history)
        save_ckpt(model, ckpt_path(cfg, seed), seed,
                  {"best_epoch": ep, "best_val": val, "stopped_epoch": int(history["epoch"][-1]), "history": history})
    return model, history


def save_ckpt(model: TransformerScheduler, path: Path, seed: int, extra: dict[str, Any] | None = None) -> None:
    """重みと構成を {"model", "config"} で保存する"""
    path.parent.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {"tf_config": asdict(model.cfg), "seed": seed, "params": count_params(model)}
    if extra is not None:
        config.update(extra)
    torch.save({"model": model.state_dict(), "config": config}, path)
    print(f"saved {path}", flush=True)


def load_model(path: Path, device: str = DEVICE) -> TransformerScheduler:
    """save_ckpt の ckpt から eval モードのモデルを戻す"""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = TransformerScheduler(TfConfig(**ckpt["config"]["tf_config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def count_params(model: nn.Module) -> int:
    """学習するパラメータの数"""
    return sum(p.numel() for p in model.parameters())


def params_table() -> list[tuple[str, int]]:
    """比較の相手と P09 のパラメータ数（H = 64・learned）"""
    am = _load("attention_rnn_model", REPO_ROOT / "src" / "models" / "AttentionRNN" / "model.py")
    rows: list[tuple[str, int]] = [
        ("LSTM", count_params(lm.LSTMScheduler(time_enc="learned"))),
        ("Attention-LSTM（additive）", count_params(am.AttentionScheduler(am.AttnConfig()))),
    ]
    for layers, ffn in ((1, 128), (2, 64), (2, 128), (2, 256)):
        cfg = TfConfig(layers=layers, ffn=ffn)
        rows.append((f"Transformer{cfg.tag()}", count_params(TransformerScheduler(cfg))))
    return rows


# ============================================================
# 5. CLI
# ============================================================
def config_from_args(args: argparse.Namespace) -> TfConfig:
    """CLI の引数から構成を作る"""
    return TfConfig(d_model=args.d_model, layers=args.layers, heads=args.heads, ffn=args.ffn,
                    weight_decay=args.weight_decay)


def main() -> None:
    """CLI"""
    ap = argparse.ArgumentParser(description="P09 自己回帰 Transformer の Stage 1")
    ap.add_argument("--d-model", type=int, default=D_MODEL)
    ap.add_argument("--layers", type=int, default=LAYERS)
    ap.add_argument("--heads", type=int, default=HEADS)
    ap.add_argument("--ffn", type=int, default=FFN)
    ap.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--epochs", type=int, default=lm.EPOCHS)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--threads", type=int, default=0, help="CPU のスレッド数（0 は torch の既定）")
    ap.add_argument("--smoke", action="store_true", help="2 epoch だけ学習し、保存しない")
    ap.add_argument("--params", action="store_true", help="パラメータ数の表を出して終わる")
    args = ap.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if args.params:
        for name, n in params_table():
            print(f"{name:40s} {n:>8,}")
        return
    cfg = config_from_args(args)
    print(f"[config] {asdict(cfg)} seed={args.seed} ckpt={ckpt_path(cfg, args.seed).name}", flush=True)
    if args.smoke:
        model, _ = train(cfg, epochs=2, seed=args.seed, device=args.device, save=False)
        pool = lm.group_pool(model, 2)
        assert pool.shape == (sm.D_GROUPS, 2, NUM_SLOTS)
        print(f"smoke: OK (params={count_params(model):,})")
        return
    train(cfg, epochs=args.epochs, seed=args.seed, device=args.device)


if __name__ == "__main__":
    main()
