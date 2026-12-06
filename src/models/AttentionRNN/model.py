"""
model.py
========
P06: Attention RNN（再帰の層の隠れ状態に、過去のスロットへの注意を足した条件付きの自己回帰モデル）の Stage 1

LSTM_Aggregate の LSTMScheduler（最低限の構成・学習型の時刻符号）に、注意の層と小さな出力の層（Decoder）を足した。
再帰の層は LSTM か GRU を選べる（Attention-LSTM / Attention-GRU）。比較の相手の LSTM・GRU は、共通の Stage 2 の
Pre-trained（H = 64・1 層・weight decay 0.01・学習型の時刻符号）をそのまま使う。

P06 の式との対応と、生成モデルにするための読み替え（決定事項、報告書にも載せる）:
    - Encoder: h_1..h_T = RNN(x_1..x_T)。x_t は直前の活動 a_{t−1} の埋め込み + 属性の埋め込み + 時刻の埋め込み
      （LSTMScheduler の入力と同じ）
    - ★注意は因果的にする: スロット t の query h_t は、h_1..h_t だけを見る（j ≤ t）。
      P06 の「Encoder(X)」を実データの 1 日 X 全体に掛けると、予測する活動 a_t 自身とその先を見てしまい、
      生成のときに使えない（生成では未来の活動がまだ無い）。そこで Encoder は直前までの活動だけを読む RNN にし、
      注意も過去と現在だけに向ける
    - Attention: e_{t,j} = score(q_t, h_j)、α_{t,j} = softmax_j(e_{t,j})（j ≤ t）、c_t = Σ_j α_{t,j} h_j
    - Decoder: p_t = softmax(out_proj(tanh(dec_proj([h_t; c_t]))))。Decoder は 1 層の全結合（Luong et al. 2015 の
      attentional hidden state と同じ形）。再帰の層は増やさない
    - score は 3 通り（--attention）:
        additive  : v^T tanh(W_q q_t + W_k h_j)（Bahdanau et al. 2015）。幅 ATTN_DIM。★既定（P06 の推奨）
        dot       : q_t · h_j / √H。注意の層にパラメータを持たない
        multihead : HEADS 個の頭で W_q q_t・W_k h_j の scaled dot-product、値は W_v h_j、出力は W_o で H に戻す
    - 属性の使い方（P06 §4）: 既定は LSTMScheduler と同じく各スロットの入力に足す。
      --cond-query で query に属性の埋め込みを足す（q_t = h_t + c_emb）。--cond-init で再帰の層の初期の隠れ状態を
      属性の埋め込みにする（LSTM は h_0 だけ、c_0 は 0）
    - 隠れ状態の幅・層数は LSTM・GRU と同じ引数（--hidden・--num-layers）で揃える
    - 学習は lm.train（交差エントロピー・AdamW・早期終了・epoch の上限 1,000）にこのモデルを渡す。weight decay の既定は
      比較の相手の Pre-trained と同じ 0.01
    - ★注意の重み α は、どのスロットを参照して出力を作ったかの記録であり、因果的な重要度ではない（P06 §7）

構造（スロット t、teacher forcing の forward）:

```mermaid
flowchart LR
    PREV["a_prev (B, S)<br/>直前の活動（s=0 は BOS=12）"] --> EA["act_embed"]
    COND["cond_idx (B, 3)"] --> EC["embed_cond → c_emb"]
    SLOT["slots = arange(S)"] --> TI["time_input（learned）"]
    EA --> X["x = 和 (B, S, H)"]
    EC -- "cond_mode に input を含む" --> X
    TI --> X
    EC -- "cond_init" --> H0["rnn の初期状態"]
    X --> RNN["rnn（LSTM / GRU、num_layers）<br/>h (B, S, H)"]
    H0 --> RNN
    RNN --> Q["query q = h（cond_query なら + c_emb）"]
    EC -- "cond_query" --> Q
    RNN --> KV["keys・values = h"]
    Q --> ATT["attn（additive / dot / multihead）<br/>因果マスク j ≤ t<br/>alpha (B, S, S)・context c (B, S, H)"]
    KV --> ATT
    RNN --> DEC["dec_proj([h; c]) → tanh"]
    ATT --> DEC
    DEC --> OUT["out_proj → logits (B, S, 12)"]
```

生成（step_embedded、1 スロットずつ）では、それまでの h を AttnState.keys に貯め、新しい h_t を足してから注意を計算する。
forward の同じスロットと同じ値になる（test_model.py で確かめる）。

使い方:
    .venv/bin/python src/models/AttentionRNN/model.py --smoke
    .venv/bin/python src/models/AttentionRNN/model.py --cell lstm --seed 42 --threads 8                 # Attention-LSTM
    .venv/bin/python src/models/AttentionRNN/model.py --cell gru --seed 42 --threads 8                  # Attention-GRU
    .venv/bin/python src/models/AttentionRNN/model.py --cell lstm --attention dot --seed 42             # 比較: dot
    .venv/bin/python src/models/AttentionRNN/model.py --cell lstm --attention multihead --seed 42       # 比較: multihead
    .venv/bin/python src/models/AttentionRNN/model.py --params                                          # パラメータ数の表

出力:
    outputs/checkpoints/attn_{cell}{構成}{接尾辞}.pt   val 最良の ckpt（config に学習曲線と構成）
        {構成} は AttnConfig.tag()（既定は _additive_h64_wd0.01、属性の使い方を変えると _cq・_ci）、
        {接尾辞} は種 42 なら空、それ以外は _s{seed}
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal, NamedTuple, get_args

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[3]   # src/models/AttentionRNN -> repo root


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

IntArr = npt.NDArray[np.int64]
Cell = Literal["lstm", "gru"]
Attention = Literal["additive", "dot", "multihead"]
CELLS: tuple[Cell, ...] = get_args(Cell)
ATTENTIONS: tuple[Attention, ...] = get_args(Attention)

# ============================================================
# 1. 設定
# ============================================================
CKPT_DIR = REPO_ROOT / "outputs" / "checkpoints"
NUM_SLOTS: int = lm.NUM_SLOTS        # 96
NUM_ACT: int = lm.NUM_ACT            # 12
BOS: int = lm.BOS                    # 12
HIDDEN: int = lm.HIDDEN              # 64
NUM_LAYERS: int = lm.NUM_LAYERS      # 1
WEIGHT_DECAY = 0.01                  # 比較の相手（共通の Stage 2 の LSTM・GRU の Pre-trained）と同じ
TIME_ENC = "learned"                 # 比較の相手と同じ（共通の約束事）
ATTN_DIM = 32                        # additive の W_q・W_k の出力の幅
HEADS = 4                            # multihead の頭の数（HIDDEN を割り切る）
SEED: int = lm.SEED                  # 42
DEVICE = "cpu"


@dataclass(frozen=True)
class AttnConfig:
    """AttentionScheduler の構成

    Attributes:
        cell: 再帰の層 lstm / gru
        attention: 注意の score additive / dot / multihead
        hidden: 隠れ状態の幅 H
        num_layers: 再帰の層数
        attn_dim: additive の幅
        heads: multihead の頭の数
        cond_query: True なら query に属性の埋め込みを足す
        cond_init: True なら再帰の層の初期の隠れ状態を属性の埋め込みにする
        weight_decay: AdamW の weight decay（重み行列だけ）
    """

    cell: Cell = "lstm"
    attention: Attention = "additive"
    hidden: int = HIDDEN
    num_layers: int = NUM_LAYERS
    attn_dim: int = ATTN_DIM
    heads: int = HEADS
    cond_query: bool = False
    cond_init: bool = False
    weight_decay: float = WEIGHT_DECAY

    def tag(self) -> str:
        """保存名の構成の印（例: _additive_h64_wd0.01、multihead は _multihead4、additive の幅を変えると _additive16）"""
        att = self.attention
        if att == "additive" and self.attn_dim != ATTN_DIM:
            att += str(self.attn_dim)
        if att == "multihead":
            att += str(self.heads)
        layers = "" if self.num_layers == NUM_LAYERS else f"_l{self.num_layers}"
        cond = ("_cq" if self.cond_query else "") + ("_ci" if self.cond_init else "")
        return f"_{att}_h{self.hidden}{layers}_wd{self.weight_decay:g}{cond}"


class AttnState(NamedTuple):
    """生成で 1 スロットずつ進めるときの状態

    Attributes:
        rnn: 再帰の層の状態。LSTM は (h, c)、GRU は h。どれも (num_layers, B, H)
        keys: これまでのスロットの最上層の h, (B, s, H)
    """

    rnn: Any
    keys: torch.Tensor


# ============================================================
# 2. 注意の層
# ============================================================
class CausalAttention(nn.Module):
    """因果的な注意。query のスロット t は、keys のスロット j ≤ t だけを見る

    Attributes:
        kind: additive / dot / multihead
        hidden: H
        heads: multihead の頭の数（ほかは 1）
    """

    def __init__(self, kind: Attention, hidden: int, attn_dim: int = ATTN_DIM, heads: int = HEADS) -> None:
        """部品を作る

        Args:
            kind: additive / dot / multihead
            hidden: 隠れ状態の幅 H
            attn_dim: additive の幅, default=ATTN_DIM
            heads: multihead の頭の数, default=HEADS。hidden を割り切ること

        Raises:
            ValueError: 未知の kind、または hidden が heads で割り切れないとき
        """
        super().__init__()
        if kind not in ATTENTIONS:
            raise ValueError(f"attention は {ATTENTIONS} のどれか: {kind}")
        self.kind: Attention = kind
        self.hidden = hidden
        self.heads = heads if kind == "multihead" else 1
        if kind == "additive":
            self.w_q = nn.Linear(hidden, attn_dim, bias=False)
            self.w_k = nn.Linear(hidden, attn_dim)
            self.v = nn.Linear(attn_dim, 1, bias=False)
        elif kind == "multihead":
            if hidden % heads != 0:
                raise ValueError(f"hidden {hidden} は heads {heads} で割り切れること")
            self.w_q = nn.Linear(hidden, hidden)
            self.w_k = nn.Linear(hidden, hidden)
            self.w_v = nn.Linear(hidden, hidden)
            self.w_o = nn.Linear(hidden, hidden)

    def forward(self, query: torch.Tensor, keys: torch.Tensor,
                offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """文脈ベクトルと注意の重みを返す

        Note:
            query のスロット番号は offset + (0..Q−1)、keys のスロット番号は 0..K−1。
            teacher forcing では offset = 0・Q = K、生成の 1 歩では offset = s・Q = 1・K = s + 1

        Args:
            query: (B, Q, H)
            keys: (B, K, H)。値（value）も同じ h を使う（multihead だけ W_v で写す）
            offset: query の先頭のスロット番号, default=0

        Returns:
            (文脈 c (B, Q, H), 注意の重み alpha (B, heads, Q, K))。alpha は j > t で 0
        """
        n_q, n_k = query.size(1), keys.size(1)
        t_idx = torch.arange(n_q, device=query.device)[:, None] + offset
        j_idx = torch.arange(n_k, device=query.device)[None, :]
        future = j_idx > t_idx                                                   # (Q, K)
        if self.kind == "multihead":
            b, d = query.size(0), self.hidden // self.heads
            q = self.w_q(query).view(b, n_q, self.heads, d).transpose(1, 2)       # (B, heads, Q, d)
            k = self.w_k(keys).view(b, n_k, self.heads, d).transpose(1, 2)
            v = self.w_v(keys).view(b, n_k, self.heads, d).transpose(1, 2)
            scores = q @ k.transpose(2, 3) / math.sqrt(d)                         # (B, heads, Q, K)
            alpha = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
            ctx = (alpha @ v).transpose(1, 2).reshape(b, n_q, self.hidden)
            return self.w_o(ctx), alpha
        if self.kind == "additive":
            proj = self.w_q(query)[:, :, None, :] + self.w_k(keys)[:, None, :, :]  # (B, Q, K, A)
            scores = self.v(torch.tanh(proj)).squeeze(-1)                         # (B, Q, K)
        else:
            scores = query @ keys.transpose(1, 2) / math.sqrt(self.hidden)        # (B, Q, K)
        alpha = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
        return alpha @ keys, alpha[:, None]


# ============================================================
# 3. モデル
# ============================================================
class AttentionScheduler(nn.Module):
    """条件付きの自己回帰モデル p_θ(a_s | a_<s, c, s)。再帰の層の後ろに因果的な注意を足したもの

    Note:
        1. 部品の作る順は act_embed・cond_embeds・cond_proj・rnn・out_proj・time_input（LSTMScheduler と同じ）の後に
           attn・dec_proj。種が同じなら、共通の部品の初期値は LSTMScheduler と一致する（LSTM のとき）
        2. lm.train・lm.batch_loss・lm.sample・lm.group_pool と、共通の Stage 2 の sample_soft がそのまま使えるように、
           属性 hidden・num_layers・time_enc・act_embed と、メソッド forward・step・step_embedded・embed_cond を
           LSTMScheduler と同じ形で持つ
        3. ★C-RNN-GAN の生成器に差し替えるときも、step_embedded(e_prev, c_emb, state, slot) の形が同じなので、
           雑音を e_prev に足す形で載せられる（統合は別の作業、P06 §5）

    Attributes:
        cfg: 構成
        hidden: H
        num_layers: 再帰の層数
        time_enc: "learned"
    """

    def __init__(self, cfg: AttnConfig = AttnConfig()) -> None:
        """部品を作る

        Args:
            cfg: 構成, default=AttnConfig()
        """
        super().__init__()
        self.cfg = cfg
        self.hidden = cfg.hidden
        self.num_layers = cfg.num_layers
        self.time_enc = TIME_ENC
        h = cfg.hidden
        self.act_embed = nn.Embedding(NUM_ACT + 1, h)                           # 12 活動 + BOS
        self.cond_embeds = nn.ModuleList([nn.Embedding(card, dim) for _, card, dim, _ in sm.COND_SPEC])
        self.cond_proj = nn.Linear(sum(sm.EMB_DIMS), h)
        rnn_cls = nn.LSTM if cfg.cell == "lstm" else nn.GRU
        self.rnn = rnn_cls(h, h, num_layers=cfg.num_layers, batch_first=True)
        self.out_proj = nn.Linear(h, NUM_ACT)
        self.time_input = lm.TimeInput(TIME_ENC, h)
        self.attn = CausalAttention(cfg.attention, h, cfg.attn_dim, cfg.heads)
        self.dec_proj = nn.Linear(2 * h, h)

    def embed_cond(self, cond_idx: torch.Tensor) -> torch.Tensor:
        """属性（性・年齢・就業）を埋め込む, (B, 3) -> (B, H)"""
        c = torch.cat([emb(cond_idx[:, i]) for i, emb in enumerate(self.cond_embeds)], dim=1)
        return self.cond_proj(c)

    def init_rnn_state(self, c_emb: torch.Tensor) -> Any:
        """再帰の層の初期状態。cond_init なら h_0 = c_emb（全層）、そうでなければ None（0 から始める）"""
        if not self.cfg.cond_init:
            return None
        h0 = c_emb[None].expand(self.num_layers, -1, -1).contiguous()
        return (h0, torch.zeros_like(h0)) if self.cfg.cell == "lstm" else h0

    def rnn_input(self, e_prev: torch.Tensor, c_emb: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """再帰の層の入力 = 直前の活動の埋め込み + 属性の埋め込み + 時刻の埋め込み

        Args:
            e_prev: (B, S, H) または (B, H)
            c_emb: (B, H)
            slots: (S,) または 0 次元
        """
        c = c_emb[:, None, :] if e_prev.dim() == 3 else c_emb
        return e_prev + c + self.time_input(slots)

    def decode(self, h: torch.Tensor, keys: torch.Tensor, c_emb: torch.Tensor,
               offset: int) -> tuple[torch.Tensor, torch.Tensor]:
        """注意と Decoder。h (B, Q, H) から logits (B, Q, 12) と alpha (B, heads, Q, K) を出す"""
        query = h + c_emb[:, None, :] if self.cfg.cond_query else h
        ctx, alpha = self.attn(query, keys, offset)
        dec = torch.tanh(self.dec_proj(torch.cat([h, ctx], dim=-1)))
        return self.out_proj(dec), alpha

    def forward_with_attention(self, a_prev: torch.Tensor,
                               cond_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """teacher forcing で logits と注意の重みを一度に出す

        Args:
            a_prev: 直前の活動, dtype=int64, (B, S)。gm.shift_right(sched) の形
            cond_idx: (B, 3)

        Returns:
            (logits (B, S, 12), alpha (B, heads, S, S))。スロット s の値は a_prev[:, :s+1] だけに依存する
        """
        c_emb = self.embed_cond(cond_idx)
        x = self.rnn_input(self.act_embed(a_prev), c_emb, torch.arange(a_prev.size(1), device=a_prev.device))
        h, _ = self.rnn(x, self.init_rnn_state(c_emb))
        return self.decode(h, h, c_emb, 0)

    def forward(self, a_prev: torch.Tensor, cond_idx: torch.Tensor) -> torch.Tensor:
        """teacher forcing の logits (B, S, 12)（lm.batch_loss が呼ぶ）"""
        return self.forward_with_attention(a_prev, cond_idx)[0]

    def step(self, a_prev: torch.Tensor, c_emb: torch.Tensor,
             state: AttnState | None, slot: int) -> tuple[torch.Tensor, AttnState]:
        """1 スロット分だけ進める（lm.sample が呼ぶ）"""
        return self.step_embedded(self.act_embed(a_prev), c_emb, state, slot)

    def step_with_attention(self, e_prev: torch.Tensor, c_emb: torch.Tensor, state: AttnState | None,
                            slot: int) -> tuple[torch.Tensor, AttnState, torch.Tensor]:
        """直前の活動の埋め込みから 1 スロット分だけ進め、注意の重みも返す

        Args:
            e_prev: 直前の活動の埋め込み, (B, H)。Stage 2 は y @ act_embed.weight[:12]
            c_emb: embed_cond の出力, (B, H)
            state: これまでの状態。s = 0 では None
            slot: 生成するスロット s

        Returns:
            (logits (B, 12), 次の状態, alpha (B, heads, s + 1))
        """
        rnn_state = self.init_rnn_state(c_emb) if state is None else state.rnn
        x = self.rnn_input(e_prev, c_emb, torch.tensor(slot, device=e_prev.device))
        h, next_rnn = self.rnn(x[:, None, :], rnn_state)                        # (B, 1, H)
        keys = h if state is None else torch.cat([state.keys, h], dim=1)        # (B, s+1, H)
        logits, alpha = self.decode(h, keys, c_emb, slot)
        return logits[:, 0], AttnState(next_rnn, keys), alpha[:, :, 0]

    def step_embedded(self, e_prev: torch.Tensor, c_emb: torch.Tensor,
                      state: AttnState | None, slot: int) -> tuple[torch.Tensor, AttnState]:
        """step_with_attention の注意の重みを捨てたもの（共通の Stage 2 の sample_soft が呼ぶ）"""
        logits, next_state, _ = self.step_with_attention(e_prev, c_emb, state, slot)
        return logits, next_state


# ============================================================
# 4. 学習・保存・読み込み
# ============================================================
def build_model(cfg: AttnConfig, hidden: int, num_layers: int, time_enc: str) -> AttentionScheduler:
    """lm.train の build_model に渡す関数（hidden・num_layers・time_enc は cfg と一致していること）

    Raises:
        ValueError: lm.train から来た値が cfg と違うとき
    """
    if (hidden, num_layers, time_enc) != (cfg.hidden, cfg.num_layers, TIME_ENC):
        raise ValueError(f"lm.train の値 {(hidden, num_layers, time_enc)} が cfg と違う")
    return AttentionScheduler(cfg)


def ckpt_path(cfg: AttnConfig, seed: int) -> Path:
    """val 最良の ckpt のパス（例: attn_lstm_additive_h64_wd0.01.pt）"""
    return CKPT_DIR / f"attn_{cfg.cell}{cfg.tag()}{lm.run_suffix(seed)}.pt"


def best_epoch(history: dict[str, list[float]]) -> tuple[int, float]:
    """lm.train と同じ規則（min_delta を超えて下がったときだけ更新）で、val 最良の epoch と値を学習曲線から求める"""
    best_val, best_ep = math.inf, 0
    for ep, va in zip(history["epoch"], history["val"]):
        if va < best_val - lm.EARLY_STOP_MIN_DELTA:
            best_val, best_ep = va, int(ep)
    return best_ep, best_val


def train(cfg: AttnConfig, epochs: int = lm.EPOCHS, seed: int = SEED, device: str = DEVICE,
          save: bool = True) -> tuple[AttentionScheduler, dict[str, list[float]]]:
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
                              hidden=cfg.hidden, num_layers=cfg.num_layers, weight_decay=cfg.weight_decay)
    if save:
        ep, val = best_epoch(history)
        save_ckpt(model, ckpt_path(cfg, seed), seed,
                  {"best_epoch": ep, "best_val": val, "stopped_epoch": int(history["epoch"][-1]), "history": history})
    return model, history


def save_ckpt(model: AttentionScheduler, path: Path, seed: int, extra: dict[str, Any] | None = None) -> None:
    """重みと構成を {"model", "config"} で保存する"""
    path.parent.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {"attn_config": asdict(model.cfg), "seed": seed, "params": count_params(model)}
    if extra is not None:
        config.update(extra)
    torch.save({"model": model.state_dict(), "config": config}, path)
    print(f"saved {path}", flush=True)


def load_model(path: Path, device: str = DEVICE) -> AttentionScheduler:
    """save_ckpt の ckpt から eval モードのモデルを戻す"""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = AttentionScheduler(AttnConfig(**ckpt["config"]["attn_config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def count_params(model: nn.Module) -> int:
    """学習するパラメータの数"""
    return sum(p.numel() for p in model.parameters())


def params_table() -> list[tuple[str, int]]:
    """比較する 4 つ（と注意の方式の違い）のパラメータ数（H = 64・1 層・learned）"""
    rows: list[tuple[str, int]] = [
        ("LSTM", count_params(lm.LSTMScheduler(time_enc="learned"))),
    ]
    gmin = _load("gru_minimal_model", REPO_ROOT / "src" / "models" / "GRU_Minimal" / "model.py")
    rows.append(("GRU", count_params(gmin.GRUMinimalScheduler(time_enc="learned"))))
    for cell in CELLS:
        for att in ATTENTIONS:
            name = f"Attention-{cell.upper()}（{att}）"
            rows.append((name, count_params(AttentionScheduler(AttnConfig(cell=cell, attention=att)))))
    return rows


# ============================================================
# 5. 注意の重みの保存
# ============================================================
@torch.no_grad()
def sample_with_attention(model: AttentionScheduler, cond_idx: torch.Tensor,
                          generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """lm.sample と同じ手順で 1 日を引き、各スロットの注意の重みも返す

    Args:
        model: 学習済みのモデル
        cond_idx: (B, 3)
        generator: CPU の torch.Generator

    Returns:
        (生成スケジュール (B, 96) int64, 注意の重み (B, heads, 96, 96)。行 t の列 j > t は 0)
    """
    dev = next(model.parameters()).device
    batch = cond_idx.size(0)
    out = torch.empty((batch, NUM_SLOTS), dtype=torch.long)
    att = torch.zeros((batch, model.attn.heads, NUM_SLOTS, NUM_SLOTS))
    with sm.eval_mode(model):
        c_emb = model.embed_cond(cond_idx.to(dev))
        a_prev = torch.full((batch,), BOS, dtype=torch.long, device=dev)
        state: AttnState | None = None
        for s in range(NUM_SLOTS):
            logits, state, alpha = model.step_with_attention(model.act_embed(a_prev), c_emb, state, s)
            a = gm.draw_categorical(logits, generator)
            out[:, s] = a
            att[:, :, s, : s + 1] = alpha.cpu()
            a_prev = a.to(dev)
    return out, att


# ============================================================
# 6. CLI
# ============================================================
def config_from_args(args: argparse.Namespace) -> AttnConfig:
    """CLI の引数から構成を作る"""
    return AttnConfig(cell=args.cell, attention=args.attention, hidden=args.hidden, num_layers=args.num_layers,
                      attn_dim=args.attn_dim, heads=args.heads, cond_query=args.cond_query,
                      cond_init=args.cond_init, weight_decay=args.weight_decay)


def main() -> None:
    """CLI"""
    ap = argparse.ArgumentParser(description="P06 Attention RNN の Stage 1")
    ap.add_argument("--cell", choices=CELLS, default="lstm")
    ap.add_argument("--attention", choices=ATTENTIONS, default="additive")
    ap.add_argument("--hidden", type=int, default=HIDDEN)
    ap.add_argument("--num-layers", type=int, default=NUM_LAYERS)
    ap.add_argument("--attn-dim", type=int, default=ATTN_DIM)
    ap.add_argument("--heads", type=int, default=HEADS)
    ap.add_argument("--cond-query", action="store_true")
    ap.add_argument("--cond-init", action="store_true")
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
            print(f"{name:28s} {n:>8,}")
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
