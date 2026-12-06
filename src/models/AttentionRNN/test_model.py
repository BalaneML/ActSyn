"""
P06 Attention RNN（model.py・stage2_adapter.py）の単体テスト

    a. 因果性: スロット s の logits は a_prev[:, :s+1] だけで決まり、注意の重みは j > t で 0、各行の和は 1
    b. 1 歩ずつ（step_embedded）と一度に（forward）が同じ logits を出す。2 つの再帰の層 × 3 つの注意 × 属性の使い方
    c. 共通の Stage 2 の sample_soft で引いた one-hot の集計の勾配が、注意の層・再帰の層・act_embed に届く
    d. sample_with_attention: 生成は lm.sample と同じ値、注意の重みは下三角で各行の和は 1
    e. ckpt の保存と読み戻し・保存名・登録名から構成への変換
    f. 共通の Stage 2 で回せて、途中の ckpt からの再開がビット単位で一致する

    .venv/bin/python src/models/AttentionRNN/test_model.py
"""
import importlib.util
import itertools
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path) -> Any:
    """sys.modules に一意名で載せる"""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


s2c: Any = _load("stage2_common", HERE.parent / "Stage2_Common" / "stage2_common.py")
am: Any = _load("attention_rnn_model", HERE / "model.py")
aa: Any = _load("stage2_adapter_attention", HERE / "stage2_adapter.py")
lm: Any = am.lm
gm: Any = am.gm
sm: Any = am.sm


def _cond(n: int) -> torch.Tensor:
    """群の条件を n 行"""
    return torch.as_tensor(sm.cond_grid(), dtype=torch.long)[torch.arange(n) % sm.D_GROUPS]


def _configs() -> list[Any]:
    """2 つの再帰の層 × 3 つの注意（属性は入力に足す）と、属性を query・初期状態に使う 2 通り"""
    cfgs = [am.AttnConfig(cell=c, attention=a) for c, a in itertools.product(am.CELLS, am.ATTENTIONS)]
    cfgs += [am.AttnConfig(cell="lstm", cond_query=True, cond_init=True, num_layers=2),
             am.AttnConfig(cell="gru", attention="multihead", cond_query=True, cond_init=True)]
    return cfgs


def test_causal() -> None:
    """a. 因果性と注意の重み"""
    torch.manual_seed(0)
    sched = torch.randint(0, sm.NUM_ACT, (4, sm.NUM_SLOTS))
    for cfg in _configs():
        model = am.AttentionScheduler(cfg).eval()
        a_prev = gm.shift_right(sched)
        logits, alpha = model.forward_with_attention(a_prev, _cond(4))
        changed = a_prev.clone()
        changed[:, 50:] = (changed[:, 50:] + 1) % sm.NUM_ACT
        logits2 = model(changed, _cond(4))
        assert torch.equal(logits[:, :50], logits2[:, :50]), cfg
        assert not torch.allclose(logits[:, 50:], logits2[:, 50:]), cfg
        upper = torch.triu(torch.ones(sm.NUM_SLOTS, sm.NUM_SLOTS, dtype=torch.bool), diagonal=1)
        assert float(alpha[..., upper].abs().max()) == 0.0, cfg
        assert torch.allclose(alpha.sum(-1), torch.ones_like(alpha.sum(-1)), atol=1e-5), cfg
    print("a. 因果性・注意の重みは下三角で和 1: OK")


def test_step_matches_forward() -> None:
    """b. step_embedded と forward が一致する"""
    torch.manual_seed(1)
    sched = torch.randint(0, sm.NUM_ACT, (3, sm.NUM_SLOTS))
    for cfg in _configs():
        model = am.AttentionScheduler(cfg).eval()
        with torch.no_grad():
            full = model(gm.shift_right(sched), _cond(3))
            c_emb = model.embed_cond(_cond(3))
            state, prev = None, torch.full((3,), am.BOS, dtype=torch.long)
            for s in range(sm.NUM_SLOTS):
                logits, state = model.step(prev, c_emb, state, s)
                assert torch.allclose(logits, full[:, s], atol=1e-5), (cfg, s)
                prev = sched[:, s]
    print("b. 1 歩ずつと一度にの logits が一致（6 構成 + 属性の使い方 2 通り）: OK")


def test_aggregate_gradient() -> None:
    """c. sample_soft の集計の勾配が注意の層まで届く"""
    for att in am.ATTENTIONS:
        torch.manual_seed(2)
        model = am.AttentionScheduler(am.AttnConfig(attention=att))
        y, _, _ = aa.s2.sample_soft(model, _cond(6), torch.Generator().manual_seed(3), 1.0, 0)
        assert y.shape == (6, sm.NUM_ACT, sm.NUM_SLOTS) and torch.equal(y.sum(1), torch.ones(6, sm.NUM_SLOTS))
        (y[:, 0].mean() - y[:, 5].mean()).backward()
        parts = [model.rnn, model.dec_proj, model.act_embed] + ([model.attn] if att != "dot" else [])
        for part in parts:
            assert sum(float(p.grad.abs().sum()) for p in part.parameters() if p.grad is not None) > 0, (att, part)
    print("c. 集計の勾配が注意の層・再帰の層・act_embed に届く: OK")


def test_sample_with_attention() -> None:
    """d. sample_with_attention は lm.sample と同じ値で、注意の重みは下三角"""
    torch.manual_seed(4)
    model = am.AttentionScheduler(am.AttnConfig(attention="multihead")).eval()
    acts, att = am.sample_with_attention(model, _cond(5), torch.Generator().manual_seed(7))
    ref = lm.sample(model, _cond(5), torch.Generator().manual_seed(7))
    assert torch.equal(acts, ref)
    assert att.shape == (5, am.HEADS, sm.NUM_SLOTS, sm.NUM_SLOTS)
    assert torch.allclose(att.sum(-1), torch.ones(5, am.HEADS, sm.NUM_SLOTS), atol=1e-5)
    assert float(torch.triu(att, diagonal=1).abs().max()) == 0.0
    print("d. 注意の重みつきの生成が lm.sample と一致: OK")


def test_ckpt_and_names() -> None:
    """e. 保存と読み戻し・保存名・登録名"""
    torch.manual_seed(5)
    cfg = am.AttnConfig(cell="gru", attention="dot", cond_query=True)
    model = am.AttentionScheduler(cfg)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "m.pt"
        am.save_ckpt(model, path, 42)
        back = am.load_model(path)
    assert back.cfg == cfg and all(torch.equal(v, back.state_dict()[k]) for k, v in model.state_dict().items())
    assert am.ckpt_path(am.AttnConfig(), 42).name == "attn_lstm_additive_h64_wd0.01.pt"
    assert am.ckpt_path(am.AttnConfig(cell="gru", attention="multihead"), 43).name == "attn_gru_multihead4_h64_wd0.01_s43.pt"
    assert am.ckpt_path(cfg, 42).name == "attn_gru_dot_h64_wd0.01_cq.pt"
    assert aa.config_of("attn_gru") == am.AttnConfig(cell="gru")
    assert aa.config_of("attn_lstm_multihead") == am.AttnConfig(attention="multihead")
    assert set(aa.NAMES) <= set(s2c.MODEL_ADAPTERS)
    print("e. ckpt の読み戻し・保存名・登録名: OK")


def test_common_loop_resume() -> None:
    """f. 共通の Stage 2 で回せて、再開がビット単位で一致する"""
    tgt = s2c.st.load_stula_targets()
    every = np.ones(sm.D_GROUPS, dtype=bool)
    settings = s2c.Stage2Settings(steps=4, d_sub=1, n=4, val_every=2, save_every=2)
    with tempfile.TemporaryDirectory() as tmp:
        full_dir, part_dir = Path(tmp) / "full", Path(tmp) / "part"
        torch.manual_seed(0)
        full = aa.AttentionAdapter("attn_lstm", am.AttentionScheduler(), 42)
        before = {k: v.clone() for k, v in full.model.state_dict().items()}
        full_hist = s2c.train_stage2(full, tgt, every, 42, settings, out_dir=full_dir)
        after = full.model.state_dict()
        assert any(not torch.equal(after[k], before[k]) for k in before if k.startswith("attn.")), "注意の層が動いていない"
        part_dir.mkdir()
        shutil.copy(s2c.ck.ckpt_path(full_dir, 2), s2c.ck.ckpt_path(part_dir, 2))
        torch.manual_seed(0)
        resumed = aa.AttentionAdapter("attn_lstm", am.AttentionScheduler(), 42)
        hist = s2c.train_stage2(resumed, tgt, every, 42, settings, out_dir=part_dir, resume=True)
    sa, sb = full.model.state_dict(), resumed.model.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa), "再開: 重みが違う"
    keys = [k for k in full_hist[-1] if k != "sec"]
    assert all(r1.get(k) == r2.get(k) for r1, r2 in zip(full_hist, hist) for k in keys), "再開: 記録が違う"
    print("f. 共通の Stage 2 で回せる・再開がビット単位で一致: OK")


if __name__ == "__main__":
    test_causal()
    test_step_matches_forward()
    test_aggregate_gradient()
    test_sample_with_attention()
    test_ckpt_and_names()
    test_common_loop_resume()
    print("all OK")
