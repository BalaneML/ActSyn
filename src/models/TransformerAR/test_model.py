"""
P09 自己回帰 Transformer（model.py・stage2_adapter.py）の単体テスト

    a. 因果性: スロット s の logits は a_prev[:, :s+1] だけで決まる
    b. 1 歩ずつ（step_embedded、key・value のキャッシュ）と一度に（forward）が同じ logits を出す
    c. 共通の Stage 2 の sample_soft で引いた one-hot の集計の勾配が、全部の層と act_embed に届く
    d. 切り詰めた BPTT（s2.detach_state）が状態のテンソルにそのまま効く
    e. ckpt の保存と読み戻し・保存名・登録名
    f. 共通の Stage 2 で回せて、途中の ckpt からの再開がビット単位で一致する（素の設定と P08 の設定）

    .venv/bin/python src/models/TransformerAR/test_model.py
"""
import importlib.util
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
tm: Any = _load("transformer_ar_model", HERE / "model.py")
ta: Any = _load("stage2_adapter_transformer", HERE / "stage2_adapter.py")
lm: Any = tm.lm
gm: Any = tm.gm
sm: Any = tm.sm


def _cond(n: int) -> torch.Tensor:
    """群の条件を n 行"""
    return torch.as_tensor(sm.cond_grid(), dtype=torch.long)[torch.arange(n) % sm.D_GROUPS]


def _configs() -> list[Any]:
    """既定と、層・頭・幅を変えた 2 通り"""
    return [tm.TfConfig(), tm.TfConfig(layers=1, heads=1, ffn=64), tm.TfConfig(d_model=32, layers=3, heads=8)]


def test_causal() -> None:
    """a. 因果性"""
    torch.manual_seed(0)
    sched = torch.randint(0, sm.NUM_ACT, (4, sm.NUM_SLOTS))
    for cfg in _configs():
        model = tm.TransformerScheduler(cfg).eval()
        a_prev = gm.shift_right(sched)
        with torch.no_grad():
            logits = model(a_prev, _cond(4))
            changed = a_prev.clone()
            changed[:, 50:] = (changed[:, 50:] + 1) % sm.NUM_ACT
            logits2 = model(changed, _cond(4))
        assert torch.allclose(logits[:, :50], logits2[:, :50], atol=1e-6), cfg
        assert not torch.allclose(logits[:, 50:], logits2[:, 50:]), cfg
    print("a. 因果性: OK")


def test_step_matches_forward() -> None:
    """b. step_embedded と forward が一致する"""
    torch.manual_seed(1)
    sched = torch.randint(0, sm.NUM_ACT, (3, sm.NUM_SLOTS))
    for cfg in _configs():
        model = tm.TransformerScheduler(cfg).eval()
        with torch.no_grad():
            full = model(gm.shift_right(sched), _cond(3))
            c_emb = model.embed_cond(_cond(3))
            state, prev = None, torch.full((3,), tm.BOS, dtype=torch.long)
            worst = 0.0
            for s in range(sm.NUM_SLOTS):
                logits, state = model.step(prev, c_emb, state, s)
                worst = max(worst, float((logits - full[:, s]).abs().max()))
                prev = sched[:, s]
            d_head = cfg.d_model // cfg.heads
            assert len(state) == 2 * cfg.layers
            assert all(t.shape == (3, cfg.heads, sm.NUM_SLOTS, d_head) for t in state), [t.shape for t in state]
        assert worst < 1e-5, (cfg, worst)
    print("b. 1 歩ずつと一度にの logits が一致（3 構成）: OK")


def test_aggregate_gradient() -> None:
    """c. sample_soft の集計の勾配が全部の層と act_embed に届く"""
    torch.manual_seed(2)
    model = tm.TransformerScheduler()
    y, _, _ = ta.s2.sample_soft(model, _cond(6), torch.Generator().manual_seed(3), 1.0, 0)
    assert y.shape == (6, sm.NUM_ACT, sm.NUM_SLOTS) and torch.equal(y.sum(1), torch.ones(6, sm.NUM_SLOTS))
    (y[:, 0].mean() - y[:, 5].mean()).backward()
    parts = {"act_embed": model.act_embed, "cond_proj": model.cond_proj, "time_input": model.time_input,
             "out_proj": model.out_proj, **{f"blocks.{i}": b for i, b in enumerate(model.blocks)}}
    for name, part in parts.items():
        assert sum(float(p.grad.abs().sum()) for p in part.parameters() if p.grad is not None) > 0, name
    print("c. 集計の勾配が全部の層・act_embed・時刻埋め込みに届く: OK")


def test_detach_state() -> None:
    """d. 切り詰めた BPTT が状態のテンソルに効き、前向きの値は変わらない"""
    torch.manual_seed(3)
    model = tm.TransformerScheduler()
    y0, _, _ = ta.s2.sample_soft(model, _cond(4), torch.Generator().manual_seed(5), 1.0, 0)
    y1, _, _ = ta.s2.sample_soft(model, _cond(4), torch.Generator().manual_seed(5), 1.0, 16)
    assert torch.equal(y0, y1)
    print("d. 切り詰めた BPTT で状態を切っても前向きは同じ: OK")


def test_lm_sample_and_pool() -> None:
    """lm.sample・lm.group_pool がそのまま回る"""
    model = tm.TransformerScheduler().eval()
    acts = lm.sample(model, _cond(5), torch.Generator().manual_seed(7))
    assert acts.shape == (5, sm.NUM_SLOTS) and int(acts.max()) < sm.NUM_ACT
    pool = lm.group_pool(model, 2)
    assert pool.shape == (sm.D_GROUPS, 2, sm.NUM_SLOTS)
    print("lm.sample・lm.group_pool: OK")


def test_ckpt_and_names() -> None:
    """e. 保存と読み戻し・保存名・登録名"""
    torch.manual_seed(5)
    cfg = tm.TfConfig(layers=1, ffn=64)
    model = tm.TransformerScheduler(cfg)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "m.pt"
        tm.save_ckpt(model, path, 42)
        back = tm.load_model(path)
    assert back.cfg == cfg and all(torch.equal(v, back.state_dict()[k]) for k, v in model.state_dict().items())
    assert tm.ckpt_path(tm.TfConfig(), 42).name == "tf_ar_d64_l2_h4_ff128_wd0.01.pt"
    assert tm.ckpt_path(tm.TfConfig(), 43).name == "tf_ar_d64_l2_h4_ff128_wd0.01_s43.pt"
    assert ta.config_of("tf_ar") == tm.TfConfig()
    assert set(ta.NAMES) <= set(s2c.MODEL_ADAPTERS)
    print("e. ckpt の読み戻し・保存名・登録名: OK")


def _resume_matches(settings: Any) -> None:
    """共通の Stage 2 を 4 step 回したものと、2 step の ckpt から再開したものがビット単位で一致する"""
    tgt = s2c.st.load_stula_targets()
    every = np.ones(sm.D_GROUPS, dtype=bool)
    with tempfile.TemporaryDirectory() as tmp:
        full_dir, part_dir = Path(tmp) / "full", Path(tmp) / "part"
        torch.manual_seed(0)
        full = ta.TransformerAdapter("tf_ar", tm.TransformerScheduler(), 42)
        before = {k: v.clone() for k, v in full.model.state_dict().items()}
        full_hist = s2c.train_stage2(full, tgt, every, 42, settings, out_dir=full_dir)
        after = full.model.state_dict()
        assert any(not torch.equal(after[k], before[k]) for k in before if k.startswith("blocks.")), "層が動いていない"
        part_dir.mkdir()
        shutil.copy(s2c.ck.ckpt_path(full_dir, 2), s2c.ck.ckpt_path(part_dir, 2))
        torch.manual_seed(0)
        resumed = ta.TransformerAdapter("tf_ar", tm.TransformerScheduler(), 42)
        hist = s2c.train_stage2(resumed, tgt, every, 42, settings, out_dir=part_dir, resume=True)
    sa, sb = full.model.state_dict(), resumed.model.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa), "再開: 重みが違う"
    keys = [k for k in full_hist[-1] if k != "sec"]
    assert all(r1.get(k) == r2.get(k) for r1, r2 in zip(full_hist, hist) for k in keys), "再開: 記録が違う"


def test_common_loop_resume() -> None:
    """f. 共通の Stage 2 で回せて、再開がビット単位で一致する（素の設定と P08 の設定）"""
    base = dict(steps=4, d_sub=1, n=4, val_every=2, save_every=2)
    _resume_matches(s2c.Stage2Settings(**base))
    _resume_matches(s2c.Stage2Settings(agg_weight="var", agg_rate="prob", gnb_alpha=0.3, **base))
    print("f. 共通の Stage 2 で回せる・再開がビット単位で一致（素の設定・P08 の設定）: OK")


if __name__ == "__main__":
    test_causal()
    test_step_matches_forward()
    test_aggregate_gradient()
    test_detach_state()
    test_lm_sample_and_pool()
    test_ckpt_and_names()
    test_common_loop_resume()
    print("all OK")
