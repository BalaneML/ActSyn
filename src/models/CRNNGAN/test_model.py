"""
P02 C-RNN-GAN（model.py・stage2_adapter.py）の単体テスト

    a. Stage 1a の写し: z_proj = 0 の生成器の teacher forcing の logits が LSTM の Pre-trained と一致する
    b. 識別器: 出力の形、log_d が素直な式と一致する
    c. 凍結の規則: 釣り合いの点では止めない、識別器が強すぎれば識別器を、生成器が強すぎれば生成器を止める
    d. 1 更新: 損失が有限で、止めない側だけが動く（識別器の勾配は生成器の更新に溜まらない）
    e. 途中保存と再開: 2 epoch 回した結果と、1 epoch 目の latest.pt から続けた結果が一致する
    f. 共通の Stage 2 で回せて、再開がビット単位で一致する（リハーサルは最尤、識別器なし）

    .venv/bin/python src/models/CRNNGAN/test_model.py
"""
import importlib.util
import math
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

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
cg: Any = _load("crnngan_model", HERE / "model.py")
ca: Any = _load("stage2_adapter_crnngan", HERE / "stage2_adapter.py")
sm: Any = cg.sm


def _cond(n: int) -> torch.Tensor:
    """群の条件を n 行"""
    return torch.as_tensor(sm.cond_grid(), dtype=torch.long)[torch.arange(n) % sm.D_GROUPS]


def _sched(n: int, seed: int = 0) -> torch.Tensor:
    """でたらめな 1 日を n 行"""
    return torch.randint(0, sm.NUM_ACT, (n, sm.NUM_SLOTS), generator=torch.Generator().manual_seed(seed))


def test_copy_from_lstm() -> None:
    """a. z_proj = 0 なら teacher forcing の logits が LSTM の Pre-trained と一致する"""
    gen = cg.generator_from_lstm(42)
    lstm = cg.s2.load_pretrained(42, device="cpu")
    cond, sched = _cond(6), _sched(6)
    with torch.no_grad():
        a = cg.teacher_forced_logits(gen, cond, sched, torch.Generator().manual_seed(1))
        b = lstm(cg.gm.shift_right(sched), cond)
    assert torch.allclose(a, b, atol=1e-5), float((a - b).abs().max())
    assert float(gen.z_proj.weight.abs().sum()) == 0.0
    print(f"a. Stage 1a の写し（最大差 {float((a - b).abs().max()):.1e}）: OK")


def test_discriminator() -> None:
    """b. 出力の形と log_d"""
    torch.manual_seed(0)
    disc = cg.BiLSTMDiscriminator()
    x = F.one_hot(_sched(4), sm.NUM_ACT).float()
    logits, feats = disc(x, _cond(4))
    assert logits.shape == (4, sm.NUM_SLOTS) and feats.shape == (4, sm.NUM_SLOTS, 128)
    ld, l1md = cg.log_d(logits)
    d = torch.sigmoid(logits).mean(dim=1)
    assert torch.allclose(ld, d.log(), atol=1e-6) and torch.allclose(l1md, (1 - d).log(), atol=1e-6)
    print("b. 識別器の形・log_d: OK")


def test_freeze_rule() -> None:
    """c. 凍結の規則"""
    assert cg.freeze_decision(2 * math.log(2), math.log(2)) == (False, False)
    assert cg.freeze_decision(0.4, 2.0) == (True, False)     # 識別器が強すぎる
    assert cg.freeze_decision(3.0, 0.3) == (False, True)     # 生成器が強すぎる
    print("c. 凍結の規則: OK")


def test_train_step() -> None:
    """d. 損失が有限で、止めない側だけが動く"""
    cfg = cg.CRNNGANConfig()
    torch.manual_seed(0)
    gen, disc = cg.generator_from_lstm(42), cg.BiLSTMDiscriminator(cfg)
    opt_g = torch.optim.Adam(gen.parameters(), lr=cg.LR, betas=cg.BETAS)
    opt_d = torch.optim.Adam(disc.parameters(), lr=cg.LR, betas=cg.BETAS)
    rng = torch.Generator().manual_seed(0)
    for fd, fg in ((False, False), (True, False), (False, True)):
        g0 = {k: v.clone() for k, v in gen.state_dict().items()}
        d0 = {k: v.clone() for k, v in disc.state_dict().items()}
        log = cg.train_step(gen, disc, opt_g, opt_d, cfg, _cond(8), _sched(8), rng, fd, fg)
        assert all(np.isfinite(v) for v in log.values()), log
        g_moved = any(not torch.equal(v, g0[k]) for k, v in gen.state_dict().items())
        d_moved = any(not torch.equal(v, d0[k]) for k, v in disc.state_dict().items())
        assert g_moved == (not fg) and d_moved == (not fd), (fd, fg, g_moved, d_moved)
    assert float(gen.z_proj.weight.abs().sum()) > 0, "z_proj に勾配が届いていない"
    assert all(p.requires_grad for p in disc.parameters())
    print("d. 1 更新・止める側は動かない・z_proj が学習される: OK")


def test_resume() -> None:
    """e. 2 epoch と、1 epoch 目からの再開が一致する"""
    with tempfile.TemporaryDirectory() as tmp:
        orig, orig_every = cg.CKPT_DIR, cg.SAVE_EVERY
        cg.CKPT_DIR, cg.SAVE_EVERY = Path(tmp), 1
        try:
            full, _, _ = cg.train(epochs=2, save=True, max_batches=2)
            sa = {k: v.clone() for k, v in full.state_dict().items()}
            latest = cg.run_dir(cg.CRNNGANConfig(), 42) / "latest.pt"
            ck = torch.load(latest, weights_only=False)
            assert ck["config"]["epoch"] == 2
            # 1 epoch だけ回して latest.pt を作り直し、そこから 2 epoch 目を回す
            cg.train(epochs=1, save=True, max_batches=2)
            resumed, _, hist = cg.train(epochs=2, save=True, resume=True, max_batches=2)
        finally:
            cg.CKPT_DIR, cg.SAVE_EVERY = orig, orig_every
    sb = resumed.state_dict()
    assert all(torch.allclose(sa[k], sb[k], atol=1e-6) for k in sa), "再開: 重みが違う"
    assert hist["epoch"] == [1.0, 2.0]
    print("e. 途中保存からの再開が止めずに回した結果と一致: OK")


def test_common_loop_resume() -> None:
    """f. 共通の Stage 2 で回し、step 2 から再開した結果が止めずに回した結果とビット単位で一致する"""
    tgt = s2c.st.load_stula_targets()
    every = np.ones(sm.D_GROUPS, dtype=bool)
    settings = s2c.Stage2Settings(steps=4, d_sub=1, n=4, val_every=2, save_every=2)
    with tempfile.TemporaryDirectory() as tmp:
        full_dir, part_dir = Path(tmp) / "full", Path(tmp) / "part"
        full = ca.CRNNGANAdapter(cg.generator_from_lstm(42), 42)
        full_hist = s2c.train_stage2(full, tgt, every, 42, settings, out_dir=full_dir)
        part_dir.mkdir()
        shutil.copy(s2c.ck.ckpt_path(full_dir, 2), s2c.ck.ckpt_path(part_dir, 2))
        torch.manual_seed(999)
        resumed = ca.CRNNGANAdapter(cg.generator_from_lstm(42), 42)
        hist = s2c.train_stage2(resumed, tgt, every, 42, settings, out_dir=part_dir, resume=True)
        sa, sb = full.model.state_dict(), resumed.model.state_dict()
        assert all(torch.equal(sa[k], sb[k]) for k in sa), "再開: 重みが違う"
        keys = [k for k in full_hist[-1] if k != "sec"]
        assert all(r1.get(k) == r2.get(k) for r1, r2 in zip(full_hist, hist) for k in keys), "再開: 記録が違う"
    print("f. 共通の Stage 2 で回せる・再開がビット単位で一致: OK")


if __name__ == "__main__":
    test_copy_from_lstm()
    test_discriminator()
    test_freeze_rule()
    test_train_step()
    test_resume()
    test_common_loop_resume()
    print("all OK")
