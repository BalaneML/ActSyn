"""
P03 TimeGAN（model.py・stage2_adapter.py）の単体テスト

    a. 形: 5 つのネットワークの出力の形、生成は硬い one-hot、同じ種なら同じ値
    b. 段ごとの更新: 段 1 は Embedder・Recovery だけ、段 2 は Supervisor だけ（G_loss_S は実データの h しか使わない）、
       段 3 は Discriminator 以外の 4 つ（と D_loss > 0.15 なら Discriminator）が動く
    c. 集計の勾配: 生成した硬い one-hot の和の勾配が Recovery・Supervisor を通って Generator に届く
    d. 教師ありの項: use_sup の有無で g_loss の差が 100·√G_loss_S に一致する
    e. 途中保存と再開: 通しで回した結果と、途中の latest.pt から続けた結果が一致する
    f. 共通の Stage 2 で timegan・timegan_sup が回せて、再開がビット単位で一致し、更新されるのは Generator・Supervisor だけ

    .venv/bin/python src/models/TimeGAN/test_model.py
"""
import importlib.util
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
tg: Any = _load("timegan_model", HERE / "model.py")
ta: Any = _load("stage2_adapter_timegan", HERE / "stage2_adapter.py")
sm: Any = tg.sm
PARTS = ("embedder", "recovery", "generator", "supervisor", "discriminator")


def _cond(n: int) -> torch.Tensor:
    """群の条件を n 行"""
    return torch.as_tensor(sm.cond_grid(), dtype=torch.long)[torch.arange(n) % sm.D_GROUPS]


def _batches(n: int = 8) -> Any:
    """でたらめなミニバッチを返し続ける関数"""
    g = torch.Generator().manual_seed(0)

    def nxt() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _cond(n), torch.randint(0, sm.NUM_ACT, (n, sm.NUM_SLOTS), generator=g), torch.ones(n)
    return nxt


def _moved(model: Any, before: dict[str, dict[str, torch.Tensor]]) -> set[str]:
    """before から値が変わったネットワークの名前"""
    return {p for p in PARTS
            if any(not torch.equal(v, before[p][k]) for k, v in getattr(model, p).state_dict().items())}


def _snap(model: Any) -> dict[str, dict[str, torch.Tensor]]:
    """5 つのネットワークの重みの写し"""
    return {p: {k: v.clone() for k, v in getattr(model, p).state_dict().items()} for p in PARTS}


def test_shapes() -> None:
    """a. 出力の形・硬い one-hot・再現性"""
    torch.manual_seed(0)
    model = tg.TimeGAN()
    cond = _cond(5)
    z = model.noise(5, torch.Generator().manual_seed(1))
    e_hat, h_hat, logits = model.generate_logits(cond, z)
    assert e_hat.shape == h_hat.shape == (5, sm.NUM_SLOTS, tg.HIDDEN) and logits.shape == (5, sm.NUM_SLOTS, sm.NUM_ACT)
    assert model.disc(h_hat, cond).shape == (5, sm.NUM_SLOTS)
    y1 = model.sample(cond, torch.Generator().manual_seed(2)).detach()
    y2 = model.sample(cond, torch.Generator().manual_seed(2)).detach()
    assert torch.equal(y1, y2) and torch.equal(y1, y1.round()) and torch.equal(y1.sum(2), torch.ones(5, sm.NUM_SLOTS))
    print("a. 形・硬い one-hot・再現性: OK")


def test_phase_updates() -> None:
    """b. 段ごとに動くネットワーク"""
    torch.manual_seed(0)
    model = tg.TimeGAN()
    opts = tg.Optimizers(model)
    rng = torch.Generator().manual_seed(0)
    nxt = _batches()
    for phase, expect in (("emb", {"embedder", "recovery"}), ("sup", {"supervisor"})):
        before = _snap(model)
        tg.train_batch(model, opts, phase, nxt, rng, "cpu")
        assert _moved(model, before) == expect, (phase, _moved(model, before))
    before = _snap(model)
    log = tg.train_batch(model, opts, "joint", nxt, rng, "cpu")
    expect = {"embedder", "recovery", "generator", "supervisor"} | ({"discriminator"} if log["d_trained"] else set())
    assert _moved(model, before) == expect, _moved(model, before)
    assert all(np.isfinite(v) for v in log.values()), log
    print(f"b. 段ごとの更新（段 3 の D_loss {log['d_loss']:.3f}）: OK")


def test_aggregate_gradient() -> None:
    """c. 硬い one-hot の集計の勾配が Generator に届く"""
    torch.manual_seed(0)
    model = tg.TimeGAN()
    y = model.sample(_cond(6), torch.Generator().manual_seed(3))
    (y[..., 0].mean() - y[..., 5].mean()).backward()
    for part in ("generator", "supervisor", "recovery"):
        grads = [p.grad for p in getattr(model, part).parameters()]
        assert all(g is not None for g in grads) and sum(float(g.abs().sum()) for g in grads) > 0, part
    assert all(p.grad is None for p in model.embedder.parameters())
    print("c. 集計の勾配が Recovery・Supervisor を通って Generator に届く: OK")


def test_supervised_term() -> None:
    """d. use_sup の差は 100·√G_loss_S"""
    torch.manual_seed(0)
    model = tg.TimeGAN()
    cond, sched, _ = _batches()()
    x = F.one_hot(sched, sm.NUM_ACT).float()
    z = model.noise(8, torch.Generator().manual_seed(4))
    with torch.no_grad():
        a = tg.generator_losses(model, x, cond, z, use_sup=True)
        b = tg.generator_losses(model, x, cond, z, use_sup=False)
    assert torch.allclose(a["g_loss"] - b["g_loss"], tg.W_SUP * torch.sqrt(a["g_s"]), atol=1e-5)
    print("d. 教師ありの項: OK")


def test_resume() -> None:
    """e. 通しと再開の一致（各段 1 epoch・2 反復）"""
    full_cfg = (tg.EMB_EPOCHS, tg.SUP_EPOCHS, tg.JOINT_EPOCHS, tg.CKPT_DIR, tg.SAVE_EVERY)
    with tempfile.TemporaryDirectory() as tmp:
        tg.EMB_EPOCHS, tg.SUP_EPOCHS, tg.JOINT_EPOCHS, tg.CKPT_DIR, tg.SAVE_EVERY = 1, 1, 2, Path(tmp), 1
        try:
            full, _ = tg.train(save=True, max_batches=2)
            sa = {k: v.clone() for k, v in full.state_dict().items()}
            tg.train(save=True, max_batches=2, stop_after=2)
            resumed, hist = tg.train(save=True, resume=True, max_batches=2)
        finally:
            tg.EMB_EPOCHS, tg.SUP_EPOCHS, tg.JOINT_EPOCHS, tg.CKPT_DIR, tg.SAVE_EVERY = full_cfg
    sb = resumed.state_dict()
    assert all(torch.allclose(sa[k], sb[k], atol=1e-6) for k in sa), "再開: 重みが違う"
    assert hist["epoch"] == [1.0, 2.0, 3.0, 4.0]
    print("e. 途中保存からの再開が通しの結果と一致: OK")


def test_common_loop_resume() -> None:
    """f. 共通の Stage 2 で回せて、再開がビット単位で一致し、動くのは Generator・Supervisor だけ"""
    tgt = s2c.st.load_stula_targets()
    every = np.ones(sm.D_GROUPS, dtype=bool)
    settings = s2c.Stage2Settings(steps=4, d_sub=1, n=4, val_every=2, save_every=2)
    for name in ta.NAMES:
        with tempfile.TemporaryDirectory() as tmp:
            full_dir, part_dir = Path(tmp) / "full", Path(tmp) / "part"
            torch.manual_seed(0)
            full = ta.TimeGANAdapter(name, tg.TimeGAN(), None, 42)
            before = _snap(full.model)
            full_hist = s2c.train_stage2(full, tgt, every, 42, settings, out_dir=full_dir)
            moved = _moved(full.model, before)
            assert moved >= {"generator", "supervisor"} and not moved & {"embedder", "recovery"}, moved
            part_dir.mkdir()
            shutil.copy(s2c.ck.ckpt_path(full_dir, 2), s2c.ck.ckpt_path(part_dir, 2))
            torch.manual_seed(0)
            resumed = ta.TimeGANAdapter(name, tg.TimeGAN(), None, 42)
            hist = s2c.train_stage2(resumed, tgt, every, 42, settings, out_dir=part_dir, resume=True)
            sa, sb = full.model.state_dict(), resumed.model.state_dict()
            assert all(torch.equal(sa[k], sb[k]) for k in sa), f"{name} 再開: 重みが違う"
            keys = [k for k in full_hist[-1] if k != "sec"]
            assert all(r1.get(k) == r2.get(k) for r1, r2 in zip(full_hist, hist) for k in keys), f"{name} 再開: 記録が違う"
    print("f. 共通の Stage 2 で timegan・timegan_sup が回せる・再開がビット単位で一致: OK")


if __name__ == "__main__":
    test_shapes()
    test_phase_updates()
    test_aggregate_gradient()
    test_supervised_term()
    test_resume()
    test_common_loop_resume()
    print("all OK")
