"""
P07 敵対的損失つきの Fine-tuning（model.py・stage2_adapter.py・共通の Stage 2 の γ）の単体テスト

    a. rollout_with_hidden は gen.rollout と同じ値・同じ乱数の消費で、隠れ状態から logits を作り直せる
    b. teacher_forced_hidden は cg.teacher_forced_logits と同じ logits・同じ乱数の消費
    c. Professor Forcing の 1 更新: 損失が有限、識別器と生成器が動く、識別器に勾配が溜まらない
    d. Professor Forcing の途中保存と再開: 2 epoch 回した結果と、1 epoch 目の latest.pt から続けた結果が一致する
    e. add_loss_grads: 足した勾配が 3 つの損失の和の勾配と一致し、ノルムと cos が手で計算した値と一致する
    f. 共通の Stage 2 の γ: γ = 0 なら config と保存名は前と同じ、γ と adapter の組み合わせが合わなければ止める
    g. 3 つの敵対的損失（adv・fm・pf）と none が共通の Stage 2 で回り、記録に勾配のノルムと cos が入り、
       再開がビット単位で一致する。fm は識別器が動かず、adv・pf は動く

    .venv/bin/python src/models/AdversarialFT/test_model.py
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
import torch.nn as nn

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
am: Any = _load("adversarial_ft_model", HERE / "model.py")
aa: Any = _load("stage2_adapter_adversarialft", HERE / "stage2_adapter.py")
cg: Any = am.cg
rc: Any = am.rc
sm: Any = rc.sm


def _cond(n: int) -> torch.Tensor:
    """群の条件を n 行"""
    return torch.as_tensor(sm.cond_grid(), dtype=torch.long)[torch.arange(n) % sm.D_GROUPS]


def _gen(seed: int = 0) -> Any:
    """z_proj も 0 でない、乱数で初期化した生成器"""
    torch.manual_seed(seed)
    return rc.RCGANGenerator(cg.GEN_CFG)


def test_rollout_with_hidden() -> None:
    """a. gen.rollout と一致し、隠れ状態から logits を作り直せる"""
    gen = _gen().eval()
    with torch.no_grad():
        ref = gen.rollout(_cond(5), torch.Generator().manual_seed(3), 1.0)
        g = torch.Generator().manual_seed(3)
        roll, h = am.rollout_with_hidden(gen, _cond(5), g)
        after = torch.rand(1, generator=g)
        ref_after = torch.Generator().manual_seed(3)
        gen.rollout(_cond(5), ref_after, 1.0)
    assert torch.equal(roll.acts, ref.acts) and torch.allclose(roll.logits, ref.logits, atol=1e-6)
    assert torch.equal(after, torch.rand(1, generator=ref_after)), "乱数の消費が違う"
    assert h.shape == (5, sm.NUM_SLOTS, cg.GEN_CFG.hidden)
    assert torch.allclose(gen.out_proj(h), roll.logits, atol=1e-6)
    print("a. rollout_with_hidden が gen.rollout と一致: OK")


def test_teacher_forced_hidden() -> None:
    """b. cg.teacher_forced_logits と一致"""
    gen = _gen(1).eval()
    sched = torch.randint(0, sm.NUM_ACT, (4, sm.NUM_SLOTS), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        ref = cg.teacher_forced_logits(gen, _cond(4), sched, torch.Generator().manual_seed(5))
        h, logits = am.teacher_forced_hidden(gen, _cond(4), sched, torch.Generator().manual_seed(5))
    assert torch.equal(logits, ref) and h.shape == (4, sm.NUM_SLOTS, cg.GEN_CFG.hidden)
    print("b. teacher_forced_hidden が cg.teacher_forced_logits と一致: OK")


def test_pf_step() -> None:
    """c. Professor Forcing の 1 更新"""
    gen = _gen(2).train()
    disc = am.PFDiscriminator(cg.GEN_CFG.hidden)
    opt_g = torch.optim.Adam(gen.parameters(), lr=1e-3)
    opt_d = torch.optim.Adam(disc.parameters(), lr=1e-3)
    sched = torch.randint(0, sm.NUM_ACT, (6, sm.NUM_SLOTS), generator=torch.Generator().manual_seed(1))
    g0 = {k: v.clone() for k, v in gen.state_dict().items()}
    d0 = {k: v.clone() for k, v in disc.state_dict().items()}
    log = am.train_step(gen, disc, opt_g, opt_d, am.PFConfig(), _cond(6), sched, torch.Generator().manual_seed(2))
    assert all(math.isfinite(v) for v in log.values()), log
    assert any(not torch.equal(v, g0[k]) for k, v in gen.state_dict().items())
    assert any(not torch.equal(v, d0[k]) for k, v in disc.state_dict().items())
    assert all(p.requires_grad for p in disc.parameters())
    print(f"c. Professor Forcing の 1 更新（{ {k: round(v, 3) for k, v in log.items()} }）: OK")


def test_pf_resume() -> None:
    """d. 途中保存からの再開が止めずに回した結果と一致する"""
    with tempfile.TemporaryDirectory() as tmp:
        old = am.CKPT_DIR
        am.CKPT_DIR = Path(tmp)
        try:                                   # 最後の epoch は SAVE_EVERY によらず latest.pt に書く
            g_full, d_full, _ = am.train(epochs=2, save=True, max_batches=2)
            latest = am.run_dir(am.PFConfig(), am.SEED) / "latest.pt"
            ck = torch.load(latest, weights_only=False)
            assert ck["config"]["epoch"] == 2
            shutil.rmtree(am.run_dir(am.PFConfig(), am.SEED))
            am.train(epochs=1, save=True, max_batches=2)
            g_res, d_res, hist = am.train(epochs=2, save=True, resume=True, max_batches=2)
        finally:
            am.CKPT_DIR = old
    for a, b in ((g_full, g_res), (d_full, d_res)):
        sa, sb = a.state_dict(), b.state_dict()
        assert all(torch.equal(sa[k], sb[k]) for k in sa), "再開: 重みが違う"
    assert len(hist["epoch"]) == 2
    print("d. Professor Forcing の再開が止めずに回した結果と一致: OK")


def test_add_loss_grads() -> None:
    """e. add_loss_grads の和・ノルム・cos"""
    torch.manual_seed(0)
    net = nn.Linear(4, 3)
    x = torch.randn(8, 4)
    losses = [lambda: net(x).pow(2).mean(), lambda: net(x).sin().mean(), lambda: (net(x) * 0.5).exp().mean()]
    params = list(net.parameters())

    def flat() -> torch.Tensor:
        assert all(p.grad is not None for p in params)
        return torch.cat([p.grad.flatten() for p in params if p.grad is not None]).double()

    grads = []
    for f in losses:
        net.zero_grad(set_to_none=True)
        f().backward()
        grads.append(flat())
    net.zero_grad(set_to_none=True)
    losses[0]().backward()
    log = s2c.add_loss_grads(params, losses[1](), losses[2]())
    total = flat()
    assert torch.allclose(total, grads[0] + grads[1] + grads[2], atol=1e-6)
    cos = torch.nn.functional.cosine_similarity
    assert abs(log["cos_agg_adv"] - float(cos(grads[0], grads[2], dim=0))) < 1e-9
    assert abs(log["cos_pre_adv"] - float(cos(grads[1], grads[2], dim=0))) < 1e-9
    assert abs(log["gnorm_adv"] - float(grads[2].norm())) < 1e-9
    assert log["tug_cos"] == log["cos_agg_pre"]
    print("e. add_loss_grads の和・ノルム・cos: OK")


def test_gamma_settings() -> None:
    """f. γ = 0 なら前と同じ、組み合わせが合わなければ止める"""
    s0 = s2c.Stage2Settings()
    assert "gamma" not in s2c.settings_config(s0) and s0.variant_tag("cpu") == "_lam0.01_cpu"
    assert s2c.Stage2Settings(gamma=0.01).variant_tag("cpu") == "_lam0.01_gam0.01_cpu"
    assert s2c.settings_config(s2c.Stage2Settings(gamma=0.1))["gamma"] == 0.1
    tgt = s2c.st.load_stula_targets()
    every = np.ones(sm.D_GROUPS, dtype=bool)
    none = aa.AdversarialFTAdapter("advft_lstm_none", _gen(), None, None, 42)
    adv = aa.AdversarialFTAdapter("advft_gan_adv", _gen(), cg.BiLSTMDiscriminator(), None, 42)
    for adapter, gamma in ((none, 0.01), (adv, 0.0)):
        try:
            s2c.train_stage2(adapter, tgt, every, 42, s2c.Stage2Settings(steps=1, d_sub=1, n=2, gamma=gamma))
        except ValueError:
            continue
        raise AssertionError(f"{adapter.name} γ={gamma} で止まらなかった")
    assert set(aa.NAMES) <= set(s2c.MODEL_ADAPTERS)
    print("f. γ = 0 の config・保存名は前と同じ、合わない組み合わせは止める: OK")


def _adapter(name: str) -> Any:
    """乱数で初期化した生成器と識別器で adapter を作る（事前学習の ckpt を使わない）"""
    start, mode = aa.CONFIGS[name]
    torch.manual_seed(7)
    disc: nn.Module | None = None
    if mode in ("adv", "fm"):
        disc = cg.BiLSTMDiscriminator()
    elif mode == "pf":
        disc = am.PFDiscriminator(cg.GEN_CFG.hidden)
    del start
    return aa.AdversarialFTAdapter(name, _gen(3), disc, None, 42)


def test_common_loop() -> None:
    """g. 共通の Stage 2 で回り、記録が揃い、再開がビット単位で一致する"""
    tgt = s2c.st.load_stula_targets()
    every = np.ones(sm.D_GROUPS, dtype=bool)
    for name, gamma in (("advft_gan_adv", 0.1), ("advft_gan_fm", 0.1), ("advft_pf_pf", 0.1), ("advft_gan_none", 0.0)):
        settings = s2c.Stage2Settings(steps=4, d_sub=1, n=4, val_every=2, save_every=2, gamma=gamma)
        with tempfile.TemporaryDirectory() as tmp:
            full_dir, part_dir = Path(tmp) / "full", Path(tmp) / "part"
            full = _adapter(name)
            d_before = None if full.disc is None else {k: v.clone() for k, v in full.disc.state_dict().items()}
            hist_full = s2c.train_stage2(full, tgt, every, 42, settings, out_dir=full_dir)
            part_dir.mkdir()
            shutil.copy(s2c.ck.ckpt_path(full_dir, 2), s2c.ck.ckpt_path(part_dir, 2))
            resumed = _adapter(name)
            hist_res = s2c.train_stage2(resumed, tgt, every, 42, settings, out_dir=part_dir, resume=True)
        sa, sb = full.model.state_dict(), resumed.model.state_dict()
        assert all(torch.equal(sa[k], sb[k]) for k in sa), f"{name}: 再開で重みが違う"
        keys = [k for k in hist_full[-1] if k != "sec"]
        assert all(r1.get(k) == r2.get(k) for r1, r2 in zip(hist_full, hist_res) for k in keys), f"{name}: 記録が違う"
        last = hist_full[-1]
        if gamma > 0:
            need = {"L_agg", "L_reh", "L_adv", "L_G", "lam", "gamma", "gnorm_agg", "gnorm_pre", "gnorm_adv",
                    "cos_agg_pre", "cos_agg_adv", "cos_pre_adv"}
            assert need <= set(last), need - set(last)
            assert all(math.isfinite(last[k]) for k in need), last
            assert d_before is not None and full.disc is not None
            moved = any(not torch.equal(v, d_before[k]) for k, v in full.disc.state_dict().items())
            assert moved == (aa.CONFIGS[name][1] != "fm"), f"{name}: 識別器の動きが違う（moved={moved}）"
            if aa.CONFIGS[name][1] != "fm":
                assert "L_D" in last
        else:
            assert "L_adv" not in last and "tug_cos" in last
        print(f"   {name} γ={gamma}: L_agg={last['L_agg']:.5f}  L_adv={last.get('L_adv', float('nan')):.4f}  "
              f"cos_agg_adv={last.get('cos_agg_adv', float('nan')):+.3f}")
    print("g. 4 つの構成が共通の Stage 2 で回り、記録が揃い、再開がビット単位で一致: OK")


if __name__ == "__main__":
    test_rollout_with_hidden()
    test_teacher_forced_hidden()
    test_pf_step()
    test_pf_resume()
    test_add_loss_grads()
    test_gamma_settings()
    test_common_loop()
    print("all OK")
