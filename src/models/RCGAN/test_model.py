"""
P01 RCGAN（model.py・stage2_adapter.py）の単体テスト

    a. 大きさ: 生成器は LSTM（42,196）＋ z_proj（1,088）= 43,284
    b. 生成: 前向きは硬い one-hot。同じ generator の種なら同じ値。gumbel_parts は s2c.straight_through_gumbel と同じ値
    c. 自己回帰の勾配: スロット 0 で引いた標本だけに掛けた損失の勾配が、戻した経路を通って act_embed の活動の行に届く
    d. 条件: cond_mode=none は条件を変えても同じ標本、input・init は条件で標本が変わる
    e. 更新の分離: critic_step は critic だけを動かし（勾配ペナルティの 2 階微分が CPU で通る）、
       generator_loss の勾配は生成器にだけ届く
    f. critic への表現: st・soft_gumbel・softmax のどれでも critic の値が有限で、st だけが硬い one-hot
    g. val: Wasserstein 推定は決定的
    h. ckpt: 生成器・critic・critic の optimizer・構成が保存して読み戻せる
    i. 共通の Stage 2 で回せて（critic も auxiliary_step で学習を続ける）、途中の ckpt からの再開が止めずに回した結果と
       ビット単位で一致する
    j. P04 の損失: wgan_gp・wgan・bce の critic_step が有限、wgan は重みを切り詰める、bce の生成器の損失は softplus(−D)、
       双方向・LayerNorm の critic が動く、optimizer と critic の更新回数が損失の既定に従う、保存名の印
    k. 途中保存からの再開: 2 epoch 目の latest.pt があれば 3 epoch 目から続く

    .venv/bin/python src/models/RCGAN/test_model.py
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
rc: Any = _load("rcgan_model", HERE / "model.py")
ra: Any = _load("stage2_adapter_rcgan", HERE / "stage2_adapter.py")
sm: Any = rc.sm


def _nets(cfg: Any = None, seed: int = 0) -> tuple[Any, Any]:
    """学習していない生成器と critic（CPU）"""
    cfg = rc.RCGANConfig() if cfg is None else cfg
    torch.manual_seed(seed)
    return rc.RCGANGenerator(cfg), rc.RCGANCritic(cfg)


def _adapter(seed: int = 0) -> Any:
    """学習していない RCGANAdapter（critic の optimizer は新品）"""
    gen, critic = _nets(seed=seed)
    return ra.RCGANAdapter(gen, critic, rc.make_optimizer(critic.parameters()).state_dict(), "final", 42)


def _cond(n: int) -> torch.Tensor:
    """群の条件を n 行"""
    return torch.as_tensor(sm.cond_grid(), dtype=torch.long)[torch.arange(n) % sm.D_GROUPS]


def _gen(seed: int) -> torch.Generator:
    """CPU の torch.Generator"""
    return torch.Generator().manual_seed(seed)


def test_size() -> None:
    """a. 生成器のパラメータ数"""
    gen, _ = _nets()
    assert rc.count_params(gen) == 42_196 + 1_088, rc.count_params(gen)
    print(f"a. 生成器 {rc.count_params(gen):,}: OK")


def test_generate() -> None:
    """b. 硬い one-hot・同じ種で同じ値・gumbel_parts と s2c.straight_through_gumbel の一致"""
    gen, _ = _nets()
    r1, r2 = gen.rollout(_cond(5), _gen(1)), gen.rollout(_cond(5), _gen(1))
    y = r1.y.detach()
    assert y.shape == (5, sm.NUM_SLOTS, sm.NUM_ACT) and torch.equal(y, r2.y.detach())
    assert torch.equal(y, y.round()) and torch.equal(y.sum(dim=2), torch.ones(5, sm.NUM_SLOTS))
    assert torch.equal(y.argmax(dim=2), r1.acts)
    logits = torch.randn(7, sm.NUM_ACT)
    y_a, _, a_a = rc.gumbel_parts(logits, _gen(3), 1.0)
    y_b, a_b = s2c.straight_through_gumbel(logits, _gen(3), 1.0)
    assert torch.equal(y_a, y_b) and torch.equal(a_a, a_b)
    print("b. 生成は硬い one-hot・再現性・straight_through_gumbel と一致: OK")


def test_feedback_gradient() -> None:
    """c. スロット 1 以降の logits の損失の勾配が、スロット 0 の標本を戻した経路で act_embed の活動の行に届く"""
    gen, _ = _nets()
    roll = gen.rollout(_cond(4), _gen(2))
    roll.logits[:, 1:].sum().backward()
    grad = gen.act_embed.weight.grad
    assert grad is not None
    assert float(grad[:sm.NUM_ACT].abs().sum()) > 0, "戻した標本の経路に勾配が流れていない"
    assert all(p.grad is not None for p in gen.parameters()), "勾配の届かないパラメータがある"
    print("c. 自己回帰の勾配が戻した標本の経路を通る: OK")


def test_conditioning() -> None:
    """d. none は条件に依らず、input・init は条件で変わる"""
    cond_a = _cond(28)
    cond_b = cond_a.flip(0)
    for mode, should_differ in (("none", False), ("input", True), ("init", True)):
        gen, _ = _nets(rc.RCGANConfig(cond_mode=mode))
        with torch.no_grad():
            la = gen.rollout(cond_a, _gen(4)).logits
            lb = gen.rollout(cond_b, _gen(4)).logits
        assert (not torch.equal(la, lb)) == should_differ, mode
    assert not hasattr(rc.RCGANGenerator(rc.RCGANConfig(cond_mode="none")), "cond_proj")
    print("d. 条件の入れ方 none / input / init: OK")


def test_update_separation() -> None:
    """e. critic_step は critic だけ（2 階微分が通る）、generator_loss の勾配は生成器だけ"""
    gen, critic = _nets()
    opt_d = rc.make_optimizer(critic.parameters())
    g_before = {k: v.clone() for k, v in gen.state_dict().items()}
    d_before = {k: v.clone() for k, v in critic.state_dict().items()}
    sched = torch.randint(0, sm.NUM_ACT, (8, sm.NUM_SLOTS), generator=_gen(2))
    log = rc.critic_step(gen, critic, opt_d, _cond(8), sched)
    assert all(np.isfinite(v) for v in log.values()) and log["gp"] >= 0
    assert all(torch.equal(v, g_before[k]) for k, v in gen.state_dict().items()), "critic_step が生成器を動かした"
    assert any(not torch.equal(v, d_before[k]) for k, v in critic.state_dict().items()), "critic が動いていない"
    for p in critic.parameters():
        p.grad = None
    rc.generator_loss(gen, critic, _cond(8)).backward()
    assert all(p.grad is None for p in critic.parameters()), "生成器の損失の勾配が critic に溜まった"
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in gen.parameters())
    print("e. 更新の分離・勾配ペナルティの 2 階微分: OK")


def test_fake_inputs() -> None:
    """f. 3 つの表現で critic の値が有限、st だけが硬い one-hot"""
    gen, _ = _nets()
    roll = gen.rollout(_cond(3), _gen(5))
    for kind in rc.FAKE_INPUTS:
        _, critic = _nets(rc.RCGANConfig(fake_input=kind))
        x = rc.critic_input(roll, kind)
        assert x.shape == (3, sm.NUM_SLOTS, sm.NUM_ACT)
        assert torch.isfinite(critic(x, _cond(3))).all()
        is_hard = torch.equal(x.detach(), x.detach().round())
        assert is_hard == (kind == "st"), kind
    print("f. critic への表現 st / soft_gumbel / softmax: OK")


def test_val_deterministic() -> None:
    """g. val の Wasserstein 推定は決定的"""
    gen, critic = _nets()
    _, val_part = rc.gm.load_split()
    loader = rc.gm.make_loader(val_part, shuffle=False)
    assert rc.val_wasserstein(gen, critic, loader) == rc.val_wasserstein(gen, critic, loader)
    print("g. val の決定性: OK")


def test_ckpt_roundtrip() -> None:
    """h. 生成器・critic・critic の optimizer・構成を保存して読み戻せる"""
    cfg = rc.RCGANConfig(cond_mode="init")
    gen, critic = _nets(cfg)
    opt_d = rc.make_optimizer(critic.parameters())
    rc.critic_step(gen, critic, opt_d, _cond(4), torch.zeros(4, sm.NUM_SLOTS, dtype=torch.long))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "g.pt"
        rc.save_ckpt(rc.snapshot(gen, critic, opt_d), path, cfg, 42)
        gen2, critic2, opt_state = rc.load_ckpt(path)
    assert gen2.cfg == cfg
    assert all(torch.equal(a, b) for a, b in zip(gen.state_dict().values(), gen2.state_dict().values()))
    assert all(torch.equal(a, b) for a, b in zip(critic.state_dict().values(), critic2.state_dict().values()))
    assert opt_state["state"].keys() == opt_d.state_dict()["state"].keys()
    assert rc.ckpt_path(rc.RCGANConfig(), 42, "final").name == "rcgan_zs16_h64_ch128_final.pt"
    assert rc.ckpt_path(rc.RCGANConfig(cond_mode="none"), 43, "valbest").name == "rgan_zs16_h64_ch128_valbest_s43.pt"
    print("h. ckpt の保存と読み戻し・保存名: OK")


def test_common_loop_resume() -> None:
    """i. 共通の Stage 2 で回し、step 2 から再開した結果が止めずに回した結果とビット単位で一致する"""
    tgt = s2c.st.load_stula_targets()
    every = np.ones(sm.D_GROUPS, dtype=bool)
    settings = s2c.Stage2Settings(steps=4, d_sub=1, n=4, val_every=2, save_every=2)
    with tempfile.TemporaryDirectory() as tmp:
        full_dir, part_dir = Path(tmp) / "full", Path(tmp) / "part"
        full = _adapter()
        full_hist = s2c.train_stage2(full, tgt, every, 42, settings, out_dir=full_dir)
        part_dir.mkdir()
        shutil.copy(s2c.ck.ckpt_path(full_dir, 2), s2c.ck.ckpt_path(part_dir, 2))
        torch.manual_seed(999)
        resumed = _adapter()
        hist = s2c.train_stage2(resumed, tgt, every, 42, settings, out_dir=part_dir, resume=True)
        for a, b in ((full.model, resumed.model), (full.critic, resumed.critic)):
            sa, sb = a.state_dict(), b.state_dict()
            assert all(torch.equal(sa[k], sb[k]) for k in sa), "再開: 重みが違う"
        oa, ob = full.opt_d.state_dict()["state"], resumed.opt_d.state_dict()["state"]
        assert all(torch.equal(oa[i]["exp_avg"], ob[i]["exp_avg"]) for i in oa), "再開: critic の optimizer が違う"
        keys = [k for k in full_hist[-1] if k != "sec"]
        assert all(r1.get(k) == r2.get(k) for r1, r2 in zip(full_hist, hist) for k in keys), "再開: 記録が違う"
        assert "critic_w_est" in full_hist[-1]
    print("i. 共通の Stage 2 で回せる（critic も学習）・再開がビット単位で一致: OK")


def test_p04_losses() -> None:
    """j. P04 の損失・critic の部品・optimizer・保存名"""
    sched = torch.randint(0, sm.NUM_ACT, (8, sm.NUM_SLOTS), generator=_gen(7))
    for loss in rc.GAN_LOSSES:
        cfg = rc.RCGANConfig(loss=loss, critic_bidir=(loss == "bce"), critic_norm="layer" if loss == "wgan" else "none")
        gen, critic = _nets(cfg)
        opt_d = rc.make_optimizer(critic.parameters(), cfg, "critic")
        log = rc.critic_step(gen, critic, opt_d, _cond(8), sched)
        assert all(np.isfinite(v) for v in log.values()), (loss, log)
        if loss == "wgan":
            assert max(float(p.abs().max()) for p in critic.parameters()) <= rc.WGAN_CLIP + 1e-7
            assert isinstance(opt_d, torch.optim.RMSprop) and cfg.critic_steps == 5
        if loss == "bce":
            assert cfg.critic_steps == 1 and opt_d.param_groups[0]["betas"] == (0.5, 0.999)
        torch.manual_seed(3)
        g_loss = rc.generator_loss(gen, critic, _cond(8))
        assert torch.isfinite(g_loss) and (float(g_loss) > 0 if loss == "bce" else True)
    assert rc.RCGANConfig(loss="bce", critic_hidden=64).tag() == "_zs16_h64_ch64_bce"
    assert rc.RCGANConfig(critic_bidir=True, critic_norm="layer", lr_d=3e-4).tag() == "_zs16_h64_ch128_bidir_layernorm_lrd0.0003"
    default_opt = rc.make_optimizer(_nets()[1].parameters(), rc.RCGANConfig(), "critic")
    assert default_opt.param_groups[0]["lr"] == rc.LR and default_opt.param_groups[0]["betas"] == rc.BETAS
    print("j. P04 の損失・critic の部品・optimizer・保存名: OK")


def test_train_resume() -> None:
    """k. latest.pt からの再開"""
    with tempfile.TemporaryDirectory() as tmp:
        orig = rc.CKPT_DIR
        rc.CKPT_DIR = Path(tmp)
        orig_steps = rc.G_STEPS_PER_EPOCH
        rc.G_STEPS_PER_EPOCH = 1
        try:
            cfg = rc.RCGANConfig(loss="bce")
            rc.train(cfg, epochs=2, save=True)
            latest = rc.run_dir(cfg, 42, 2) / "latest.pt"
            assert torch.load(latest, weights_only=False)["epoch"] == 2
            ck = torch.load(latest, weights_only=False)
            ck["epoch"] = 1
            ck["history"] = {k: v[:1] for k, v in ck["history"].items()}
            torch.save(ck, latest)
            _, _, hist = rc.train(cfg, epochs=2, save=True, resume=True)
        finally:
            rc.CKPT_DIR = orig
            rc.G_STEPS_PER_EPOCH = orig_steps
    assert hist["epoch"] == [1.0, 2.0]
    print("k. 途中保存からの再開: OK")


if __name__ == "__main__":
    test_size()
    test_generate()
    test_feedback_gradient()
    test_conditioning()
    test_update_separation()
    test_fake_inputs()
    test_val_deterministic()
    test_ckpt_roundtrip()
    test_common_loop_resume()
    test_p04_losses()
    test_train_resume()
    print("all OK")
