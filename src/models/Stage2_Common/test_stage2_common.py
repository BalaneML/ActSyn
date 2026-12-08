"""
共通の Stage 2（stage2_common.py）の単体テスト

    a. straight-through Gumbel: 共通の関数が LSTM_Aggregate/stage2_agg.py の同名の関数と同じ値を返す
    b. 既存の LSTM の Stage 2 と同じ計算: lr を 3 群とも 1e-3 にした stage2_agg.train_stage2 と、重みがビット単位で一致し、
       損失の記録も一致する（LSTM と GRU_Minimal の両方。val を毎 step 測り、乱数の消費の順序まで確かめる）
    c. 再開: 途中の ckpt から再開した結果が、止めずに回した結果とビット単位で一致する
       （epoch の途中から再開する場合と、epoch をちょうど使い切った step から再開する場合）
    d. 上書きしない: resume なしで ckpt が既にあると止まる。設定が違う ckpt からは再開しない
    e. 生成の前向きは硬い one-hot（LSTM と GRU_Minimal）
    f. 保存名: 変種の印は λ と計算場所を常に書き、既定と違う設定だけを足す
    g. CLI の --lr: 設定に渡り、既定と違うときだけ保存名に _lr{値} が付く
    h. L_agg^ω の重み・保存名・config・CLI
    i. agg_rate = prob の生成と 2 更新
    j. GNB（P08）の LambdaBalancer：λ_raw の式・移動平均・上下限・warmup・決め直す間隔・history からの復元
    k. GNB の balance_and_add_grads：θ.grad = g_agg + λ_t·g_pre、tug_ratio = α（移動平均・上下限なし）、None の勾配
    l. GNB の設定：α = 0 なら保存名・config が変わらない、印、CLI、scope のパラメータ
    m. GNB の学習（attn_lstm）：2 更新が通る、再開が止めずに回した結果とビット単位で一致する

    .venv/bin/python src/models/Stage2_Common/test_stage2_common.py
"""
import dataclasses
import importlib.util
import math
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


s2c: Any = _load("stage2_common", HERE / "stage2_common.py")
s2: Any = _load("lstm_stage2_agg", HERE.parent / "LSTM_Aggregate" / "stage2_agg.py")
sm: Any = s2c.sm
SEED = 42
TGT: dict = s2c.st.load_stula_targets()
EVERY = np.ones(sm.D_GROUPS, dtype=bool)
EXACT_KEYS = ("L_agg", "L_reh", "L_reh_val", "rate_mae", "rate_mse")      # ビット単位で一致すべき記録


def _same_weights(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    """2 つのモデルの全パラメータ・バッファがビット単位で同じか"""
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def _same_history(h1: list[dict[str, float]], h2: list[dict[str, float]], keys: tuple[str, ...]) -> bool:
    """記録の keys が全 step で同じ値か（どちらにも無い step は飛ばす）"""
    if len(h1) != len(h2):
        return False
    for r1, r2 in zip(h1, h2):
        for k in keys:
            if (k in r1) != (k in r2) or (k in r1 and r1[k] != r2[k]):
                return False
    return True


def test_gumbel() -> None:
    """a. 共通の straight_through_gumbel が LSTM の Stage 2 の同名の関数と同じ値を返す"""
    logits = torch.randn(64, sm.NUM_ACT, generator=torch.Generator().manual_seed(0))
    y1, a1 = s2c.straight_through_gumbel(logits, torch.Generator().manual_seed(7), 1.0)
    y2, a2 = s2.straight_through_gumbel(logits, torch.Generator().manual_seed(7), 1.0)
    assert torch.equal(y1, y2) and torch.equal(a1, a2)
    print("a. straight-through Gumbel が LSTM の Stage 2 と一致: OK")


def test_same_as_lstm_stage2(cell: str) -> None:
    """b. lr を 3 群とも 1e-3 にした既存の Stage 2 と、重み・損失の記録がビット単位で一致する"""
    steps, d_sub, n = 5, 2, 8
    old_model = s2.load_pretrained(SEED, cell, "cpu")
    old_hist = s2.train_stage2(old_model, TGT, EVERY, SEED, lam=0.01, steps=steps, d_sub=d_sub, n=n, tau=1.0,
                               bptt=0, lr_cond=1e-3, lr_time=1e-3, lr_rest=1e-3, weight_decay=0.0, out_dir=None,
                               val_every=1, cell=cell, agg_loss="mse")
    adapter = s2c.load_adapter(cell, SEED, "cpu")
    new_hist = s2c.train_stage2(adapter, TGT, EVERY, SEED,
                                s2c.Stage2Settings(steps=steps, d_sub=d_sub, n=n, lam=0.01, val_every=1))
    assert _same_weights(old_model, adapter.model), f"{cell}: 重みが既存の Stage 2 と違う"
    assert _same_history(old_hist, new_hist, EXACT_KEYS), f"{cell}: 損失の記録が既存の Stage 2 と違う"
    for r_old, r_new in zip(old_hist, new_hist):
        # パラメータの並びが違うので、ノルムと綱引きの量は足す順序の分だけ末尾の桁がずれうる（記録だけの量）
        for k in ("clip_norm", "tug_cos", "tug_ratio"):
            assert math.isclose(r_old[k], r_new[k], rel_tol=1e-6), (cell, k, r_old[k], r_new[k])
    print(f"b. 既存の LSTM の Stage 2 とビット単位で一致（{cell}、{steps} step、val 毎 step）: OK")


def test_resume_exact() -> None:
    """c. 途中の ckpt から再開した結果が、止めずに回した結果とビット単位で一致する"""
    settings = s2c.Stage2Settings(steps=16, d_sub=1, n=4, val_every=3, save_every=7)
    n_batches = len(s2c.gm.make_loader(s2c.gm.load_split()[0], shuffle=True))
    assert n_batches == 14, f"ATUS の学習分割のミニバッチ数が想定（14）と違う: {n_batches}"
    with tempfile.TemporaryDirectory() as tmp:
        full_dir = Path(tmp) / "full"
        full = s2c.load_adapter("lstm", SEED, "cpu")
        full_hist = s2c.train_stage2(full, TGT, EVERY, SEED, settings, out_dir=full_dir)
        # step 7 は epoch の途中、step 14 は epoch をちょうど使い切った位置（1 step に 1 バッチ）
        for stop in (7, 14):
            part_dir = Path(tmp) / f"from{stop}"
            part_dir.mkdir()
            shutil.copy(s2c.ck.ckpt_path(full_dir, stop), s2c.ck.ckpt_path(part_dir, stop))
            torch.manual_seed(999)                                # 再開が乱数を ckpt から戻すことを確かめる
            resumed = s2c.load_adapter("lstm", SEED, "cpu")
            hist = s2c.train_stage2(resumed, TGT, EVERY, SEED, settings, out_dir=part_dir, resume=True)
            assert _same_weights(full.model, resumed.model), f"step {stop} からの再開: 重みが違う"
            keys = tuple(k for k in full_hist[-1] if k != "sec")
            assert _same_history(full_hist, hist, keys), f"step {stop} からの再開: 記録が違う"
    print("c. 再開（epoch の途中・epoch の終わり）が止めずに回した結果とビット単位で一致: OK")


def test_refuse_overwrite() -> None:
    """d. resume なしで ckpt があると止まる。設定が違う ckpt からは再開しない"""
    settings = s2c.Stage2Settings(steps=2, d_sub=1, n=4, val_every=0, save_every=1)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        s2c.train_stage2(s2c.load_adapter("lstm", SEED, "cpu"), TGT, EVERY, SEED, settings, out_dir=out)
        try:
            s2c.train_stage2(s2c.load_adapter("lstm", SEED, "cpu"), TGT, EVERY, SEED, settings, out_dir=out)
            raise AssertionError("resume なしで上書きした")
        except FileExistsError:
            pass
        other = s2c.Stage2Settings(steps=3, d_sub=1, n=4, val_every=0, save_every=1)
        try:
            s2c.train_stage2(s2c.load_adapter("lstm", SEED, "cpu"), TGT, EVERY, SEED, other, out_dir=out, resume=True)
            raise AssertionError("設定が違う ckpt から再開した")
        except ValueError:
            pass
    print("d. 上書きしない・設定が違う ckpt から再開しない: OK")


def test_hard_one_hot(cell: str) -> None:
    """e. sample_relaxed の前向きは硬い one-hot で、勾配はモデルに届く"""
    adapter = s2c.load_adapter(cell, SEED, "cpu")
    cond = torch.as_tensor(sm.cond_grid(), dtype=torch.long)[:4]
    y = adapter.sample_relaxed(cond, torch.Generator().manual_seed(0), 1.0)
    assert y.shape == (4, sm.NUM_ACT, sm.NUM_SLOTS)
    assert torch.equal(y.detach(), y.detach().round()) and torch.equal(y.detach().sum(dim=1), torch.ones(4, sm.NUM_SLOTS))
    (y * torch.randn_like(y)).sum().backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in adapter.model.parameters())
    print(f"e. 生成の前向きは硬い one-hot（{cell}）: OK")


def test_variant_tag() -> None:
    """f. 変種の印"""
    assert s2c.Stage2Settings().variant_tag("cpu") == "_lam0.01_cpu"
    assert s2c.Stage2Settings(lam=0.003, steps=300).variant_tag("mps") == "_lam0.003_steps300_mps"
    assert s2c.Stage2Settings(lr=1e-4, val_every=5).variant_tag("cuda") == "_lam0.01_lr0.0001_val5_cuda"
    assert s2c.Stage2Settings(save_every=5, log_every=1).variant_tag("cpu") == "_lam0.01_cpu"   # 結果に効かない設定
    adapter = s2c.load_adapter("lstm", SEED, "cpu")
    assert s2c.stem(adapter, "", 42, "zeroshot") == "stage2_common_lstm_time_learned_h64_wd0.01_seed42_zeroshot"
    assert s2c.stem(adapter, "_lam0.01_cpu", 43, "all") == "stage2_common_lstm_time_learned_h64_wd0.01_lam0.01_cpu_seed43_all"
    print("f. 保存名: OK")


def test_cli_lr() -> None:
    """g. CLI の --lr"""
    ap = s2c.build_parser()
    default = s2c.settings_from_args(ap.parse_args(["--model", "ddpm_minimal"]))
    assert default == s2c.Stage2Settings() and default.variant_tag("cuda") == "_lam0.01_cuda"
    lowered = s2c.settings_from_args(ap.parse_args(["--model", "ddpm_minimal", "--lr", "1e-4"]))
    assert lowered.lr == 1e-4 and lowered.variant_tag("cuda") == "_lam0.01_lr0.0001_cuda"
    assert dataclasses.replace(lowered, lr=s2c.Stage2Settings().lr) == s2c.Stage2Settings()   # lr 以外は本番の既定
    print("g. CLI の --lr: OK")


def test_variance_weights() -> None:
    """h. L_agg^ω：重みは平均 1・V が小さいほど大きい・既定のままなら保存名と config が変わらない"""
    tgt = s2c.st.load_stula_targets()
    w = s2c.variance_weights(tgt, 1e-3)
    var = np.asarray(tgt["group_rates_var"], dtype=np.float64)
    assert w.shape == (sm.D_GROUPS, sm.NUM_ACT, sm.NUM_SLOTS) and np.isfinite(w).all()
    assert abs(w.mean() - 1.0) < 1e-12
    order = np.argsort(var.ravel())
    assert np.all(np.diff(w.ravel()[order]) <= 1e-12)                    # V が大きいほど ω は小さい（単調）
    assert abs(w.max() / w.min() - (var.max() + 1e-6) / 1e-6) < 1e-6 * w.max() / w.min()
    on = s2c.Stage2Settings(agg_weight="var", agg_rate="prob")
    assert on.variant_tag("cpu") == "_lam0.01_wvar0.001_prate_cpu"
    assert s2c.Stage2Settings(agg_weight="var", sigma0=5e-4).variant_tag("cpu") == "_lam0.01_wvar0.0005_cpu"
    assert set(s2c.settings_config(s2c.Stage2Settings())) == set(s2c.settings_config(on)) - {
        "agg_weight", "sigma0", "agg_rate"}
    ap = s2c.build_parser()
    parsed = s2c.settings_from_args(ap.parse_args(["--model", "attn_lstm", "--agg-weight", "var", "--agg-rate", "prob"]))
    assert parsed == on
    print("h. L_agg^ω の重み・保存名・config・CLI: OK")


def test_prob_rates(name: str) -> None:
    """i. agg_rate = prob：y は sample_relaxed と同じ標本、probs は確率で勾配が通る、2 更新が通る"""
    adapter = s2c.load_adapter(name, SEED, "cpu")
    cond = torch.as_tensor(sm.cond_grid(), dtype=torch.long)[:4]
    y0 = adapter.sample_relaxed(cond, torch.Generator().manual_seed(0), 1.0)
    y1, probs = adapter.sample_relaxed_probs(cond, torch.Generator().manual_seed(0), 1.0)
    assert torch.equal(y0.detach(), y1.detach())
    assert probs.shape == y1.shape and torch.allclose(probs.detach().sum(dim=1), torch.ones(4, sm.NUM_SLOTS), atol=1e-5)
    probs[:, 3].sum().backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in adapter.model.parameters())
    tgt = s2c.st.load_stula_targets()
    history = s2c.train_stage2(adapter, tgt, np.ones(sm.D_GROUPS, dtype=bool), SEED,
                               s2c.Stage2Settings(steps=2, d_sub=2, n=4, val_every=0, agg_weight="var",
                                                  agg_rate="prob"))
    assert len(history) == 2 and all(math.isfinite(h["L_agg"]) and math.isfinite(h["rate_mse_onehot"])
                                     for h in history)
    print(f"i. agg_rate = prob の生成と 2 更新（{name}）: OK")


def test_gnb_balancer() -> None:
    """j. LambdaBalancer の λ の決め方"""
    st = s2c.Stage2Settings(lam=0.05, gnb_alpha=0.5, gnb_ema=0.0, gnb_clip=False)
    b = s2c.LambdaBalancer(st)
    r = b.update(1, 2.0, 4.0)
    assert math.isclose(r["lam_raw"], 0.5 * 2.0 / (4.0 + st.gnb_eps)) and r["lam"] == r["lam_raw"]
    # 移動平均（初回は λ_raw）と上下限
    st = s2c.Stage2Settings(gnb_alpha=1.0, gnb_ema=0.5, gnb_min=0.1, gnb_max=0.6)
    b = s2c.LambdaBalancer(st)
    r1 = b.update(1, 1.0, 1.0)                          # λ_raw ≈ 1 → λ̄ ≈ 1 → clip 0.6
    assert math.isclose(r1["lam_ema"], 1.0, rel_tol=1e-6) and r1["lam"] == 0.6
    r2 = b.update(2, 0.0, 1.0)                          # λ_raw = 0 → λ̄ = 0.5 → 0.5
    assert math.isclose(r2["lam_ema"], 0.5, rel_tol=1e-6) and math.isclose(r2["lam"], 0.5, rel_tol=1e-6)
    r3 = b.update(3, 0.0, 1.0)                          # λ̄ = 0.25
    r4 = b.update(4, 0.0, 1.0)                          # λ̄ = 0.125
    r5 = b.update(5, 0.0, 1.0)                          # λ̄ = 0.0625 → clip 0.1
    assert math.isclose(r4["lam"], 0.125, rel_tol=1e-6) and r5["lam"] == 0.1 and r3["gnb_updated"] == 1.0
    # warmup と決め直す間隔
    st = s2c.Stage2Settings(lam=0.02, gnb_alpha=1.0, gnb_ema=0.0, gnb_clip=False, gnb_every=3, gnb_warmup=2)
    b = s2c.LambdaBalancer(st)
    rs = [b.update(t, float(t), 1.0) for t in range(1, 8)]
    assert [r["lam"] for r in rs[:2]] == [0.02, 0.02]                     # warmup 中は lam
    assert [r["gnb_updated"] for r in rs] == [1, 0, 0, 1, 0, 0, 1]       # step 1・4・7 で決め直す
    assert math.isclose(rs[2]["lam"], 1.0, rel_tol=1e-6)                  # step 3 は step 1 の値を保つ
    assert math.isclose(rs[4]["lam"], 4.0, rel_tol=1e-6) and math.isclose(rs[6]["lam"], 7.0, rel_tol=1e-6)
    # history からの復元
    c = s2c.LambdaBalancer(st)
    c.load_history([{**rs[4]}])
    assert c.update(6, 100.0, 1.0)["lam"] == rs[5]["lam"]                 # 間の step は戻した λ_hold を保つ
    try:
        c.load_history([{"lam": 0.01}])
        raise AssertionError("GNB なしの history から戻した")
    except ValueError:
        pass
    print("j. GNB の LambdaBalancer: OK")


def test_gnb_grads() -> None:
    """k. balance_and_add_grads が θ.grad を g_agg + λ_t·g_pre にし、tug_ratio が α になる"""
    torch.manual_seed(0)
    w1 = torch.nn.Parameter(torch.randn(5))
    w2 = torch.nn.Parameter(torch.randn(3))
    w3 = torch.nn.Parameter(torch.randn(2))                 # L_agg にも L_reh にも使わない（勾配は None）
    params = [w1, w2, w3]
    x = torch.randn(5)

    def losses() -> tuple[torch.Tensor, torch.Tensor]:
        return (w1 * x).sum() ** 2, (w1 ** 2).sum() + (w2 ** 3).sum()

    l_agg, l_reh = losses()
    g_agg = torch.autograd.grad(l_agg, params, allow_unused=True)
    g_reh = torch.autograd.grad(l_reh, params, allow_unused=True)
    alpha = 0.3
    st = s2c.Stage2Settings(gnb_alpha=alpha, gnb_ema=0.0, gnb_clip=False)
    l_agg, l_reh = losses()
    l_agg.backward()
    rec = s2c.balance_and_add_grads(params, [True, True, True], l_reh, None, s2c.LambdaBalancer(st), 1)
    lam = rec["lam"]
    for p, ga, gr in zip(params, g_agg, g_reh):
        want = None if ga is None and gr is None else (0 if ga is None else ga) + (0 if gr is None else lam * gr)
        assert (p.grad is None) == (want is None)
        if want is not None:
            assert torch.allclose(p.grad, want)
    assert math.isclose(rec["tug_ratio"], alpha, rel_tol=1e-6), rec["tug_ratio"]
    # scope を w2 だけにすると、λ はその部分のノルムで決まる
    for p in params:
        p.grad = None
    l_agg, l_reh = losses()
    l_agg.backward()
    rec2 = s2c.balance_and_add_grads(params, [False, True, False], l_reh, None, s2c.LambdaBalancer(st), 1)
    assert rec2["gnorm_agg_scope"] == 0.0 and rec2["lam"] == 0.0           # w2 には g_agg が無い → λ_raw = 0
    try:
        s2c.balance_and_add_grads(params, [False, False, False], l_reh, None, s2c.LambdaBalancer(st), 1)
        raise AssertionError("scope が空でも通った")
    except ValueError:
        pass
    print("k. GNB の balance_and_add_grads: OK")


def test_gnb_settings() -> None:
    """l. GNB の保存名・config・CLI・scope のパラメータ"""
    on = s2c.Stage2Settings(gnb_alpha=0.3)
    assert on.variant_tag("cpu") == "_lam0.01_gnb0.3_cpu"
    assert s2c.Stage2Settings(gnb_alpha=1, gnb_scope="out", gnb_ema=0, gnb_warmup=20,
                              gnb_clip=False).variant_tag("cpu") == "_lam0.01_gnb1_gnbout_gema0_gwarm20_gnoclip_cpu"
    assert set(s2c.settings_config(on)) - set(s2c.settings_config(s2c.Stage2Settings())) == {
        f.name for f in dataclasses.fields(on) if f.name.startswith("gnb_")}
    for bad in ({"gnb_ema": 0.5}, {"gnb_alpha": -1.0}, {"gnb_alpha": 1.0, "gnb_min": 2.0, "gnb_max": 1.0},
                {"gnb_alpha": 1.0, "gnb_ema": 1.0}, {"gnb_alpha": 1.0, "gnb_scope": "x"}):
        try:
            s2c.Stage2Settings(**bad)
            raise AssertionError(f"通った: {bad}")
        except ValueError:
            pass
    ap = s2c.build_parser()
    parsed = s2c.settings_from_args(ap.parse_args(["--model", "attn_lstm", "--gnb-alpha", "0.3"]))
    assert parsed == on
    parsed = s2c.settings_from_args(ap.parse_args(["--model", "attn_lstm", "--gnb-alpha", "1", "--gnb-scope", "rnn",
                                                   "--no-gnb-clip", "--gnb-every", "5"]))
    assert parsed == s2c.Stage2Settings(gnb_alpha=1.0, gnb_scope="rnn", gnb_clip=False, gnb_every=5)
    adapter = s2c.load_adapter("attn_lstm", SEED, "cpu")
    names = {id(p): n for n, p in adapter.model.named_parameters()}
    assert [names[id(p)] for p in adapter.balance_parameters("out")] == ["out_proj.weight", "out_proj.bias"]
    assert all(names[id(p)].startswith("rnn.") for p in adapter.balance_parameters("rnn"))
    assert len(adapter.balance_parameters("rnn")) == 4
    assert len(adapter.balance_parameters("all")) == len(list(adapter.model.parameters()))
    assert len(s2c.load_adapter("lstm", SEED, "cpu").balance_parameters("rnn")) == 4      # lstm.*
    print("l. GNB の保存名・config・CLI・scope: OK")


def test_gnb_train_resume() -> None:
    """m. GNB の学習（attn_lstm）：tug_ratio ≈ α（上下限・移動平均なし）、再開がビット単位で一致"""
    alpha = 0.3
    quick = s2c.Stage2Settings(steps=2, d_sub=2, n=4, val_every=0, gnb_alpha=alpha, gnb_ema=0.0, gnb_clip=False)
    hist = s2c.train_stage2(s2c.load_adapter("attn_lstm", SEED, "cpu"), TGT, EVERY, SEED, quick)
    assert len(hist) == 2 and all(math.isfinite(h["L_agg"]) for h in hist)
    assert all(math.isclose(h["tug_ratio"], alpha, rel_tol=1e-4) for h in hist), [h["tug_ratio"] for h in hist]
    assert all(h["lam"] == h["lam_raw"] for h in hist)
    settings = s2c.Stage2Settings(steps=6, d_sub=1, n=4, val_every=0, save_every=3, gnb_alpha=alpha, gnb_every=2)
    with tempfile.TemporaryDirectory() as tmp:
        full_dir = Path(tmp) / "full"
        full = s2c.load_adapter("attn_lstm", SEED, "cpu")
        full_hist = s2c.train_stage2(full, TGT, EVERY, SEED, settings, out_dir=full_dir)
        part_dir = Path(tmp) / "from3"
        part_dir.mkdir()
        shutil.copy(s2c.ck.ckpt_path(full_dir, 3), s2c.ck.ckpt_path(part_dir, 3))   # step 3 は決め直さない step の前
        resumed = s2c.load_adapter("attn_lstm", SEED, "cpu")
        hist = s2c.train_stage2(resumed, TGT, EVERY, SEED, settings, out_dir=part_dir, resume=True)
        assert _same_weights(full.model, resumed.model), "GNB の再開: 重みが違う"
        keys = tuple(k for k in full_hist[-1] if k != "sec")
        assert _same_history(full_hist, hist, keys), "GNB の再開: 記録が違う"
    print("m. GNB の学習（attn_lstm）と再開: OK")


if __name__ == "__main__":
    test_gumbel()
    for cell_ in ("lstm", "gru_minimal"):
        test_same_as_lstm_stage2(cell_)
        test_hard_one_hot(cell_)
    test_resume_exact()
    test_refuse_overwrite()
    test_variant_tag()
    test_cli_lr()
    test_variance_weights()
    for name_ in ("attn_lstm", "lstm"):
        test_prob_rates(name_)
    test_gnb_balancer()
    test_gnb_grads()
    test_gnb_settings()
    test_gnb_train_resume()
    print("all OK")
