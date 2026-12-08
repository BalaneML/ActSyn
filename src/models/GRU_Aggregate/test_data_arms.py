"""data_arms.py と gm.load_split(arm) のテスト

    .venv/bin/python src/models/GRU_Aggregate/test_data_arms.py
"""
import importlib.util
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path) -> Any:
    """sys.modules に一意名で載せる"""
    cached = sys.modules.get(name)
    if cached is not None and getattr(cached, "__file__", None) == str(path):
        return cached
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gm: Any = _load("test_data_arms_gru_model", HERE / "model.py")
da: Any = gm.da
sm: Any = gm.sm


def test_base_is_unchanged() -> None:
    """base は arm を足す前の load_split() と同じ配列"""
    cond_idx, sched, weight, _ = sm.load_data()
    train_idx, val_idx = sm.split_indices(len(sched))
    train, val = gm.load_split("base")
    assert np.array_equal(train.cond_idx, cond_idx[train_idx])
    assert np.array_equal(train.sched, sched[train_idx])
    assert np.array_equal(train.weight, weight[train_idx])
    assert np.array_equal(val.sched, sched[val_idx])
    assert len(train.sched) == 3363 and len(val.sched) == 373


def test_frac_arms_are_nested_and_val_is_shared() -> None:
    """frac25 ⊂ frac50 ⊂ base、人数は割合どおり、val は全 arm で同じ"""
    base_train, base_val = gm.load_split("base")
    r25 = da.frac_rows(len(base_train.sched), 0.25)
    r50 = da.frac_rows(len(base_train.sched), 0.50)
    assert len(r25) == round(3363 * 0.25) and len(r50) == round(3363 * 0.50)
    assert set(r25.tolist()) <= set(r50.tolist())
    for arm, rows in (("frac25", r25), ("frac50", r50)):
        train, val = gm.load_split(arm)
        assert np.array_equal(train.sched, base_train.sched[rows])
        assert np.array_equal(val.sched, base_val.sched)


def test_val_case_ids_match_split() -> None:
    """val_case_ids は sm.load_data の平日の並びで val の行の TUCASEID"""
    ids = da.val_case_ids()
    df = pd.read_csv(sm.DATA_PATH)
    weekday = df.loc[df["day_of_week"].between(2, 6)].reset_index(drop=True)
    _, val_idx = sm.split_indices(len(weekday))
    assert len(ids) == 373 and len(set(ids.tolist())) == 373
    scols = [f"s{i}" for i in range(sm.NUM_SLOTS)]
    assert np.array_equal(weekday.loc[val_idx, scols].to_numpy(), gm.load_split()[1].sched)
    assert np.array_equal(weekday.loc[val_idx, "TUCASEID"].to_numpy(), ids)


def test_multiyear_excludes_val_and_2020(tmp_path: Path) -> None:
    """years は平日だけ・2020 を除く・共通の val の TUCASEID を除く"""
    df = pd.read_csv(sm.DATA_PATH).head(40).copy()
    df["year"] = 2024
    df.loc[df.index[:5], "year"] = 2020
    path = tmp_path / "multi.csv"
    df.to_csv(path, index=False)
    exclude = df["TUCASEID"].to_numpy()[5:8]
    _, sched, _ = da.load_multiyear_train(exclude, path)
    keep = (df["day_of_week"].between(2, 6) & (df["year"] != 2020) & ~df["TUCASEID"].isin(exclude))
    assert len(sched) == int(keep.sum())


def test_unknown_arm_and_tag() -> None:
    """未知の arm は ValueError、base の印は空"""
    assert da.arm_tag("base") == "" and da.arm_tag("frac25") == "_datafrac25"
    try:
        gm.load_split("frac10")
    except ValueError:
        return
    raise AssertionError("未知の arm で ValueError が出ない")


if __name__ == "__main__":
    test_base_is_unchanged()
    test_frac_arms_are_nested_and_val_is_shared()
    test_val_case_ids_match_split()
    with tempfile.TemporaryDirectory() as tmp:
        test_multiyear_excludes_val_and_2020(Path(tmp))
    test_unknown_arm_and_tag()
    print("all OK")
