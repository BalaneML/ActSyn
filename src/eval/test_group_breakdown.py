"""
test_group_breakdown.py
=======================
schedule_rules.py と group_breakdown.py の検証。test_schedule_plausibility.py と同じ形式
（main() に素の assert ＋ 診断 print）。

重要な項目:
    (1) ルールの真偽を、手で作った日誌で確かめる（04:00 起点・円周で数えること）
    (2) 分解：性の効果だけを持たせた人工の値で、性の割合が 1 になる。残りだけの値で残りが 1 になる
    (3) 分解：7 つの項の平方和の和が総平方和に一致する（直交であること）
    (4) 群の番号が stage2_targets.d_index と一致する

使い方:
    .venv/bin/python3 src/eval/test_group_breakdown.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sr = _load("schedule_rules", HERE / "schedule_rules.py")
gb = _load("group_breakdown", HERE / "group_breakdown.py")

SLEEP, MEALS, WORK, LEISURE, TRAVEL = 0, 1, 2, 8, 7


def slot(hour: float) -> int:
    """時計の時刻（時）→ スロット番号（04:00 起点）"""
    return int(round(((hour - 4) % 24) * 4))


def typical_day() -> np.ndarray:
    """23:00〜07:00 睡眠・朝食・移動・仕事 9:00〜18:00・移動・夕食・余暇 の 1 日"""
    d = np.full(96, LEISURE, dtype=np.int64)
    d[slot(4):slot(7)] = SLEEP          # 04:00〜07:00
    d[slot(23):] = SLEEP                # 23:00〜04:00（配列の末尾）
    d[slot(7):slot(7.5)] = MEALS
    d[slot(8.5):slot(9)] = TRAVEL
    d[slot(9):slot(18)] = WORK
    d[slot(18):slot(18.5)] = TRAVEL
    d[slot(19):slot(19.5)] = MEALS
    return d


def test_rules() -> None:
    print("(1) ルールの真偽")
    ok = typical_day()
    sched = np.stack([ok] * 7)
    # 0: そのまま（どれも違反しない）
    # 1: H1 03:45 だけ余暇 → 境目で活動が変わる
    sched[1, -1] = LEISURE
    # 2: H2 睡眠を 2 時間にする
    sched[2] = LEISURE
    sched[2, slot(1):slot(3)] = SLEEP
    sched[2, slot(9):slot(18)] = WORK
    # 3: H3 2:30 に食事
    sched[3, slot(2.5)] = MEALS
    # 4: D7 帰りの移動を消す
    sched[4, slot(18):slot(18.5)] = WORK
    # 5: H5 余暇の中に 15 分の食事を 11 回
    for k in range(11):
        sched[5, slot(19.5) + 1 + 2 * k] = MEALS
    # 6: H9 一日中睡眠（エピソード 1 個）
    sched[6] = SLEEP
    vm = sr.violation_matrix(sched)
    keys = [r.key for r in sr.RULES]
    expect = {0: set(), 1: {"H1"}, 2: {"H2"}, 3: {"H3"}, 4: {"D7"}, 5: {"H5"}, 6: {"H9"}}
    for i, want in expect.items():
        got = {k for k, v in zip(keys, vm[i]) if v}
        print(f"  日誌 {i}: 違反 {sorted(got)}")
        assert want <= got, (i, want, got)
        if i == 0:
            assert got == set(), got
    # 典型の 1 日：エピソードは 睡眠・食事・余暇・移動・仕事・移動・余暇・食事・余暇 = 9（円周で睡眠は 1 本）
    assert int(sr.circular_episode_total(ok[None])[0]) == 9, sr.circular_episode_total(ok[None])
    assert int(sr.single_slot_episodes(ok[None])[0]) == 0
    print("  OK")


def test_anova() -> None:
    print("(2)(3) 分解")
    rng = np.random.default_rng(0)
    tbl = gb.group_table()
    sex = tbl["sex"].to_numpy()
    age = tbl["age"].to_numpy()
    y_sex = np.where(sex == 1, 0.3, -0.1)
    r = gb.three_way_anova(y_sex)
    print(f"  性だけ: share 性 = {r['share']['性']:.6f}, grand_mean = {r['grand_mean']:.3f}")
    assert abs(r["share"]["性"] - 1.0) < 1e-12 and abs(r["grand_mean"] - 0.1) < 1e-12

    y_age = 0.01 * age ** 2
    r = gb.three_way_anova(y_age)
    assert abs(r["share"]["年齢"] - 1.0) < 1e-12

    y = rng.normal(size=gb.D_GROUPS)
    r = gb.three_way_anova(y, var=np.ones(gb.D_GROUPS))
    total = sum(r["ss"].values())
    print(f"  乱数: 項の和 {total:.6f} / 総平方和 {r['ss_total']:.6f}")
    assert abs(total - r["ss_total"]) < 1e-10
    assert sum(r["df"].values()) == gb.D_GROUPS - 1

    # 残りだけ（3 次の交互作用）：主効果と 2 次の交互作用がすべて 0 になる配列
    cube = np.zeros((2, 7, 2))
    cube[0, 0, 0] = cube[1, 0, 1] = cube[0, 1, 1] = cube[1, 1, 0] = 1.0
    cube[0, 0, 1] = cube[1, 0, 0] = cube[0, 1, 0] = cube[1, 1, 1] = -1.0
    r = gb.three_way_anova(cube.ravel())
    print(f"  3 次だけ: share 残り = {r['share']['残り']:.6f}")
    assert abs(r["share"]["残り"] - 1.0) < 1e-12
    print("  OK")


def test_index() -> None:
    print("(4) 群の番号")
    st = _load("test_gb_stage2_targets", REPO_ROOT / "src" / "models" / "DDPM_Aggregate_Simple" / "stage2_targets.py")
    for s in range(2):
        for a in range(7):
            for e in range(2):
                assert gb.d_index(s, a, e) == st.d_index(s, a, e)
    tbl = gb.group_table()
    assert list(tbl["d"]) == list(range(28))
    print(f"  例: d=0 {tbl.loc[0, 'label']}, d=27 {tbl.loc[27, 'label']}")
    print("  OK")


def main() -> None:
    test_rules()
    test_anova()
    test_index()
    print("\ntest_group_breakdown: OK")


if __name__ == "__main__":
    main()
