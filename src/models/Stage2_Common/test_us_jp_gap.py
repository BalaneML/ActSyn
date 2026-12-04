"""
test_us_jp_gap.py
=================
us_jp_gap.py の検証。test_eval_overview.py と同じ形式（main() に素の assert ＋ 診断 print）。

重要な項目:
    (1) 項目の一覧（ITEMS）の key が重ならず、gap_items がちょうど ITEMS の key を返す
    (2) 引き直し：重みの大きい個票が多く引かれ、引き直した率が加重の率に二項の幅で一致する
    (3) はみ出し・縮み率・分類が、手で作った数値で期待どおり
    (4) 睡眠だけ／身の回りの用事込みの 2 値のスケジュールが、手で作ったエピソードで期待どおり
        （コード不能の埋め方を含む）
    (5) 起床・就寝の近似が、段差の曲線で厳密な時刻を返す
    (6) 20 分類の 01+02 を畳んだ曲線が A* の睡眠・身の回りの用事と一致する
    (7) 率から計算した全国曲線の誤差（wMAPE を含む）が eval_overview.curve_errors と一致する
    (8) 群構成の分解で、群構成の差と行動の差の和が全体の差に一致する
    (9) 就寝から起床までの長さの床の行が、起床の行 − 就寝の行になる（手で作った数値）

使い方:
    .venv/bin/python src/models/Stage2_Common/test_us_jp_gap.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_overview as eo  # noqa: E402  # pyright: ignore[reportMissingImports]
import us_jp_gap as ug  # noqa: E402  # pyright: ignore[reportMissingImports]

SMALL_M = 200


def test_items() -> None:
    """(1) 項目の一覧と gap_items の key"""
    keys = [it.key for it in ug.ITEMS]
    assert len(keys) == len(set(keys)), "key が重なっている"
    assert all(it.family in ug.FAMILIES for it in ug.ITEMS)
    atus = ug.load_atus()
    pool = ug.build_atus_pool(atus, m=SMALL_M)
    gaps = ug.gap_items(pool, ug.sc.st.load_stula_targets(), ug.ge.load_refs())
    assert list(gaps) == keys, set(gaps) ^ set(keys)
    print(f"[1] 項目 {len(keys)} 個、gap_items の key が一致: OK")


def test_resample() -> None:
    """(2) 重み付きの引き直し"""
    d = np.zeros(ug.gb.D_GROUPS * 2, dtype=np.int64)
    d[ug.gb.D_GROUPS:] = np.arange(ug.gb.D_GROUPS)                  # 群 0 に 29 人、ほかは 1 人ずつ
    d[:ug.gb.D_GROUPS] = 0
    sched = np.zeros((len(d), 96), dtype=np.int64)
    sched[0] = 3                                                    # 群 0 の 1 人目だけ活動 3
    w = np.ones(len(d))
    w[0] = 1000.0
    toy = ug.AtusData(sched, d, w, np.arange(len(d), dtype=np.int64))
    pool = ug.build_atus_pool(toy, m=1000, seed=0)
    share = float((pool[0, :, 0] == 3).mean())
    expect = 1000.0 / (1000.0 + 28.0)                               # 群 0 の重みの和 = 1000 + 28
    assert abs(share - expect) < 0.03, (share, expect)

    atus = ug.load_atus()
    chk = ug.resample_check(atus, ug.build_atus_pool(atus))
    assert chk["max_abs_diff"] < 5 * chk["binom_se_max"], chk
    print(f"[2] 重みの大きい個票の割合 {share:.3f}（期待 {expect:.3f}）、最大差 {chk['max_abs_diff']:.4f}"
          f" < 5 × {chk['binom_se_max']:.4f}: OK")


def test_closure() -> None:
    """(3) はみ出し・縮み率・分類"""
    assert ug.excess(0.5, None) == 0.5
    assert ug.excess(0.4, (0.3, 0.6)) == 0.0
    assert np.isclose(ug.excess(-0.8, (-0.3, -0.1)), -0.5)
    assert np.isclose(ug.excess(0.9, (0.6, 0.3)), 0.3)             # 区間の向きは問わない
    assert np.isclose(ug.closure(-0.8, -0.2), 0.75)
    assert np.isclose(ug.closure(-0.8, -0.4, (-0.3, -0.1)), 0.8)    # はみ出し 0.5 → 0.1
    assert np.isnan(ug.closure(0.0, 0.1))
    assert ug.classify(-0.8, -0.2, 0.1) == "埋まった"
    assert ug.classify(-0.8, -0.4, 0.1) == "一部"
    assert ug.classify(-0.8, -0.7, 0.1) == "埋まらない"
    assert ug.classify(-0.8, -1.0, 0.1) == "広がった"
    assert ug.classify(0.05, 0.08, 0.1) == "もともと小さい"
    assert ug.classify(0.05, 0.5, 0.1) == "広がった"                 # Pre が小さくても Fine で広がれば数える
    assert ug.classify(0.3, 0.35, 0.1, (0.3, 0.6)) == "床の内"
    assert ug.classify(0.9, 0.35, 0.1, (0.3, 0.6)) == "床の内"
    print("[3] はみ出し・縮み率・分類: OK")


def test_binary_schedules() -> None:
    """(4) 2 値のスケジュール"""
    # 04:00〜07:00 睡眠（010101）、07:00〜07:30 身支度（010201）、07:30〜07:45 コード不能（直前の身支度で埋まる）、
    # 07:45〜翌 04:00 仕事（050101）
    ep = pd.DataFrame({"TUCASEID": [7] * 4, "TUACTIVITY_N": [1, 2, 3, 4],
                       "duration_min": [180, 30, 15, 1215], "tier1": [1, 1, 50, 5],
                       "trcode": [10101, 10201, 500101, 50101]})
    toy = ug.AtusData(np.zeros((1, 96), dtype=np.int64), np.zeros(1, dtype=np.int64), np.ones(1),
                      np.array([7], dtype=np.int64))
    sleep = ug.binary_schedules(toy, ep, "sleep")[0]
    personal = ug.binary_schedules(toy, ep, "personal")[0]
    assert (sleep[:12] == ug.SP).all() and (sleep[12:] == ug.OTHER_X).all(), sleep[:16]
    assert (personal[:15] == ug.SP).all() and (personal[15:] == ug.OTHER_X).all(), personal[:16]
    try:
        ug.binary_schedules(toy, ep, "nap")
    except ValueError:
        pass
    else:
        raise AssertionError("知らない kind で ValueError が出ない")
    print("[4] 睡眠だけは 12 スロット、身の回りの用事込みは 15 スロット（コード不能を含む）: OK")


def test_rate_implied() -> None:
    """(5) 段差の曲線で厳密な時刻"""
    r = np.zeros((1, 96))
    r[0, :12] = 1.0                                                 # 04:00〜07:00 に全員が睡眠
    r[0, 76:] = 1.0                                                 # 23:00〜04:00 に全員が睡眠
    assert np.isclose(ug.rate_implied_wake(r)[0], 7.0), ug.rate_implied_wake(r)
    assert np.isclose(ug.rate_implied_bed(r)[0], 23.0), ug.rate_implied_bed(r)
    print("[5] 起床 7.0 時・就寝 23.0 時: OK")


def test_stula_curve() -> None:
    """(6) 01+02 を畳んだ曲線と A* の睡眠・身の回りの用事"""
    tgt = ug.sc.st.load_stula_targets()
    a_star = np.asarray(tgt["group_rates_tbl"], dtype=np.float64)[:, ug.SP, :]
    diff = float(np.nanmax(np.abs(ug.stula_activity_curve(("01", "02")) - a_star)))
    assert diff < 1e-12, diff
    print(f"[6] 01+02 と A* の最大差 {diff:.1e}: OK")


def test_curve_errors() -> None:
    """(7) 率から計算した全国曲線の誤差と eval_overview.curve_errors"""
    tgt = ug.sc.st.load_stula_targets()
    pool = ug.build_atus_pool(ug.load_atus(), m=SMALL_M)
    a = eo.curve_errors(pool, tgt)
    b = ug.curve_errors_from_rates(np.asarray(ug.sc.cur.pool_to_slot_rates(pool), dtype=np.float64), tgt)
    assert a.keys() == b.keys()
    worst = max(abs(a[k] - b[k]) for k in a)
    assert worst < 1e-12, worst
    # wMAPE ＝ MAE（pt）÷（100 × A* の全国曲線の平均）。全活動は 12 活動の MAE の和 ÷（100 × 12 活動の平均の和）
    truth = ug.national_curve(np.asarray(tgt["group_rates_tbl"], dtype=np.float64), tgt)
    for c, name in enumerate(ug.ACT_NAMES):
        assert np.isclose(a[f"curve_wmape_{name}"], a[f"curve_mae_pt_{name}"] / (100 * np.nanmean(truth[c]))), name
    mae_sum = sum(a[f"curve_mae_pt_{n}"] for n in ug.ACT_NAMES)
    assert np.isclose(a["curve_wmape_all"], mae_sum / (100 * np.nanmean(truth, axis=1).sum()))
    print(f"[7] curve_errors との最大差 {worst:.1e}、wMAPE ＝ MAE ÷ A* の平均: OK")


def test_composition() -> None:
    """(8) 群構成の差 + 行動の差 = 全体の差"""
    comp = ug.composition_effect(ug.load_atus(), ug.sc.st.load_stula_targets())
    gap = float(np.abs(comp["composition"] + comp["behavior"] - comp["total"]).max())
    assert gap < 1e-9, gap
    for col in ("atus_us", "atus_jp"):
        assert abs(float(comp[col].sum()) - 100.0) < 1e-9, (col, comp[col].sum())   # 12 活動の和は 100 pt
    # 公表の率は % の小数 1 桁に丸めてあるので、A* の 12 活動の和は 100 から少しずれる
    assert abs(float(comp["japan"].sum()) - 100.0) < 0.01, comp["japan"].sum()
    print(f"[8] 分解の和の最大差 {gap:.1e}、ATUS の列の和は 100 pt、日本は {comp['japan'].sum():.4f} pt: OK")


def test_span_floor_row() -> None:
    """(9) 長さの床の行 ＝ 起床の行 − 就寝の行"""
    wake = pd.Series({"atus_merged_bias": 0.70, "atus_sleep_bias": 0.40, "delta_us": 0.30, "delta_us_rate": 0.60,
                      "delta_jp_rate": 0.80, "delta_jp_cal": 0.40, "jp_check": 0.05})
    bed = pd.Series({"atus_merged_bias": -1.00, "atus_sleep_bias": -0.80, "delta_us": -0.20, "delta_us_rate": -0.40,
                     "delta_jp_rate": -0.20, "delta_jp_cal": -0.10, "jp_check": -0.02})
    row = ug.span_floor_row(wake, bed, same_sign=20)
    assert np.isclose(row["atus_merged_bias"], 1.70) and np.isclose(row["delta_us"], 0.50)
    assert np.isclose(row["delta_jp_cal"], 0.50)                     # 起床・就寝を別々に較正してから引く
    assert np.isclose(row["calib"], 0.50 / 1.00)
    assert np.isclose(row["floor_lo"], 0.50) and np.isclose(row["floor_hi"], 0.50)
    assert row["atus_sleep_same_sign"] == 20
    assert set(row) == set(ug.SPAN_LINEAR_COLS) | {"calib", "floor_lo", "floor_hi", "atus_sleep_same_sign"}
    print("[9] 長さの床の行: OK")


def main() -> None:
    """全テスト"""
    test_items()
    test_resample()
    test_closure()
    test_binary_schedules()
    test_rate_implied()
    test_stula_curve()
    test_curve_errors()
    test_composition()
    test_span_floor_row()
    print("すべて OK")


if __name__ == "__main__":
    main()
