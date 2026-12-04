"""
test_eval_overview.py
=====================
eval_overview.py の検証。test_group_breakdown.py と同じ形式（main() に素の assert ＋ 診断 print）。

重要な項目:
    (1) 指標の一覧（METRICS）の key が重ならず、分類・向きが決めた値のどれかである
    (2) source = csv の指標が、実際の採点 CSV にちょうど 1 行ずつある（CSV が無ければ飛ばす）
    (3) ルールを満たす日の割合：手で作った日誌で、群ごとの割合・重み・H をすべて満たす日が期待どおり
    (4) Fine − Pre の向きの判定が、指標の向きごとに正しい
    (5) 派生の指標（就寝から起床までの長さのずれ）が wake_bias − bed_bias になる
    (6) 個票間のハミング距離（source = pairs）が、手で作ったプールで期待どおり
    (7) 距離の分布（pair_distributions）が (6) の値と一致し、図 2 枚が描ける
    (8) 群別の時刻別行動者率の適合（group_rate_fit）：A* そのものの率は MAE 0、wMAPE と床は式どおり、図が描ける
    (9) 時刻別の誤差（slot_errors）：群別の誤差の符号と値・床が group_rate_fit と一致・上位セルの時刻・時刻別の wMAPE・図 4 枚が描ける
    (10) Pre → Fine の変化の図：相対変化が「Pre と理想の距離」で割った値になり、2 枚が描ける

使い方:
    .venv/bin/python src/models/Stage2_Common/test_eval_overview.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_overview as eo  # noqa: E402  # pyright: ignore[reportMissingImports]

SLEEP, MEALS, WORK, TRAVEL, LEISURE = 0, 1, 2, 7, 8


def good_day() -> np.ndarray:
    """H をすべて満たす日（04:00〜11:00 睡眠、移動 2 回、仕事、余暇、23:00 から睡眠）"""
    day = np.full(96, SLEEP, dtype=np.int64)
    day[28:30] = MEALS                    # 11:00〜11:30
    day[30:31] = TRAVEL                   # 11:30〜11:45
    day[31:60] = WORK                     # 11:45〜19:00
    day[60:61] = TRAVEL                   # 19:00〜19:15
    day[61:76] = LEISURE                  # 19:15〜23:00
    return day


def fragmented_day() -> np.ndarray:
    """15 分で終わるエピソードが 11 回を超える日（H5 に違反する）"""
    day = good_day()
    for t in range(62, 76, 2):            # 余暇の中に 15 分の食事を 7 回
        day[t] = MEALS
    day[40:52:2] = LEISURE                # 仕事の中に 15 分の余暇を 6 回
    return day


def test_catalog() -> None:
    """(1) 指標の一覧の形"""
    keys = [s.key for s in eo.METRICS]
    assert len(keys) == len(set(keys)), "key が重なっている"
    for s in eo.METRICS:
        assert s.category in eo.CATEGORIES, s
        assert s.direction in eo.DIRECTIONS, s
        assert s.source in eo.SOURCES, s
        assert (s.source == "csv") == (s.statistic != ""), f"csv の指標には statistic が要る: {s.key}"
    assert eo.metric_by_key("rate_mse").trained
    assert not eo.metric_by_key("exact_mae").trained
    print(f"[1] 指標 {len(keys)} 個、分類 {len(eo.CATEGORIES)} 個: OK")


def test_csv_lookup() -> None:
    """(2) 採点 CSV に source = csv の指標がちょうど 1 行ずつある"""
    n_checked = 0
    for method in eo.ge.METHODS:
        path = eo.score_csv_path(method)
        if not path.exists():
            print(f"[2] 飛ばす（CSV が無い）: {path.name}")
            continue
        scores = eo.load_scores(path)
        vals = eo.csv_values(scores)                               # 無いか 2 行以上なら ValueError
        assert len(vals) == sum(s.source == "csv" for s in eo.METRICS)
        unlisted = eo.unlisted_csv_metrics(scores)
        assert not unlisted, f"{path.name} に一覧に無い指標がある: {unlisted}"
        n_checked += 1
    print(f"[2] 採点 CSV {n_checked} 本で、指標がちょうど 1 行ずつあり、一覧に無い指標も無い: OK")


def test_rule_satisfaction() -> None:
    """(3) 群ごとの割合・重み・H をすべて満たす日"""
    good, bad = good_day(), fragmented_day()
    assert not eo.ge.gb.sr.rule_by_key("H5").violates(good[None])[0]
    assert eo.ge.gb.sr.rule_by_key("H5").violates(bad[None])[0]

    sched = np.stack([good, good, bad, good])
    d = np.array([0, 0, 0, 1])
    out = eo.satisfaction_by_group(sched, d)
    assert np.isclose(out.loc[0, "rule_H5"], 2 / 3), out.loc[0]
    assert np.isclose(out.loc[0, "rule_H_all"], 2 / 3), out.loc[0]
    assert np.isclose(out.loc[1, "rule_H_all"], 1.0)
    assert out.loc[2:].isna().all().all(), "個票の無い群は NaN"

    w = np.array([1.0, 1.0, 2.0, 1.0])                               # 違反する日の重みを 2 倍に
    out_w = eo.satisfaction_by_group(sched, d, w)
    assert np.isclose(out_w.loc[0, "rule_H5"], 0.5), out_w.loc[0]
    print("[3] 群ごとの割合・重み・H をすべて満たす日: OK")


def test_change_direction() -> None:
    """(4) Fine − Pre の向き"""
    assert eo.change_direction(0.3, 0.2, "lower") == "良い向き"
    assert eo.change_direction(0.2, 0.3, "lower") == "悪い向き"
    assert eo.change_direction(-0.8, 0.5, "abs_lower") == "良い向き"
    assert eo.change_direction(0.1, -0.4, "abs_lower") == "悪い向き"
    assert eo.change_direction(0.8, 0.9, "higher") == "良い向き"
    assert eo.change_direction(0.8, 0.9, "none") == "—"
    assert eo.change_direction(float("nan"), 0.9, "lower") == "—"
    assert eo.change_direction(0.5, 0.5, "lower") == "同じ"
    try:
        eo.change_direction(0.1, 0.2, "up")
    except ValueError:
        pass
    else:
        raise AssertionError("知らない向きで ValueError が出ない")
    print("[4] Fine − Pre の向き: OK")


def test_derived_values() -> None:
    """(5) 派生の指標"""
    out = eo.derived_values({"wake_bias": 0.30, "bed_bias": -0.40})
    assert np.isclose(out["sleep_span_bias"], 0.70)
    derived = {s.key for s in eo.METRICS if s.source == "derived"}
    assert derived == set(out), derived ^ set(out)
    print("[5] 派生の指標: OK")


def test_pair_values() -> None:
    """(6) 個票間のハミング距離（全組み合わせ）"""
    pool = np.zeros((28, 2, 96), dtype=np.int64)
    pool[:, 1, :48] = WORK                                # 各群の 2 人目だけ前半 48 スロットが仕事
    out = eo.pool_pair_values(pool)
    assert set(out) == eo.PAIR_METRICS == {s.key for s in eo.METRICS if s.source == "pairs"}
    assert np.isclose(out["group_hamming_mean"], 0.5)     # 群の中の組は 1 つだけで、距離 48/96
    # 全 56 人：1 人目どうし・2 人目どうしは距離 0、1 人目と 2 人目は 0.5。0.5 の組は 28 × 28 / C(56, 2)
    share = 28 * 28 / (56 * 55 / 2)
    assert np.isclose(out["pairwise_hamming_mean"], 0.5 * share)
    assert np.isclose(out["pairwise_hamming_std"], 0.5 * np.sqrt(share * (1 - share)))
    assert out["pairwise_hamming_iqr"] == 0.5             # q25 = 0、q75 = 0.5（0.5 の組が半分を超える）
    print(f"[6] ハミング距離（全組み合わせ）: OK（0.5 の組の割合 {share:.3f}）")


def test_pair_distributions() -> None:
    """(7) 距離の分布（全組み合わせ）と、その図"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import eval_overview_plots as eop  # pyright: ignore[reportMissingImports]

    pool = np.zeros((28, 2, 96), dtype=np.int64)
    pool[:, 1, :48] = WORK
    dist = eo.pair_distributions({"lstm_pre": pool, "lstm_fine": pool, "sa": pool}, with_atus=False)
    pair = eo.pool_pair_values(pool)
    assert int(dist.hist["lstm_pre"].sum()) == 56 * 55 // 2
    assert np.isclose(dist.mean("lstm_pre"), pair["pairwise_hamming_mean"])
    assert np.allclose(dist.by_group["sa"], 0.5) and (dist.n_per_group["sa"] == 2).all()
    for fig in (eop.hamming_hist_panels(dist), eop.group_hamming_panels(dist)):
        assert len([ax for ax in fig.axes if ax.get_visible()]) == 2    # LSTM と SA のパネルだけ
        plt.close(fig)
    assert eop.group_label(0) == "男無業 15–24" and eop.group_label(27) == "女有業 75+"
    print("[7] 距離の分布と図: OK")


def test_group_rate_fit() -> None:
    """(8) 群別の時刻別行動者率の適合"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import eval_overview_plots as eop  # pyright: ignore[reportMissingImports]

    n_g, n_c, n_t, m = 28, 12, 96, 4
    pool = np.zeros((n_g, m, n_t), dtype=np.int64)
    pool[:, :2, :48] = WORK                                   # 各群の半分が前半 48 スロットだけ仕事
    a_star = np.zeros((n_g, n_c, n_t))
    a_star[:, SLEEP] = 1.0                                    # A* は全員がずっと睡眠
    a_star[:, SLEEP, :2] = 0.5                                # 最初の 2 スロットだけ睡眠 0.5・食事 0.5
    a_star[:, MEALS, :2] = 0.5
    var_t = np.full((n_g, n_c, n_t), 0.01)
    tgt = {"group_rates_tbl": a_star, "group_rates_var": var_t}
    fit = eo.group_rate_fit({"lstm_pre": pool, "lstm_fine": pool, "sa": pool}, tgt, atus_rates=a_star)
    allr = fit[fit["activity"] == eo.GROUP_FIT_ALL].set_index(["method_key", "d"])
    # 生成は前半 48 スロットで睡眠 0.5・仕事 0.5、後半は睡眠 1。A* と違うのは
    #   スロット 0〜1：食事 50 pt・仕事 50 pt、スロット 2〜47：睡眠 50 pt・仕事 50 pt → |誤差| の和 = 50 × (4 + 92) pt
    assert np.isclose(allr.loc[("lstm_pre", 0), "mae_pt"], 50 * 96 / 1152)
    assert np.isclose(allr.loc[("lstm_pre", 0), "wmape"], 0.5 * 96 / a_star[0].sum())     # 分母 Σ A* = 96
    act = fit[(fit["method_key"] == "lstm_pre") & (fit["d"] == 0)].set_index("activity")["wmape"]
    assert np.isclose(act["MEALS"], 2 * 0.5 / 1.0)            # 食事：|誤差| の和 1.0 ÷ Σ A* 1.0
    assert np.isclose(act["SLEEP_PERSONAL"], 46 * 0.5 / 95.0)
    assert np.isnan(act["WORK"])                              # Σ A* = 0 は NaN
    assert np.isclose(allr.loc[(eo.ATUS_KEY, 3), "mae_pt"], 0.0) and np.isnan(allr.loc[(eo.ATUS_KEY, 3), "floor_pt"])
    # 床：A* が 0 か 1 のセルは二項の項が 0 で √(2 × 0.01 / π)、0.5 の 4 セルは √(2 × (0.01 + 0.25 / M) / π)
    floor_expect = 100 * (1148 * np.sqrt(0.02 / np.pi) + 4 * np.sqrt(2 * (0.01 + 0.25 / m) / np.pi)) / 1152
    assert np.isclose(allr.loc[("sa", 5), "floor_pt"], floor_expect)
    sleep = fit[(fit["activity"] == "SLEEP_PERSONAL") & (fit["method_key"] == "lstm_fine")]
    assert np.allclose(sleep["mae_pt"], 46 * 50 / 96)         # 96 スロット中 46 で 50 pt
    tbl = eo.group_fit_table(fit)                             # 3 手法 + ATUS + 床
    assert tbl.shape == (28, 5) and tbl.index[0] == "男無業 15–24"
    summ = eo.group_fit_summary(fit, np.ones(n_g))
    assert summ.loc["LSTM Fine-tuned", "Pre より下がった群"] == 0          # Pre と同じプール
    try:
        eo.group_rate_fit({"lstm_pre": pool}, {"group_rates_tbl": a_star, "group_rates_var": None})
    except ValueError:
        pass
    else:
        raise AssertionError("group_rates_var が無いのに ValueError が出ない")
    for fig in (eop.group_fit_panels(fit), eop.group_activity_heatmaps(fit),
                eop.group_activity_heatmaps(fit, "pre", "wmape")):
        plt.close(fig)
    print("[8] 群別の時刻別行動者率の適合: OK")


def test_slot_errors() -> None:
    """(9) 時刻別の誤差（群別のセルと上位セル）"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import eval_overview_plots as eop  # pyright: ignore[reportMissingImports]

    n_g, n_c, n_t, m = 28, 12, 96, 4
    pool = np.zeros((n_g, m, n_t), dtype=np.int64)
    pool[:, :2, :48] = WORK                                   # 各群の半分が前半 48 スロットだけ仕事
    pool_fine = pool.copy()
    pool_fine[5, :, 40] = SLEEP                               # 群 5 のスロット 40（14:00）だけ全員睡眠に戻す
    a_star = np.zeros((n_g, n_c, n_t))
    a_star[:, SLEEP] = 1.0
    var_t = np.full((n_g, n_c, n_t), 0.01)
    tgt = {"group_rates_tbl": a_star, "group_rates_var": var_t}
    # 全国曲線は stula の人口が要るので、群別の部分だけを slot_errors と同じ式で確かめる
    pools = {"lstm_pre": pool, "lstm_fine": pool_fine, "sa": pool}
    rates = {k: np.asarray(eo.sc.cur.pool_to_slot_rates(p), dtype=np.float64) for k, p in pools.items()}
    group = {k: 100.0 * (r - a_star) for k, r in rates.items()}
    floor = {k: 100.0 * np.sqrt(2.0 * (var_t + a_star * (1.0 - a_star) / m) / np.pi) for k in pools}
    se = eo.SlotErrors(a_star=a_star, national_truth=a_star[0], national={k: g[0] for k, g in group.items()},
                       group=group, floor=floor)
    assert np.isclose(group["lstm_pre"][0, SLEEP, 0], -50.0) and np.isclose(group["lstm_pre"][0, WORK, 0], 50.0)
    assert np.isclose(group["lstm_pre"][0, SLEEP, 60], 0.0)
    # 床と MAE は group_rate_fit と一致する
    fit = eo.group_rate_fit(pools, tgt)
    allr = fit[fit["activity"] == eo.GROUP_FIT_ALL].set_index(["method_key", "d"])
    assert np.isclose(allr.loc[("lstm_pre", 3), "mae_pt"], np.abs(group["lstm_pre"][3]).mean())
    assert np.isclose(allr.loc[("lstm_pre", 3), "floor_pt"], floor["lstm_pre"][3].mean())
    try:
        eo.slot_errors(pools, {"group_rates_tbl": a_star, "group_rates_var": None})
    except ValueError:
        pass
    else:
        raise AssertionError("group_rates_var が無いのに ValueError が出ない")
    top = eo.top_slot_cells(se, n=3)
    assert len(top) == 3 * 3 and set(top["順位"]) == {1, 2, 3}
    assert eo.slot_label(0) == "04:00" and eo.slot_label(40) == "14:00" and eo.slot_label(95) == "03:45"
    above = eo.cells_above_floor(se)
    # 誤差 50 pt のセル（2 活動 × 48 スロット × 28 群）は床 √(0.02/π) × 100 ≈ 8 pt の 2.5 倍を超える
    assert np.isclose(above["LSTM Pre-trained"], 2 * 48 / (12 * 96))
    assert above["LSTM Fine-tuned"] < above["LSTM Pre-trained"]
    # 時刻別の wMAPE：Pre は前半 48 スロットで全群の睡眠が 50 pt 少ない → 0.5 ÷ 1。後半は 0。仕事は A* = 0 で NaN
    pop = np.arange(1.0, n_g + 1.0)                           # 群ごとに違う人口でも、全群で同じ誤差なら値は変わらない
    wm = eo.slot_wmape(se, pop)
    assert np.allclose(wm["lstm_pre"][SLEEP, :48], 0.5) and np.allclose(wm["lstm_pre"][SLEEP, 48:], 0.0)
    assert np.isnan(wm["lstm_pre"][WORK]).all()
    # Fine は群 5 のスロット 40 だけ誤差 0 → 分子が群 5 の人口の割合だけ減る
    assert np.isclose(wm["lstm_fine"][SLEEP, 40], 0.5 * (1 - pop[5] / pop.sum()))
    for fig in (eop.curve_error_summary(se), eop.curve_error_panels(se), eop.group_slot_heatmaps(se, SLEEP),
                eop.slot_wmape_panels(se, pop)):
        plt.close(fig)
    print("[9] 時刻別の誤差: OK")


def test_pre_fine_plots() -> None:
    """(10) Pre → Fine の変化の図（数の積み上げ棒と、Fine − Pre の色の表）"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import eval_overview_plots as eop  # pyright: ignore[reportMissingImports]

    rows = []
    for model in ("lstm", "vae_minimal"):
        for stage, v in (("pre", 0.8), ("fine", 0.9 if model == "lstm" else 0.7)):
            rows.append({"method_key": f"{model}_{stage}", "metric": "rule_H1", "value": v})
            rows.append({"method_key": f"{model}_{stage}", "metric": "exact_mae", "value": 0.2 if stage == "pre" else 0.1})
    chg = eo.pre_fine_change(pd.DataFrame(rows))
    kinds = chg.set_index(["指標", "モデル"])["向き"]
    h1 = eo.metric_by_key("rule_H1").label
    assert kinds[(h1, "LSTM")] == "良い向き" and kinds[(h1, "VAE")] == "悪い向き"
    assert eo.metric_by_label(h1).key == "rule_H1"
    fig = eop.pre_fine_heatmap(chg, eo.CAT_RULES)
    img = fig.axes[0].images[0].get_array()
    assert img is not None
    # 理想 1 との距離 0.2 のうち 0.1 動いた → ±0.5
    assert np.allclose(np.asarray(img)[0], [0.5, -0.5]), img
    plt.close(fig)
    plt.close(eop.pre_fine_count_bars(chg))
    print("[10] Pre → Fine の変化の図: OK")


def main() -> None:
    """全テスト"""
    test_catalog()
    test_csv_lookup()
    test_rule_satisfaction()
    test_change_direction()
    test_derived_values()
    test_pair_values()
    test_pair_distributions()
    test_group_rate_fit()
    test_slot_errors()
    test_pre_fine_plots()
    print("すべて OK")


if __name__ == "__main__":
    main()
