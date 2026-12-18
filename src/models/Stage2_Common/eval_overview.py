"""
eval_overview.py
================
評価の基盤：比べる 11 手法 × 指標の一覧表を作る（2026-11-30 のユーザー決定で新設）

比べる手法は group_eval_data.METHODS と同じ 9 つ:
    LSTM・VAE・GAN（Stage 1 は AdamW、最終 epoch から）・DDPM（幅 32、Fine は学習率 1e-4）の Pre-trained / Fine-tuned と、
    比較 a の SA（ルールあり、K = 10⁵、群あたり 100 本）。

値の出どころは 2 つ:
    1. 採点 CSV（data/processed/aggregates/{stem}.csv）。共通 Stage 2 と SA が同じ関数 gs2.score_pool で書いたもの。
       評価はやり直さない。ただし、CSV が評価のプールと同じ生成から作られたことを、教師への適合の指標を
       プールから計算し直して確かめる（verify_scores。生成プールの取り違えの対策）
    2. 評価のプール（make_eval_pools.py が保存した個票）。CSV に無いものをここで計算する:
       ルールを満たす日の割合・全国の時刻別曲線の活動ごとの誤差（pt）・群別の誤差の分解（G3）の要約・
       個票間のハミング距離（全組み合わせ。CSV の同じ名前の値は 2 万組の抜き出しなので使わない）
    採点 CSV の指標は、本数・件数（CSV_COUNT_METRICS）を除いてすべて METRICS に載せる（unlisted_csv_metrics で確かめる）

ATUS 平日の実データの値は「目盛り」として並べる。★米国は正解に使わない（2026-11-30 のユーザー決定）。
12 分類にしたときに指標がどの水準になるかを見るためだけに置く。

指標ごとに、比べる相手・実際の加重・良い向き・ABSS の使い道を METRICS に書く。
★教師への適合の指標（rate_* ・mae_* ・dev_*）は、CSV の加重の欄が stula_pop だが、値は群 × 活動 × スロットの
  セルの単純平均（stage2_targets.eval_against）。ここでは実際の加重を書く。

データフロー:

```mermaid
flowchart TD
    M["ge.METHODS（11 手法）"] --> CP["score_csv_path(method, seed)"]
    CP --> LS["load_scores(path)<br/>scores（縦持ち、mask_name = all）"]
    M --> LP["ge.load_pools(seed)<br/>pools[key] (28, M, 96)"]
    LP --> VF["verify_scores(pool, scores, tgt)<br/>教師への適合をプールから計算し直した最大差"]
    LS --> VF
    LS --> CV["csv_values(scores)<br/>METRICS の source = csv の値"]
    LP --> RR["rule_rates(pool, pop)<br/>ルールを満たす日の割合（日本の人口で加重）"]
    LP --> NE["national_curve_error(pool, tgt)<br/>truth (12, 96)・err (12, 96) pt"]
    NE --> CE["curve_errors(pool, tgt)<br/>全国の曲線の活動ごとの誤差（pt・wMAPE）"]
    LP --> SE["slot_errors(pools, tgt)<br/>SlotErrors（national・group・floor）"]
    NE --> SE
    SE --> TC["top_slot_cells(se)・cells_above_floor(se)<br/>|誤差| の上位セル・床の外の割合"]
    LP --> PV["pool_pair_values(pool)<br/>個票間のハミング距離（全組み合わせ）"]
    PV --> TB
    LP --> PD["pair_distributions(pools)<br/>距離のヒストグラム・群の中の平均（図の材料）"]
    LP --> G3["g3_values(pools, refs)<br/>群別の誤差の分解の要約"]
    CE --> TB
    G3 --> TB
    ATUS["sm.load_data()<br/>sched_real・d_real・w_real"] --> AR["atus_reference(pop)<br/>目盛りの値"]
    CV --> TB["build_overview(seed)<br/>table（method_key・metric・value の縦持ち）"]
    RR --> TB
    AR --> TB
    TB --> WD["wide(table, category)<br/>行 指標 × 列 手法"]
    TB --> PF["pre_fine_change(table)<br/>モデルごとの Fine − Pre"]
```

使い方:
    .venv/bin/python src/models/Stage2_Common/eval_overview.py            # 一覧表を作って CSV に書く
    notebook: notebooks/eval_overview/eval_overview.ipynb

出力:
    outputs/eval_overview/eval_overview_seed{種}.csv     一覧表（縦持ち）
    outputs/eval_overview/metric_catalog.csv              指標の一覧（名前・比べる相手・加重・向き・使い道）
    outputs/eval_overview/slot_errors_seed{種}.npz        時刻別の誤差（save_slot_errors。notebook の 3.11 で書く）
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import group_eval_data as ge  # noqa: E402  # pyright: ignore[reportMissingImports]
import make_eval_pools as mp  # noqa: E402  # pyright: ignore[reportMissingImports]
import stage2_common as sc  # noqa: E402  # pyright: ignore[reportMissingImports]

IntArr = npt.NDArray[np.int64]
FloatArr = npt.NDArray[np.float64]

OUT_DIR = sc.REPO_ROOT / "outputs" / "eval_overview"
ATUS_KEY = "atus"
ATUS_LABEL = "ATUS 平日（目盛り）"

# ------------------------------------------------------------
# 指標の一覧
# ------------------------------------------------------------
CAT_TEACHER = "1. 教師 A* への適合（学習に使った量）"
CAT_ACTIVITY = "2. 活動ごとの時刻別行動者率の絶対誤差（学習に使った量）"
CAT_PUBLISHED = "3. 学習に使っていない公表表"
CAT_SEQUENCE = "4. 1 日のつながり"
CAT_RULES = "5. ルールを満たす日の割合（仮のルール）"
CAT_DIVERSITY = "6. 多様性と条件付け"
CAT_MEMORIZATION = "7. 学習データの暗記"
CAT_CURVE = "8. 活動ごとの全国の時刻別曲線の誤差（学習に使った量）"
CAT_G3 = "9. 群別の誤差の分解（G3、28 群を等しく扱う）"
CATEGORIES: tuple[str, ...] = (CAT_TEACHER, CAT_ACTIVITY, CAT_PUBLISHED, CAT_SEQUENCE, CAT_RULES, CAT_DIVERSITY,
                               CAT_MEMORIZATION, CAT_CURVE, CAT_G3)
SOURCES: tuple[str, ...] = ("csv", "rules", "curve", "g3", "derived", "pairs")

# 採点 CSV にあるが一覧に載せない指標（評価ではなく本数・件数）
CSV_COUNT_METRICS: frozenset[str] = frozenset({"n_cells", "exact_n", "union_n", "wake_n_groups", "bed_n_groups",
                                               "n_ref_per_side"})
# 11 分類（mask = 11act）の活動ごとの行は、12 分類の同じ活動の行と同じ値なので一覧に載せない（LSTM Pre で差 0 を確認）
PER_ACTIVITY_PREFIXES: tuple[str, ...] = ("mae_", "rmse_", "rel_")
# 採点 CSV にもあるが、一覧ではプールの全組み合わせから計算し直す指標（source = pairs、2026-12-04 のユーザー決定）。
# CSV の値は 2 万組の抜き出しなので、四分位範囲が 1/96 の 1 段ずれることがある（DDPM Pre-trained で 0.146 と 0.135）
PAIR_METRICS: frozenset[str] = frozenset({"pairwise_hamming_mean", "pairwise_hamming_std", "pairwise_hamming_iqr",
                                          "group_hamming_mean"})

# G3 で分解する応答（group_eval_data.group_responses の response 列）と、表に出す項
G3_RESPONSES: dict[str, str] = {"part_absmean": "日次行動者率の |誤差| の平均", "wake": "起床時刻のずれ",
                                "bed": "就寝時刻のずれ", "part_家事": "家事の日次行動者率の誤差"}
G3_TERMS: dict[str, str] = {"性": "性の割合", "年齢": "年齢の割合", "就業": "就業の割合",
                            "交互作用": "2 次の交互作用の割合", "resid_to_floor": "残り ÷ 床"}
G3_INTERACTIONS: tuple[str, ...] = ("性×年齢", "性×就業", "年齢×就業")

CURVE_WMAPE_ALL = "curve_wmape_all"           # 全活動の全国曲線の wMAPE（curve_errors）

W_CELL = "群 × 活動 × スロットのセルの単純平均（CSV の欄は stula_pop）"
W_DEV = "人口平均を引いたあと、セルの単純平均（CSV の欄は stula_pop）"
W_GROUP_SLOT = "群 × スロットの単純平均"
W_JP = "日本の推定人口で加重"
W_JP_GROUP = "群ごとの割合を日本の推定人口で加重"
W_ATUS = "ATUS 平日の群構成で加重"
W_NONE = "加重なし"

REF_ASTAR = "A*（社会生活基本調査 時間帯編）"
REF_PART = "生活時間編 第 70-3 表（日次行動者率）"
REF_TIME = "平均時刻編（起床・就寝）"
REF_ATUS = "ATUS 平日（目盛り）"
REF_TRAIN = "ATUS の学習データ"

USE_STATE = "① ある時刻の状態"
USE_DAY = "② 1 人の 1 日のつながり"
USE_COND = "④ 条件を変えたときの変わり方"
USE_VARIETY = "⑤ 日ごとの違い・まれな行動"
USE_NONE = "—"

DIRECTIONS: tuple[str, ...] = ("lower", "abs_lower", "higher", "none")
DIRECTION_JA: dict[str, str] = {"lower": "小さいほど良い", "abs_lower": "0 に近いほど良い", "higher": "大きいほど良い",
                                "none": "向きなし（手法の間と目盛りで比べる）"}


@dataclasses.dataclass(frozen=True)
class MetricSpec:
    """一覧表の指標 1 つ

    Attributes:
        key: 指標の名前。source = csv なら採点 CSV の metric 列、rules なら rule_{ルールの key}
        label: 表に出す日本語の名前
        category: CATEGORIES のどれか
        reference: 比べる相手
        weighting: 28 群をまとめるときの実際の加重
        direction: DIRECTIONS のどれか
        use: ABSS が活動スケジュールから読むもの（2026-11-16 の Claude の整理 ①〜⑤、ユーザーの採否は未確認）
        source: SOURCES のどれか。"csv"（採点 CSV から読む）/ "rules"（プールからルールを計算する）/
            "curve"（時刻別行動者率の全国の曲線から計算する）/ "g3"（群別の誤差を分解する）/
            "derived"（ほかの指標の値から計算する、derived_values）/
            "pairs"（プールの全組み合わせから個票間のハミング距離を計算する、pair_values）
        statistic: 採点 CSV の statistic 列（source = csv のとき）
        eval_kind: 採点 CSV の eval_kind 列（source = csv のとき）
        trained: Stage 2 と SA が直接合わせる量なら True
        mask: 採点 CSV の mask 列（12act / 11act）
        csv_metric: 採点 CSV の metric 列。空なら key と同じ
    """
    key: str
    label: str
    category: str
    reference: str
    weighting: str
    direction: str
    use: str
    source: str = "csv"
    statistic: str = ""
    eval_kind: str = "all"
    trained: bool = False
    mask: str = "12act"
    csv_metric: str = ""

    @property
    def metric_in_csv(self) -> str:
        """採点 CSV の metric 列の名前"""
        return self.csv_metric or self.key


def _teacher(key: str, label: str, weighting: str = W_CELL, statistic: str = "slot_rate",
             eval_kind: str = "in-teacher", category: str = CAT_TEACHER) -> MetricSpec:
    """教師への適合の指標（学習に使った量）"""
    return MetricSpec(key, label, category, REF_ASTAR, weighting, "lower", USE_STATE, statistic=statistic,
                      eval_kind=eval_kind, trained=True)


def _activity_specs() -> list[MetricSpec]:
    """活動ごとの時刻別行動者率の誤差（mae_・rmse_・rel_{活動名}、12 活動 × 3）

    Note:
        rel_ は MAE ÷ その活動の A* の平均（量の水準が違う活動を同じ尺度にする）
    """
    kinds = (("mae", "MAE"), ("rmse", "RMSE"), ("rel", "相対 MAE"))
    return [_teacher(f"{k}_{c.name}", f"{name} {ge.ACT_JA[int(c)]}", category=CAT_ACTIVITY)
            for k, name in kinds for c in sc.st.Common]


def _curve_specs() -> list[MetricSpec]:
    """活動ごとの全国の時刻別曲線の誤差。平均誤差（pt、符号つき）・MAE（pt）・最大 |誤差|（pt）・wMAPE の 4 つ × 12 活動と、
    全活動の wMAPE

    Note:
        曲線は 28 群を日本の推定人口で加重して 1 本にしたもの（national_curve_mse と同じ畳み方）。
        平均誤差は 1 日のシェアの差 × 100、MAE は時刻の形のずれも拾う（slot_rate_errors.py の説明）。
        wMAPE ＝ Σ_t |生成 − A*| ÷ Σ_t A*（＝ MAE ÷ A* の全国曲線の平均、比）。A* の平均が 1% 未満の活動
        （スポーツ・ボランティア）では分母が小さく 1 を超える。全活動の wMAPE は分母が 96（各スロットで 12 活動の和が 1）
        なので、スロットごとの 12 活動の分布の L1 距離の平均になる（2026-12-04 のユーザー決定で追加）。
        床は付けない（Stage 2 では床が小さすぎて判定に使えない）
    """
    kinds = (("bias_pt", "平均誤差（pt、符号つき）", "abs_lower"), ("mae_pt", "MAE（pt）", "lower"),
             ("max_pt", "最大 |誤差|（pt）", "lower"), ("wmape", "wMAPE（MAE ÷ A* の平均）", "lower"))
    specs = [MetricSpec(f"curve_{k}_{c.name}", f"{name} {ge.ACT_JA[int(c)]}", CAT_CURVE, REF_ASTAR,
                        "28 群を日本の推定人口で加重した曲線", direction, USE_STATE, source="curve", trained=True)
             for k, name, direction in kinds for c in sc.st.Common]
    specs.append(MetricSpec(CURVE_WMAPE_ALL, "wMAPE（MAE ÷ A* の平均） 全活動", CAT_CURVE, REF_ASTAR,
                            "28 群を日本の推定人口で加重した曲線", "lower", USE_STATE, source="curve", trained=True))
    return specs


def _g3_specs() -> list[MetricSpec]:
    """群別の誤差の分解（G3）の要約。応答 4 つ × 項 5 つ"""
    return [MetricSpec(f"g3_{resp}_{term}", f"{resp_ja}：{term_ja}", CAT_G3, f"{REF_PART}・{REF_TIME}",
                       "28 群を等しく扱う（群の単純平均）", "none", USE_COND, source="g3")
            for resp, resp_ja in G3_RESPONSES.items() for term, term_ja in G3_TERMS.items()]


def _extra_csv(key: str, label: str, category: str, reference: str, weighting: str, statistic: str,
               use: str = USE_DAY, direction: str = "none") -> MetricSpec:
    """採点 CSV にある、一覧の主な指標以外の指標"""
    return MetricSpec(key, label, category, reference, weighting, direction, use, statistic=statistic)


def _rule_specs() -> list[MetricSpec]:
    """ルールを満たす日の割合（schedule_rules.RULES と、H をすべて満たす日）"""
    specs = [MetricSpec(f"rule_{r.key}", f"{r.key} {r.text}", CAT_RULES, REF_ATUS, W_JP_GROUP,
                        "higher" if r.kind == "H" else "none", USE_DAY, source="rules")
             for r in ge.gb.sr.RULES]
    specs.append(MetricSpec("rule_H_all", "仮の H ルールをすべて満たす", CAT_RULES, REF_ATUS, W_JP_GROUP, "higher",
                            USE_DAY, source="rules"))
    return specs


METRICS: list[MetricSpec] = [
    # 1. 教師 A* への適合
    _teacher("rate_mse", "時刻別行動者率の二乗誤差"),
    _teacher("rate_mae", "時刻別行動者率の絶対誤差"),
    _teacher("max_abs_err", "時刻別行動者率の最大絶対誤差", weighting="群 × 活動 × スロットの最大"),
    _teacher("dev_rmse", "群の差の誤差（RMSE）", weighting=W_DEV),
    _teacher("rate_jsd", "時刻ごとの 12 活動の分布の JSD", weighting=W_GROUP_SLOT),
    _teacher("national_curve_mse", "全国の時刻別曲線の二乗誤差", weighting=W_JP, statistic="national_curve",
             eval_kind="all"),
    _teacher("rate_rmse", "時刻別行動者率の RMSE"),
    _teacher("dev_mae", "群の差の誤差（MAE）", weighting=W_DEV),
    _teacher("rate_mse_split", "時刻別行動者率の二乗誤差（半分ずつの積、生成の雑音を除いた推定）"),
    *[dataclasses.replace(_teacher(k, f"{label}（OTHER_X を除く 11 活動）"), key=f"{k}_11act", mask="11act",
                          csv_metric=k)
      for k, label in (("rate_mse", "時刻別行動者率の二乗誤差"), ("rate_mae", "時刻別行動者率の絶対誤差"),
                       ("rate_rmse", "時刻別行動者率の RMSE"), ("max_abs_err", "時刻別行動者率の最大絶対誤差"),
                       ("dev_rmse", "群の差の誤差（RMSE）"), ("dev_mae", "群の差の誤差（MAE）"),
                       ("rate_mse_split", "二乗誤差（半分ずつの積）"))],
    # 2. 活動ごと
    *_activity_specs(),
    # 3. 学習に使っていない公表表
    MetricSpec("exact_mae", "日次行動者率の絶対誤差（1 対 1 の 7 活動）", CAT_PUBLISHED, REF_PART, W_JP, "lower",
               USE_DAY, statistic="daily_participation"),
    MetricSpec("exact_max_abs", "日次行動者率の最大絶対誤差（7 活動）", CAT_PUBLISHED, REF_PART, "群 × 活動の最大",
               "lower", USE_DAY, statistic="daily_participation"),
    MetricSpec("union_outside_rate", "日次行動者率が区間の外に出た割合（5 活動）", CAT_PUBLISHED, REF_PART, W_JP,
               "lower", USE_DAY, statistic="daily_participation"),
    MetricSpec("wake_bias", "平均起床時刻のずれ（時、生成 − 公表）", CAT_PUBLISHED, REF_TIME, W_JP, "abs_lower",
               USE_DAY, statistic="derived_clock"),
    MetricSpec("wake_mae", "平均起床時刻の絶対誤差（時）", CAT_PUBLISHED, REF_TIME, W_JP, "lower", USE_DAY,
               statistic="derived_clock"),
    MetricSpec("bed_bias", "平均就寝時刻のずれ（時、生成 − 公表）", CAT_PUBLISHED, REF_TIME, W_JP, "abs_lower",
               USE_DAY, statistic="derived_clock"),
    MetricSpec("sleep_span_bias", "就寝から起床までの長さのずれ（時、生成 − 公表）", CAT_PUBLISHED, REF_TIME, W_JP,
               "abs_lower", USE_DAY, source="derived"),
    MetricSpec("bed_mae", "平均就寝時刻の絶対誤差（時）", CAT_PUBLISHED, REF_TIME, W_JP, "lower", USE_DAY,
               statistic="derived_clock"),
    MetricSpec("union_max_gap", "日次行動者率の区間からの外れ幅の最大（5 活動）", CAT_PUBLISHED, REF_PART,
               "群 × 活動の最大", "lower", USE_DAY, statistic="daily_participation"),
    MetricSpec("wake_max_abs", "平均起床時刻の最大絶対誤差（時）", CAT_PUBLISHED, REF_TIME, "群の最大", "lower",
               USE_DAY, statistic="derived_clock"),
    MetricSpec("bed_max_abs", "平均就寝時刻の最大絶対誤差（時）", CAT_PUBLISHED, REF_TIME, "群の最大", "lower",
               USE_DAY, statistic="derived_clock"),
    MetricSpec("wake_undef_gap", "起床時刻が定まらない人の割合の差（生成 − 公表）", CAT_PUBLISHED, REF_TIME, W_JP,
               "abs_lower", USE_DAY, statistic="derived_clock"),
    MetricSpec("bed_undef_gap", "就寝時刻が定まらない人の割合の差（生成 − 公表）", CAT_PUBLISHED, REF_TIME, W_JP,
               "abs_lower", USE_DAY, statistic="derived_clock"),
    # 4. 1 日のつながり（ATUS は目盛り）
    MetricSpec("switch_mean", "活動の切り替え回数の平均", CAT_SEQUENCE, REF_ATUS, W_ATUS, "none", USE_DAY,
               statistic="sequence"),
    MetricSpec("single_slot_ratio", "15 分で終わるエピソードの割合", CAT_SEQUENCE, REF_ATUS, W_ATUS, "none",
               USE_DAY, statistic="sequence"),
    MetricSpec("wrap_closure_rate", "日付の境目（03:45 と 04:00）で活動が違う日の割合", CAT_SEQUENCE, REF_ATUS,
               W_ATUS, "none", USE_DAY, statistic="sequence"),
    MetricSpec("bigram_jsd", "活動の遷移の分布の JSD（ATUS との距離）", CAT_SEQUENCE, REF_ATUS, W_ATUS, "none",
               USE_DAY, statistic="sequence"),
    MetricSpec("switch_emd", "切り替え回数の分布の EMD（ATUS との距離）", CAT_SEQUENCE, REF_ATUS, W_ATUS, "none",
               USE_DAY, statistic="sequence"),
    MetricSpec("night_intrusion_rate", "夜の睡眠に別の活動が割り込む日の割合", CAT_SEQUENCE, REF_ATUS, W_ATUS, "none",
               USE_DAY, statistic="plausibility"),
    MetricSpec("main_sleep_mean_min", "最長の睡眠のまとまりの長さの平均（分）", CAT_SEQUENCE, REF_ATUS, W_ATUS, "none",
               USE_DAY, statistic="plausibility"),
    MetricSpec("main_sleep_nocturnal", "最長の睡眠のまとまりの中心が夜にある割合", CAT_SEQUENCE, REF_ATUS, W_ATUS,
               "none", USE_DAY, statistic="plausibility"),
    MetricSpec("work_block_mean_min", "最長の仕事のまとまりの長さの平均（分、仕事をした人）", CAT_SEQUENCE, REF_ATUS,
               W_ATUS, "none", USE_DAY, statistic="plausibility"),
    MetricSpec("meals_count_mean", "食事のエピソード数の平均", CAT_SEQUENCE, REF_ATUS, W_ATUS, "none", USE_DAY,
               statistic="plausibility"),
    _extra_csv("travel_odd_rate", "移動のエピソード数が奇数の日の割合", CAT_SEQUENCE, REF_ATUS, W_ATUS, "plausibility"),
    _extra_csv("travel_single_rate", "移動のエピソードが 1 回だけの日の割合", CAT_SEQUENCE,
               REF_ATUS, W_ATUS, "plausibility"),
    _extra_csv("sleep_holder_rate", "睡眠・身の回りの用事がある日の割合", CAT_SEQUENCE, REF_ATUS, W_ATUS,
               "plausibility"),
    _extra_csv("main_sleep_share_ok", "最長の睡眠のまとまりが睡眠の 5 割以上を占める日の割合", CAT_SEQUENCE, REF_ATUS,
               W_ATUS, "plausibility"),
    _extra_csv("main_sleep_share_mean", "睡眠に占める最長のまとまりの割合の平均", CAT_SEQUENCE, REF_ATUS, W_ATUS,
               "plausibility"),
    _extra_csv("work_holder_rate", "仕事がある日の割合", CAT_SEQUENCE, REF_ATUS, W_ATUS, "plausibility"),
    _extra_csv("work_block_daytime", "最長の仕事のまとまりが日中に収まる割合", CAT_SEQUENCE, REF_ATUS, W_ATUS,
               "plausibility"),
    _extra_csv("work_span_daytime", "仕事の始めから終わりまでが日中に収まる割合", CAT_SEQUENCE, REF_ATUS, W_ATUS,
               "plausibility"),
    _extra_csv("work_span_mean_min", "仕事の始めから終わりまでの長さの平均（分、仕事をした人）", CAT_SEQUENCE,
               REF_ATUS, W_ATUS, "plausibility"),
    _extra_csv("meals_count_ok", "食事のエピソードが 2〜4 回の日の割合", CAT_SEQUENCE, REF_ATUS, W_ATUS, "plausibility"),
    _extra_csv("other_x_share", "その他（OTHER_X）のスロットの割合", CAT_SEQUENCE, REF_ATUS, W_NONE, "slot_rate",
               use=USE_STATE),
    # 5. ルールを満たす日の割合
    *_rule_specs(),
    # 6. 多様性と条件付け
    MetricSpec("pairwise_hamming_mean", "個票の間のハミング距離の平均", CAT_DIVERSITY, REF_ATUS, W_NONE, "none",
               USE_VARIETY, source="pairs"),
    MetricSpec("pairwise_hamming_std", "個票の間のハミング距離の標準偏差", CAT_DIVERSITY, REF_ATUS, W_NONE, "none",
               USE_VARIETY, source="pairs"),
    MetricSpec("group_hamming_mean", "群の中の個票の間のハミング距離の平均", CAT_DIVERSITY, REF_ATUS, W_NONE, "none",
               USE_VARIETY, source="pairs"),
    MetricSpec("var_ratio_median", "個人ごとの要約の分散の比（生成 / ATUS）の中央値", CAT_DIVERSITY, REF_ATUS, W_ATUS,
               "none", USE_VARIETY, statistic="diversity"),
    MetricSpec("separation_ratio", "群の間の距離の比（生成 / ATUS）", CAT_DIVERSITY, REF_ATUS, W_ATUS, "none",
               USE_COND, statistic="conditioning"),
    MetricSpec("pairwise_hamming_iqr", "個票の間のハミング距離の四分位範囲", CAT_DIVERSITY, REF_ATUS, W_NONE, "none",
               USE_VARIETY, source="pairs"),
    _extra_csv("var_ratio_switches", "切り替え回数の分散の比（生成 / ATUS）", CAT_DIVERSITY, REF_ATUS, W_ATUS,
               "diversity", use=USE_VARIETY),
    # 7. 暗記
    MetricSpec("exact_copy_rate", "学習データの丸写しの割合", CAT_MEMORIZATION, REF_TRAIN, W_NONE, "lower", USE_NONE,
               statistic="memorization"),
    MetricSpec("dcr_gap", "最近傍距離の差（学習 − 保留）", CAT_MEMORIZATION, REF_TRAIN, W_NONE, "none", USE_NONE,
               statistic="memorization"),
    _extra_csv("dcr_train", "学習データへの最近傍距離の平均", CAT_MEMORIZATION, REF_TRAIN, W_NONE, "memorization",
               use=USE_NONE),
    _extra_csv("dcr_holdout", "保留データへの最近傍距離の平均", CAT_MEMORIZATION, REF_TRAIN, W_NONE, "memorization",
               use=USE_NONE),
    _extra_csv("memorized", "暗記と判定したか（1 = 暗記）", CAT_MEMORIZATION, REF_TRAIN, W_ATUS, "memorization",
               use=USE_NONE, direction="lower"),
    # 8. 全国の時刻別曲線の活動ごとの誤差（pt）
    *_curve_specs(),
    # 9. 群別の誤差の分解（G3）
    *_g3_specs(),
]


def metric_by_key(key: str) -> MetricSpec:
    """key から指標を引く

    Raises:
        KeyError: 無い key のとき
    """
    for spec in METRICS:
        if spec.key == key:
            return spec
    raise KeyError(f"指標 {key} は METRICS に無い")


def metric_by_label(label: str) -> MetricSpec:
    """表示名から指標を引く（pre_fine_change の「指標」の列は表示名）

    Raises:
        KeyError: 無い表示名のとき
    """
    for spec in METRICS:
        if spec.label == label:
            return spec
    raise KeyError(label)


def metric_catalog() -> pd.DataFrame:
    """指標の一覧（notebook の表と metric_catalog.csv）"""
    return pd.DataFrame([{"分類": s.category, "key": s.key, "指標": s.label, "比べる相手": s.reference,
                          "加重": s.weighting, "向き": DIRECTION_JA[s.direction], "使い道": s.use,
                          "学習に使った量": s.trained} for s in METRICS])


# ------------------------------------------------------------
# 採点 CSV
# ------------------------------------------------------------
def score_csv_path(method: Any, seed: int = sc.SEED) -> Path:
    """手法の採点 CSV のパス

    Args:
        method: group_eval_data.Method
        seed: 種

    Returns:
        採点 CSV のパス。SA は group_eval_data.SA_POOL と同じ stem
    """
    if method.stage == "sa":
        sa_stem = ge.SA_POOL.name.removesuffix("_pool.npz")
        return sc.OUT_DIR / f"{sc.STEM_HEAD}_{sa_stem}_sa.csv"
    adapter = sc.load_adapter(mp.adapter_name(method.model), seed, "cpu")
    return sc.OUT_DIR / f"{mp.arm_stem(adapter, method.model, method.stage, seed)}.csv"


def load_scores(path: Path) -> pd.DataFrame:
    """採点 CSV を読み、28 群すべてを教師にした行（mask_name = all）だけを残す

    Raises:
        FileNotFoundError: CSV が無いとき
    """
    if not path.exists():
        raise FileNotFoundError(f"採点 CSV が無い: {path}")
    df = pd.read_csv(path)
    return df.loc[df["mask_name"] == "all"].reset_index(drop=True)


def lookup(scores: pd.DataFrame, statistic: str, metric: str, eval_kind: str, mask: str = "12act") -> float:
    """採点 CSV から値を 1 つ引く

    Raises:
        ValueError: 当てはまる行がちょうど 1 つでないとき
    """
    hit = scores.loc[(scores["statistic"] == statistic) & (scores["metric"] == metric)
                     & (scores["eval_kind"] == eval_kind) & (scores["mask"] == mask), "value"]
    if len(hit) != 1:
        raise ValueError(f"{statistic}/{metric}/{eval_kind}/{mask} の行が {len(hit)} 個（1 個のはず）")
    return float(hit.iloc[0])


def csv_values(scores: pd.DataFrame) -> dict[str, float]:
    """METRICS のうち source = csv の指標の値"""
    return {s.key: lookup(scores, s.statistic, s.metric_in_csv, s.eval_kind, s.mask)
            for s in METRICS if s.source == "csv"}


def derived_values(values: dict[str, float]) -> dict[str, float]:
    """ほかの指標の値から計算する指標（source = derived）

    Note:
        就寝から起床までの長さ（平均起床 − 平均就寝 + 24 時）のずれ ＝ wake_bias − bed_bias。
        どちらも平均時刻編の推定人口で加重した平均なので、差は長さのずれの人口加重平均になる。
        今の取り出しでは身の回りの用事も睡眠に数えるので、日本の生活を再現しても定義の床だけ正に出る
        （床は us_jp_gap.sleep_definition_floor の sleep_span の行、notebook の 6.6）

    Args:
        values: 指標の key → 値。wake_bias・bed_bias を含む

    Returns:
        sleep_span_bias → 値
    """
    return {"sleep_span_bias": values["wake_bias"] - values["bed_bias"]}


def unlisted_csv_metrics(scores: pd.DataFrame) -> list[str]:
    """採点 CSV にあるが METRICS に無い指標（本数・件数の CSV_COUNT_METRICS は除く）

    Returns:
        "statistic/mask/metric" の list。空なら CSV の指標はすべて一覧に載っている
    """
    listed = {(s.statistic, s.mask, s.metric_in_csv) for s in METRICS if s.source == "csv"}
    present = {(str(a), str(b), str(c)) for a, b, c in zip(scores["statistic"], scores["mask"], scores["metric"],
                                                          strict=True)}
    return sorted(f"{a}/{b}/{c}" for a, b, c in present - listed
                  if c not in CSV_COUNT_METRICS and c not in PAIR_METRICS and not (b == "11act" and c.startswith(PER_ACTIVITY_PREFIXES)))


def verify_scores(pool: IntArr, scores: pd.DataFrame, tgt: dict[str, Any]) -> float:
    """採点 CSV が、このプールから作られたかを確かめる

    教師への適合の指標（gs2.score_pool の軸 1）をプールから計算し直し、CSV の値との最大の絶対差を返す。
    同じプールから作った CSV なら 0（浮動小数点の丸めの差だけ）になる。

    Args:
        pool: 評価のプール, (28, M, 96)
        scores: load_scores の戻り値
        tgt: 教師（st.load_stula_targets()）

    Returns:
        最大の絶対差
    """
    every = np.ones(sc.sm.D_GROUPS, dtype=bool)
    rows = sc.gs2.score_pool(pool, tgt, {"all": every}, {}, full=False)
    diffs = [abs(lookup(scores, r["statistic"], r["metric"], r["eval_kind"], r["mask"]) - float(r["value"]))
             for r in rows]
    return float(max(diffs))


# ------------------------------------------------------------
# 全国の時刻別曲線の活動ごとの誤差（pt）
# ------------------------------------------------------------
def national_curve_error(pool: IntArr, tgt: dict[str, Any]) -> tuple[FloatArr, FloatArr]:
    """全国の時刻別曲線の A* と、生成との誤差（pt）

    28 群を日本の推定人口で加重して 1 本の曲線にする（national_curve_mse と同じ畳み方）。

    Args:
        pool: 評価のプール, (28, M, 96)
        tgt: 教師（st.load_stula_targets()）

    Returns:
        (truth, err)。truth は A* の全国曲線（率）, (12, 96)。err は (生成 − A*) × 100（pt）, (12, 96)
    """
    rates = np.asarray(sc.cur.pool_to_slot_rates(pool), dtype=np.float64)
    a_star = np.asarray(tgt["group_rates_tbl"], dtype=np.float64)
    truth = np.asarray(sc.cur.weighted_slot_rates(a_star, tgt), dtype=np.float64)
    err = 100.0 * (np.asarray(sc.cur.weighted_slot_rates(rates, tgt), dtype=np.float64) - truth)
    return truth, err


def curve_errors(pool: IntArr, tgt: dict[str, Any]) -> dict[str, float]:
    """活動ごとの全国の時刻別曲線の誤差（pt と wMAPE）

    28 群を日本の推定人口で加重して 1 本の曲線 (12, 96) にし、A* を同じく畳んだ曲線と比べる。
    誤差 = (生成 − A*) × 100。平均誤差は 96 スロットの符号つきの平均、MAE は絶対値の平均、最大 |誤差| は絶対値の最大。
    wMAPE は Σ_t |誤差| ÷ Σ_t A*（比。pt ではない）。全活動の wMAPE は 12 活動 × 96 スロットで和を取る。
    us_jp_gap.curve_errors_from_rates が同じ計算を率から行う（test_us_jp_gap の (7) で一致を確かめる）

    Args:
        pool: 評価のプール, (28, M, 96)
        tgt: 教師（st.load_stula_targets()）

    Returns:
        curve_{bias_pt|mae_pt|max_pt|wmape}_{活動名} → 値、curve_wmape_all → 値
    """
    truth, err = national_curve_error(pool, tgt)
    out: dict[str, float] = {}
    for c in sc.st.Common:
        e = err[int(c)]
        out[f"curve_bias_pt_{c.name}"] = float(np.nanmean(e))
        out[f"curve_mae_pt_{c.name}"] = float(np.nanmean(np.abs(e)))
        out[f"curve_max_pt_{c.name}"] = float(np.nanmax(np.abs(e)))
        out[f"curve_wmape_{c.name}"] = float(np.nansum(np.abs(e)) / (100.0 * np.nansum(truth[int(c)])))
    out[CURVE_WMAPE_ALL] = float(np.nansum(np.abs(err)) / (100.0 * np.nansum(truth)))
    return out


# ------------------------------------------------------------
# 群別の時刻別行動者率の適合
# ------------------------------------------------------------
GROUP_FIT_ALL = "all"     # group_rate_fit の activity 列で、12 活動 × 96 スロットの平均を表す値
AGE7_LABELS: tuple[str, ...] = ("15–24", "25–34", "35–44", "45–54", "55–64", "65–74", "75+")


def _methods(methods: list[Any] | None) -> list[Any]:
    """手法の list。None なら ge.METHODS（11 手法）。候補モデルの比較は ge.CANDIDATE_METHODS を渡す"""
    return list(ge.METHODS) if methods is None else list(methods)


def group_label(d: int) -> str:
    """群の番号 d（0..27）を「男有業 45–54」の形にする（d = 14 × 性 + 2 × 年齢 + 就業）"""
    sex, rest = divmod(d, 14)
    age, employed = divmod(rest, 2)
    return f"{'男' if sex == 0 else '女'}{'有業' if employed else '無業'} {AGE7_LABELS[age]}"


def _weighted_group_rates(sched: IntArr, d: IntArr, w: FloatArr) -> FloatArr:
    """個票の重みで加重した群別・時刻別行動者率, (28, 12, 96)。個票の無い群は NaN"""
    n_groups, n_act, n_slot = sc.sm.D_GROUPS, len(sc.st.Common), sched.shape[1]
    acc = np.zeros((n_groups, n_act, n_slot), dtype=np.float64)
    slots = np.broadcast_to(np.arange(n_slot)[None, :], sched.shape)
    np.add.at(acc, (np.broadcast_to(d[:, None], sched.shape), sched, slots),
              np.broadcast_to(w[:, None], sched.shape))
    wsum = np.bincount(d, weights=w, minlength=n_groups)
    with np.errstate(invalid="ignore", divide="ignore"):
        return acc / wsum[:, None, None]


def atus_group_rates() -> FloatArr:
    """ATUS 平日の群別・時刻別行動者率（調査ウェイトで加重。目盛り）, (28, 12, 96)"""
    cond_idx, sched_real, w_real, _ = sc.sm.load_data()
    return _weighted_group_rates(np.asarray(sched_real, dtype=np.int64),
                                 np.asarray(sc.sm.cond_to_d(cond_idx), dtype=np.int64),
                                 np.asarray(w_real, dtype=np.float64))


def group_rate_fit(pools: dict[str, IntArr], tgt: dict[str, Any],
                   atus_rates: FloatArr | None = None, methods: list[Any] | None = None) -> pd.DataFrame:
    """群ごと・活動ごとの、時刻別行動者率の A* との MAE（pt）・wMAPE と、MAE の床

    MAE（pt）= 96 スロットの |生成 − A*| × 100 の平均。activity = GROUP_FIT_ALL の行は 12 活動 × 96 スロットの平均で、
    28 群の単純平均は採点 CSV の rate_mae × 100 と一致する（セルの単純平均どうし）。
    wMAPE = Σ_t |生成 − A*| ÷ Σ_t A*（比。3.8 の全国曲線の wMAPE を群ごとにしたもの）。GROUP_FIT_ALL の行は
    12 活動 × 96 スロットで和を取る。Σ_t A* = 0 のセルは NaN。A* の小さいセル（例：男無業 15–24 の介護は平均 0.016%）
    では 1 を大きく超える

    Note:
        床 floor_pt は「群ごとの真の率をそのまま生成するモデル」でも残る MAE の近似で、2 つの標本誤差を足す:
        教師の標本誤差の分散 V（tgt["group_rates_var"]、design effect を無視した下限）と、
        生成のプールの二項の分散 A*(1 − A*)/M（M = 群あたりの本数）。セルごとに E|N(0, V + A*(1 − A*)/M)| =
        √(2(V + A*(1 − A*)/M)/π) とし、スロット（と活動）で平均する。
        ★SA は A* に合わせて個票を選ぶので、二項の床は当てはまらない（MAE が床を下回る）。
        ATUS の行（atus_rates を渡したとき）は目盛りで、床は付けない（NaN）

    Args:
        pools: 手法の key → 評価のプール (28, M, 96)
        tgt: 教師（st.load_stula_targets()）。group_rates_var が要る
        atus_rates: ATUS 平日の群別の率 (28, 12, 96)（atus_group_rates()）。None なら ATUS の行を作らない
        methods: 計算する手法。None なら ge.METHODS

    Returns:
        列 method_key・d・activity（活動名か GROUP_FIT_ALL）・mae_pt・wmape・floor_pt の縦持ち DataFrame

    Raises:
        ValueError: tgt に group_rates_var が無いとき
    """
    a_star = np.asarray(tgt["group_rates_tbl"], dtype=np.float64)
    if tgt.get("group_rates_var") is None:
        raise ValueError("group_rates_var が無いので床を出せない（層表が未生成）")
    var_t = np.asarray(tgt["group_rates_var"], dtype=np.float64)
    names = [c.name for c in sc.st.Common]
    sum_all = np.nansum(a_star, axis=(1, 2))                                     # (28,)
    sum_act = np.nansum(a_star, axis=2)                                          # (28, 12)

    def ratio(num: FloatArr, den: FloatArr) -> FloatArr:
        """num ÷ den。den = 0 は NaN"""
        return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)

    def rows_of(key: str, rates: FloatArr, floor_cell: FloatArr | None) -> list[dict[str, Any]]:
        mae = 100.0 * np.abs(rates - a_star)                                     # (28, 12, 96)
        floor_all = (np.full(a_star.shape[0], np.nan) if floor_cell is None
                     else 100.0 * np.nanmean(floor_cell, axis=(1, 2)))           # (28,)
        floor_act = (np.full(a_star.shape[:2], np.nan) if floor_cell is None
                     else 100.0 * np.nanmean(floor_cell, axis=2))                # (28, 12)
        mae_all = np.nanmean(mae, axis=(1, 2))
        mae_act = np.nanmean(mae, axis=2)
        wmape_all = ratio(np.nansum(mae, axis=(1, 2)) / 100.0, sum_all)
        wmape_act = ratio(np.nansum(mae, axis=2) / 100.0, sum_act)
        out: list[dict[str, Any]] = []
        for d in range(a_star.shape[0]):
            out.append({"method_key": key, "d": d, "activity": GROUP_FIT_ALL,
                        "mae_pt": float(mae_all[d]), "wmape": float(wmape_all[d]), "floor_pt": float(floor_all[d])})
            for c, name in enumerate(names):
                out.append({"method_key": key, "d": d, "activity": name,
                            "mae_pt": float(mae_act[d, c]), "wmape": float(wmape_act[d, c]),
                            "floor_pt": float(floor_act[d, c])})
        return out

    rows: list[dict[str, Any]] = []
    for method in _methods(methods):
        if method.key not in pools:
            continue
        pool = np.asarray(pools[method.key], dtype=np.int64)
        rates = np.asarray(sc.cur.pool_to_slot_rates(pool), dtype=np.float64)
        floor_cell = np.sqrt(2.0 * (var_t + a_star * (1.0 - a_star) / pool.shape[1]) / np.pi)
        rows += rows_of(method.key, rates, floor_cell)
    if atus_rates is not None:
        rows += rows_of(ATUS_KEY, np.asarray(atus_rates, dtype=np.float64), None)
    return pd.DataFrame(rows)


def group_fit_table(fit: pd.DataFrame, activity: str = GROUP_FIT_ALL, methods: list[Any] | None = None) -> pd.DataFrame:
    """group_rate_fit の 1 活動分を、行 28 群 × 列 手法 の MAE（pt）の表にする

    列は METHODS の順に手法、ATUS（あれば）、最後に「床（M = 2,000）」（Pre/Fine のプールの床。SA の床は別）。

    Args:
        fit: group_rate_fit の戻り値
        activity: 活動名か GROUP_FIT_ALL
        methods: 列に並べる手法。None なら ge.METHODS。床は最初の手法（Pre/Fine のプール）のもの

    Returns:
        行 群の名前（d の順）× 列 手法の名前 の DataFrame
    """
    ms = _methods(methods)
    sub = fit.loc[fit["activity"] == activity]
    mae = sub.pivot(index="d", columns="method_key", values="mae_pt")
    labels = {m.key: m.label for m in ms} | {ATUS_KEY: ATUS_LABEL}
    keys = [m.key for m in ms if m.key in mae.columns] + ([ATUS_KEY] if ATUS_KEY in mae.columns else [])
    out = mae[keys].rename(columns=labels)
    floor = sub.loc[sub["method_key"] == ms[0].key].set_index("d")["floor_pt"]
    out[f"床（M = {sc.EVAL_N:,}）"] = floor
    out.index = pd.Index([group_label(int(d)) for d in out.index], name="群")
    return out


def group_fit_summary(fit: pd.DataFrame, pop: FloatArr, methods: list[Any] | None = None) -> pd.DataFrame:
    """手法ごとの、群別の MAE（12 活動の平均、pt）の要約

    Args:
        fit: group_rate_fit の戻り値
        pop: 28 群の日本の推定人口, (28,)
        methods: 行に並べる手法。None なら ge.METHODS

    Returns:
        行 手法 × 列 要約 の DataFrame。列は 28 群の単純平均（= rate_mae × 100）・人口加重平均・最小・最大・
        最も悪い群・床に対する比の中央値・床の 2 倍以内の群の数・Pre → Fine で MAE が下がった群の数（Fine の行だけ）
    """
    sub = fit.loc[fit["activity"] == GROUP_FIT_ALL]
    mae = sub.pivot(index="d", columns="method_key", values="mae_pt")
    floor = sub.pivot(index="d", columns="method_key", values="floor_pt")
    w = np.asarray(pop, dtype=np.float64) / float(np.sum(pop))
    ms = _methods(methods)
    labels = {m.key: m.label for m in ms} | {ATUS_KEY: ATUS_LABEL}
    keys = [m.key for m in ms if m.key in mae.columns] + ([ATUS_KEY] if ATUS_KEY in mae.columns else [])
    rows: list[dict[str, Any]] = []
    for key in keys:
        y = mae[key].to_numpy(dtype=np.float64)
        ratio = y / floor[key].to_numpy(dtype=np.float64)
        row: dict[str, Any] = {"手法": labels[key], "単純平均": float(y.mean()), "人口加重平均": float(w @ y),
                               "最小": float(y.min()), "最大": float(y.max()),
                               "最も悪い群": group_label(int(np.argmax(y))),
                               "床に対する比（中央値）": float(np.median(ratio)),
                               "床の 2 倍以内の群": int((ratio <= 2.0).sum()) if np.isfinite(ratio).all() else np.nan,
                               "Pre より下がった群": np.nan}
        pre_key = key.removesuffix("_fine") + "_pre"
        if key.endswith("_fine") and pre_key in mae.columns:
            row["Pre より下がった群"] = int((y < mae[pre_key].to_numpy(dtype=np.float64)).sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index("手法")


# ------------------------------------------------------------
# 時刻別の誤差（全国の曲線と群別のセル）
# ------------------------------------------------------------
SLOT_START_HOUR = 4       # スロット 0 は 04:00（src/eval/slot_rate_errors.SLOT_START_HOUR と同じ）
SLOT_MINUTES = 15


def slot_label(slot: int) -> str:
    """スロットの開始時刻を HH:MM で返す（スロット 0 = 04:00、24 時以降は 0 時に戻す）"""
    minutes = SLOT_START_HOUR * 60 + slot * SLOT_MINUTES
    return f"{(minutes // 60) % 24:02d}:{minutes % 60:02d}"


@dataclasses.dataclass(frozen=True)
class SlotErrors:
    """時刻別行動者率の誤差（pt = 行動者率 × 100、正 = 生成が多い）を、時刻を畳まずに持つ

    Attributes:
        a_star: 群別の A*（率）, (28, 12, 96)
        national_truth: A* の全国曲線（率）, (12, 96)
        national: 手法の key → 全国曲線の誤差（pt）, (12, 96)。curve_errors の要約の元
        group: 手法の key → 群別のセルの誤差（pt）, (28, 12, 96)
        floor: 手法の key → セルの床（pt）, (28, 12, 96)。group_rate_fit と同じ式の E|誤差|
    """
    a_star: FloatArr
    national_truth: FloatArr
    national: dict[str, FloatArr]
    group: dict[str, FloatArr]
    floor: dict[str, FloatArr]


def slot_errors(pools: dict[str, IntArr], tgt: dict[str, Any], methods: list[Any] | None = None) -> SlotErrors:
    """手法ごとに、全国曲線と群別のセルの時刻別の誤差を計算する

    床は group_rate_fit の Note と同じ（教師の標本誤差の分散 V と、プールの二項の分散 A*(1 − A*)/M を足し、
    √(2(V + A*(1 − A*)/M)/π)）。★SA は A* に合わせて個票を選ぶので、二項の床は当てはまらない。

    Args:
        pools: 手法の key → 評価のプール (28, M, 96)
        tgt: 教師（st.load_stula_targets()）。group_rates_var が要る
        methods: 計算する手法。None なら ge.METHODS

    Returns:
        SlotErrors。手法は methods の順

    Raises:
        ValueError: tgt に group_rates_var が無いとき
    """
    a_star = np.asarray(tgt["group_rates_tbl"], dtype=np.float64)
    if tgt.get("group_rates_var") is None:
        raise ValueError("group_rates_var が無いので床を出せない（層表が未生成）")
    var_t = np.asarray(tgt["group_rates_var"], dtype=np.float64)
    truth = np.asarray(sc.cur.weighted_slot_rates(a_star, tgt), dtype=np.float64)
    national: dict[str, FloatArr] = {}
    group: dict[str, FloatArr] = {}
    floor: dict[str, FloatArr] = {}
    for method in _methods(methods):
        if method.key not in pools:
            continue
        pool = np.asarray(pools[method.key], dtype=np.int64)
        rates = np.asarray(sc.cur.pool_to_slot_rates(pool), dtype=np.float64)          # (28, 12, 96)
        national[method.key] = national_curve_error(pool, tgt)[1]
        group[method.key] = 100.0 * (rates - a_star)
        floor[method.key] = 100.0 * np.sqrt(2.0 * (var_t + a_star * (1.0 - a_star) / pool.shape[1]) / np.pi)
    return SlotErrors(a_star=a_star, national_truth=truth, national=national, group=group, floor=floor)


def slot_wmape(se: SlotErrors, pop: FloatArr) -> dict[str, FloatArr]:
    """手法ごとに、活動 × 時刻の wMAPE を 28 群のセルから求める

    wMAPE[c, t] = Σ_d π_d |生成 − A*|_{d,c,t} ÷ Σ_d π_d A*_{d,c,t}（比。π_d は日本の推定人口の割合）。
    群の誤差を打ち消し合わせない（全国曲線の誤差は、群の過不足が足し合わされて打ち消す）。
    分子と分母をそれぞれ 96 スロットで足して割ると、その活動の 1 日の wMAPE（群を人口で加重）になる。
    Σ_d π_d A* = 0 のスロットは NaN

    Args:
        se: slot_errors の戻り値
        pop: 28 群の日本の推定人口, (28,)

    Returns:
        手法の key → wMAPE (12, 96)
    """
    w = np.asarray(pop, dtype=np.float64).reshape(-1)
    w = w / w.sum()
    den = np.einsum("d,dct->ct", w, se.a_star)                                   # (12, 96)
    out: dict[str, FloatArr] = {}
    for key, err in se.group.items():
        num = np.einsum("d,dct->ct", w, np.abs(err)) / 100.0
        out[key] = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    return out


def top_slot_cells(se: SlotErrors, n: int = 5, methods: list[Any] | None = None) -> pd.DataFrame:
    """手法ごとに、群別のセル（群 × 活動 × スロット）を |誤差| の大きい順に n 個並べる

    隣のスロットも別のセルとして数える（抑制しない。slot_rate_errors の Top-k と同じ決め方）。

    Args:
        se: slot_errors の戻り値
        n: 手法あたりのセルの数
        methods: 手法の名前を引く list。None なら ge.METHODS

    Returns:
        列 手法・順位・群・活動・時刻・A*（pt）・誤差（pt）・床（pt）・誤差 ÷ 床 の DataFrame
    """
    labels = {m.key: m.label for m in _methods(methods)}
    rows: list[dict[str, Any]] = []
    for key, err in se.group.items():
        order = np.argsort(-np.abs(np.nan_to_num(err)), axis=None)[:n]
        for rank, flat in enumerate(order, start=1):
            d, c, t = (int(i) for i in np.unravel_index(flat, err.shape))
            e, f = float(err[d, c, t]), float(se.floor[key][d, c, t])
            rows.append({"手法": labels[key], "順位": rank, "群": group_label(d), "活動": ge.ACT_JA[c],
                         "時刻": slot_label(t), "A*（pt）": 100.0 * float(se.a_star[d, c, t]),
                         "誤差（pt）": e, "床（pt）": f, "誤差 ÷ 床": abs(e) / f if f > 0 else np.nan})
    return pd.DataFrame(rows)


def cells_above_floor(se: SlotErrors, factor: float = 2.5, methods: list[Any] | None = None) -> pd.Series:
    """手法ごとに、|誤差| が床の factor 倍を超えるセルの割合（28 群 × 12 活動 × 96 スロットのうち）

    床は E|誤差| なので、正規分布なら factor = 2.5 がおよそ 2σ に当たる（E|Z| = 0.80σ）。

    Args:
        se: slot_errors の戻り値
        factor: 床の何倍を超えたら数えるか
        methods: 手法の名前を引く list。None なら ge.METHODS

    Returns:
        手法の名前 → 割合（0〜1）
    """
    labels = {m.key: m.label for m in _methods(methods)}
    return pd.Series({labels[k]: float(np.mean(np.abs(e) > factor * se.floor[k])) for k, e in se.group.items()},
                     name=f"床の {factor:g} 倍を超えるセルの割合")


def save_slot_errors(se: SlotErrors, seed: int = sc.SEED, name: str = "slot_errors") -> Path:
    """SlotErrors を npz に書く（キー a_star・national_truth・national__{key}・group__{key}・floor__{key}）

    Args:
        se: slot_errors の戻り値
        seed: 種（ファイル名に使う）
        name: ファイル名の頭（候補モデルの比較は eval_candidates_slot_errors）

    Returns:
        書いたファイルのパス
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}_seed{seed}.npz"
    arrays: dict[str, FloatArr] = {"a_star": se.a_star, "national_truth": se.national_truth}
    for name, d in (("national", se.national), ("group", se.group), ("floor", se.floor)):
        arrays |= {f"{name}__{k}": v for k, v in d.items()}
    np.savez_compressed(path, **arrays)  # pyright: ignore[reportArgumentType]
    return path


# ------------------------------------------------------------
# 群別の誤差の分解（G3）
# ------------------------------------------------------------
def g3_values(pools: dict[str, IntArr], refs: dict[str, Any]) -> dict[str, dict[str, float]]:
    """手法ごとの G3 の要約（group_eval.ipynb の 3 節と同じ計算）

    Args:
        pools: 手法の key → 評価のプール
        refs: group_eval_data.load_refs() の戻り値

    Returns:
        手法の key → {g3_{応答}_{項} → 値}。項は性・年齢・就業の割合、2 次の交互作用の割合の和、残り ÷ 床
    """
    resp = ge.all_responses(pools, refs)
    tbl = ge.anova_by(resp, list(G3_RESPONSES), list(pools))
    out: dict[str, dict[str, float]] = {k: {} for k in pools}
    records: dict[Any, dict[str, Any]] = tbl.to_dict(orient="index")
    for idx, row in records.items():
        method, response = str(idx[0]), str(idx[1])
        vals = out[method]
        for term in ("性", "年齢", "就業", "resid_to_floor"):
            vals[f"g3_{response}_{term}"] = float(row[term])
        vals[f"g3_{response}_交互作用"] = float(sum(float(row[t]) for t in G3_INTERACTIONS))
    return out


# ------------------------------------------------------------
# ルールを満たす日の割合
# ------------------------------------------------------------
def satisfaction_by_group(sched: IntArr, d: IntArr, w: FloatArr | None = None) -> pd.DataFrame:
    """群ごとの、ルールを満たす日の割合

    Args:
        sched: スケジュール, (N, 96)
        d: 群の番号, (N,)
        w: 個票の重み, (N,)。None なら一様

    Returns:
        行 群 d（0〜27）× 列 rule_{key} と rule_H_all の DataFrame。個票の無い群は NaN
    """
    rules = ge.gb.sr.RULES
    ok = ~ge.gb.sr.violation_matrix(sched)                                     # (N, R)
    is_h = np.array([r.kind == "H" for r in rules])
    cols = {f"rule_{r.key}": ok[:, j] for j, r in enumerate(rules)}
    cols["rule_H_all"] = ok[:, is_h].all(axis=1)
    weight = np.ones(len(sched)) if w is None else np.asarray(w, dtype=np.float64)
    out = pd.DataFrame(np.nan, index=pd.RangeIndex(sc.sm.D_GROUPS, name="d"), columns=list(cols))
    for g in range(sc.sm.D_GROUPS):
        m = d == g
        if not m.any():
            continue
        wg = weight[m] / weight[m].sum()
        for name, flag in cols.items():
            out.loc[g, name] = float((wg * flag[m]).sum())
    return out


def pair_values(sched: IntArr, groups: IntArr) -> dict[str, float]:
    """個票間のハミング距離の指標（source = pairs）を、全組み合わせから厳密に計算する

    Note:
        採点 CSV の同じ名前の値は 2 万組の抜き出し（im.pairwise_distance_dist）。抜き出しの雑音は平均・標準偏差で
        ±0.001 程度だが、四分位範囲は 1/96 刻みなので 1 段ずれることがある。ここでは抜き出しをやめる。
        距離は加重なし（群 × 2,000 人を等しく扱う。ATUS も調査ウェイトを使わない）

    Args:
        sched: 個票 (N, 96)
        groups: 群の番号 (N,)

    Returns:
        PAIR_METRICS の key → 値
    """
    im = sc.gs2.sel.im
    pair = im.pairwise_distance_exact(sched)
    by_group = im.group_hamming_mean_exact(sched, groups, sc.sm.D_GROUPS)
    return {"pairwise_hamming_mean": pair["mean"], "pairwise_hamming_std": pair["std"],
            "pairwise_hamming_iqr": pair["iqr"], "group_hamming_mean": float(np.nanmean(by_group))}


def pool_pair_values(pool: IntArr) -> dict[str, float]:
    """pair_values を評価のプール (28, M, 96) に当てる"""
    arr = np.asarray(pool, dtype=np.int64)
    return pair_values(arr.reshape(-1, arr.shape[2]), np.repeat(np.arange(arr.shape[0]), arr.shape[1]))


def pair_sampling_check(table: pd.DataFrame, seed: int = sc.SEED, methods: list[Any] | None = None) -> pd.DataFrame:
    """全組み合わせの値（一覧）と、採点 CSV の 2 万組の抜き出しの値を並べる

    Args:
        table: Overview.table
        seed: 種
        methods: 並べる手法。None なら ge.METHODS

    Returns:
        行 手法、列 (指標の label, 全組み合わせ / 抜き出し) の DataFrame
    """
    specs = [s for s in METRICS if s.key in PAIR_METRICS]
    rows: dict[str, dict[tuple[str, str], float]] = {}
    for method in _methods(methods):
        csv = score_csv_path(method, seed)
        sub = table.loc[table["method_key"] == method.key]
        if sub.empty or not csv.exists():
            continue
        scores = load_scores(csv)
        exact = dict(zip(sub["metric"], sub["value"], strict=True))
        rows[method.label] = {}
        for s in specs:
            rows[method.label][(s.label, "全組み合わせ")] = float(exact[s.key])
            rows[method.label][(s.label, "抜き出し")] = lookup(scores, "diversity", s.key, "all")
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.columns = pd.MultiIndex.from_tuples(list(out.columns))
    return out


@dataclasses.dataclass(frozen=True)
class PairDistributions:
    """個票間のハミング距離の分布（全組み合わせ）。図（eval_overview_plots.hamming_*）の材料

    Attributes:
        hist: 手法の key（ATUS は ATUS_KEY）→ ヒストグラム (T + 1,)。hist[k] はスロット k 個で活動が違う組の数
        by_group: 手法の key → 群ごとの、群の中の全組の距離の平均 (28,)。距離は活動が違うスロットの割合
        n_per_group: 手法の key → 群ごとの個票の数 (28,)
    """
    hist: dict[str, IntArr]
    by_group: dict[str, FloatArr]
    n_per_group: dict[str, IntArr]

    def mean(self, key: str) -> float:
        """全組の距離の平均（pairwise_hamming_mean と同じ値）"""
        h = self.hist[key]
        dist = np.arange(len(h), dtype=np.float64) / (len(h) - 1)
        return float((dist * h).sum() / h.sum())


def pair_distributions(pools: dict[str, IntArr], with_atus: bool = True,
                       methods: list[Any] | None = None) -> PairDistributions:
    """全手法（と ATUS 平日）の、個票間のハミング距離の分布を全組み合わせから求める

    Note:
        加重なし（pair_values と同じ）。56,000 人の手法 1 つで約 14 秒（M5 Pro の CPU）

    Args:
        pools: ge.load_pools の 1 つ目。key → プール (28, M, 96)
        with_atus: False なら ATUS 平日を計算しない
        methods: 計算する手法。None なら ge.METHODS

    Returns:
        PairDistributions
    """
    im = sc.gs2.sel.im
    hist: dict[str, IntArr] = {}
    by_group: dict[str, FloatArr] = {}
    n_per_group: dict[str, IntArr] = {}

    def add(key: str, sched: IntArr, groups: IntArr) -> None:
        hist[key] = im.hamming_histogram_all_pairs(sched)
        by_group[key] = np.asarray(im.group_hamming_mean_exact(sched, groups, sc.sm.D_GROUPS), dtype=np.float64)
        n_per_group[key] = np.bincount(groups, minlength=sc.sm.D_GROUPS).astype(np.int64)

    for method in _methods(methods):
        if method.key not in pools:
            continue
        pool = np.asarray(pools[method.key], dtype=np.int64)
        add(method.key, pool.reshape(-1, pool.shape[2]), np.repeat(np.arange(pool.shape[0]), pool.shape[1]))
    if with_atus:
        cond_idx, sched_real, _, _ = sc.sm.load_data()
        add(ATUS_KEY, np.asarray(sched_real, dtype=np.int64),
            np.asarray(sc.sm.cond_to_d(cond_idx), dtype=np.int64))
    return PairDistributions(hist, by_group, n_per_group)


def rule_rates(pool: IntArr, pop: FloatArr) -> dict[str, float]:
    """ルールを満たす日の割合（群ごとの割合を日本の推定人口で加重）

    Args:
        pool: 評価のプール, (28, M, 96)
        pop: 28 群の日本の推定人口, (28,)

    Returns:
        rule_{key} → 割合
    """
    arr = np.asarray(pool, dtype=np.int64)
    sched = arr.reshape(-1, arr.shape[2])
    d = np.repeat(np.arange(arr.shape[0]), arr.shape[1])
    by_group = satisfaction_by_group(sched, d)
    return {c: ge.gb.population_weighted_mean(by_group[c].to_numpy(dtype=np.float64), pop) for c in by_group}


# ------------------------------------------------------------
# ATUS の目盛り
# ------------------------------------------------------------
def atus_reference(pop: FloatArr) -> dict[str, float]:
    """ATUS 平日の実データの値（目盛り）

    Note:
        ★正解ではない（2026-11-30 のユーザー決定）。12 分類にしたときの指標の水準を見るためだけに使う。
        加重は生成側と同じにする: 1 日のつながりの指標は ATUS の調査ウェイト（＝ ATUS の群構成）、
        ルールは群ごとの割合（調査ウェイト）を日本の推定人口で加重。
        ATUS との距離・比の指標（bigram_jsd・switch_emd・var_ratio_median・separation_ratio）と、教師・公表表・
        暗記の指標は NaN にする

    Args:
        pop: 28 群の日本の推定人口, (28,)

    Returns:
        指標の key → 値
    """
    sel = sc.gs2.sel
    cond_idx, sched_real, w_real, _ = sc.sm.load_data()
    sched_real = np.asarray(sched_real, dtype=np.int64)
    d_real = np.asarray(sc.sm.cond_to_d(cond_idx), dtype=np.int64)
    w_real = np.asarray(w_real, dtype=np.float64)

    frag = sel.im.fragmentation_summary(sched_real, w_real)
    feas = sel.fe.feasibility_summary(sched_real, w_real)
    plaus = sel.sp.plausibility_summary(sched_real, w_real)
    by_group = satisfaction_by_group(sched_real, d_real, w_real)

    out: dict[str, float] = {s.key: float("nan") for s in METRICS}
    out.update({
        "switch_mean": float(frag["switch_mean"]),
        "single_slot_ratio": float(frag["single_slot_ratio"]),
        "wrap_closure_rate": float(frag["wrap_closure_rate"]),
        "night_intrusion_rate": float(feas["night_intrusion"]),
        "travel_odd_rate": float(feas["travel_odd"]),
        "travel_single_rate": float(feas["travel_single_rate"]),
        "other_x_share": float((sched_real == int(sc.st.Common.OTHER_X)).mean()),   # 生成側と同じく加重なし
    })
    out.update(pair_values(sched_real, d_real))
    for key, value in plaus.items():
        if key in out:
            out[key] = float(value)
    for col in by_group:
        out[col] = ge.gb.population_weighted_mean(by_group[col].to_numpy(dtype=np.float64), pop)
    return out


# ------------------------------------------------------------
# 一覧表
# ------------------------------------------------------------
@dataclasses.dataclass
class Overview:
    """一覧表と、その出どころの確かめ

    Attributes:
        table: 縦持ちの一覧表。列 method_key・method・category・metric・label・value
        checks: 手法ごとの出どころ。列 method・score_csv・pool・n_per_group・csv_vs_pool_max_diff
        missing: プールか採点 CSV が無くて飛ばした手法の key
        methods: 並べた手法（列の順もこれで決める）
    """
    table: pd.DataFrame
    checks: pd.DataFrame
    missing: list[str]
    methods: list[Any] = dataclasses.field(default_factory=lambda: list(ge.METHODS))


def build_overview(seed: int = sc.SEED, with_atus: bool = True, methods: list[Any] | None = None) -> Overview:
    """手法（既定は 11 手法）と ATUS の目盛りの一覧表を作る

    Args:
        seed: 種
        with_atus: False なら ATUS の目盛りを計算しない（テスト用に速くする）
        methods: 並べる手法（group_eval_data.Method の list）。None なら ge.METHODS。
            候補モデルの比較は ge.CANDIDATE_METHODS

    Returns:
        Overview
    """
    methods = list(ge.METHODS) if methods is None else list(methods)
    pools, missing = ge.load_pools(seed, methods)        # Pre/Fine は ckpt の SHA-256 を照合して読む
    refs = ge.load_refs()
    tgt = sc.st.load_stula_targets()
    pop = np.asarray(refs["pop"], dtype=np.float64)

    g3 = g3_values(pools, refs)
    g3_keys = [s.key for s in METRICS if s.source == "g3"]
    values: dict[str, dict[str, float]] = {}
    checks: list[dict[str, Any]] = []
    for method in methods:
        if method.key not in pools:
            continue
        csv = score_csv_path(method, seed)
        if not csv.exists():
            missing.append(method.key)
            continue
        scores = load_scores(csv)
        pool = pools[method.key]
        g3_m = {k: g3[method.key].get(k, float("nan")) for k in g3_keys}   # 分解できない応答は NaN
        csv_vals = csv_values(scores)
        values[method.key] = {**csv_vals, **derived_values(csv_vals), **rule_rates(pool, pop),
                              **curve_errors(pool, tgt), **pool_pair_values(pool), **g3_m}
        checks.append({"method": method.label, "score_csv": csv.name,
                       "pool": ge.method_pool_path(method, seed).name, "n_per_group": int(pool.shape[1]),
                       "csv_vs_pool_max_diff": verify_scores(pool, scores, tgt)})
    if with_atus:
        values[ATUS_KEY] = atus_reference(pop)

    labels = {m.key: m.label for m in methods} | {ATUS_KEY: ATUS_LABEL}
    rows = [{"method_key": mk, "method": labels[mk], "category": s.category, "metric": s.key, "label": s.label,
             "value": vals[s.key]} for mk, vals in values.items() for s in METRICS]
    return Overview(pd.DataFrame(rows), pd.DataFrame(checks), missing, methods)


def method_order(table: pd.DataFrame, methods: list[Any] | None = None) -> list[str]:
    """表の列の順（methods の順、最後に ATUS）。methods が None なら ge.METHODS"""
    methods = list(ge.METHODS) if methods is None else methods
    present = set(table["method_key"])
    keys = [m.key for m in methods if m.key in present] + ([ATUS_KEY] if ATUS_KEY in present else [])
    labels = {m.key: m.label for m in methods} | {ATUS_KEY: ATUS_LABEL}
    return [labels[k] for k in keys]


def wide(table: pd.DataFrame, category: str, drop_empty_atus: bool = True,
         methods: list[Any] | None = None) -> pd.DataFrame:
    """1 つの分類の指標を、行 指標 × 列 手法 の表にする

    Args:
        table: Overview.table
        category: CATEGORIES のどれか
        drop_empty_atus: True なら、ATUS の値がすべて NaN のときに ATUS の列を落とす
        methods: 列の順を決める手法の list。None なら ge.METHODS（候補モデルでは Overview.methods を渡す）

    Returns:
        行 指標の label（METRICS の順）× 列 手法の label の DataFrame
    """
    sub = table.loc[table["category"] == category]
    piv = sub.pivot(index="label", columns="method", values="value")
    order = [s.label for s in METRICS if s.category == category]
    piv = piv.reindex(index=order, columns=method_order(table, methods))
    if drop_empty_atus and ATUS_LABEL in piv.columns and bool(piv[ATUS_LABEL].isna().all()):
        piv = piv.drop(columns=ATUS_LABEL)
    piv.columns.name = None
    return piv


def change_direction(pre: float, fine: float, direction: str) -> str:
    """Fine − Pre が良い向きか（雑音の床は考えない。向きだけ）

    Args:
        pre: Pre-trained の値
        fine: Fine-tuned の値
        direction: DIRECTIONS のどれか

    Returns:
        "良い向き" / "悪い向き" / "同じ" / "—"（向きなし、または NaN）

    Raises:
        ValueError: direction が DIRECTIONS に無いとき
    """
    if direction not in DIRECTIONS:
        raise ValueError(f"direction は {DIRECTIONS} のどれか: {direction}")
    if direction == "none" or np.isnan(pre) or np.isnan(fine):
        return "—"
    if direction == "lower":
        gain = pre - fine
    elif direction == "abs_lower":
        gain = abs(pre) - abs(fine)
    else:
        gain = fine - pre
    if gain == 0:
        return "同じ"
    return "良い向き" if gain > 0 else "悪い向き"


def pre_fine_change(table: pd.DataFrame, categories: tuple[str, ...] = CATEGORIES,
                    model_labels: dict[str, str] | None = None) -> pd.DataFrame:
    """モデルごとの Pre-trained → Fine-tuned の変化

    Args:
        table: Overview.table
        categories: 対象の分類
        model_labels: Arm のキー → モデルの名前。None なら mp.ARMS と ge.MODEL_LABELS。
            Pre と Fine の両方がそろうモデルだけが行になる（候補モデルでは ge.CANDIDATE_LABELS）

    Returns:
        列 分類・指標・モデル・Pre-trained・Fine-tuned・Fine − Pre・向き の DataFrame
    """
    val: dict[tuple[str, str], float] = {
        (str(mk), str(mt)): float(v)
        for mk, mt, v in zip(table["method_key"], table["metric"], table["value"], strict=True)}
    labels = {m: ge.MODEL_LABELS[m] for m in mp.ARMS} if model_labels is None else model_labels
    rows = []
    for spec in METRICS:
        if spec.category not in categories:
            continue
        for model, model_label in labels.items():
            pre_key, fine_key = (f"{model}_pre", spec.key), (f"{model}_fine", spec.key)
            if pre_key not in val or fine_key not in val:
                continue
            pre, fine = val[pre_key], val[fine_key]
            rows.append({"分類": spec.category, "指標": spec.label, "モデル": model_label,
                         "Pre-trained": pre, "Fine-tuned": fine, "Fine − Pre": fine - pre,
                         "向き": change_direction(pre, fine, spec.direction)})
    return pd.DataFrame(rows)


def save(overview: Overview, seed: int = sc.SEED, name: str = "eval_overview") -> tuple[Path, Path]:
    """一覧表と指標の一覧を CSV に書く

    Args:
        overview: build_overview の戻り値
        seed: 種
        name: 一覧表のファイル名の頭（候補モデルの比較は eval_candidates）

    Returns:
        (一覧表のパス, 指標の一覧のパス)
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table_path = OUT_DIR / f"{name}_seed{seed}.csv"
    catalog_path = OUT_DIR / "metric_catalog.csv"
    overview.table.to_csv(table_path, index=False)
    metric_catalog().to_csv(catalog_path, index=False)
    return table_path, catalog_path


def main() -> None:
    """CLI：一覧表を作って書く"""
    ov = build_overview()
    table_path, catalog_path = save(ov)
    print(ov.checks.to_string(index=False))
    print(f"無くて飛ばした手法: {ov.missing}")
    print(f"書いた: {table_path}\n書いた: {catalog_path}")


if __name__ == "__main__":
    main()
