"""
schedule_rules.py
=================
「1 日の活動のルールを満たす日の割合」で活動スケジュールを評価するための、ルールの置き場
（2026-11-30 のユーザー案。計画は群別の評価 G4）

ルールは 1 本 = 関数 1 つで、個票の配列 (N, 96) から「違反したか」の真偽 (N,) を返す。
種類は 3 つ（2026-11-30 合意）:

| 種類 | 意味 | 正解の割合 |
| --- | --- | --- |
| H | あり得ない日を除くルール | ほぼ 100% が満たす（常識・調査の品質基準） |
| S | 公表値があるルール | 公表表から分かる |
| D | 正解が無いルール | 不明（手法の間で比べるだけ） |

★いまの一覧は **仮**（provisional = True）。ユーザーが文献の候補にルールを足し、妥当性評価（V1〜V7）を
  通したものだけを本番の一覧にする。ここにあるのは、既存のガードレールに当たる H のルールで、
  群別の違反の仕組みが動くことを確かめるためのもの。閾値は 12 分類の ATUS 実データで目盛りを直す前の値。

★座標：スケジュールは 04:00 起点の 96 スロットで、日付の境目（03:45 → 04:00）をまたいで円周とみなす
  （schedule_plausibility.py と同じ）。夜の睡眠は配列の端をまたぐので、エピソードは円周で数える。

データフロー:

```mermaid
flowchart LR
    POOL["sched (N, 96)<br/>04:00 起点・12 分類"] --> R["rule.violates(sched)<br/>(N,) bool"]
    RULES["RULES: list[ScheduleRule]"] --> R
    R --> VR["violation_rates(sched, rules)<br/>ルールごとの違反の割合"]
```

使い方:
    sr = <importlib で src/eval/schedule_rules.py をロード>
    for rule in sr.RULES:
        rate = rule.violates(sched).mean()
"""
from __future__ import annotations

import dataclasses
import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path) -> Any:
    """sys.modules に一意名で載せる（src/eval の他モジュールと同じ作法）"""
    cached = sys.modules.get(name)
    if cached is not None and getattr(cached, "__file__", None) == str(path):
        return cached
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ★円周の run 分解は schedule_plausibility のものだけを使う（同じ問題への答えを 2 つにしない）
spl: Any = _load("schedule_rules_schedule_plausibility", REPO_ROOT / "src" / "eval" / "schedule_plausibility.py")

NUM_SLOTS: int = spl.NUM_SLOTS          # 96
SLOT_MIN: int = spl.SLOT_MIN            # 15
SLEEP_PERSONAL = 0                       # 共通 12 分類の番号（crosswalk_atus_stula.Common）
WORK = 2
TRAVEL = 7

IntArr = npt.NDArray[np.int64]
BoolArr = npt.NDArray[np.bool_]
FloatArr = npt.NDArray[np.float64]

KINDS: tuple[str, ...] = ("H", "S", "D")


@dataclasses.dataclass(frozen=True)
class ScheduleRule:
    """1 日の活動のルール 1 本

    Attributes:
        key: 短い名前（H1 など。計画の候補の番号と同じ）
        kind: "H" / "S" / "D"
        text: ルールの文（満たすべき内容）
        source: 出どころ（文献・既存の指標）
        sa_overlap: SA の目的関数（R1〜R4）と重なるか。重なるルールは別枠で報告する
        provisional: 仮のルールか（妥当性評価 V1〜V7 を通していない）
        violates: 個票 (N, 96) → 違反したか (N,) bool
    """
    key: str
    kind: str
    text: str
    source: str
    sa_overlap: bool
    provisional: bool
    violates: Callable[[IntArr], BoolArr]


# ============================================================
# 1. 個票ごとの量（ルールの部品）
# ============================================================
def circular_switches(sched: IntArr) -> IntArr:
    """個票ごとの、円周上で活動が切り替わる回数 (N,)

    Note:
        03:45 → 04:00 の切り替えも 1 回と数える。円周上のエピソード数は、切り替えが 0 回なら 1、
        それ以外は切り替えの回数と同じ

    Args:
        sched: スケジュール, dtype=int64, (N, 96)

    Returns:
        切り替えの回数, dtype=int64, (N,)
    """
    s = np.asarray(sched)
    return (s != np.roll(s, 1, axis=1)).sum(axis=1).astype(np.int64)


def circular_episode_total(sched: IntArr) -> IntArr:
    """個票ごとの、円周上のエピソードの総数 (N,)（切り替えが無い日は 1）"""
    sw = circular_switches(sched)
    return np.where(sw == 0, 1, sw).astype(np.int64)


def single_slot_episodes(sched: IntArr) -> IntArr:
    """個票ごとの、15 分（1 スロット）で終わるエピソードの数 (N,)

    Note:
        前後のスロットの両方と活動が違うスロットを数える（円周）。切り替えが 0 回の日は 0

    Args:
        sched: スケジュール, dtype=int64, (N, 96)

    Returns:
        1 スロットのエピソードの数, dtype=int64, (N,)
    """
    s = np.asarray(sched)
    alone = (s != np.roll(s, 1, axis=1)) & (s != np.roll(s, -1, axis=1))
    return alone.sum(axis=1).astype(np.int64)


def clock_slots(start_hour: float, end_hour: float) -> IntArr:
    """時計の区間 [start_hour, end_hour) に入るスロットの番号（04:00 起点）

    Args:
        start_hour: 区間の始め（時、0〜24）
        end_hour: 区間の終わり（時、0〜24）。start_hour より小さければ 0 時をまたぐ

    Returns:
        スロット番号, dtype=int64
    """
    clock = np.asarray(spl.slot_to_clock_min(np.arange(NUM_SLOTS)), dtype=np.float64) / 60.0
    if start_hour <= end_hour:
        sel = (clock >= start_hour) & (clock < end_hour)
    else:
        sel = (clock >= start_hour) | (clock < end_hour)
    return np.nonzero(sel)[0].astype(np.int64)


# ============================================================
# 2. 仮のルール（既存のガードレールに当たるもの）
# ============================================================
MIN_MAIN_SLEEP_SLOTS = 12            # H2: 3 時間
DEEP_NIGHT = (2.0, 4.0)              # H3: 2:00〜4:00
DEEP_NIGHT_ALLOWED = (SLEEP_PERSONAL, WORK, TRAVEL)
MAX_SINGLE_SLOT_EPISODES = 10        # H5: 仮の閾値（12 分類の ATUS で目盛りを直す前）
MIN_EPISODES = 5                     # H9: ATUS User's Guide §6.4（細かい分類での基準。12 分類では緩すぎる可能性）


def violates_wrap(sched: IntArr) -> BoolArr:
    """H1 違反：日付の境目（03:45 と 04:00）で活動が変わる"""
    s = np.asarray(sched)
    return np.asarray(s[:, 0] != s[:, -1])


def violates_main_sleep(sched: IntArr) -> BoolArr:
    """H2 違反：最長の睡眠・身の回りの用事のまとまりが 3 時間未満"""
    _, length = spl.longest_circular_block(sched, SLEEP_PERSONAL)
    return np.asarray(length < MIN_MAIN_SLEEP_SLOTS)


def violates_deep_night(sched: IntArr) -> BoolArr:
    """H3 違反：2:00〜4:00 に睡眠・身の回りの用事・仕事・移動以外の活動がある"""
    s = np.asarray(sched)[:, clock_slots(*DEEP_NIGHT)]
    return np.asarray(~np.isin(s, DEEP_NIGHT_ALLOWED).all(axis=1))


def violates_travel_parity(sched: IntArr) -> BoolArr:
    """D7 を満たさない：移動のエピソード数が奇数（行きと帰りがそろわない）

    Note:
        2026-11-30 のユーザー決定で H4 から D7 に移した。ATUS 平日の実データ（12 分類、調査ウェイトで加重）でも
        26.9% が満たさないので、「ほぼ全員が満たす」H としては成り立たない（移動が別の活動の中に
        含まれる日・往復が日付をまたぐ日がある）。正解の割合が無いので、手法の間で比べるだけにする
    """
    return np.asarray(spl.circular_episode_counts(sched, TRAVEL) % 2 == 1)


def violates_fragmentation(sched: IntArr) -> BoolArr:
    """H5 違反：15 分で終わるエピソードが MAX_SINGLE_SLOT_EPISODES 回を超える"""
    return np.asarray(single_slot_episodes(sched) > MAX_SINGLE_SLOT_EPISODES)


def violates_min_episodes(sched: IntArr) -> BoolArr:
    """H9 違反：エピソードが MIN_EPISODES 個未満"""
    return np.asarray(circular_episode_total(sched) < MIN_EPISODES)


RULES: list[ScheduleRule] = [
    ScheduleRule("H1", "H", "日付の境目（03:45 と 04:00）で同じ活動", "Shone & Hillel 2025 の home-based の言い換え・"
                 "既存の wrap_closure_rate", False, True, violates_wrap),
    ScheduleRule("H2", "H", "最長の睡眠・身の回りの用事のまとまりが 3 時間以上", "DDPM 幅 16 の診断",
                 False, True, violates_main_sleep),
    ScheduleRule("H3", "H", "2:00〜4:00 は睡眠・身の回りの用事・仕事・移動のどれか", "既存の night_intrusion に近い",
                 False, True, violates_deep_night),
    ScheduleRule("H5", "H", f"15 分で終わるエピソードが {MAX_SINGLE_SLOT_EPISODES} 回以下",
                 "既存の single_slot_ratio", False, True, violates_fragmentation),
    ScheduleRule("H9", "H", f"エピソードが {MIN_EPISODES} 個以上", "ATUS User's Guide §6.4", False, True,
                 violates_min_episodes),
    # D：正解の割合が無いルール（手法の間で比べるだけ）。violates は「満たさない」を返す
    ScheduleRule("D7", "D", "移動のエピソード数が偶数", "既存の travel_odd_rate（2026-11-30 に H4 から移した）",
                 False, True, violates_travel_parity),
]


def rule_by_key(key: str) -> ScheduleRule:
    """key からルールを引く

    Raises:
        KeyError: 無い key のとき
    """
    for rule in RULES:
        if rule.key == key:
            return rule
    raise KeyError(f"ルール {key} は無い。あるのは {[r.key for r in RULES]}")


def violation_matrix(sched: IntArr, rules: list[ScheduleRule] | None = None) -> BoolArr:
    """個票 × ルールの違反の真偽, (N, 96) → (N, R)

    Args:
        sched: スケジュール, dtype=int64, (N, 96)
        rules: 使うルール。None なら RULES 全部

    Returns:
        違反したか, dtype=bool, (N, len(rules))
    """
    rs = RULES if rules is None else rules
    s = np.asarray(sched, dtype=np.int64)
    return np.stack([np.asarray(r.violates(s), dtype=bool) for r in rs], axis=1)
