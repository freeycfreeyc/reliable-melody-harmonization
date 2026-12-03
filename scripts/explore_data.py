"""Hooktheory 데이터셋 기초 통계 (CLAUDE.md 5절 수치 재현용)."""
import collections
import gzip
import json
import statistics as st
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "data/raw/Hooktheory.json.gz"
MAJOR = (2, 2, 1, 2, 2, 2)
MINOR = (2, 1, 2, 2, 1, 2)
EXCLUDE_TAGS = {"KEY_CHANGES", "METER_CHANGES", "TEMPO_CHANGES", "SWING_CHANGES"}


def is_usable(entry):
    tags = set(entry["tags"])
    meter = entry["annotations"]["meters"][0]
    return ({"MELODY", "HARMONY"} <= tags and not tags & EXCLUDE_TAGS
            and (meter["beats_per_bar"], meter["beat_unit"]) == (4, 4))


def is_tension_chord(intervals):
    # 4음 이상(7th 이상 확장음) 또는 dim/aug 3화음
    return len(intervals) >= 3 or tuple(intervals) in {(3, 3), (4, 4)}


def main():
    data = json.load(gzip.open(PATH))
    print("전체 구간:", len(data))
    usable = [e for e in data.values() if is_usable(e)]
    print("필터 후:", len(usable))
    print("분할:", collections.Counter(e["split"] for e in usable))

    modes = collections.Counter()
    for e in usable:
        sdi = tuple(e["annotations"]["keys"][0]["scale_degree_intervals"])
        modes["major" if sdi == MAJOR else "minor" if sdi == MINOR else "other"] += 1
    print("모드:", modes)

    bars = [e["annotations"]["num_beats"] / 4 for e in usable]
    print(f"마디 수: 중앙값 {st.median(bars):.0f}, 평균 {st.mean(bars):.1f}, "
          f"p90 {sorted(bars)[int(.9 * len(bars))]:.0f}")
    print("8마디 윈도우:", sum(max(1, int(b // 8)) for b in bars))

    notes, chords = [], []
    for e, b in zip(usable, bars):
        if b >= 8:
            notes.append(len(e["annotations"]["melody"]) / b * 8)
            chords.append(len(e["annotations"]["harmony"]) / b * 8)
    print(f"8마디당 멜로디 음: 중앙값 {st.median(notes):.0f}, p95 {sorted(notes)[int(.95 * len(notes))]:.0f}")
    print(f"8마디당 코드: 중앙값 {st.median(chords):.0f}, p95 {sorted(chords)[int(.95 * len(chords))]:.0f}")

    qualities = collections.Counter()
    ratios = []
    for e in usable:
        harmony = e["annotations"]["harmony"]
        for c in harmony:
            qualities[tuple(c["root_position_intervals"])] += 1
        if harmony:
            ratios.append(sum(is_tension_chord(c["root_position_intervals"]) for c in harmony) / len(harmony))
    total = sum(qualities.values())
    print("코드 간격 유형:", len(qualities))
    for iv, n in qualities.most_common(10):
        print(f"  {iv}: {n / total:.1%}")
    ratios.sort()
    n = len(ratios)
    print(f"텐션 비율: p25 {ratios[n // 4]:.2f}, 중앙값 {ratios[n // 2]:.2f}, p75 {ratios[3 * n // 4]:.2f}, "
          f">=0.30 비중 {sum(r >= .3 for r in ratios) / n:.1%}")


if __name__ == "__main__":
    main()
