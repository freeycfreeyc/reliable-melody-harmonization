"""CLAUDE.md 11절 미결정 사항을 정하기 위한 데이터 분석.

- 코드 품질 클래스 후보와 커버리지
- 선법 분포
- 구간 길이와 윈도우 분할
- Tension 비율 분포 (텐션 코드 정의별)
"""
import collections
import gzip
import json
import sys
from itertools import accumulate
from pathlib import Path

from explore_data import EXCLUDE_TAGS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harmony import music  # noqa: E402
from harmony.music import pc_set  # noqa: E402

PATH = Path(__file__).resolve().parent.parent / "data/raw/Hooktheory.json.gz"
MODE_NAMES = {
    (2, 2, 1, 2, 2, 2): "major", (2, 1, 2, 2, 1, 2): "minor",
    (2, 2, 1, 2, 2, 1): "mixolydian", (2, 1, 2, 2, 2, 1): "dorian",
    (2, 2, 2, 1, 2, 2): "lydian", (1, 2, 2, 2, 1, 2): "phrygian",
    (1, 2, 2, 1, 2, 2): "locrian", (2, 1, 2, 2, 1, 3): "harmonic_minor",
}
# 품질 정의는 harmony/music.py와 공유 (구성음 집합 → 이름)
QUALITIES = {pcs: name for name, pcs in music.QUALITIES.items()}


def scale_pcs(sdi):
    return {s % 12 for s in accumulate([0] + list(sdi))}


def usable(e):
    tags = set(e["tags"])
    m = e["annotations"]["meters"][0]
    return ({"MELODY", "HARMONY"} <= tags and not tags & EXCLUDE_TAGS
            and (m["beats_per_bar"], m["beat_unit"]) == (4, 4))


def main():
    data = [e for e in json.load(gzip.open(PATH)).values() if usable(e)]
    print(f"사용 구간: {len(data)}\n")

    # 1. 선법
    modes = collections.Counter(
        MODE_NAMES.get(tuple(e["annotations"]["keys"][0]["scale_degree_intervals"]), "other") for e in data)
    print("[선법]", dict(modes.most_common()), "\n")

    # 2. 코드 품질 커버리지
    sets = collections.Counter()
    for e in data:
        for c in e["annotations"]["harmony"]:
            sets[pc_set(c["root_position_intervals"])] += 1
    total = sum(sets.values())
    covered = sum(n for s, n in sets.items() if s in QUALITIES)
    print(f"[코드 품질] 구성음 집합 {len(sets)}종, 후보 {len(QUALITIES)}개 클래스가 덮는 비율: {covered / total:.2%}")
    for s, n in sets.most_common(25):
        print(f"  {QUALITIES.get(s, '(미분류)'):>9} {s}: {n / total:.2%}")
    print("  미분류 상위:", [(s, f"{n / total:.2%}") for s, n in sets.most_common() if s not in QUALITIES][:8])
    inv = collections.Counter(c["inversion"] for e in data for c in e["annotations"]["harmony"])
    print("  전위:", {k: f"{v / total:.1%}" for k, v in sorted(inv.items())}, "\n")

    # 3. 구간 길이
    bars = collections.Counter()
    pickup = 0
    for e in data:
        a = e["annotations"]
        b = a["num_beats"] / 4
        bars["<4" if b < 4 else "4-7" if b < 8 else "8" if b == 8 else "9-16" if b <= 16 else ">16"] += 1
        if a["num_beats"] % 4:
            pickup += 1
    print("[구간 길이(마디)]", dict(bars), f"| 박 수가 4의 배수가 아닌 구간: {pickup}")
    neg = sum(1 for e in data if any(m["onset"] < 0 for m in e["annotations"]["melody"]))
    print(f"  음수 onset(못갖춘마디) 구간: {neg}\n")

    # 4. Tension 비율 (정의 A: 4음 이상 또는 dim/aug, 정의 B: A + 비다이어토닉 구성음 포함)
    def ratios(e, borrowed):
        a = e["annotations"]
        key = a["keys"][0]
        scale = scale_pcs(key["scale_degree_intervals"])
        if MODE_NAMES.get(tuple(key["scale_degree_intervals"])) == "minor":
            scale |= {11}  # 단조의 이끎음(화성단조 V)은 다이어토닉으로 취급
        tense = 0
        for c in a["harmony"]:
            s = pc_set(c["root_position_intervals"])
            rel = {(p + c["root_pitch_class"] - key["tonic_pitch_class"]) % 12 for p in s}
            t = len(s) >= 4 or QUALITIES.get(s) in ("dim", "aug")
            if borrowed and not rel <= scale:
                t = True
            tense += t
        return tense / len(a["harmony"])

    for name, borrowed in [("A: 확장음·dim·aug", False), ("B: A + 비다이어토닉", True)]:
        rs = sorted(ratios(e, borrowed) for e in data)
        n = len(rs)
        q = {p: rs[int(p / 100 * (n - 1))] for p in (25, 40, 50, 60, 67, 75)}
        zero = sum(r == 0 for r in rs) / n
        print(f"[Tension 비율 {name}] 0인 구간 {zero:.1%} | 분위수 " +
              ", ".join(f"p{p}={v:.2f}" for p, v in q.items()))
        for th in (0.2, 0.25, 0.3, 0.35):
            print(f"    임계값 {th:.2f} 이상 → High {sum(r >= th for r in rs) / n:.1%}")


if __name__ == "__main__":
    main()
