"""규칙 기반 베이스라인 (CLAUDE.md 6.4절 비교 모델 1번).

마디마다 멜로디 음을 가장 오래 품는 다이어토닉 3화음을 고른다. Tension 조건은 사용하지 않는다.
"""
from harmony.music import chord_tones

# (근음, 품질), 동점일 때 선호 순서대로 나열
DIATONIC_TRIADS = {
    "major": [(0, "maj"), (7, "maj"), (5, "maj"), (9, "min"), (2, "min"), (4, "min"), (11, "dim")],
    "minor": [(0, "min"), (7, "maj"), (5, "min"), (8, "maj"), (3, "maj"), (10, "maj"), (2, "dim")],
}


def rule_based(window):
    triads = DIATONIC_TRIADS[window["mode"]]
    chords = []
    prev = triads[0]
    for bar in range(window["n_bars"]):
        lo, hi = bar * 4, (bar + 1) * 4
        weight = {}
        for onset, dur, pitch in window["melody"]:
            overlap = min(onset + dur, hi) - max(onset, lo)
            if overlap > 0:
                weight[pitch % 12] = weight.get(pitch % 12, 0) + overlap
        if weight:
            # max는 동점이면 앞(더 선호되는) 화음을 고른다
            prev = max(triads, key=lambda t: sum(w for pc, w in weight.items() if pc in chord_tones(*t)))
        if chords and (chords[-1][2], chords[-1][3]) == prev:
            chords[-1][1] += 4  # 같은 화음이 이어지면 하나로 합친다
        else:
            chords.append([lo, 4, *prev])
    return {**window, "chords": chords}
