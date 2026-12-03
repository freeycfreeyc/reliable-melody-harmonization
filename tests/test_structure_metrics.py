"""곡 구조 지표 테스트: contrast, switch_at_sect (2026-10-06).

사용자 지적: repeat_cons만 보면 "모든 코드를 같게 내는 모델"이 만점을 받는다.
실제 음악은 같은 멜로디의 31~38%를 다른 코드로 답한다 (변주·모달 인터체인지).
"""
from harmony.metrics import contrast_counts, evaluate, repeat_counts, switch_counts

# 마디 = 4박. 멜로디 (onset, dur, pitch), 코드 (onset, dur, root, quality)
MEL_A = [(0.0, 1.0, 60), (1.0, 1.0, 62)]
MEL_B = [(0.0, 1.0, 67), (1.0, 1.0, 69)]


def win(bar_melodies, bar_chords, section_starts=()):
    melody, chords = [], []
    for bar, notes in enumerate(bar_melodies):
        melody += [(on + bar * 4, d, p) for on, d, p in notes]
    for bar, (root, qual) in enumerate(bar_chords):
        chords.append([bar * 4, 4, root, qual])
    return {"n_bars": len(bar_chords), "melody": melody, "chords": chords,
            "section_starts": list(section_starts), "mode": "major", "tension": "low"}


def test_contrast_counts_only_differing_melody_pairs():
    w = win([MEL_A, MEL_B], [(0, "maj"), (7, "maj")])
    assert contrast_counts(w) == (1, 1)          # 멜로디 다름, 코드도 다름


def test_contrast_is_zero_when_chords_never_change():
    w = win([MEL_A, MEL_B, MEL_A], [(0, "maj")] * 3)
    diff, pairs = contrast_counts(w)
    assert pairs == 2 and diff == 0              # 멜로디가 달라도 코드가 같다


def test_repeat_cons_rewards_what_contrast_punishes():
    """같은 코드만 내는 모델: repeat_cons 만점, contrast 0. 둘을 같이 봐야 하는 이유."""
    w = win([MEL_A, MEL_A, MEL_B], [(0, "maj")] * 3)
    same, rpairs = repeat_counts(w)
    diff, cpairs = contrast_counts(w)
    assert (same, rpairs) == (1, 1)              # repeat_cons = 1.0
    assert (diff, cpairs) == (0, 2)              # contrast = 0.0


def test_switch_counts_splits_boundary_and_interior():
    # 4마디, 2마디에서 구간 시작. 코드는 1->2에서만 바뀐다
    w = win([MEL_A] * 4, [(0, "maj"), (0, "maj"), (7, "maj"), (7, "maj")], section_starts=[2])
    on, n_on, off, n_off = switch_counts(w)
    assert (on, n_on) == (1, 1)                  # 경계(2마디)에서 바뀜
    assert (off, n_off) == (0, 2)                # 내부(1, 3마디)에서는 안 바뀜


def test_switch_at_sect_is_one_when_boundaries_are_ignored():
    """경계와 무관하게 매 마디 바꾸면 경계 전환율 = 내부 전환율 = 1 → 비율 1."""
    chords = [(0, "maj"), (7, "maj"), (5, "maj"), (2, "maj")]
    w = win([MEL_A] * 4, chords, section_starts=[2])
    on, n_on, off, n_off = switch_counts(w)
    assert on / n_on == off / n_off == 1.0


def test_switch_counts_with_no_section_starts():
    w = win([MEL_A] * 3, [(0, "maj"), (7, "maj"), (7, "maj")])
    on, n_on, off, n_off = switch_counts(w)
    assert (on, n_on) == (0, 0)                  # 경계가 없으면 분자 집계도 없다
    assert (off, n_off) == (1, 2)


def test_switch_at_sect_is_nan_when_interior_never_changes():
    """내부 전환율이 0이면 비율이 정의되지 않는다 (실제 말뭉치에서는 일어나지 않는다)."""
    w = win([MEL_A] * 4, [(0, "maj"), (0, "maj"), (7, "maj"), (7, "maj")], section_starts=[2])
    out = evaluate([w], [w])
    assert out["switch_at_sect"] != out["switch_at_sect"]


def test_evaluate_reports_both_new_metrics():
    # 6마디, 3마디에서 구간 시작. 경계에서 1/1 전환, 내부(1,2,4,5)에서 1/4 전환 → 비율 4.0
    chords = [(0, "maj"), (0, "maj"), (0, "maj"), (7, "maj"), (7, "maj"), (5, "maj")]
    w = win([MEL_A, MEL_A, MEL_B, MEL_B, MEL_A, MEL_A], chords, section_starts=[3])
    out = evaluate([w], [w])
    assert out["switch_at_sect"] == 4.0           # 전환이 경계에 몰려 있다
    assert 0.0 < out["contrast"] <= 1.0


def test_evaluate_handles_constant_chord_model():
    ref = win([MEL_A, MEL_B], [(0, "maj"), (7, "maj")], section_starts=[1])
    flat = win([MEL_A, MEL_B], [(0, "maj"), (0, "maj")], section_starts=[1])
    out = evaluate([flat], [ref])
    assert out["repeat_cons"] != out["repeat_cons"] or out["repeat_cons"] == 1.0  # 쌍이 없으면 nan
    assert out["contrast"] == 0.0                # 바뀌어야 할 때 안 바뀐다
