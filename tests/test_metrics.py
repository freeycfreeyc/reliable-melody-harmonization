"""평가 지표 단위 테스트 (손으로 계산할 수 있는 작은 예시)."""
import math

import pytest

from harmony import metrics as M


def window(melody, chords, n_bars=1, mode="major"):
    return {"melody": melody, "chords": chords, "n_bars": n_bars, "mode": mode}


@pytest.mark.parametrize("pc,root,quality,expected", [
    (5, 0, "maj", True),     # C 위의 F: E보다 반음 위 → 충돌
    (0, 0, "maj7", False),   # Cmaj7 위의 C: 코드 구성음
    (11, 0, "maj", False),   # C 위의 B: 장7도 울림, 허용
    (6, 0, "maj", False),    # C 위의 F#: #11, 허용
    (8, 0, "maj", True),     # C 위의 Ab: G보다 반음 위 → 충돌
    (2, 0, "maj", False),    # C 위의 D: 9th, 허용
    (1, 0, "maj", True),     # C 위의 Db
])
def test_is_clash(pc, root, quality, expected):
    assert M.is_clash(pc, root, quality) is expected


def test_clash_counts_strong_beats_only():
    # 1박 F(충돌), 2박 F(약박이라 제외), 3박 G(코드톤)
    w = window([[0, 1, 65], [1, 1, 65], [2, 2, 67]], [[0, 4, 0, "maj"]])
    assert M.clash_counts(w) == (1, 2)


def test_che_and_cc():
    w = window([], [[0, 1, 0, "maj"], [1, 1, 7, "maj"], [2, 1, 0, "maj"], [3, 1, 7, "maj"]])
    assert M.cc(w) == 2
    assert M.che(w) == pytest.approx(math.log(2))


def test_ctd_zero_for_repeated_chord():
    w = window([], [[0, 2, 0, "maj"], [2, 2, 0, "maj"]])
    assert M.ctd(w) == pytest.approx(0.0)


def test_ctnctr():
    # C, D(비화성음, 다음 음 E와 2반음 → 적절), E / 코드 C → (2 + 1) / (2 + 1) = 1
    w = window([[0, 1, 60], [1, 1, 62], [2, 2, 64]], [[0, 4, 0, "maj"]])
    assert M.ctnctr(w) == pytest.approx(1.0)
    # 마지막 음이 비화성음 F#이고 다음 음이 없음 → (2 + 1) / (2 + 2)
    w = window([[0, 1, 60], [1, 1, 62], [2, 1, 64], [3, 1, 66]], [[0, 4, 0, "maj"]])
    assert M.ctnctr(w) == pytest.approx(0.75)


def test_pcs_consonant_vs_dissonant():
    root_on_c = window([[0, 0.25, 60]], [[0, 1, 0, "maj"]])  # C 대 C,E,G: 0, 8(단6), 5(완전4) → (1+1+0)/3
    assert M.pcs(root_on_c) == pytest.approx(2 / 3)
    db_on_c = window([[0, 0.25, 61]], [[0, 1, 0, "maj"]])    # Db 대 C,E,G: 1, 9, 6 → (-1+1-1)/3
    assert M.pcs(db_on_c) == pytest.approx(-1 / 3)


def test_mctd_chord_tone_closer_than_clash():
    chord = [[0, 4, 0, "maj"]]
    assert M.mctd(window([[0, 1, 64]], chord)) < M.mctd(window([[0, 1, 61]], chord))


def test_frame_accuracy():
    ref = window([], [[0, 2, 0, "maj"], [2, 2, 7, "maj"]])
    pred = window([], [[0, 4, 0, "maj"]])
    assert M.frame_accuracy(pred, ref) == pytest.approx(0.5)
    assert M.frame_accuracy(ref, ref) == pytest.approx(1.0)


def test_harmonic_rhythm():
    w = window([], [[0, 8, 0, "maj"], [8, 2, 7, "maj"], [10, 2, 5, "maj"]], n_bars=4)
    assert M.chords_per_bar(w) == pytest.approx(0.75)
    assert M.static_bar_ratio(w) == pytest.approx(0.5)  # 2마디(이어짐), 4마디(코드 없음)
    assert M.longest_hold(w) == 2
    assert M.longest_hold(window([], [[0, 12, 0, "maj"], [12, 4, 7, "maj"]], n_bars=4)) == 3
    assert M.longest_hold(window([], [[12, 4, 0, "maj"]], n_bars=4)) == 1  # 앞의 빈 3마디는 지속이 아님


def test_split_at_bars():
    from harmony.midi_io import split_at_bars
    assert split_at_bars(2, 7) == [(2, 2), (4, 4), (8, 1)]
    assert split_at_bars(0, 4) == [(0, 4)]


def test_progression_stats():
    # C → F → G → C : T S D T, 8마디 끝이 G→C (D→T 종지)
    w = window([], [[0, 8, 0, "maj"], [8, 8, 5, "maj"], [16, 8, 7, "maj"], [24, 8, 0, "maj"]], n_bars=8)
    counts = M.progression_counts([w])
    assert counts["funcs"] == {("T", "S"): 1, ("S", "D"): 1, ("D", "T"): 1}
    assert counts["d_to_t"] == 1.0 and counts["cadence"] == 1.0
    stats = M.progression_stats([w], [w])
    assert stats["func_tvd"] == 0.0 and stats["bigram_tvd"] == 0.0
    other = window([], [[0, 16, 0, "maj"], [16, 16, 5, "maj"]], n_bars=8)  # T → S 만
    assert M.progression_stats([other], [w])["func_tvd"] == pytest.approx(2 / 3)


def test_evaluate_keys():
    w = window([[0, 1, 60]], [[0, 4, 0, "maj"]])
    out = M.evaluate([w], [w])
    assert set(out) == {"clash_rate", "tension_ratio", "CHE", "CC", "CTD", "CTnCTR", "PCS", "MCTD",
                        "chords_per_bar", "static_bars", "long_hold", "frame_acc",
                        "func_tvd", "bigram_tvd", "d_to_t", "cadence", "repeat_cons",
                        "contrast", "switch_at_sect"}
    assert out["frame_acc"] == 1.0
