"""보이싱의 단2도 회피 테스트 (2026-10-06 청취 피드백: maj7이 으깨지는 소리).

사용자 지적: "코드들에 미와 파가 연달아 붙어있어서 듣기에 거슬림" (03번).
원인은 모델이 아니라 렌더링이었다 — Fmaj7을 한 옥타브 안에 밀어 넣으면 E3·F3이 붙는다.
"""
from harmony.midi_io import BASS_LOW, _has_minor_second, voice
from harmony.music import QUALITIES

SEMITONE_QUALITIES = ["maj7", "maj9", "m9", "madd9", "mMaj7"]


def upper(root, quality):
    """베이스를 뺀 위 성부."""
    pitches = voice([[0, 4, root, quality]])[0][2]
    return sorted(pitches)[1:]


def test_detects_minor_second():
    assert _has_minor_second([52, 53, 57])
    assert _has_minor_second([60, 64, 67, 71, 72])
    assert not _has_minor_second([52, 55, 60])
    assert not _has_minor_second([])


def test_no_minor_second_in_any_chord():
    """20개 품질 x 12개 근음 전부에서 위 성부에 반음 쌍이 없어야 한다."""
    for quality in QUALITIES:
        for root in range(12):
            assert not _has_minor_second(upper(root, quality)), (quality, root)


def test_fmaj7_no_longer_collides():
    """회귀 테스트: 예전에는 E3(52)과 F3(53)이 같이 나왔다."""
    pitches = upper(5, "maj7")
    assert not (52 in pitches and 53 in pitches)


def test_semitone_qualities_were_the_problem():
    """이 품질들은 구성음 자체에 반음 쌍이 있어서 밀집 배치에서 문제가 됐다.

    옥타브를 벌려야만 풀리는 것은 아니다 (Cmaj7은 [60,64,67,71]로 옥타브 안에서도 해결된다).
    불변식은 "단2도가 없다"이고, 그건 test_no_minor_second_in_any_chord가 전부 검사한다.
    """
    for quality in SEMITONE_QUALITIES:
        pcs = sorted(QUALITIES[quality])
        assert any((b - a) % 12 == 1 for a in pcs for b in pcs if a != b), quality
        assert not _has_minor_second(upper(0, quality)), quality


def test_all_chord_tones_are_kept():
    """벌리면서 구성음을 잃지 않는다."""
    for quality in QUALITIES:
        for root in range(12):
            want = {(root + p) % 12 for p in QUALITIES[quality]}
            assert {p % 12 for p in upper(root, quality)} == want, (quality, root)


def test_bass_is_the_root():
    for quality in QUALITIES:
        for root in range(12):
            pitches = voice([[0, 4, root, quality]])[0][2]
            assert min(pitches) == BASS_LOW + root % 12


def test_plain_triads_stay_close():
    """반음 쌍이 없는 품질은 밀집 배치를 유지한다 (불필요하게 벌리지 않는다)."""
    for quality in ("maj", "min", "sus4", "m7", "7"):
        spread = max(upper(0, quality)) - min(upper(0, quality))
        assert spread <= 12, (quality, spread)


def test_voice_leading_still_applies():
    """이어지는 코드는 직전 코드와 가까운 자리바꿈을 고른다."""
    chords = [[0, 4, 0, "maj"], [4, 4, 7, "maj"], [8, 4, 5, "maj"]]
    voiced = voice(chords)
    centers = [sum(sorted(p)[1:]) / len(sorted(p)[1:]) for _, _, p in voiced]
    assert all(abs(b - a) < 7 for a, b in zip(centers, centers[1:]))
