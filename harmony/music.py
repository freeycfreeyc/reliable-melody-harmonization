"""음악 규칙: 코드 품질 클래스, 음계, 텐션 판정, 음높이 변환.

전처리·평가·제약 디코딩이 모두 이 모듈의 정의를 공유한다 (CLAUDE.md 6.1절).
"""
from itertools import accumulate

# 근음 기준 구성음 집합(mod 12) → 품질 이름. 데이터 빈도순으로 나열해서
# 가장 가까운 클래스를 찾을 때 동점이면 더 흔한 클래스가 선택되게 한다.
QUALITIES = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "m7": (0, 3, 7, 10), "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11), "sus4": (0, 5, 7), "add9": (0, 2, 4, 7), "dim": (0, 3, 6),
    "sus2": (0, 2, 7), "m7b5": (0, 3, 6, 10), "7sus4": (0, 5, 7, 10), "m9": (0, 2, 3, 7, 10),
    "madd9": (0, 2, 3, 7), "maj9": (0, 2, 4, 7, 11), "dim7": (0, 3, 6, 9), "9": (0, 2, 4, 7, 10),
    "aug": (0, 4, 8), "mMaj7": (0, 3, 7, 11), "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9),
}
QUALITY_NAMES = list(QUALITIES)
_BY_SET = {pcs: name for name, pcs in QUALITIES.items()}

# 모드 계열: 장조·믹솔리디안 → major, 단조·도리안 → minor, 나머지는 제외(None)
MODE_FAMILY = {
    (2, 2, 1, 2, 2, 2): "major", (2, 2, 1, 2, 2, 1): "major",
    (2, 1, 2, 2, 1, 2): "minor", (2, 1, 2, 2, 2, 1): "minor",
}
# 다이어토닉 판정용 음계 (으뜸음 C 기준). 단조는 이끎음 B(화성단조 V)를 포함한다.
SCALE = {
    "major": frozenset({0, 2, 4, 5, 7, 9, 11}),
    "minor": frozenset({0, 2, 3, 5, 7, 8, 10, 11}),
}
PITCH_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# 화성 기능 (으뜸음 C 기준 근음 → T 토닉 / S 서브도미넌트 / D 도미넌트). 진행 논리 분석·기능 토큰용.
# 다이어토닉은 교과서 기준. 조성 밖 근음은 흔한 쓰임에 따른 휴리스틱이다 (CLAUDE.md 6.5절):
#   장조 ♭VII·♭VI·♭II = S (단조에서 빌려 온 서브도미넌트), ♭III = T, #IV = D (V의 이끎화음)
#   단조 ♭VII·III+·#IV = D, ♭II·IV(도리안의 장6도) = S
FUNCTION = {
    "major": {0: "T", 4: "T", 9: "T", 2: "S", 5: "S", 7: "D", 11: "D",
              10: "S", 8: "S", 1: "S", 3: "T", 6: "D"},
    "minor": {0: "T", 3: "T", 8: "T", 2: "S", 5: "S", 9: "S", 7: "D", 11: "D",
              10: "D", 1: "S", 4: "D", 6: "D"},
}


def function_of(root, mode):
    return FUNCTION[mode][root % 12]


def pc_set(intervals):
    """root_position_intervals → 근음 기준 구성음 집합 (mod 12, 정렬된 튜플)."""
    return tuple(sorted({s % 12 for s in accumulate([0, *intervals])}))


def map_quality(intervals):
    """구성음 간격을 20개 품질 클래스 중 하나로 매핑. 정확히 일치하지 않으면 가장 가까운 클래스."""
    pcs = pc_set(intervals)
    if pcs in _BY_SET:
        return _BY_SET[pcs]
    if pcs in {(0,), (0, 7)}:  # 단음, 파워코드
        return "maj"
    s = set(pcs)
    has_third = bool(s & {3, 4})

    def score(q):
        c = set(QUALITIES[q])
        invented_third = not has_third and bool(c & {3, 4})
        # 겹치는 음 +1, 새로 추가되는 음 -1, 빠지는 음 -0.5, 없던 3음을 만들어 내면 추가 -1
        return len(s & c) - len(c - s) - 0.5 * len(s - c) - invented_third

    # max는 동점이면 먼저 나온(더 흔한) 클래스를 고른다
    return max(QUALITY_NAMES, key=score)


def chord_tones(root, quality):
    """근음 pitch class와 품질 → 코드 구성음 pitch class 집합."""
    return frozenset((root + p) % 12 for p in QUALITIES[quality])


def is_tension_chord(root, quality, mode):
    """텐션 코드: 4음 이상, dim/aug, 또는 계열 음계 밖의 구성음 포함 (으뜸음 C 기준 root)."""
    if len(QUALITIES[quality]) >= 4 or quality in ("dim", "aug"):
        return True
    return not chord_tones(root, quality) <= SCALE[mode]


def to_midi_pitch(octave, pitch_class):
    """Hooktheory JSON의 (octave, pitch_class) → MIDI 음 번호. 테스트 MIDI 499개로 검증 (CLAUDE.md 5절)."""
    return 60 + 12 * octave + pitch_class


def transpose_shift(tonic):
    """으뜸음을 C로 옮기는 반음 수. 음역 이동을 줄이도록 -5 ~ +6 범위에서 고른다."""
    return -tonic if tonic <= 6 else 12 - tonic


def chord_name(root, quality):
    return PITCH_NAMES[root % 12] + {"maj": "", "min": "m"}.get(quality, quality)
