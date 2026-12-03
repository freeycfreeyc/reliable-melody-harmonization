"""윈도우 → MIDI 파일 (멜로디 트랙 + 보이싱한 코드 트랙).

보이싱 규칙:
- 베이스: 근음, MIDI 36~47 (C2 옥타브)
- 위 성부: 코드 구성음을 MIDI 52~63 (E3~D#4) 부근에 배치. 자리바꿈 후보 중 직전 코드와
  음 이동 합이 가장 작은 것을 고른다 (간단한 성부 진행).
- **단2도 회피 (2026-10-06)**: 위 성부에 반음으로 붙은 쌍이 없는 후보를 우선한다. maj7 계열은
  구성음에 반음 쌍이 있어서 한 옥타브 안에 밀어 넣으면 으깨지는 소리가 났다 (사용자 청취 03번).
- 같은 코드가 마디를 넘어 이어지면 마디마다 다시 친다. 긴 음 하나로 두면 피아노 음이 감쇠해서
  코드가 방치된 것처럼 들린다 (2026-10-01 청취 피드백).
"""
import pretty_midi

from harmony.music import QUALITIES

BASS_LOW = 36
UPPER_LOW, UPPER_HIGH = 52, 64


def _has_minor_second(pitches):
    """인접한 두 음이 반음 차이인가. 밀집 배치에서 가장 거슬리는 울림이다."""
    s = sorted(pitches)
    return any(b - a == 1 for a, b in zip(s, s[1:]))


def _spread(cand):
    """단2도로 붙은 쌍의 아래 음을 한 옥타브 올려 벌린 변형들."""
    out = []
    s = sorted(cand)
    for i, (a, b) in enumerate(zip(s, s[1:])):
        if b - a == 1:
            out.append(sorted(s[:i] + s[i + 1:] + [a + 12]))
            out.append(sorted(s[:i + 1] + s[i + 2:] + [b + 12]))
    return out


def _upper_candidates(root, quality):
    """자리바꿈 후보. **단2도가 없는 후보를 우선한다** (2026-10-06 청취 피드백).

    maj7·maj9·m9·madd9·mMaj7은 구성음에 반음 쌍이 있어서, 모든 음을 한 옥타브 안에 밀어 넣으면
    근음과 7도가 붙어 으깨지는 소리가 난다 (예: Fmaj7 → E3, F3). 12개 근음 중 11개에서 발생했다.
    """
    pcs = sorted((root + p) % 12 for p in QUALITIES[quality])
    base = [UPPER_LOW + (pc - UPPER_LOW) % 12 for pc in pcs]  # 각 음을 [52, 64)에 배치
    base.sort()
    cands = [base]
    for k in range(1, len(base)):  # 아래 음을 한 옥타브씩 올린 자리바꿈들
        cands.append(sorted(base[k:] + [p + 12 for p in base[:k]]))
    cands += [c for cand in list(cands) for c in _spread(cand)]
    clean = [c for c in cands if not _has_minor_second(c)]
    return clean or cands


def voice(chords):
    """[[onset, dur, root, quality]] → [(onset, dur, [midi pitches])]."""
    out, prev = [], None
    for onset, dur, root, quality in chords:
        cands = _upper_candidates(root, quality)
        if prev is None:
            upper = cands[0]
        else:
            center = sum(prev) / len(prev)
            upper = min(cands, key=lambda c: abs(sum(c) / len(c) - center))
        prev = upper
        out.append((onset, dur, [BASS_LOW + root % 12, *upper]))
    return out


def split_at_bars(onset, dur, beats_per_bar=4):
    """[onset, onset+dur) 구간을 마디 경계에서 잘라 (시작, 길이) 목록으로 돌려준다."""
    out, t, end = [], onset, onset + dur
    while t < end - 1e-9:
        nxt = min(end, (int(t // beats_per_bar) + 1) * beats_per_bar)
        out.append((t, nxt - t))
        t = nxt
    return out


def window_to_midi(window, path, tempo=100.0, transpose=0):
    """transpose: 원래 키로 되돌릴 반음 수 (기본 0 = C 기준 그대로)."""
    sec = 60.0 / tempo  # 1박의 길이(초)
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    mel = pretty_midi.Instrument(program=0, name="Melody")
    for onset, dur, pitch in window["melody"]:
        mel.notes.append(pretty_midi.Note(100, pitch + transpose, onset * sec, (onset + dur) * sec))
    chd = pretty_midi.Instrument(program=0, name="Chords")
    for onset, dur, pitches in voice(window["chords"]):
        for seg_on, seg_dur in split_at_bars(onset, dur):  # 마디마다 다시 치기
            for i, p in enumerate(pitches):
                chd.notes.append(pretty_midi.Note(80 if i else 90, p + transpose, seg_on * sec, (seg_on + seg_dur) * sec))
    pm.instruments += [mel, chd]
    pm.write(str(path))
