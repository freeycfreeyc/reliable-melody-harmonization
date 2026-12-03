"""박 정렬 멜로디 힌트와 윈도우 stride 단위 테스트 (2026-10-03)."""
from harmony.preprocess import WINDOW_BARS, window_starts
from harmony.tokenizer import Tokenizer


def beat_tok(melody, bar=0):
    return Tokenizer(melody_hint=True, hint_beat=True).bar_hints(melody, bar)


def test_beat_hints_are_one_per_beat():
    # 1박마다 한 음씩 (onset, dur, pitch)
    melody = [(0.0, 1.0, 60), (1.0, 1.0, 62), (2.0, 1.0, 64), (3.0, 1.0, 65)]
    assert beat_tok(melody) == ["HINT_0", "HINT_2", "HINT_4", "HINT_5"]


def test_beat_hints_mark_rests():
    melody = [(0.0, 1.0, 60), (2.0, 1.0, 64)]
    assert beat_tok(melody) == ["HINT_0", "HINT_R", "HINT_4", "HINT_R"]


def test_beat_hints_follow_sustained_note():
    """길게 끄는 음은 걸치는 박마다 다시 나온다 — 박 위치 정보가 유지된다."""
    assert beat_tok([(0.0, 4.0, 60)]) == ["HINT_0"] * 4


def test_beat_hints_pick_highest_when_overlapping():
    melody = [(0.0, 1.0, 60), (0.0, 1.0, 67)]
    assert beat_tok(melody)[0] == "HINT_7"


def test_beat_hints_are_bar_local():
    melody = [(4.0, 1.0, 60)]            # 둘째 마디 1박
    assert beat_tok(melody, bar=0) == ["HINT_R"] * 4
    assert beat_tok(melody, bar=1) == ["HINT_0", "HINT_R", "HINT_R", "HINT_R"]


def test_longest_mode_is_unchanged_and_differs_from_beat():
    melody = [(0.0, 1.0, 60), (1.0, 3.0, 62)]
    longest = Tokenizer(melody_hint=True).bar_hints(melody, 0)
    assert longest == ["HINT_2", "HINT_0"]          # 오래 울리는 순
    assert beat_tok(melody) == ["HINT_0", "HINT_2", "HINT_2", "HINT_2"]


def test_hint_r_only_exists_in_beat_mode():
    assert "HINT_R" in Tokenizer(melody_hint=True, hint_beat=True).id
    assert "HINT_R" not in Tokenizer(melody_hint=True).id


def test_hint_beat_survives_save_load(tmp_path):
    tok = Tokenizer(melody_hint=True, hint_beat=True, func_token=True)
    tok.save(tmp_path)
    assert Tokenizer.load(tmp_path).config() == tok.config()


def test_hint_r_is_input_only():
    tok = Tokenizer(melody_hint=True, hint_beat=True)
    assert tok.id["HINT_R"] in tok.no_loss_ids


def test_stride_eight_is_disjoint():
    assert window_starts(16) == [(0, 8), (8, 8)]


def test_stride_four_doubles_windows_and_keeps_phrase_alignment():
    starts = window_starts(16, stride=4)
    assert starts == [(0, 8), (4, 8), (8, 8), (12, 4)]
    assert all(start % 4 == 0 for start, _ in starts)


def test_short_tail_is_dropped_below_min_bars():
    assert window_starts(10) == [(0, 8)]            # 남은 2마디는 버린다
    assert window_starts(12) == [(0, 8), (8, 4)]    # 4마디는 살린다


def test_default_stride_is_window_bars():
    assert window_starts(24) == window_starts(24, stride=WINDOW_BARS)
