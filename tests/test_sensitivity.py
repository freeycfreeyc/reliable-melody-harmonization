"""생성 단계 멜로디 민감도 테스트 (harmony/sensitivity.py, 2026-10-08)."""
import math

from harmony.sensitivity import measure, norm_edit, pair_windows, summarize, swapped


def win(wid, mode="major", chords=((0, 0),), melody=((0.0, 1.0, 60),)):
    return {"id": wid, "mode": mode, "tension": "low", "n_bars": 8,
            "melody": [list(m) for m in melody],
            "chords": [[float(i * 4), 4.0, r, q] for i, (r, q) in enumerate(chords)]}


class FakeGen:
    """멜로디를 보는 정도를 조절할 수 있는 가짜 생성기."""

    def __init__(self, melody_aware=True, noisy=False):
        self.melody_aware, self.noisy = melody_aware, noisy

    def generate(self, windows, seed=0):
        out = []
        for w in windows:
            n = len(w["melody"]) if self.melody_aware else 1
            if self.noisy:
                n += seed % 3
            out.append({**w, "chords": [[float(i * 4), 4.0, i % 12, "maj"] for i in range(n)]})
        return out


def test_pairing_is_within_mode_and_never_self():
    ws = [win("a#0"), win("b#0"), win("c#0", mode="minor"), win("d#0", mode="minor")]
    partner = pair_windows(ws, seed=1)
    for i, j in enumerate(partner):
        assert j is not None and j != i
        assert ws[j]["mode"] == ws[i]["mode"]


def test_pairing_leaves_lonely_mode_unpaired():
    ws = [win("a#0"), win("b#0"), win("c#0", mode="minor")]
    partner = pair_windows(ws, seed=0)
    assert partner[2] is None                      # 단조가 하나뿐이면 짝이 없다
    assert partner[0] is not None and partner[1] is not None


def test_swapped_changes_only_melody():
    a, b = win("a#0", melody=((0.0, 1.0, 60),)), win("b#0", melody=((0.0, 1.0, 67), (1.0, 1.0, 69)))
    s = swapped(a, b)
    assert s["melody"] == b["melody"]
    for key in ("id", "mode", "tension", "n_bars", "chords"):
        assert s[key] == a[key]


def test_norm_edit_is_zero_for_identical_and_one_for_disjoint():
    a = win("a#0", chords=((0, "maj"), (7, "maj")))
    assert norm_edit(a, a) == 0.0
    b = win("b#0", chords=((3, "min"), (5, "min")))
    assert norm_edit(a, b) == 1.0


def test_melody_blind_model_has_swap_equal_to_noise():
    """멜로디를 안 보는 모델은 멜로디를 바꿔도 출력이 그대로다 → swap == noise."""
    ws = [win("a#0", melody=((0.0, 1.0, 60),)),
          win("b#0", melody=((0.0, 1.0, 67), (1.0, 1.0, 69), (2.0, 1.0, 71)))]
    rows = measure(FakeGen(melody_aware=False), ws, pair_windows(ws, 0))
    assert all(r["swap"] == 0.0 and r["noise"] == 0.0 for r in rows)


def test_melody_aware_model_has_swap_above_noise():
    ws = [win("a#0", melody=((0.0, 1.0, 60),)),
          win("b#0", melody=((0.0, 1.0, 67), (1.0, 1.0, 69), (2.0, 1.0, 71)))]
    rows = measure(FakeGen(melody_aware=True), ws, pair_windows(ws, 0))
    assert all(r["swap"] > r["noise"] for r in rows)


def test_noise_captures_seed_variation():
    ws = [win("a#0"), win("b#0")]
    quiet = measure(FakeGen(melody_aware=False, noisy=False), ws, pair_windows(ws, 0))
    loud = measure(FakeGen(melody_aware=False, noisy=True), ws, pair_windows(ws, 0))
    assert all(r["noise"] == 0.0 for r in quiet)
    assert any(r["noise"] > 0.0 for r in loud)     # 멜로디를 안 봐도 seed로 흔들린다


def test_ratio_is_zero_when_swap_equals_noise():
    rows = [{"noise": 0.1, "swap": 0.1, "gt": 0.8, "song": f"s{i}"} for i in range(6)]
    assert summarize(rows)["ratio"][0] == 0.0


def test_ratio_is_one_when_swap_reaches_gt():
    rows = [{"noise": 0.1, "swap": 0.8, "gt": 0.8, "song": f"s{i}"} for i in range(6)]
    assert summarize(rows)["ratio"][0] == 1.0


def test_ratio_skips_windows_where_ceiling_is_not_above_floor():
    rows = [{"noise": 0.5, "swap": 0.5, "gt": 0.5, "song": "a"},
            {"noise": 0.1, "swap": 0.5, "gt": 0.9, "song": "b"},
            {"noise": 0.1, "swap": 0.5, "gt": 0.9, "song": "c"}]
    out = summarize(rows)
    assert out["n_ratio"] == 2                     # 천장 == 바닥인 윈도우는 제외
    assert math.isclose(out["ratio"][0], 0.5)


def test_summary_reports_all_columns():
    rows = [{"noise": 0.1, "swap": 0.4, "gt": 0.9, "song": f"s{i}"} for i in range(5)]
    out = summarize(rows)
    for key in ("noise", "swap", "gt", "ratio"):
        assert len(out[key]) == 3                  # (평균, lo, hi)
