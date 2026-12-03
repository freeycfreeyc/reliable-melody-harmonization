"""조건부 다양성 지표 단위 테스트 (harmony/diversity.py)."""
from harmony.diversity import edit_distance, ngram_bleu, signature, summarize, usable_at


def win(chords, melody=()):
    return {"n_bars": 8, "chords": list(chords), "melody": list(melody),
            "mode": "major", "tension": "low"}


def test_signature_uses_bar_root_quality():
    w = win([[0, 4, 0, 0], [4.0, 4, 7, 0]])
    assert signature(w) == ((0, 0, 0), (1, 7, 0))


def test_signature_ignores_duration():
    a = win([[0, 4, 0, 0]])
    b = win([[0, 16, 0, 0]])
    assert signature(a) == signature(b)


def test_edit_distance():
    assert edit_distance((1, 2, 3), (1, 2, 3)) == 0
    assert edit_distance((1, 2, 3), (1, 2)) == 1
    assert edit_distance((1, 2, 3), (3, 2, 1)) == 2
    assert edit_distance((), (1, 2)) == 2


def test_self_bleu_is_one_for_identical_sequences():
    seq = [1, 2, 3, 4, 5]
    assert ngram_bleu(seq, [list(seq), list(seq)]) == 1.0


def test_self_bleu_is_lower_for_dissimilar_sequences():
    same = ngram_bleu([1, 2, 3, 4], [[1, 2, 3, 4]])
    diff = ngram_bleu([1, 2, 3, 4], [[9, 8, 7, 6]])
    assert diff < same
    assert diff < 1e-6          # 겹치는 n-gram이 없으면 평활값(log(0) 방지)만 남는다


def test_self_bleu_handles_empty_input():
    assert ngram_bleu([], [[1, 2]]) == 0.0
    assert ngram_bleu([1, 2], []) == 0.0


def test_summarize_deterministic_system_has_no_diversity():
    """같은 진행을 K번 내면 distinct=1/K, self_bleu=1, pair_dist=0, usable=1."""
    w = win([[0, 4, 0, 0], [4.0, 4, 7, 0]])
    out = summarize([[w] * 4], ["major"], ["low"], None, cut_clash=1.0, cut_nll=(0.0, 1.0))
    assert out["distinct"] == 0.25
    assert out["self_bleu"] == 1.0
    assert out["pair_dist"] == 0.0
    assert out["usable"] == 1.0


def test_summarize_counts_distinct_usable_progressions():
    a = win([[0, 4, 0, 0]])
    b = win([[0, 4, 5, 0]])
    c = win([[0, 4, 7, 0]])
    out = summarize([[a, b, c, a]], ["major"], ["low"], None, cut_clash=1.0, cut_nll=(0.0, 1.0))
    assert out["distinct"] == 0.75          # 서로 다른 진행 3개 / 4
    assert out["usable"] == 3.0             # 품질 컷이 느슨하면 서로 다른 3개가 모두 통과
    assert out["pair_dist"] > 0


def test_summarize_quality_cut_rejects_everything_when_strict():
    a = win([[0, 4, 0, 0]])
    b = win([[0, 4, 5, 0]])
    out = summarize([[a, b]], ["major"], ["low"], None, cut_clash=-1.0, cut_nll=(0.0, 1.0))
    assert out["usable"] == 0.0


def test_usable_band_is_two_sided():
    """prior_nll이 띠 밖이면(너무 낮아도) 탈락한다 — 관습적일수록 통과하는 결함을 막는다."""
    rows = [{"_samples": [("a", 0.0, 0.10), ("b", 0.0, 0.40), ("c", 0.0, 0.90)]}]
    assert usable_at(rows, 1.0, (0.2, 0.6)) == [1]      # b만 통과
    assert usable_at(rows, 1.0, (0.0, 1.0)) == [3]      # 띠가 넓으면 셋 다
    assert usable_at(rows, 1.0, (0.0, 0.5)) == [2]      # 한쪽만 열면 a도 통과


def test_usable_respects_clash_cut_independently():
    rows = [{"_samples": [("a", 0.0, 0.4), ("b", 0.5, 0.4)]}]
    assert usable_at(rows, 0.1, (0.0, 1.0)) == [1]
    assert usable_at(rows, 0.9, (0.0, 1.0)) == [2]


def test_usable_counts_distinct_not_samples():
    rows = [{"_samples": [("a", 0.0, 0.4), ("a", 0.0, 0.4), ("b", 0.0, 0.4)]}]
    assert usable_at(rows, 1.0, (0.0, 1.0)) == [2]
