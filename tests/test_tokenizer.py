"""토크나이저 왕복 테스트: 전처리된 모든 윈도우를 인코딩 → 디코딩해서 원본과 비교한다.

실행: python -m pytest tests/  (data/processed가 있어야 함)
"""
import json
from pathlib import Path

import pytest

from harmony.tokenizer import MAX_DUR, PITCH_MAX, PITCH_MIN, Tokenizer

PROCESSED = Path(__file__).resolve().parent.parent / "data/processed"
pytestmark = pytest.mark.skipif(not (PROCESSED / "valid.jsonl").exists(), reason="전처리 결과 없음")


def load(split):
    return [json.loads(line) for line in open(PROCESSED / f"{split}.jsonl")]


@pytest.fixture(scope="module", params=[(True, False), (False, False), (True, True), (True, False, True, True)],
                ids=["bar_index", "plain_bar", "bar_index_hint", "func_rhythm"])
def tok(request):
    return Tokenizer(*request.param)


def test_vocab_unique(tok):
    assert len(set(tok.vocab)) == len(tok.vocab)


@pytest.mark.parametrize("split", ["train", "valid", "test"])
def test_round_trip(tok, split):
    for w in load(split):
        ids, loss_start = tok.encode(w)
        assert tok.vocab[ids[loss_start - 1]] == "SEP"
        out = tok.decode(ids)
        assert (out["mode"], out["tension"], out["n_bars"]) == (w["mode"], w["tension"], w["n_bars"])

        # 코드: 시작 위치·근음·품질이 정확히 일치 (길이는 다음 코드까지로 재구성되므로 비교하지 않음)
        assert [c[0:1] + c[2:] for c in out["chords"]] == [c[0:1] + c[2:] for c in w["chords"]], w["id"]

        # 멜로디: 같은 위치 중복음 제거·음역 접기·길이 상한을 반영한 기대값과 일치
        best = {}
        for onset, dur, pitch in w["melody"]:
            if onset not in best or pitch > best[onset][1]:
                best[onset] = (dur, pitch)
        expected = []
        for onset, (dur, pitch) in sorted(best.items()):
            while pitch < PITCH_MIN:
                pitch += 12
            while pitch > PITCH_MAX:
                pitch -= 12
            expected.append([onset, min(dur, MAX_DUR / 4), pitch])
        assert out["melody"] == expected, w["id"]


def test_melody_hints(tok):
    melody = [[0, 3, 64], [3, 1, 62], [4, 1, 60]]  # 1마디: E 3박, D 1박 / 2마디: C
    names = [tok.vocab[i] for i in tok.encode_chords([], n_bars=2, melody=melody)]
    if tok.melody_hint:
        assert names == [tok.bar_token(0), "HINT_4", "HINT_2", tok.bar_token(1), "HINT_0", "EOS"]
    else:
        assert names == [tok.bar_token(0), tok.bar_token(1), "EOS"]


def test_function_and_rhythm_tokens(tok):
    chords = [[0, 4, 0, "maj"], [4, 2, 7, "7"], [6, 2, 5, "maj"]]
    names = [tok.vocab[i] for i in tok.encode_chords(chords, n_bars=2, mode="major")]
    if tok.func_token:
        assert names == [tok.bar_token(0), "POS_0", "FUNC_T", "ROOT_0", "QUAL_maj", tok.bar_token(1), "POS_0",
                         "FUNC_D", "ROOT_7", "QUAL_7", "POS_8", "FUNC_S", "ROOT_5", "QUAL_maj", "EOS"]
    assert tok.decode_chords(tok.encode_chords(chords, n_bars=2, mode="major"), 2) == \
        [[0.0, 4.0, 0, "maj"], [4.0, 2.0, 7, "7"], [6.0, 2.0, 5, "maj"]]
    prefix = [tok.vocab[i] for i in tok.encode_prefix("major", "low", [], 1, rhythm="fast")]
    assert ("RHYTHM_FAST" in prefix) == tok.rhythm_cond


def test_bar_tokens(tok):
    names = [tok.vocab[i] for i in tok.encode_chords([], n_bars=3)]
    assert names == (["BAR_1", "BAR_2", "BAR_3", "EOS"] if tok.bar_index else ["BAR", "BAR", "BAR", "EOS"])


def test_save_load(tok, tmp_path):
    tok.save(tmp_path)
    assert Tokenizer.load(tmp_path).vocab == tok.vocab
    assert Tokenizer.load(tmp_path).melody_hint == tok.melody_hint
    assert Tokenizer.load(tmp_path / "없는폴더").bar_index is False  # 설정 없는 이전 체크포인트


def test_repeated_chord_is_merged_on_decode(tok):
    ids = [tok.id[t] for t in [tok.bar_token(0), "POS_0", "ROOT_0", "QUAL_maj", tok.bar_token(1), "POS_0",
                               "ROOT_0", "QUAL_maj", "POS_8", "ROOT_7", "QUAL_maj", "EOS"]]
    assert tok.decode_chords(ids, n_bars=2) == [[0.0, 6.0, 0, "maj"], [6.0, 2.0, 7, "maj"]]


def test_decode_chords_skips_malformed(tok):
    ids = [tok.id[t] for t in [tok.bar_token(0), "POS_0", "ROOT_0", "QUAL_maj", "POS_8", "QUAL_min",
                               tok.bar_token(1), "POS_0", "ROOT_7", "QUAL_7", "EOS"]]
    assert tok.decode_chords(ids, n_bars=2) == [[0.0, 4.0, 0, "maj"], [4.0, 4.0, 7, "7"]]
