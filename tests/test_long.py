"""긴 문맥(8·16·32마디 혼합) 학습 경로 테스트 (2026-10-03): 구간 잇기, 경계 토큰, 템포·리듬 UNK 조건,
조건 드롭아웃, 생성기의 SECT 삽입, 반복 일관성 지표. 실제 데이터 없이 합성 예시로 확인한다."""
import json

import torch

from harmony import dataset as D
from harmony import metrics as M
from harmony.generate import Generator
from harmony.model import build_model
from harmony.preprocess import section_bpm
from harmony.preprocess_long import build_passages, passage_windows
from harmony.tokenizer import Tokenizer, tempo_label


def entry(start_s, bars=4, spb=0.5, split="TRAIN", tonic=0):
    """합성 구간: 마디마다 C(0,4,7) 코드 하나와 1·3박 멜로디 음."""
    beats = bars * 4
    return {
        "tags": ["MELODY", "HARMONY"], "split": split,
        "hooktheory": {"artist": "a", "song": "s"},
        "alignment": {"refined": {"beats": list(range(beats + 1)),
                                  "times": [start_s + i * spb for i in range(beats + 1)]}},
        "annotations": {
            "num_beats": beats, "meters": [{"beat": 0, "beats_per_bar": 4, "beat_unit": 4}],
            "keys": [{"beat": 0, "tonic_pitch_class": tonic, "scale_degree_intervals": [2, 2, 1, 2, 2, 2]}],
            "melody": [{"onset": b * 4 + o, "offset": b * 4 + o + 1, "octave": 0, "pitch_class": 4}
                       for b in range(bars) for o in (0, 2)],
            "harmony": [{"onset": b * 4, "offset": b * 4 + 4, "root_pitch_class": (0, 5, 7, 0)[b % 4],
                         "root_position_intervals": [4, 3], "inversion": 0} for b in range(bars)]}}


def test_section_bpm():
    assert section_bpm(entry(0, spb=0.5)) == 120.0
    assert tempo_label(120.0) == "mid" and tempo_label(80) == "slow" and tempo_label(None) == "unk"


def test_build_passages_joins_contiguous_and_marks_jumps():
    import collections
    stats = collections.Counter()
    a, b = entry(0), entry(8.0)          # a: 0~8초, b는 바로 이어짐
    c, d = entry(30.0), entry(38.0)      # c는 건너뜀, d는 c에 바로 이어짐
    dup = entry(30.5)                    # c와 크게 겹침 → 먼저 시작한 c를 남기고 중복으로 뺀다
    passages = build_passages([("a", a), ("b", b), ("dup", dup), ("c", c), ("d", d)], stats)
    assert len(passages) == 1
    assert [(h, j) for h, _, j in passages[0]] == [("a", False), ("b", False), ("c", True), ("d", False)]
    assert stats["dup_section"] == 1
    ws = passage_windows(passages[0], [8, 16], lambda s, W: 4 if s == "train" else W, 0.25, collections.Counter())
    w16 = [w for w in ws if w["n_bars"] == 16]
    assert len(w16) == 1 and w16[0]["boundaries"] == [8] and w16[0]["n_sections"] == 4  # 9번째 마디에서 건너뜀
    assert [w["boundaries"] for w in ws if w["n_bars"] == 8 and w["start"] == 4] == [[4]]
    assert [w["boundaries"] for w in ws if w["n_bars"] == 8 and w["start"] == 8] == [[]]  # 윈도우 첫 마디는 표시 안 함
    assert w16[0]["bpm"] == 120.0
    # 이어 붙인 마디 위치: 3번째 구간(c)의 첫 코드는 9번째 마디(32박)에서 시작
    assert any(ch[0] == 32 for ch in w16[0]["chords"])


def long_tok():
    return Tokenizer(bar_index=True, melody_hint=True, hint_beat=True, func_token=True, rhythm_cond=True,
                     max_bars=32, sect_token=True, tempo_cond=True, rhythm_unk=True)


def long_window(n_bars=12, boundaries=(5,), bpm=80.0):
    return {"id": "x", "mode": "major", "tension": "low", "n_bars": n_bars, "bpm": bpm,
            "boundaries": list(boundaries),
            "melody": [[b * 4 + o, 1, 64] for b in range(n_bars) for o in (0, 2)],
            "chords": [[b * 4, 4, (0, 5, 7, 0)[b % 4], "maj"] for b in range(n_bars)]}


def test_default_config_unchanged():
    old = Tokenizer(bar_index=True, melody_hint=True, func_token=True, rhythm_cond=True)
    assert len(old.vocab) == len(set(old.vocab)) and "SECT" not in old.id and "BAR_9" not in old.id
    assert set(old.config()) == {"bar_index", "melody_hint", "func_token", "rhythm_cond", "chord_only", "hint_beat"}


def test_long_round_trip_and_tokens(tmp_path):
    tok = long_tok()
    w = long_window()
    ids, start = tok.encode(w)
    names = [tok.vocab[i] for i in ids]
    assert "TEMPO_SLOW" in names[:6] and "RHYTHM_MID" in names[:6]
    # 경계 마디(6번째 마디)에는 멜로디 쪽과 코드 쪽 모두 BAR 바로 뒤에 SECT
    assert [names[i + 1] for i, t in enumerate(names) if t == "BAR_6"] == ["SECT", "SECT"]
    out = tok.decode(ids)
    assert out["n_bars"] == 12
    merged = [c for k, c in enumerate(w["chords"]) if k == 0 or c[2:] != w["chords"][k - 1][2:]]  # 연속 같은 코드는 합쳐짐
    assert [c[0] for c in out["chords"]] == [c[0] for c in merged]   # 경계·힌트 토큰이 디코딩을 방해하지 않음
    assert tok.id["SECT"] in tok.no_loss_ids
    tok.save(tmp_path)
    assert Tokenizer.load(tmp_path).vocab == tok.vocab


def test_condition_dropout(tmp_path, monkeypatch):
    tok = long_tok()
    (tmp_path / "toy.jsonl").write_text(json.dumps(long_window(8, ())) + "\n")
    monkeypatch.setattr(D, "PROCESSED", tmp_path)
    r_pos, t_pos = tok.condition_positions()
    ds = D.WindowDataset("toy", tok, rhythm_dropout=1.0, tempo_dropout=1.0)
    ids, _ = ds[0]
    assert tok.vocab[ids[r_pos]] == "RHYTHM_UNK" and tok.vocab[ids[t_pos]] == "TEMPO_UNK"
    keep, _ = D.WindowDataset("toy", tok)[0]
    assert tok.vocab[keep[r_pos]].startswith("RHYTHM_") and tok.vocab[keep[r_pos]] != "RHYTHM_UNK"
    assert D.WindowDataset("toy", tok, max_len=10).dropped == 1


def test_generator_inserts_sect_and_accepts_unk():
    torch.manual_seed(0)
    tok = long_tok()
    gen = Generator(build_model(tok, "tiny", n_positions=2048).eval(), tok, torch.device("cpu"))
    w = long_window(16, (5, 11))
    p = gen.generate([w], rhythm="unk", tempo="fast", return_tokens=True, seed=1)[0]
    toks = p["tokens"]
    for bar in (5, 11):
        k = toks.index(f"BAR_{bar + 1}")
        assert toks[k + 1] == "SECT"
    assert sum(t.startswith("BAR_") for t in toks) == 16
    assert p["chords"] and all(0 <= c[0] < 64 for c in p["chords"])


def test_repeat_counts():
    w = long_window(4, ())          # 모든 마디 멜로디가 같다 → 6쌍
    same, pairs = M.repeat_counts(w)
    assert pairs == 6 and same == 1  # 코드 C F G C: 1·4마디 쌍만 같음
    assert M.evaluate([w])["repeat_cons"] == same / pairs


def test_short_model_generates_long_input_in_pieces():
    """마디 상한 8인 모델에 16마디를 주면 8마디 조각 두 개로 나눠 생성하고 이어 붙인다 (긴 문맥 없음 기준선)."""
    from harmony.generate import join_pieces, split_window
    w = long_window(16, (5, 11))
    pieces = split_window(w, 8)
    assert [p["n_bars"] for p in pieces] == [8, 8] and pieces[1]["boundaries"] == [3]
    assert pieces[1]["melody"][0][0] == 0 and pieces[1]["chords"][0][0] == 0
    assert join_pieces(w, pieces, 8)["chords"][-1][0] == w["chords"][-1][0]
    torch.manual_seed(0)
    tok = Tokenizer(bar_index=True, melody_hint=True, hint_beat=True, func_token=True, rhythm_cond=True)
    gen = Generator(build_model(tok, "tiny").eval(), tok, torch.device("cpu"))
    p = gen.generate([w, long_window(8, ())], seed=2)
    assert p[0]["n_bars"] == 16 and max(c[0] for c in p[0]["chords"]) >= 32   # 뒤 조각의 코드도 있다
    assert p[1]["n_bars"] == 8
