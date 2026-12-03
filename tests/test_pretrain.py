"""사전학습 경로 테스트: 코드 기호 해석, 키 추정, 누출 n-gram, 코드만 있는 시퀀스, 캐시 데이터셋."""
import json

from harmony.chordonomicon import estimate_key, estimate_key_diatonic, merge, ngrams, parse_chord, parse_song
from harmony.dataset import PretrainDataset
from harmony.tokenizer import Tokenizer


def test_parse_chord():
    assert parse_chord("C") == (0, "maj")
    assert parse_chord("Amin") == (9, "min")
    assert parse_chord("Fs7") == (6, "7")
    assert parse_chord("Csus4") == (0, "sus4")      # C# + 'us4'가 아님
    assert parse_chord("Cssus4") == (1, "sus4")
    assert parse_chord("A/Cs") == (9, "maj")         # 슬래시 베이스는 버림
    assert parse_chord("Bbmaj7") == (10, "maj7")
    assert parse_chord("Gno3d") == (7, "maj")        # 파워코드
    assert parse_chord("Xyz") is None


def test_parse_song_sections():
    secs = parse_song("<intro_1> C <verse_1> F C G7 C <chorus_1> Amin F")
    assert [name for name, _ in secs] == ["intro", "verse", "chorus"]
    assert secs[1][1] == [(5, "maj"), (0, "maj"), (7, "7"), (0, "maj")]


def test_key_estimators_on_obvious_progressions():
    g_major = [(7, "maj"), (0, "maj"), (2, "7"), (7, "maj"), (4, "min"), (0, "maj"), (2, "maj"), (7, "maj")]
    assert estimate_key(g_major) == (7, "major") == estimate_key_diatonic(g_major)
    a_minor = [(9, "min"), (2, "min"), (4, "7"), (9, "min"), (5, "maj"), (4, "7"), (9, "min")]
    assert estimate_key_diatonic(a_minor) == (9, "minor")


def test_ngrams_are_transposition_invariant():
    prog = [(0, "maj"), (7, "maj"), (9, "min"), (5, "maj")] * 2 + [(2, "min")]
    shifted = [((r + 5) % 12, q) for r, q in prog]
    assert ngrams(prog, 8) == ngrams(shifted, 8) and len(ngrams(prog, 8)) == 2
    assert merge([(0, "maj"), (0, "maj"), (7, "7")]) == [(0, "maj"), (7, "7")]


def test_chord_only_encoding_and_dataset(tmp_path):
    tok = Tokenizer(func_token=True, rhythm_cond=True, chord_only=True)
    ids, start = tok.encode_chord_only("major", "low", [[0, "maj"], [7, "7"]])
    names = [tok.vocab[i] for i in ids]
    assert names == ["BOS", "KEY_MAJ", "TENSION_LOW", "NOMELODY", "SEP",
                     "FUNC_T", "ROOT_0", "QUAL_maj", "FUNC_D", "ROOT_7", "QUAL_7", "EOS"]
    assert names[start - 1] == "SEP"
    rows = [{"song": "1", "section": "verse", "mode": "major", "tension": "low", "chords": [[0, "maj"], [5, "maj"]]},
            {"song": "2", "section": "chorus", "mode": "minor", "tension": "high", "chords": [[0, "min"], [7, "7"]]}]
    for split in ("train", "valid"):
        (tmp_path / f"{split}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    ds = PretrainDataset("train", tok, directory=tmp_path)
    assert len(ds) == 2 and ds[1][0] == tok.encode_chord_only("minor", "high", [[0, "min"], [7, "7"]])[0]
    again = PretrainDataset("train", tok, directory=tmp_path)  # 캐시에서 다시 읽기
    assert again[0] == ds[0] and again.lengths() == ds.lengths()
