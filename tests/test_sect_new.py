"""SECT_NEW 토큰 테스트 (2026-10-06).

SECT는 "주석이 끊긴 이음새이니 진짜 진행으로 믿지 말라"는 경고고,
SECT_NEW는 "여기서 음악이 바뀐다"는 정보다. 의미가 반대이므로 토큰을 분리한다.
"""
from harmony.tokenizer import Tokenizer, sect_new_bars


def win(n_bars=8, boundaries=(), section_starts=()):
    return {"n_bars": n_bars, "mode": "major", "tension": "low",
            "melody": [(float(b * 4), 1.0, 60) for b in range(n_bars)],
            "chords": [[float(b * 4), 4.0, 0, "maj"] for b in range(n_bars)],
            "boundaries": list(boundaries), "section_starts": list(section_starts)}


def names(tok, window):
    ids, _ = tok.encode(window)
    return [tok.vocab[i] for i in ids]


def test_sect_new_bars_excludes_jumps():
    w = win(section_starts=[2, 4, 6], boundaries=[4])
    assert sect_new_bars(w) == {2, 6}


def test_sect_new_bars_handles_missing_fields():
    assert sect_new_bars({"n_bars": 8}) == set()
    assert sect_new_bars({"section_starts": None, "boundaries": None}) == set()


def test_token_only_exists_when_enabled():
    assert "SECT_NEW" in Tokenizer(sect_token=True, sect_new=True).id
    assert "SECT_NEW" not in Tokenizer(sect_token=True).id
    assert "SECT" not in Tokenizer(sect_new=True).id


def test_sect_new_emitted_at_continuous_transitions():
    tok = Tokenizer(sect_token=True, sect_new=True)
    toks = names(tok, win(section_starts=[2], boundaries=[]))
    assert "SECT_NEW" in toks and "SECT" not in toks


def test_jump_wins_over_section_start_on_same_bar():
    """같은 마디가 둘 다에 해당하면 SECT(경고)가 우선한다."""
    tok = Tokenizer(sect_token=True, sect_new=True)
    toks = names(tok, win(section_starts=[4], boundaries=[4]))
    assert "SECT" in toks and "SECT_NEW" not in toks


def test_both_tokens_appear_when_both_kinds_exist():
    tok = Tokenizer(sect_token=True, sect_new=True)
    toks = names(tok, win(section_starts=[2, 4], boundaries=[4]))
    assert toks.count("SECT") == 2 and toks.count("SECT_NEW") == 2   # 멜로디 쪽 + 코드 쪽


def test_sect_new_is_input_only():
    tok = Tokenizer(sect_token=True, sect_new=True)
    assert tok.id["SECT_NEW"] in tok.no_loss_ids
    assert tok.id["SECT"] in tok.no_loss_ids


def test_sect_new_follows_bar_token():
    tok = Tokenizer(sect_token=True, sect_new=True, bar_index=True)
    toks = names(tok, win(section_starts=[2]))
    i = toks.index("SECT_NEW")
    assert toks[i - 1] == "BAR_3"            # 0부터 세는 2번 마디 = BAR_3


def test_disabled_flag_emits_nothing():
    tok = Tokenizer(sect_token=True, sect_new=False)
    assert "SECT_NEW" not in names(tok, win(section_starts=[2]))


def test_config_roundtrip(tmp_path):
    tok = Tokenizer(sect_token=True, sect_new=True, melody_hint=True, max_bars=32)
    tok.save(tmp_path)
    assert Tokenizer.load(tmp_path).config() == tok.config()


def test_old_config_without_sect_new_still_loads(tmp_path):
    """예전 체크포인트는 sect_new 키가 없다 — 기본값 False로 읽혀야 한다."""
    (tmp_path / "tokenizer_config.json").write_text(
        '{"bar_index": true, "melody_hint": true, "sect_token": true, "max_bars": 32}')
    tok = Tokenizer.load(tmp_path)
    assert tok.sect_new is False
    assert tok.sect_token is True
