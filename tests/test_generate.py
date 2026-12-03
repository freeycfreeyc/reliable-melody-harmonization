"""생성기 테스트: 학습 안 된(무작위) tiny 모델로도 형식 제약과 충돌 제약이 지켜지는지 확인한다."""
import pytest
import torch

from harmony.dataset import PROCESSED, load_windows
from harmony.generate import Generator
from harmony.metrics import clash_counts
from harmony.model import build_model
from harmony.tokenizer import Tokenizer

pytestmark = pytest.mark.skipif(not (PROCESSED / "valid.jsonl").exists(), reason="전처리 결과 없음")


@pytest.fixture(scope="module", params=[(True, False), (False, False), (True, True), (True, False, True, True)],
                ids=["bar_index", "plain_bar", "bar_index_hint", "func_rhythm"])
def setup(request):
    torch.manual_seed(0)
    tok = Tokenizer(*request.param)
    gen = Generator(build_model(tok, "tiny").eval(), tok, torch.device("cpu"))
    return gen, load_windows("valid", 24)


def test_output_is_well_formed(setup):
    gen, windows = setup
    for w, p in zip(windows, gen.generate(windows, seed=1)):
        assert p["n_bars"] == w["n_bars"] and p["melody"] == w["melody"]
        onsets = [c[0] for c in p["chords"]]
        assert onsets == sorted(set(onsets))                     # 시간순, 중복 없음
        assert all(0 <= o < w["n_bars"] * 4 for o in onsets)     # 윈도우 안
        assert all(c[1] > 0 for c in p["chords"])


def test_hints_are_inserted(setup):
    gen, windows = setup
    for w, p in zip(windows[:6], gen.generate(windows[:6], seed=4, return_tokens=True)):
        toks = p["tokens"]
        for bar in range(w["n_bars"]):  # 각 마디 토큰 바로 뒤에 그 마디 힌트가 정확히 들어가야 한다
            k = toks.index(gen.tok.bar_token(bar)) if gen.tok.bar_index else \
                [i for i, t in enumerate(toks) if t == "BAR"][bar]
            hints = gen.tok.bar_hints(w["melody"], bar)
            assert toks[k + 1:k + 1 + len(hints)] == hints
        assert not any(t.startswith("HINT_") for t in toks) or gen.tok.melody_hint


def test_tension_override(setup):
    gen, windows = setup
    assert all(p["tension"] == "low" for p in gen.generate(windows, tension="low"))


def test_hold_penalty_reduces_long_holds(setup):
    from harmony.metrics import longest_hold
    gen, windows = setup
    # 벌점이 아주 크면 사실상 금지와 같아서, 첫 코드 이후 2마디를 넘는 지속이 없어야 한다
    assert all(longest_hold(p) <= 2 for p in gen.generate(windows, hold_penalty=1e4, seed=3))


def test_melody_reliance_runs(setup):
    from harmony.diagnostics import melody_reliance
    gen, windows = setup
    out = melody_reliance(gen.model, gen.tok, windows[:8], torch.device("cpu"))
    assert set(out) == {"real", "empty", "shuffled", "melody_gain"}


def test_chord_starts_with_melody(setup):
    """멜로디가 시작된 마디부터는 첫 음 위치(또는 그 이전)에 코드가 있어야 한다 (빈 시작 마디 금지)."""
    gen, windows = setup
    for w, p in zip(windows, gen.generate(windows, seed=5)):
        first_note = min(on for on, _d, _p in w["melody"])
        assert p["chords"] and p["chords"][0][0] <= first_note


def test_function_tokens_are_consistent(setup):
    """기능 토큰 모델: 생성된 FUNC와 그 뒤 근음의 기능이 일치해야 한다."""
    from harmony.music import FUNCTION
    gen, windows = setup
    if not gen.tok.func_token:
        return
    for w, p in zip(windows[:8], gen.generate(windows[:8], seed=7, return_tokens=True)):
        toks = p["tokens"]
        for i, t in enumerate(toks):
            if t.startswith("FUNC_"):
                assert FUNCTION[w["mode"]][int(toks[i + 1][5:])] == t[5:]


def test_rerank_selects_one_per_window(setup):
    from harmony.rerank import Reranker
    gen, windows = setup
    rr = Reranker(windows)
    preds = gen.generate(windows[:5], n_candidates=4, reranker=rr, seed=6)
    assert len(preds) == 5 and all("lm_score" in p for p in preds)
    assert [p["id"] for p in preds] == [w["id"] for w in windows[:5]]


def test_constrained_has_no_clashes(setup):
    gen, windows = setup
    clashes = sum(clash_counts(p)[0] for p in gen.generate(windows, constrained=True, seed=2))
    assert clashes == 0
