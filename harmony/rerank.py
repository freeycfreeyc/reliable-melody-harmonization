"""여러 개 생성 후 고르기 (sample-and-rerank).

한 멜로디에 코드 진행 후보를 N개 샘플링하고, 아래 점수의 가중합이 가장 높은 후보를 고른다.
- lm: 모델 확신도 (코드 내용 토큰의 평균 로그확률, Generator가 붙이는 lm_score)
- fit: 멜로디 음길이 중 코드 구성음에 해당하는 비율
- clash: 강박 충돌 비율 (harmony.metrics.is_clash). 빼는 점수
- prior: 코드 진행 보편성. Chordonomicon 사전학습 모델의 코드당 NLL이 **목표값(TRAIN 정답 중앙값)에서
  얼마나 먼지**에 감점 = -|nll - target|. **양방향**이라는 점이 중요하다 (2026-10-03):
  "낮을수록 좋다"로 쓰면 규칙 베이스라인 쪽(가장 관습적)으로 끌려가고, lm 가중치가 정체를 악화시킨 것과
  같은 함정에 빠진다. 실측에서 가장 보편적인 것은 규칙(0.353)이고 정답은 0.477로 가장 덜 보편적이다.
  멜로디를 보는 모델이 후보를 제안하고 진행 사전지식이 고르는 구조라, 사전학습을 생성기에 넣었을 때처럼
  사전지식이 멜로디 조건화를 밀어내지 못한다 (12절 H4 참조).
- prog: 진행 논리. 학습 데이터에서 센 화성 기능 전이의 PMI = log P(다음|이전) − log P(다음)의 평균.
  "흔한 전이"가 아니라 "특징적인 전이"(D→T 같은 해결)에 가점을 준다. 전이가 없으면 0(중립).

기본 가중치는 fit=1, clash=1, lm=0, prog=0이다 (2026-10-02, 1에폭 모델 VALID 200윈도우 실험):
- lm(모델 확신도)만 쓰면 정체가 심해진다 (3마디 이상 지속 40%→62%). 확률이 가장 높은 진행은 "안전하게 끄는"
  진행이다 (텍스트 생성의 neural text degeneration과 같은 현상).
- 전이 확률의 평균(PMI 이전 버전)은 코드가 적은 후보가 최고점을 받는 결함이 있었다 → PMI로 수정.
- fit만 써도 충돌·협화도가 좋아지면서 다양성과 화성 리듬이 유지되고 정체도 줄었다 (40%→33%).

주의 (CLAUDE.md 0.7절 2번): clash·prog는 평가 지표와 같은 규칙을 쓰므로, 리랭킹 후 그 지표가 좋아지는 것은
부분적으로 자명하다. 효과는 청취와 규칙 밖 지표(frame_acc, CHE, 화성 리듬 등)로도 확인한다.
"""
import math
from collections import Counter

from harmony.metrics import chord_at, clash_counts
from harmony.music import chord_tones, function_of

FUNCS = ("T", "S", "D")


def chord_tone_ratio(w):
    """멜로디 음길이 중 그때 울리는 코드의 구성음인 비율."""
    on = total = 0.0
    for onset, dur, pitch in w["melody"]:
        c = chord_at(w["chords"], onset)
        if c is None:
            continue
        total += dur
        on += dur * (pitch % 12 in chord_tones(*c))
    return on / total if total else 0.0


class Reranker:
    def __init__(self, train_windows, w_lm=0.0, w_fit=1.0, w_clash=1.0, w_prog=0.0,
                 w_prior=0.0, prior=None, prior_target=None):
        """prior: `nll_per_chord(preds, modes, tensions)`를 가진 채점기 (harmony.diversity.PriorScorer).

        prior_target: 목표 prior_nll (보통 TRAIN 정답의 중앙값). w_prior>0이면 둘 다 필요하다.
        """
        self.weights = dict(lm=w_lm, fit=w_fit, clash=w_clash, prog=w_prog, prior=w_prior)
        self.prior, self.prior_target = prior, prior_target
        if w_prior:
            assert prior is not None and prior_target is not None, "w_prior>0이면 prior와 prior_target이 필요하다"
        counts = Counter()
        for w in train_windows:
            fs = [function_of(r, w["mode"]) for _, _, r, _ in w["chords"]]
            counts.update((w["mode"], a, b) for a, b in zip(fs, fs[1:]))
        # 모드별 PMI(a→b) = log P(b|a) − log P(b), add-1 평활
        self.pmi = {}
        for mode in ("major", "minor"):
            total = sum(counts[(mode, a, b)] + 1 for a in FUNCS for b in FUNCS)
            p_next = {b: sum(counts[(mode, a, b)] + 1 for a in FUNCS) / total for b in FUNCS}
            for a in FUNCS:
                row = sum(counts[(mode, a, b)] + 1 for b in FUNCS)
                for b in FUNCS:
                    self.pmi[(mode, a, b)] = math.log((counts[(mode, a, b)] + 1) / row) - math.log(p_next[b])

    def annotate(self, preds):
        """후보 전체의 prior_nll을 한 번에 채점해 각 예측에 붙인다 (모델 호출을 배치로 묶기 위함)."""
        if not self.weights["prior"] or self.prior is None:
            return preds
        nlls = self.prior.nll_per_chord(preds, [p["mode"] for p in preds], [p["tension"] for p in preds])
        for p, nll in zip(preds, nlls):
            p["prior_nll"] = nll
        return preds

    def features(self, pred):
        fs = [function_of(r, pred["mode"]) for _, _, r, _ in pred["chords"]]
        trans = [self.pmi[(pred["mode"], a, b)] for a, b in zip(fs, fs[1:])]
        clashes, strong = clash_counts(pred)
        nll = pred.get("prior_nll")
        # 양방향: 목표(정답 중앙값)에서 멀수록 감점. 너무 뻔한 것도 너무 괴상한 것도 벌점.
        prior = -abs(nll - self.prior_target) if (nll is not None and nll == nll
                                                 and self.prior_target is not None) else 0.0
        return {"lm": pred.get("lm_score", 0.0), "fit": chord_tone_ratio(pred),
                "clash": clashes / strong if strong else 0.0,
                "prog": sum(trans) / len(trans) if trans else 0.0, "prior": prior}

    def score(self, pred):
        f = self.features(pred)
        w = self.weights
        return (w["lm"] * f["lm"] + w["fit"] * f["fit"] - w["clash"] * f["clash"]
                + w["prog"] * f["prog"] + w["prior"] * f["prior"])

    def select(self, candidates):
        return max(candidates, key=self.score)
