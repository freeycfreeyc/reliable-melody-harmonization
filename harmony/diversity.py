"""한 멜로디에 대한 조건부 다양성·품질 평가 (2026-10-03, 교수님 미팅 반영).

질문: "한 멜로디에 얼마나 다양하고, 듣기 좋은 코드 진행을 낼 수 있는가."
규칙 베이스라인은 결정적이라 이 축에서 구조적으로 1가지만 낸다 → 모델의 차별점이 드러나는 축이다.

실행: python -m harmony.diversity <체크포인트...> [--k 8 --n 150 --prior checkpoints/pre_func/last]

지표 (멜로디마다 K개를 샘플링해서 계산, 윈도우 평균):
- distinct   : 서로 다른 진행 수 / K (높을수록 다양)
- self_bleu  : 샘플끼리의 BLEU-3 평균 (낮을수록 다양). Texygen(Zhu et al. 2018)의 Self-BLEU.
               참조가 하나뿐인 BLEU는 정답이 여럿인 화성화에 쓰면 안 되지만(frame_acc와 같은 결함),
               Self-BLEU는 참조를 쓰지 않고 샘플 간 유사도만 재므로 다양성 지표로 타당하다.
- pair_dist  : 샘플 쌍의 정규화 편집거리 평균 (높을수록 다양). self_bleu 해석 보조.
- clash_rate : K개 평균. 우리 규칙이므로 순환 주의 (CLAUDE.md 0.7절 2번).
- PCS        : K개 평균.
- prior_nll  : Chordonomicon 사전학습 모델 아래의 코드당 NLL. "보편적이고 듣기 좋은 진행인가"의
               **외부 기준**이다. 우리 규칙과 독립이라 순환 논리를 피한다. 낮을수록 보편적.
- usable@P   : **핵심 지표.** 품질 컷을 통과한 '서로 다른' 진행 수 (0~K).
               "정답만큼 괜찮으면서 서로 다른 진행을 몇 개 낼 수 있나"를 센다.
               컷은 임의값이 아니라 **정답 코드의 분포에서 뽑는다**: clash는 P분위 이하,
               prior_nll은 **정답 분포의 가운데 P%를 덮는 양방향 띠**.
               prior_nll을 한쪽(이하)으로 하면 "관습적일수록 통과"가 되어 규칙 베이스라인이 정답을
               이기는 결함이 생긴다 (2026-10-03 확인). P=90(느슨)/75/50(엄격) 세 수준을 같이 본다.

모든 수치는 **곡 단위 부트스트랩 95% 신뢰구간**과 함께 낸다 (`harmony/stats.py`).
한 곡에서 윈도우가 여러 개 나오므로 윈도우 단위 리샘플링은 구간을 좁게 만든다.
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from harmony.baselines import rule_based
from harmony.dataset import load_windows
from harmony.generate import Generator
from harmony.metrics import clash_counts, pcs
from harmony.model import load_checkpoint, pick_device
from harmony.stats import mean_ci, song_of

ROOT = Path(__file__).resolve().parent.parent
COLUMNS = ["usable", "distinct", "self_bleu", "pair_dist", "clash_rate", "PCS", "prior_nll"]


def signature(w):
    """진행의 동일성 판정용 서열: (마디, 근음, 품질)."""
    return tuple((int(onset // 4), root, qual) for onset, _dur, root, qual in w["chords"])


def ngram_bleu(cand, refs, n_max=3):
    """참조 여러 개에 대한 BLEU-n (clipped precision의 기하평균 x brevity penalty)."""
    if not cand or not refs:
        return 0.0
    logs, used = 0.0, 0
    for n in range(1, n_max + 1):
        if len(cand) < n:
            break
        cg = Counter(tuple(cand[i:i + n]) for i in range(len(cand) - n + 1))
        best = Counter()
        for r in refs:
            rg = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
            for g, c in rg.items():
                best[g] = max(best[g], c)
        total = sum(cg.values())
        if total == 0:
            break
        hit = sum(min(c, best[g]) for g, c in cg.items())
        logs += math.log(max(hit, 1e-9) / total)
        used += 1
    if used == 0:
        return 0.0
    ref_len = min((len(r) for r in refs), key=lambda length: (abs(length - len(cand)), length))
    bp = math.exp(1 - ref_len / len(cand)) if len(cand) < ref_len else 1.0
    return bp * math.exp(logs / used)


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def quality(w):
    c, t = clash_counts(w)
    return (c / t if t else 0.0), pcs(w)


class PriorScorer:
    """Chordonomicon 사전학습 모델로 진행의 보편성을 잰다 (코드당 NLL)."""

    def __init__(self, checkpoint, device):
        self.model, self.tok = load_checkpoint(checkpoint, device)
        self.model.eval()
        self.device = device
        assert self.tok.chord_only, "사전학습(chord_only) 체크포인트여야 한다"
        self.content = set(self.tok.ids_with_prefix("ROOT_")) | set(self.tok.ids_with_prefix("QUAL_"))

    @torch.no_grad()
    def nll_per_chord(self, preds, modes, tensions, batch_size=64):
        out = []
        for s in range(0, len(preds), batch_size):
            chunk = list(zip(preds[s:s + batch_size], modes[s:s + batch_size], tensions[s:s + batch_size]))
            encoded = []
            for w, mode, tension in chunk:
                chords = [[r, q] for _o, _d, r, q in w["chords"]]
                encoded.append(self.tok.encode_chord_only(mode, tension, chords) if chords else None)
            real = [e for e in encoded if e]
            if not real:
                out += [float("nan")] * len(encoded)
                continue
            n = max(len(ids) for ids, _ in real)
            ids = torch.full((len(real), n), self.tok.pad_id, dtype=torch.long)
            att = torch.zeros_like(ids)
            tgt = torch.full_like(ids, -100)
            for b, (seq, start) in enumerate(real):
                ids[b, :len(seq)] = torch.tensor(seq)
                att[b, :len(seq)] = 1
                for k in range(start, len(seq)):
                    if seq[k] in self.content:
                        tgt[b, k] = seq[k]
            logits = self.model(input_ids=ids.to(self.device),
                                attention_mask=att.to(self.device)).logits[:, :-1].float()
            shifted = tgt[:, 1:].to(self.device)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), shifted.reshape(-1),
                                   ignore_index=-100, reduction="none").view(shifted.shape)
            per = (loss.sum(1) / (shifted != -100).sum(1).clamp(min=1)).tolist()
            it = iter(per)
            out += [next(it) if e else float("nan") for e in encoded]
        return out


def prior_target(prior, windows, limit=2000):
    """리랭커의 목표 prior_nll = TRAIN 정답의 중앙값.

    VALID로 튜닝하지 않기 위해 TRAIN 정답에서 뽑는다 (CLAUDE.md 작업 규칙).
    """
    ws = [w for w in windows if w["chords"]][:limit]
    vals = sorted(v for v in prior.nll_per_chord(ws, [w["mode"] for w in ws], [w["tension"] for w in ws])
                  if v == v)
    return vals[len(vals) // 2]


def per_window(samples, modes, tensions, prior):
    """samples[i] = 윈도우 i의 K개 예측 → 윈도우별 지표 dict 리스트.

    평균을 미리 내지 않고 윈도우 값을 보존한다 (곡 단위 부트스트랩 CI와 여러 컷 수준을 위해).
    """
    rows = []
    for i, ss in enumerate(samples):
        sigs = [signature(s) for s in ss]
        row = {"distinct": len(dict.fromkeys(sigs)) / len(sigs)}
        if len(sigs) > 1:
            bl = [ngram_bleu(list(sigs[j]), [list(x) for x in sigs[:j] + sigs[j + 1:]])
                  for j in range(len(sigs))]
            row["self_bleu"] = sum(bl) / len(bl)
            total = count = 0
            for a in range(len(sigs)):
                for b in range(a + 1, len(sigs)):
                    total += edit_distance(sigs[a], sigs[b]) / max(len(sigs[a]), len(sigs[b]), 1)
                    count += 1
            row["pair_dist"] = total / count
        else:
            row["self_bleu"] = 1.0
            row["pair_dist"] = 0.0
        qs = [quality(s) for s in ss]
        row["clash_rate"] = sum(c for c, _ in qs) / len(qs)
        row["PCS"] = sum(v for _, v in qs) / len(qs)
        nlls = (prior.nll_per_chord(ss, [modes[i]] * len(ss), [tensions[i]] * len(ss))
                if prior else [float("nan")] * len(ss))
        finite = [n for n in nlls if n == n]
        row["prior_nll"] = sum(finite) / len(finite) if finite else float("nan")
        row["_samples"] = [(sg, c, nl) for sg, (c, _), nl in zip(sigs, qs, nlls)]
        rows.append(row)
    return rows


def usable_at(rows, cut_clash, nll_band):
    """컷을 통과한 '서로 다른' 진행 수 (윈도우별).

    clash는 한쪽(<=컷): 충돌이 적은 것은 실제로 더 좋다 (H1의 신뢰성 목표).
    prior_nll은 **양방향 띠**(lo<=nll<=hi): 한쪽으로 하면 "관습적일수록 통과"가 되어
    규칙 베이스라인이 정답을 이기는 결함이 생긴다 (2026-10-03 발견, 12절).
    """
    lo, hi = nll_band
    return [len({sg for sg, c, nl in r["_samples"]
                 if c <= cut_clash and (nl != nl or lo <= nl <= hi)}) for r in rows]


def summarize(samples, modes, tensions, prior, cut_clash, cut_nll):
    """윈도우 평균 dict (단위 테스트·간단 사용용)."""
    rows = per_window(samples, modes, tensions, prior)
    out = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0] if not k.startswith("_")}
    u = usable_at(rows, cut_clash, cut_nll)
    out["usable"] = sum(u) / len(u)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="*")
    p.add_argument("--k", type=int, default=8, help="멜로디당 샘플 수")
    p.add_argument("--n", type=int, default=150, help="윈도우 수")
    p.add_argument("--split", default="valid")
    p.add_argument("--bars", type=int, default=8, help="이 길이의 윈도우만 쓴다 (valid16이면 16)")
    p.add_argument("--prior", default="checkpoints/pre_func/last", help="보편성 채점용 사전학습 체크포인트")
    p.add_argument("--candidates", type=int, default=1, help=">1이면 리랭킹을 적용한다 (다양성 비용 측정용)")
    p.add_argument("--w-lm", type=float, default=0.0)
    p.add_argument("--w-fit", type=float, default=1.0)
    p.add_argument("--w-clash", type=float, default=1.0)
    p.add_argument("--w-prog", type=float, default=0.0)
    p.add_argument("--w-prior", type=float, default=0.0, help="양방향 prior 항 가중치 (0이면 끔)")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--constrained", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    windows = [w for w in load_windows(args.split) if w["n_bars"] == args.bars][:args.n]
    modes = [w["mode"] for w in windows]
    tensions = [w["tension"] for w in windows]
    device = pick_device()
    prior = PriorScorer(args.prior, device) if args.prior else None

    songs = [song_of(w["id"]) for w in windows]
    gt_quality = [quality(w) for w in windows]
    gt_nll = prior.nll_per_chord(windows, modes, tensions) if prior else [float("nan")] * len(windows)

    def quantile(xs, q):
        vals = sorted(x for x in xs if x == x)
        return vals[int(q * (len(vals) - 1))] if vals else float("nan")

    # 품질 컷을 정답 분포에서 뽑는다 (느슨 -> 엄격).
    # clash는 상한 하나, prior_nll은 정답 분포의 가운데 P%를 덮는 양방향 띠.
    cuts = {}
    for q in (0.9, 0.75, 0.5):
        tail = (1 - q) / 2
        cuts[int(q * 100)] = (quantile([c for c, _ in gt_quality], q),
                              (quantile(gt_nll, tail), quantile(gt_nll, 1 - tail)))
    print(f"[{args.split}] {args.bars}마디 {len(windows)}개 (곡 {len(set(songs))}개) | K={args.k} | "
          f"리랭킹 {args.candidates} | T={args.temperature} top-p={args.top_p} | 충돌제약 {args.constrained}")
    for pct, (cc, (lo, hi)) in cuts.items():
        print(f"  품질 컷 @{pct}: clash<={cc:.4f}, prior_nll {lo:.4f}~{hi:.4f} (정답 분포 가운데 {pct}%)")

    reranker = None
    if args.candidates > 1:
        from harmony.rerank import Reranker
        train = load_windows("train")
        target = prior_target(prior, train) if (args.w_prior and prior) else None
        if target is not None:
            print(f"  리랭커 prior 목표값 (TRAIN 정답 중앙값): {target:.4f}, 가중치 {args.w_prior}")
        reranker = Reranker(train, w_lm=args.w_lm, w_fit=args.w_fit, w_clash=args.w_clash,
                            w_prog=args.w_prog, w_prior=args.w_prior, prior=prior, prior_target=target)

    raw = {"ground_truth": per_window([[w] for w in windows], modes, tensions, prior),
           "rule": per_window([[rule_based(w)] * args.k for w in windows], modes, tensions, prior)}
    for ckpt in args.checkpoints:
        model, tok = load_checkpoint(ckpt, device)
        gen = Generator(model, tok, device)
        runs = [gen.generate(windows, seed=s, temperature=args.temperature, top_p=args.top_p,
                             constrained=args.constrained, n_candidates=args.candidates,
                             reranker=reranker) for s in range(args.k)]
        raw[ckpt] = per_window([[runs[s][i] for s in range(args.k)] for i in range(len(windows))],
                               modes, tensions, prior)

    columns = [f"usable@{p}" for p in cuts] + COLUMNS[1:]
    rows = {}
    for name, rws in raw.items():
        r = {}
        for pct, (cc, band) in cuts.items():
            r[f"usable@{pct}"] = mean_ci(usable_at(rws, cc, band), songs)
        for c in COLUMNS[1:]:
            if name == "ground_truth" and c in ("distinct", "self_bleu", "pair_dist"):
                r[c] = (float("nan"),) * 3      # 진행이 하나뿐이라 정의되지 않는다
            else:
                r[c] = mean_ci([x[c] for x in rws], songs)
        rows[name] = r

    width = max(len(k) for k in rows) + 2
    print()
    print(f"{'system':>{width}s}" + "".join(f"{c:>21s}" for c in columns))
    for name, r in rows.items():
        print(f"{name:>{width}s}" + "".join(f"{r[c][0]:9.3f} [{r[c][1]:.3f},{r[c][2]:.3f}]" for c in columns))
    print()
    print("숫자는 평균 [곡 단위 부트스트랩 95% CI]. 두 구간이 겹치지 않으면 차이가 유의하다고 본다.")

    out = ROOT / "results" / (args.out or f"diversity_{args.split}.json")
    out.write_text(json.dumps({"k": args.k, "n": len(windows), "songs": len(set(songs)),
                               "cuts": {str(k): v for k, v in cuts.items()},
                               "candidates": args.candidates, "temperature": args.temperature,
                               "top_p": args.top_p, "constrained": args.constrained,
                               "weights": {"lm": args.w_lm, "fit": args.w_fit, "clash": args.w_clash,
                                           "prog": args.w_prog, "prior": args.w_prior},
                               "rows": {n: {c: list(v) for c, v in r.items()} for n, r in rows.items()},
                               "raw": {n: [[[str(hash(sg)), c, nl] for sg, c, nl in w["_samples"]]
                                           for w in rws] for n, rws in raw.items()}},
                              indent=2))
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
