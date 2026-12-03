"""체크포인트 여러 개를 같은 윈도우·같은 설정으로 비교한다 (모델 설계 비교용, 기본은 VALID).

실행: python -m harmony.compare checkpoints/a/best checkpoints/b/best [--split valid --n 400 --hold-penalty 0]
      긴 문맥 평가: --split valid16 --bars 16  /  --split valid32 --bars 32 (harmony.preprocess_long 출력)
출력: 표준 출력 표 + results/compare_<split>.json

지표: 멜로디 의존도(melody_gain, 클수록 멜로디를 참고), 진행 논리(func_tvd·bigram_tvd·d_to_t·cadence),
rhythm_gap(리듬 조건 모델만: fast와 slow를 줬을 때 마디당 코드 수 차이), repeat_cons(같은 멜로디 마디에 같은 코드),
tempo_cpb_err(템포 조건 + 리듬 UNK 모델만: 리듬을 지정하지 않았을 때 템포 구간별 마디당 코드 수가 정답과 다른 정도,
낮을수록 템포에 맞는 화성 리듬), 3마디 이상 지속(long_hold), 마디당 코드 수,
충돌률, CHE, PCS, CTnCTR, MCTD, frame_acc, swap_gap(조건 충실도). 정답 코드도 기준선으로 함께 출력한다.
"""
import argparse
import json
from pathlib import Path

from harmony.baselines import rule_based
from harmony.dataset import load_windows
from harmony.diagnostics import melody_reliance
from harmony.generate import Generator, split_window
from harmony.metrics import chords_per_bar, evaluate, tension_ratio
from harmony.model import load_checkpoint, pick_device
from harmony.stats import mean_ci, ratio_ci, song_of

ROOT = Path(__file__).resolve().parent.parent
COLUMNS = ["melody_gain", "func_tvd", "cadence", "repeat_cons", "contrast", "switch_at_sect",
           "long_hold", "chords_per_bar",
           "clash_rate", "CHE", "PCS", "MCTD", "frame_acc", "swap_gap", "rhythm_gap", "tempo_cpb_err"]


def tempo_cpb_table(preds, windows):
    """템포 구간별 평균 마디당 코드 수 {slow/mid/fast: (값, 개수)} (BPM 없는 윈도우 제외)."""
    from harmony.tokenizer import tempo_label
    groups = {}
    for p, w in zip(preds, windows):
        t = tempo_label(w.get("bpm"))
        if t != "unk":
            groups.setdefault(t, []).append(chords_per_bar(p))
    return {t: (sum(v) / len(v), len(v)) for t, v in groups.items()}


CI_RATIO = {"clash_rate": "clash_counts", "repeat_cons": "repeat_counts"}
CI_MEAN = ["CHE", "PCS", "MCTD", "chords_per_bar", "long_hold", "frame_acc"]


def confidence(preds, refs, songs):
    """주요 지표의 곡 단위 부트스트랩 95% CI. 비율 지표는 분자/분모를, 나머지는 윈도우 값을 쓴다."""
    from harmony.metrics import che, chords_per_bar as cpb, clash_counts, frame_accuracy,         longest_hold, mctd, pcs, repeat_counts, LONG_HOLD_BARS
    out = {}
    for name, fn in (("clash_rate", clash_counts), ("repeat_cons", repeat_counts)):
        pairs = [fn(w) for w in preds]
        out[name] = ratio_ci([a for a, _ in pairs], [b for _, b in pairs], songs)
    macro = {"CHE": che, "PCS": pcs, "MCTD": mctd, "chords_per_bar": cpb,
             "long_hold": lambda w: float(longest_hold(w) >= LONG_HOLD_BARS)}
    for name, fn in macro.items():
        out[name] = mean_ci([fn(w) for w in preds], songs)[1:]
    out["frame_acc"] = mean_ci([frame_accuracy(p, r) for p, r in zip(preds, refs)], songs)[1:]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--split", default="valid")
    p.add_argument("--n", type=int, default=400, help="윈도우 수")
    p.add_argument("--bars", type=int, default=8, help="이 길이의 윈도우만 쓴다 (valid16이면 16, valid32면 32)")
    p.add_argument("--hold-penalty", type=float, default=0.0)
    p.add_argument("--constrained", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--candidates", type=int, default=1, help=">1이면 후보 N개 중 리랭커가 고른다")
    p.add_argument("--w-lm", type=float, default=0.0)
    p.add_argument("--w-fit", type=float, default=1.0)
    p.add_argument("--w-clash", type=float, default=1.0)
    p.add_argument("--w-prog", type=float, default=0.0)
    p.add_argument("--ci", action="store_true",
                   help="주요 지표에 곡 단위 부트스트랩 95%% CI를 붙여 따로 출력한다")
    args = p.parse_args()

    windows = [w for w in load_windows(args.split) if w["n_bars"] == args.bars][:args.n]
    device = pick_device()
    reranker = None
    if args.candidates > 1:
        from harmony.rerank import Reranker
        reranker = Reranker(load_windows("train"), args.w_lm, args.w_fit, args.w_clash, args.w_prog)
    songs = [song_of(w["id"]) for w in windows]
    preds_of = {"ground_truth": windows, "rule": [rule_based(w) for w in windows]}
    rows = {k: evaluate(v, windows) for k, v in preds_of.items()}
    for ckpt in args.checkpoints:
        model, tok = load_checkpoint(ckpt, device)
        gen = Generator(model, tok, device)
        kw = dict(constrained=args.constrained, hold_penalty=args.hold_penalty, seed=args.seed,
                  n_candidates=args.candidates, reranker=reranker,
                  temperature=args.temperature, top_p=args.top_p)
        preds = gen.generate(windows, **kw)
        preds_of[ckpt] = preds
        r = evaluate(preds, windows)
        limit = tok.max_bars if tok.bar_index else 99
        diag = windows if all(w["n_bars"] <= limit for w in windows) else \
            [p for w in windows for p in split_window(w, limit)]   # 짧은 모델: 조각 단위로 진단
        r.update(melody_reliance(model, tok, diag, device))
        hi = gen.generate(windows, tension="high", **kw)
        lo = gen.generate(windows, tension="low", **kw)
        r["swap_gap"] = (sum(map(tension_ratio, hi)) - sum(map(tension_ratio, lo))) / len(windows)
        if tok.rhythm_cond:  # 같은 멜로디에 fast / slow를 줬을 때 마디당 코드 수 차이
            fast = gen.generate(windows, rhythm="fast", **kw)
            slow = gen.generate(windows, rhythm="slow", **kw)
            r["rhythm_gap"] = (sum(map(chords_per_bar, fast)) - sum(map(chords_per_bar, slow))) / len(windows)
        if tok.tempo_cond and tok.rhythm_unk:  # 리듬을 지정하지 않으면 템포에 맞는 화성 리듬을 내는가
            unk = gen.generate(windows, rhythm="unk", **kw)
            gen_t, gt_t = tempo_cpb_table(unk, windows), tempo_cpb_table(windows, windows)
            total = sum(n for _, n in gt_t.values())
            r["tempo_cpb_err"] = sum(abs(gen_t[t][0] - v) * n for t, (v, n) in gt_t.items()) / total
            r["tempo_cpb_table"] = {t: {"gen": gen_t[t][0], "gt": gt_t[t][0], "n": gt_t[t][1]} for t in gt_t}
        rows[ckpt] = r

    print(f"[{args.split}] {args.bars}마디 윈도우 {len(windows)}개 | hold_penalty {args.hold_penalty} | 충돌 제약 {args.constrained}"
          f" | 후보 {args.candidates}")
    width = max(map(len, rows))
    print(" " * width + " " + " ".join(f"{c:>14}" for c in COLUMNS))
    for name, r in rows.items():
        print(f"{name:>{width}} " + " ".join(f"{r[c]:14.4f}" if c in r else f"{'-':>14}" for c in COLUMNS))
    if args.ci:
        print()
        print("곡 단위 부트스트랩 95% CI (두 구간이 겹치지 않으면 차이가 유의하다고 본다)")
        names = list(CI_RATIO) + CI_MEAN
        print(" " * width + " " + " ".join(f"{c:>22}" for c in names))
        for name, pr in preds_of.items():
            ci = confidence(pr, windows, songs)
            cells = []
            for c in names:
                lo, hi = ci.get(c, (float("nan"),) * 2)
                v = rows[name].get(c)
                cells.append(f"{v:8.3f} [{lo:.3f},{hi:.3f}]" if isinstance(v, (int, float)) else f"{'-':>22}")
            print(f"{name:>{width}} " + " ".join(cells))
    (ROOT / "results").mkdir(exist_ok=True)
    for name, r in rows.items():
        if "tempo_cpb_table" in r:
            print(f"  {name} 리듬 UNK일 때 템포별 마디당 코드 (생성 / 정답): " + ", ".join(
                f"{t} {v['gen']:.2f}/{v['gt']:.2f}" for t, v in r["tempo_cpb_table"].items()))
    (ROOT / f"results/compare_{args.split}.json").write_text(json.dumps({"args": vars(args), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
