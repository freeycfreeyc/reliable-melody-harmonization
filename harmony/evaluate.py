"""시스템별 지표 계산.

실행:
  python -m harmony.evaluate --split test                                   # 정답, 규칙 베이스라인
  python -m harmony.evaluate --split test --checkpoint checkpoints/base/best # + 모델 (무제약, 충돌 제약)
  (--limit N: 앞 N개 윈도우만, 빠른 확인용)
출력: 표준 출력 표 + results/<split>_metrics.json (--out으로 파일 이름 변경 가능)

- ground_truth: 데이터의 정답 코드
- rule: 규칙 기반 베이스라인
- gpt: 학습된 모델 (제약 없음)
- gpt_constrained: + 충돌 제약 디코딩
- gpt_hold: + 지속 벌점 (화성 정체 완화, --hold-penalty λ)
- gpt_both: 충돌 제약 + 지속 벌점
- gpt_rerank / gpt_rerank_constrained: 후보 N개 중 리랭커가 고른 것 (--candidates N>1일 때만)
모델 시스템은 조건 충실도 실험(swap)도 한다. 같은 멜로디에 Tension을 모두 High로, 모두 Low로 강제해 생성하고
텐션 비율 차이(swap_gap)를 잰다.
"""
import argparse
import json
from pathlib import Path

from harmony.baselines import rule_based
from harmony.dataset import load_windows
from harmony.metrics import evaluate, tension_ratio

ROOT = Path(__file__).resolve().parent.parent
COLUMNS = ["func_tvd", "d_to_t", "clash_rate", "tension_high", "tension_low", "fidelity_gap", "swap_gap",
           "CHE", "CC", "CTD", "CTnCTR", "PCS", "MCTD", "chords_per_bar", "static_bars", "long_hold", "frame_acc"]


def base_systems():
    """이름 → (윈도우 리스트, tension 강제값 또는 None) → 예측 윈도우 리스트."""
    return {
        "ground_truth": lambda ws, tension=None: ws,
        "rule": lambda ws, tension=None: [rule_based(w) for w in ws],
    }


def model_systems(checkpoint, seed=0, hold_penalty=2.0, candidates=1, w_prior=0.0,
                  prior_ckpt="checkpoints/pre_func/last"):
    """candidates>1이면 리랭킹 시스템도 만든다. w_prior>0이면 gpt_rerank_prior가 추가된다."""
    from harmony.generate import Generator
    from harmony.model import load_checkpoint, pick_device

    device = pick_device()
    gen = Generator(*load_checkpoint(checkpoint, device), device)
    reranker = reranker_prior = None
    if candidates > 1:
        from harmony.rerank import Reranker
        train = load_windows("train")
        reranker = Reranker(train)
        if w_prior:
            from harmony.diversity import PriorScorer, prior_target
            scorer = PriorScorer(prior_ckpt, device)
            reranker_prior = Reranker(train, w_prior=w_prior, prior=scorer,
                                      prior_target=prior_target(scorer, train))

    def system(constrained, penalty, n=1, rr=None):
        return lambda ws, tension=None: gen.generate(ws, tension=tension, constrained=constrained,
                                                     hold_penalty=penalty, seed=seed,
                                                     n_candidates=n, reranker=rr or reranker)
    systems = {
        "gpt": system(False, 0.0),
        "gpt_constrained": system(True, 0.0),
        "gpt_hold": system(False, hold_penalty),
        "gpt_both": system(True, hold_penalty),
    }
    if candidates > 1:
        systems["gpt_rerank"] = system(False, 0.0, candidates)
        systems["gpt_rerank_constrained"] = system(True, 0.0, candidates)
        if reranker_prior is not None:
            systems["gpt_rerank_prior"] = system(False, 0.0, candidates, rr=reranker_prior)
    return systems


def mean_tension(preds):
    return sum(tension_ratio(p) for p in preds) / len(preds)


def run(windows, system, swap):
    preds = system(windows)
    out = evaluate(preds, windows)
    # 정답 라벨이 High/Low인 윈도우에서의 텐션 비율 (라벨 조건으로 생성)
    for label in ("high", "low"):
        out[f"tension_{label}"] = mean_tension([p for p, w in zip(preds, windows) if w["tension"] == label])
    out["fidelity_gap"] = out["tension_high"] - out["tension_low"]
    if swap:  # 같은 멜로디에 조건만 바꿔 생성
        out["swap_high"] = mean_tension(system(windows, "high"))
        out["swap_low"] = mean_tension(system(windows, "low"))
        out["swap_gap"] = out["swap_high"] - out["swap_low"]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["train", "valid", "test"])
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--systems", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hold-penalty", type=float, default=2.0, help="gpt_hold·gpt_both의 지속 벌점 λ")
    parser.add_argument("--candidates", type=int, default=1, help=">1이면 gpt_rerank 시스템 추가 (후보 수)")
    parser.add_argument("--out", default=None, help="결과 JSON 파일 이름 (results/ 아래)")
    args = parser.parse_args()

    systems = base_systems()
    if args.checkpoint:
        systems.update(model_systems(args.checkpoint, args.seed, args.hold_penalty, args.candidates))
    names = args.systems or list(systems)
    windows = load_windows(args.split, args.limit)
    results = {n: run(windows, systems[n], swap=n.startswith("gpt")) for n in names}

    print(f"[{args.split}] 윈도우 {len(windows):,}개" + (f" | 체크포인트 {args.checkpoint}" if args.checkpoint else ""))
    print(f"{'system':>16} " + " ".join(f"{c:>12}" for c in COLUMNS))
    for name, r in results.items():
        print(f"{name:>16} " + " ".join(f"{r[c]:12.4f}" if c in r else f"{'-':>12}" for c in COLUMNS))

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    fname = args.out or f"{args.split}_metrics.json"
    (out_dir / fname).write_text(json.dumps(
        {"split": args.split, "n_windows": len(windows), "checkpoint": args.checkpoint,
         "hold_penalty": args.hold_penalty, "results": results}, indent=2))


if __name__ == "__main__":
    main()
