"""생성 단계 멜로디 민감도 (2026-10-08).

`diag_shuffled - diag_real`(diagnostics.py)은 **teacher forcing**이라 자유 생성과 다르다.
이 프로젝트에서 손실 지표가 생성 품질을 잘못 예측한 전례가 여러 번 있다 (best vs last, 사전학습).
그래서 같은 윈도우에 **진짜 멜로디**와 **다른 곡 멜로디**를 주고 각각 생성해, 두 출력이 얼마나
다른지를 잰다. 조건(모드·Tension·리듬)·구간 경계·seed를 모두 고정하므로 **차이의 원인은 멜로디 하나**다.

실행: python -m harmony.sensitivity <체크포인트...> --greedy [--split valid16 --bars 16 --n 150]

**샘플링(T=1.0)으로는 측정이 불가능하다 (2026-10-08 실측).** 같은 멜로디에 seed만 바꿔도 출력이
0.68~0.76만큼 달라지는데(=`noise`) 천장(`gt`)이 0.90~0.92라 쓸 수 있는 폭이 0.15~0.21뿐이다.
비율의 신뢰구간이 [-2.09, 1.62]까지 벌어져 어떤 비교도 성립하지 않았다.
→ **`--greedy`(결정적 디코딩)로 잰다.** noise가 0이 되어 분모가 `gt`로 안정된다.
한계: greedy는 실사용(샘플링)과 다른 동작 모드다. "모델이 멜로디 정보를 갖고 있는가"는 재지만
"샘플링 출력이 멜로디에 따라 달라지는가"는 재지 못한다.

윈도우마다 세 값을 재고(진행 서열의 정규화 편집거리) 곡 단위 부트스트랩 CI와 함께 낸다:
- `noise` : 같은 멜로디, seed만 다름 → **바닥**. 샘플링 잡음이다.
- `swap`  : 멜로디만 다름, seed 동일 → **측정값**.
- `gt`    : 두 멜로디의 **정답** 진행끼리의 거리 → **천장**. 실제 음악이 멜로디에 따라 달라지는 정도.
- `ratio` = (swap - noise) / (gt - noise). **0이면 멜로디를 무시하고, 1이면 정답만큼 민감하다.**

`swap`만 보면 안 된다: 샘플링이 시끄러운 모델은 멜로디를 안 봐도 `swap`이 커진다. `noise`를 빼야
멜로디 때문에 달라진 몫이 남는다.

짝은 **같은 모드·같은 마디 수**에서 고른다 (조성 불일치가 아니라 멜로디 내용만 바꾸기 위함).
이 점이 `diagnostics.py`의 `shuffled`와 다르다 — 그쪽은 모드를 맞추지 않는다.
"""
import argparse
import json
import random
from pathlib import Path

from harmony.dataset import load_windows
from harmony.diversity import edit_distance, signature
from harmony.generate import Generator
from harmony.model import load_checkpoint, pick_device
from harmony.stats import mean_ci, song_of

ROOT = Path(__file__).resolve().parent.parent
COLUMNS = ["ratio", "swap", "noise", "gt"]


def pair_windows(windows, seed=0):
    """같은 모드끼리 짝을 지어 섞는다. 짝이 없으면(모드가 하나뿐) 전체에서 고른다."""
    rng = random.Random(seed)
    by_mode = {}
    for i, w in enumerate(windows):
        by_mode.setdefault(w["mode"], []).append(i)
    partner = [None] * len(windows)
    for idxs in by_mode.values():
        if len(idxs) < 2:
            continue
        order = list(idxs)
        rng.shuffle(order)
        shifted = order[1:] + order[:1]        # 한 칸 돌려서 자기 자신과 짝이 되지 않게 한다
        for a, b in zip(order, shifted):
            partner[a] = b
    return partner


def swapped(window, donor):
    """멜로디만 바꾼 윈도우. 조건·코드·구간 경계는 그대로 둔다 (단일 변수)."""
    return {**window, "melody": donor["melody"]}


def norm_edit(a, b):
    sa, sb = signature(a), signature(b)
    return edit_distance(sa, sb) / max(len(sa), len(sb), 1)


def measure(gen, windows, partner, seed=0, **kw):
    """윈도우별 (noise, swap, gt). 짝이 없는 윈도우는 제외한다.

    kw는 generate로 그대로 넘긴다 (temperature·top_p). greedy면 noise가 0으로 나와야 한다 —
    0이 아니면 디코딩이 결정적이지 않다는 뜻이므로 경고를 띄운다.
    """
    keep = [i for i, p in enumerate(partner) if p is not None]
    ws = [windows[i] for i in keep]
    donors = [windows[partner[i]] for i in keep]
    real_a = gen.generate(ws, seed=seed, **kw)
    real_b = gen.generate(ws, seed=seed + 1000, **kw)
    swap_a = gen.generate([swapped(w, d) for w, d in zip(ws, donors)], seed=seed, **kw)
    rows = []
    for w, d, ra, rb, sa in zip(ws, donors, real_a, real_b, swap_a):
        rows.append({"noise": norm_edit(ra, rb), "swap": norm_edit(ra, sa),
                     "gt": norm_edit(w, d), "song": song_of(w["id"])})
    return rows


def summarize(rows):
    songs = [r["song"] for r in rows]
    out = {}
    for k in ("noise", "swap", "gt"):
        out[k] = mean_ci([r[k] for r in rows], songs)
    ratios = [(r["swap"] - r["noise"]) / (r["gt"] - r["noise"])
              for r in rows if r["gt"] - r["noise"] > 1e-9]
    kept = [r["song"] for r in rows if r["gt"] - r["noise"] > 1e-9]
    out["ratio"] = mean_ci(ratios, kept) if len(ratios) > 1 else (float("nan"),) * 3
    out["n_ratio"] = len(ratios)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--split", default="valid16")
    p.add_argument("--bars", type=int, default=16)
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--greedy", action="store_true",
                   help="결정적 디코딩(거의 argmax)으로 잰다. noise가 0이 되어 분모가 gt로 안정된다")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if args.greedy:                 # 샘플링 변동이 멜로디 효과를 압도해서(2026-10-08) 기본 경로로 쓴다
        args.temperature, args.top_p = 0.02, 1.0

    windows = [w for w in load_windows(args.split) if w["n_bars"] == args.bars][:args.n]
    partner = pair_windows(windows, args.seed)
    device = pick_device()
    mode = "greedy" if args.greedy else f"T={args.temperature} top-p={args.top_p}"
    print(f"[{args.split}] {args.bars}마디 {len(windows)}개 | 짝 지어진 윈도우 "
          f"{sum(p is not None for p in partner)}개 | seed {args.seed} | {mode}")

    rows = {}
    for ckpt in args.checkpoints:
        model, tok = load_checkpoint(ckpt, device)
        gen = Generator(model, tok, device)
        rows[ckpt] = summarize(measure(gen, windows, partner, args.seed,
                                       temperature=args.temperature, top_p=args.top_p))
        if args.greedy and rows[ckpt]["noise"][0] > 1e-6:
            print(f"  경고: {ckpt}의 noise가 {rows[ckpt]['noise'][0]:.4f}로 0이 아니다 "
                  f"— 디코딩이 결정적이지 않다")

    width = max(len(k) for k in rows) + 2
    print()
    print(f"{'system':>{width}s}" + "".join(f"{c:>21s}" for c in COLUMNS))
    for name, r in rows.items():
        print(f"{name:>{width}s}" + "".join(f"{r[c][0]:9.3f} [{r[c][1]:.3f},{r[c][2]:.3f}]"
                                           for c in COLUMNS))
    print()
    print("ratio = (swap-noise)/(gt-noise). 0이면 멜로디를 무시, 1이면 정답만큼 민감.")
    if args.greedy:
        print("greedy이므로 noise는 0이어야 하고 ratio = swap/gt다.")
    print("숫자는 평균 [곡 단위 부트스트랩 95% CI].")

    out = ROOT / "results" / (args.out or f"sensitivity_{args.split}.json")
    out.write_text(json.dumps({"split": args.split, "bars": args.bars, "n": len(windows),
                               "seed": args.seed, "temperature": args.temperature, "top_p": args.top_p,
                               "greedy": args.greedy,
                               "rows": {n: {c: list(v) if isinstance(v, tuple) else v
                                            for c, v in r.items()} for n, r in rows.items()}},
                              indent=2))
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
