"""샘플 윈도우를 시스템별 MIDI로 내보내 DAW에서 들어 보기 위한 스크립트.

실행: python -m harmony.export --n 6 [--checkpoint checkpoints/<run>/best] [--split valid]
개발 중 청취는 VALID로만 한다. TEST는 최종 평가 때만 쓴다 (CLAUDE.md 작업 규칙).
출력: outputs/midi/<번호>_<id>_<system>.mid  (+ outputs/midi/index.txt: 코드 심볼 목록)
"""
import argparse
import json
import random
from pathlib import Path

from harmony.evaluate import base_systems, model_systems
from harmony.midi_io import window_to_midi
from harmony.music import chord_name

ROOT = Path(__file__).resolve().parent.parent


def chord_line(window):
    bars = [[] for _ in range(window["n_bars"])]
    for onset, _dur, root, quality in window["chords"]:
        bars[int(onset // 4)].append(chord_name(root, quality))
    return "| " + " | ".join(" ".join(b) or "-" for b in bars) + " |"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="valid")
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--hold-penalty", type=float, default=2.0)
    parser.add_argument("--candidates", type=int, default=1, help=">1이면 gpt_rerank 샘플도 내보낸다")
    parser.add_argument("--w-prior", type=float, default=0.0,
                        help=">0이면 gpt_rerank_prior(양방향 prior 항) 샘플도 내보낸다")
    parser.add_argument("--systems", nargs="+", default=None)
    parser.add_argument("--out", default="outputs/midi", help="출력 폴더 (레포 기준 상대 경로 또는 절대 경로)")
    parser.add_argument("--tempo", type=float, default=100.0, help="MIDI 렌더링 템포 (청취용)")
    parser.add_argument("--tempo-from-data", action="store_true", help="윈도우에 BPM이 있으면 그 템포로 렌더링")
    parser.add_argument("--bars", type=int, default=8, help="이 길이의 윈도우만 (valid16이면 16, valid32면 32)")
    parser.add_argument("--rhythm", default=None, help="모델 시스템에 줄 리듬 조건 (예: unk). 없으면 정답 라벨")
    args = parser.parse_args()
    systems = base_systems()
    if args.checkpoint:
        systems.update(model_systems(args.checkpoint, args.seed, args.hold_penalty, args.candidates,
                                     args.w_prior))
    names = args.systems or list(systems)

    windows = [json.loads(line) for line in open(ROOT / f"data/processed/{args.split}.jsonl")]
    windows = [w for w in windows if w["n_bars"] == args.bars]
    if args.rhythm:  # 모델 시스템이 쓰는 리듬 조건을 덮어쓴다 (generate가 윈도우의 "rhythm" 값을 먼저 본다)
        windows = [{**w, "rhythm": args.rhythm} for w in windows]
    rng = random.Random(args.seed)
    # High와 Low를 절반씩 뽑는다
    picks = (rng.sample([w for w in windows if w["tension"] == "high"], args.n // 2)
             + rng.sample([w for w in windows if w["tension"] == "low"], args.n - args.n // 2))

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for k, w in enumerate(picks, 1):
        safe_id = w["id"].replace("#", "_")
        extra = f"  {w['n_bars']}마디  bpm={w.get('bpm')}" + (f"  경계={w['boundaries']}" if w.get("boundaries") else "")
        lines.append(f"[{k:02d}] {w['id']}  mode={w['mode']}  tension={w['tension']}{extra}")
        for name in names:
            pred = systems[name]([w])[0]
            bpm = w.get("bpm") if args.tempo_from_data and w.get("bpm") else args.tempo
            window_to_midi(pred, out / f"{k:02d}_{safe_id}_{name}.mid", tempo=bpm)
            lines.append(f"  {name:>12}: {chord_line(pred)}")
    (out / "index.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
