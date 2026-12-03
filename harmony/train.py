"""소형 GPT 학습 (CLAUDE.md 6.3절).

실행 예:
  python -m harmony.train --run-name smoke --size tiny --epochs 1 --limit-train 2000   # 동작 확인
  python -m harmony.train --run-name base --epochs 40                                  # 본 학습
  python -m harmony.train --run-name pre --pretrain-dir data/processed/pretrain --epochs 2 --chord-only on ...
                                                                                       # Chordonomicon 사전학습
  python -m harmony.train --run-name ft --init-from checkpoints/pre/last --epochs 40    # Hooktheory로 파인튜닝

사전학습(--pretrain-dir): 코드만 있는 시퀀스로 학습한다. 멜로디 의존도 진단은 건너뛴다.
파인튜닝(--init-from): 그 체크포인트의 가중치와 토크나이저 설정을 그대로 쓴다 (--size·토큰 옵션은 무시).

출력: checkpoints/<run-name>/best/ (검증 손실 최저 모델), last/, args.json, log.jsonl
CUDA에서는 fp16 autocast를 쓰고, MPS·CPU에서는 fp32로 학습한다.

맥(MPS) 메모리 대책 (CLAUDE.md 7절): 8GB 맥에서 MPS 할당기가 캐시를 4.5GB까지 쥐어 스왑이 났다.
- MPS 메모리 상한을 권장 작업 메모리의 60%로 둔다 (환경변수로 이미 지정했으면 그 값을 따른다).
- MPS에서는 그래디언트 체크포인팅을 기본으로 켠다 (최대 메모리 약 4.5GB → 1.3GB, 속도 손실 약 8%).
"""
import argparse
import json
import math
import os
import time

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.6")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.42")
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers.utils import logging as hf_logging

from harmony.dataset import LengthBucketSampler, PretrainDataset, WindowDataset, load_windows, make_collate
from harmony.diagnostics import melody_reliance
from harmony.model import build_model, load_checkpoint, pick_device
from harmony.tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parent.parent


def chord_loss(model, batch, device, amp):
    """코드 구간 토큰의 cross-entropy 합과 토큰 수."""
    batch = {k: v.to(device) for k, v in batch.items()}
    with amp:
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    logits = logits[:, :-1].float()
    labels = batch["labels"][:, 1:]
    loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                               ignore_index=-100, reduction="sum")
    return loss_sum, (labels != -100).sum()


@torch.no_grad()
def evaluate_loss(model, loader, device, amp):
    model.eval()
    total = count = 0
    for batch in loader:
        s, n = chord_loss(model, batch, device, amp)
        total += s.item()
        count += n.item()
    model.train()
    return total / count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--size", default="small")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=6144, help="배치당 (크기 × 최대 길이) 상한")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--limit-train", type=int, default=None)
    p.add_argument("--limit-valid", type=int, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--bar-index", choices=["on", "off"], default="on", help="마디 번호 토큰 BAR_1~8 사용")
    p.add_argument("--melody-hint", choices=["on", "off"], default="off", help="코드 쪽 마디마다 멜로디 음이름 힌트")
    p.add_argument("--hint-beat", choices=["on", "off"], default="off",
                   help="멜로디 힌트를 박 정렬로 낸다 (각 박의 음이름, 쉬면 HINT_R). --melody-hint on일 때만 의미 있음")
    p.add_argument("--func-token", choices=["on", "off"], default="off", help="코드마다 화성 기능 토큰 FUNC_T/S/D")
    p.add_argument("--rhythm-cond", choices=["on", "off"], default="off", help="화성 리듬 조건 토큰 RHYTHM_*")
    p.add_argument("--chord-only", choices=["on", "off"], default="off",
                   help="NOMELODY 토큰을 어휘에 넣는다. 사전학습과 그 파인튜닝은 on이어야 한다")
    p.add_argument("--train-file", default="train",
                   help="data/processed/<이름>.jsonl. 긴 문맥 학습은 train_long (harmony.preprocess_long 출력)")
    p.add_argument("--valid-file", default="valid", help="검증 손실용 (기본: 기존 8마디 VALID)")
    p.add_argument("--max-bars", type=int, default=8, help="마디 번호 토큰 수. 긴 문맥은 32")
    p.add_argument("--n-positions", type=int, default=640, help="모델 최대 길이. 긴 문맥(32마디)은 2048")
    p.add_argument("--sect-token", choices=["on", "off"], default="off", help="원곡에서 건너뛴 구간 경계 토큰 SECT")
    p.add_argument("--sect-new", choices=["on", "off"], default="off",
                   help="이어진 구간 전환(verse->chorus)을 SECT_NEW로 알려준다")
    p.add_argument("--tempo-cond", choices=["on", "off"], default="off", help="템포 조건 토큰 TEMPO_*")
    p.add_argument("--rhythm-dropout", type=float, default=0.0,
                   help="학습 중 RHYTHM 조건을 RHYTHM_UNK로 가리는 확률 (>0이면 RHYTHM_UNK를 어휘에 넣는다)")
    p.add_argument("--tempo-dropout", type=float, default=0.0, help="학습 중 TEMPO 조건을 TEMPO_UNK로 가리는 확률")
    p.add_argument("--pretrain-dir", default=None, help="코드만 있는 사전학습 데이터 폴더 (harmony.chordonomicon 출력)")
    p.add_argument("--init-from", default=None, help="이 체크포인트에서 이어서 학습 (파인튜닝)")
    p.add_argument("--diag-windows", type=int, default=300, help="에폭마다 멜로디 의존도를 잴 VALID 윈도우 수")
    p.add_argument("--grad-ckpt", choices=["auto", "on", "off"], default="auto",
                   help="그래디언트 체크포인팅. auto는 MPS에서만 켠다")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=100)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    hf_logging.disable_progress_bar()
    device = pick_device(args.device)
    if args.init_from:
        model, tok = load_checkpoint(args.init_from, device)
        model.train()
        print(f"파인튜닝 시작점: {args.init_from} | 토크나이저 {tok.config()}")
    else:
        tok = Tokenizer(bar_index=args.bar_index == "on", melody_hint=args.melody_hint == "on",
                        func_token=args.func_token == "on", rhythm_cond=args.rhythm_cond == "on",
                        chord_only=args.chord_only == "on" or bool(args.pretrain_dir),
                        hint_beat=args.hint_beat == "on", max_bars=args.max_bars,
                        sect_token=args.sect_token == "on",
                        sect_new=args.sect_new == "on", tempo_cond=args.tempo_cond == "on",
                        rhythm_unk=args.rhythm_dropout > 0)
    out = ROOT / "checkpoints" / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({**vars(args), "device": str(device)}, indent=2))

    if args.pretrain_dir:
        train_ds = PretrainDataset("train", tok, args.limit_train, args.pretrain_dir)
        valid_ds = PretrainDataset("valid", tok, args.limit_valid, args.pretrain_dir)
    else:
        max_len = model.config.n_positions if args.init_from else args.n_positions
        train_ds = WindowDataset(args.train_file, tok, args.limit_train, args.rhythm_dropout,
                                 args.tempo_dropout, max_len, seed=args.seed)
        valid_ds = WindowDataset(args.valid_file, tok, args.limit_valid, max_len=max_len)
        if train_ds.dropped or valid_ds.dropped:
            print(f"최대 길이 {max_len} 초과로 버린 윈도우: 학습 {train_ds.dropped}, 검증 {valid_ds.dropped}")
    collate = make_collate(tok.pad_id, tok.no_loss_ids)
    sampler = LengthBucketSampler(train_ds.lengths(), args.batch_size, args.max_tokens, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate)
    valid_loader = DataLoader(valid_ds, batch_sampler=LengthBucketSampler(valid_ds.lengths(), 64, args.max_tokens,
                                                                          shuffle=False),
                              collate_fn=collate)

    diag_windows = [] if args.pretrain_dir else \
        [w for w in load_windows("valid") if w["n_bars"] == 8][:args.diag_windows]
    if not args.init_from:
        model = build_model(tok, args.size, args.dropout, args.n_positions).to(device)
    grad_ckpt = args.grad_ckpt == "on" or (args.grad_ckpt == "auto" and device.type == "mps")
    if grad_ckpt:
        model.gradient_checkpointing_enable()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(sampler)

    def lr_at(step):  # 선형 웜업 후 코사인 감소
        if step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        progress = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    use_amp = device.type == "cuda"
    amp = torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"장치 {device} (체크포인팅 {'on' if grad_ckpt else 'off'}) | 파라미터 {n_params / 1e6:.1f}M | 학습 {len(train_ds):,} / 검증 {len(valid_ds):,} 윈도우 "
          f"| 에폭당 {len(sampler)} 스텝, 총 {total_steps} 스텝")
    log = open(out / "log.jsonl", "a")
    best, step, t0 = float("inf"), 0, time.time()
    model.train()
    for epoch in range(1, args.epochs + 1):
        sampler.set_epoch(epoch)
        run_sum = run_n = 0
        for batch in train_loader:
            s, n = chord_loss(model, batch, device, amp)
            loss = s / n
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run_sum += s.item()
            run_n += n.item()
            if step % args.log_every == 0:
                print(f"  step {step:6d} | train loss {run_sum / run_n:.4f} | lr {sched.get_last_lr()[0]:.2e} "
                      f"| {time.time() - t0:.0f}s")

        valid = evaluate_loss(model, valid_loader, device, amp)
        diag = melody_reliance(model, tok, diag_windows, device) if diag_windows else {}
        rec = {"epoch": epoch, "step": step, "train_loss": run_sum / run_n, "valid_loss": valid,
               **{f"diag_{k}": round(v, 4) for k, v in diag.items()}, "elapsed_s": round(time.time() - t0)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        mark = ""
        if valid < best:
            best = valid
            model.save_pretrained(out / "best")
            tok.save(out / "best")
            mark = " *best"
        model.save_pretrained(out / "last")
        tok.save(out / "last")
        gain = f" | 멜로디 의존도 {diag['melody_gain']:.3f}" if diag else ""
        print(f"epoch {epoch:3d} | train {rec['train_loss']:.4f} | valid {valid:.4f} "
              f"(ppl {math.exp(valid):.2f}){gain} | {rec['elapsed_s']}s{mark}")
    print(f"완료. 최저 검증 손실 {best:.4f} → {out / 'best'}")


if __name__ == "__main__":
    main()
