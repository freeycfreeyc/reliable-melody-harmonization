"""멜로디 의존도 진단: 모델이 코드를 고를 때 멜로디를 얼마나 참고하는가.

같은 정답 코드에 대해 코드 내용 토큰(ROOT, QUAL)의 평균 손실을 세 조건에서 잰다.
- real: 진짜 멜로디
- empty: 멜로디 없음 (마디 토큰만)
- shuffled: 다른 윈도우의 멜로디
melody_gain = empty − real. 클수록 멜로디가 코드 예측에 도움이 된다는 뜻이다.
(1에폭, 번호 없는 BAR 모델: real 1.242, empty 1.311, shuffled 1.394 → gain 0.069. CLAUDE.md 6.3절)
"""
import random

import torch
import torch.nn.functional as F

from harmony.tokenizer import rhythm_label


@torch.no_grad()
def melody_reliance(model, tok, windows, device, batch_size=32, seed=0):
    rng = random.Random(seed)
    others = windows[:]
    rng.shuffle(others)
    conditions = {
        "real": lambda w, o: w["melody"],
        "empty": lambda w, o: [],
        "shuffled": lambda w, o: o["melody"],
    }
    content_ids = set(tok.ids_with_prefix("ROOT_")) | set(tok.ids_with_prefix("QUAL_"))  # FUNC는 제외 (모델 간 비교 가능하게)
    was_training = model.training
    model.eval()
    out = {}
    for name, melody_of in conditions.items():
        seqs = []
        for w, o in zip(windows, others):
            bd = w.get("boundaries", ())
            prefix = tok.encode_prefix(w["mode"], w["tension"], melody_of(w, o), w["n_bars"], rhythm_label(w),
                                       w.get("bpm"), bd)
            chords = tok.encode_chords(w["chords"], w["n_bars"], melody_of(w, o), w["mode"], bd)  # 힌트도 같은 조건
            seqs.append((prefix + chords, len(prefix)))
        total = count = 0.0
        for s in range(0, len(seqs), batch_size):
            batch = seqs[s:s + batch_size]
            n = max(len(ids) for ids, _ in batch)
            ids = torch.full((len(batch), n), tok.pad_id, dtype=torch.long)
            att = torch.zeros_like(ids)
            target = torch.full_like(ids, -100)
            for b, (seq, start) in enumerate(batch):
                ids[b, :len(seq)] = torch.tensor(seq)
                att[b, :len(seq)] = 1
                for k in range(start, len(seq)):
                    if seq[k] in content_ids:
                        target[b, k] = seq[k]
            logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits[:, :-1].float()
            tgt = target[:, 1:].to(device)
            total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                                     ignore_index=-100, reduction="sum").item()
            count += (tgt != -100).sum().item()
        out[name] = total / count
    out["melody_gain"] = out["empty"] - out["real"]
    if was_training:
        model.train()
    return out
