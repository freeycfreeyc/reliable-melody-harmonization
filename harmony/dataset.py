"""학습용 데이터셋, 배치 구성, 길이 버킷 샘플러."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data/processed"


def load_windows(split, limit=None):
    with open(PROCESSED / f"{split}.jsonl") as f:
        windows = [json.loads(line) for line in f]
    return windows[:limit] if limit else windows


class WindowDataset(Dataset):
    """윈도우를 (토큰 id, 손실 시작 위치)로 미리 인코딩해 둔다.

    조건 드롭아웃 (2026-10-03): rhythm_dropout / tempo_dropout 확률로 RHYTHM·TEMPO 토큰을 UNK로 바꿔서
    돌려준다. 꺼낼 때마다 새로 정하므로 에폭마다 다른 윈도우가 가려진다. 사용자가 조건을 주지 않았을 때
    모델이 멜로디·템포로 스스로 정하는 법을 배우게 한다.
    max_len을 넘는 윈도우는 버리고 그 수를 dropped에 남긴다.
    """

    def __init__(self, split, tok, limit=None, rhythm_dropout=0.0, tempo_dropout=0.0, max_len=None, seed=0):
        items = [tok.encode(w) for w in load_windows(split, limit)]
        self.items = [it for it in items if max_len is None or len(it[0]) <= max_len]
        self.dropped = len(items) - len(self.items)
        r_pos, t_pos = tok.condition_positions()
        self.drops = []
        if rhythm_dropout and r_pos is not None:
            assert tok.rhythm_unk, "리듬 드롭아웃에는 rhythm_unk 토크나이저가 필요하다"
            self.drops.append((r_pos, tok.id["RHYTHM_UNK"], rhythm_dropout))
        if tempo_dropout and t_pos is not None:
            self.drops.append((t_pos, tok.id["TEMPO_UNK"], tempo_dropout))
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ids, start = self.items[i]
        if self.drops:
            ids = list(ids)
            for pos, unk, p in self.drops:
                if self.rng.random() < p:
                    ids[pos] = unk
        return ids, start

    def lengths(self):
        return [len(ids) for ids, _ in self.items]


class PretrainDataset(Dataset):
    """코드만 있는 사전학습 시퀀스 (harmony.chordonomicon 출력). 구간이 많아 토큰을 uint8 배열로 캐시한다.

    캐시: data/processed/pretrain/<split>_<토크나이저 설정 해시>.npz (ids, offsets, loss_starts)
    """

    def __init__(self, split, tok, limit=None, directory=None):
        directory = Path(directory or PROCESSED / "pretrain")
        tag = hashlib.md5(json.dumps(tok.config(), sort_keys=True).encode()).hexdigest()[:8]
        cache = directory / f"{split}_{tag}.npz"
        if cache.exists():
            z = np.load(cache)
            self.ids, self.offsets, self.starts = z["ids"], z["offsets"], z["starts"]
        else:
            assert len(tok) < 256, "uint8 캐시는 어휘 256개 미만에서만"
            chunks, offsets, starts, n = [], [0], [], 0
            with open(directory / f"{split}.jsonl") as f:
                for line in f:
                    r = json.loads(line)
                    ids, s = tok.encode_chord_only(r["mode"], r["tension"], r["chords"])
                    chunks.append(np.asarray(ids, dtype=np.uint8))
                    n += len(ids)
                    offsets.append(n)
                    starts.append(s)
            self.ids = np.concatenate(chunks) if chunks else np.zeros(0, np.uint8)
            self.offsets, self.starts = np.asarray(offsets, np.int64), np.asarray(starts, np.int16)
            np.savez(cache, ids=self.ids, offsets=self.offsets, starts=self.starts)
        self.n = len(self.offsets) - 1 if limit is None else min(limit, len(self.offsets) - 1)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.ids[self.offsets[i]:self.offsets[i + 1]].tolist(), int(self.starts[i])

    def lengths(self):
        return np.diff(self.offsets[:self.n + 1]).tolist()


def make_collate(pad_id, no_loss_ids=()):
    """오른쪽 패딩. labels는 코드 구간(loss_start 이후)만 남기고 나머지는 -100.

    no_loss_ids(멜로디 힌트 등 입력 전용 토큰)도 -100으로 둔다.
    """
    no_loss = torch.tensor(sorted(no_loss_ids), dtype=torch.long)

    def collate(batch):
        n = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        attention = torch.zeros((len(batch), n), dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        for b, (ids, loss_start) in enumerate(batch):
            input_ids[b, :len(ids)] = torch.tensor(ids)
            attention[b, :len(ids)] = 1
            labels[b, loss_start:len(ids)] = torch.tensor(ids[loss_start:])
        if len(no_loss):
            labels[torch.isin(labels, no_loss)] = -100
        return {"input_ids": input_ids, "attention_mask": attention, "labels": labels}
    return collate


class LengthBucketSampler(Sampler):
    """비슷한 길이끼리 배치를 묶어 패딩을 줄인다. 에폭마다 순서를 섞는다.

    배치는 최대 batch_size개이면서 (배치 크기 × 배치 내 최대 길이) ≤ max_tokens가 되도록 자른다.
    긴 시퀀스 배치에서 메모리가 튀는 것을 막기 위함이다 (맥북 8GB에서 스왑 발생, CLAUDE.md 7절).
    """

    def __init__(self, lengths, batch_size, max_tokens=None, shuffle=True, seed=0, pool=50):
        self.lengths, self.batch_size, self.max_tokens = lengths, batch_size, max_tokens
        self.shuffle, self.seed, self.pool = shuffle, seed, pool
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _batches(self):
        idx = list(range(len(self.lengths)))
        rng = random.Random(self.seed + self.epoch)
        if self.shuffle:
            rng.shuffle(idx)
        chunk = self.batch_size * self.pool
        batches = []
        for s in range(0, len(idx), chunk):
            part = sorted(idx[s:s + chunk], key=lambda i: self.lengths[i])
            batch = []
            for i in part:  # 길이 오름차순이므로 마지막에 넣는 것이 배치 내 최대 길이
                if batch and (len(batch) == self.batch_size or
                              (self.max_tokens and (len(batch) + 1) * self.lengths[i] > self.max_tokens)):
                    batches.append(batch)
                    batch = []
                batch.append(i)
            if batch:
                batches.append(batch)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        return iter(self._batches())

    def __len__(self):
        return len(self._batches())
