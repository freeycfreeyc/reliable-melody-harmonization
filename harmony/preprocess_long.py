"""Hooktheory → 긴 문맥 윈도우 JSONL (8·16·32마디 혼합, 2026-10-03, CLAUDE.md 6.1절).

실행: python -m harmony.preprocess_long [--train-stride 4 --lengths 8 16 32]
출력 (기존 data/processed/{train,valid,test}.jsonl은 건드리지 않는다. 8마디 평가는 기존 valid.jsonl로 한다):
  data/processed/train_long.jsonl       TRAIN, 8·16·32마디 혼합 (stride 4)
  data/processed/{valid,test}{16,32}.jsonl  VALID·TEST 긴 윈도우 (stride = 길이, 겹치지 않음)
  data/processed/meta_long.json

구간 잇기 (passage):
- 같은 곡·같은 키의 구간을 원곡 시간(영상 정렬 시작 시각)순으로 이어 붙인다.
- 앞 구간과 1초 넘게 겹치면 같은 부분을 중복으로 받아 적은 것으로 보고 뺀다 (곡의 약 4%).
- 앞 구간 끝과 2초 이내로 붙어 있으면 "이어짐", 아니면 "건너뜀"이다. 건너뛴 구간이 시작되는 마디는
  boundaries에 넣고 토크나이저가 SECT 토큰으로 표시한다 (가짜 전환을 진짜 진행으로 배우지 않게).
- section_starts (2026-10-06): **모든 내부 구간 시작 마디.** boundaries(2초 이상 끊긴 전환)의 상위집합이다.
  시간상 이어진 구간 전환이 verse->chorus 같은 진짜 음악적 전환인데 지금까지 표시되지 않았다
  (16마디 VALID의 35%가 여기 해당). 전환이 "제자리에서" 일어나는지 측정하고 조건으로 주기 위해 기록한다.
- 정렬 정보가 없는 구간은 순서를 알 수 없으므로 잇지 않는다.
- 같은 키만 잇는다 (조옮김 기준이 같아야 하므로). 구간은 ceil(박/4) 마디를 차지한다.

윈도우 한 줄 = 기존 형식 + "boundaries"·"section_starts" (윈도우 기준 마디 번호, 0부터) + "n_sections".
Tension 임계값은 기존 data/processed/meta.json의 값(0.25)을 그대로 쓴다 (라벨 기준을 바꾸지 않기 위해).
"""
import argparse
import collections
import gzip
import json
import math
import statistics
from pathlib import Path

from harmony.music import MODE_FAMILY, is_tension_chord, map_quality, to_midi_pitch, transpose_shift
from harmony.preprocess import (MAX_CHORDS_PER_BAR, RAW, events_in_window, keep_section, merge_repeated,
                                section_bpm, window_starts)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/processed"
JOIN_GAP_S = 2.0       # 이 이내로 붙어 있으면 "이어짐"
DUP_OVERLAP_S = 1.0    # 이보다 많이 겹치면 중복 주석


def section_span(entry):
    al = entry.get("alignment") or {}
    t = al.get("refined") or al.get("user")
    return (t["times"][0], t["times"][-1]) if t and t.get("times") else None


def build_passages(entries, stats):
    """[(hid, entry)] (같은 곡·같은 키) → [[(hid, entry, jumped), ...], ...]. jumped = 앞 구간과 이어지지 않음."""
    timed = sorted((e for e in entries if section_span(e[1])), key=lambda e: section_span(e[1])[0])
    passages = [[(h, e, False)] for h, e in entries if not section_span(e)]  # 순서 모름 → 단독
    current = []
    for hid, entry in timed:
        if not current:
            current = [(hid, entry, False)]
            continue
        prev_end = section_span(current[-1][1])[1]
        start = section_span(entry)[0]
        if start < prev_end - DUP_OVERLAP_S:
            stats["dup_section"] += 1
            continue
        current.append((hid, entry, start - prev_end > JOIN_GAP_S))
    if current:
        passages.append(current)
    return passages


def passage_events(passage):
    """구간들을 이어 붙인 멜로디·코드(박 단위, 으뜸음 C 기준), 건너뛴 경계 마디, 전체 마디 수, BPM."""
    key = passage[0][1]["annotations"]["keys"][0]
    tonic, shift = key["tonic_pitch_class"], transpose_shift(key["tonic_pitch_class"])
    melody, chords, run, jumps, sect_starts, bar, bpms = [], [], [], [], [], 0, []
    for i, (_hid, entry, jumped) in enumerate(passage):
        a = entry["annotations"]
        if i:                 # 모든 내부 구간 시작 (첫 구간의 0은 경계가 아니다)
            sect_starts.append(bar)
        if jumped:
            jumps.append(bar)
            chords += merge_repeated(sorted(run))   # 이어진 구간끼리만 같은 코드를 합친다
            run = []
        off = bar * 4
        melody += [(m["onset"] + off, m["offset"] + off, to_midi_pitch(m["octave"], m["pitch_class"]) + shift)
                   for m in a["melody"]]
        run += [(c["onset"] + off, c["offset"] + off, (c["root_pitch_class"] - tonic) % 12,
                 map_quality(c["root_position_intervals"])) for c in a["harmony"]]
        bar += math.ceil(a["num_beats"] / 4)
        b = section_bpm(entry)
        if b:
            bpms.append(b)
    chords += merge_repeated(sorted(run))
    bpm = round(statistics.median(bpms), 1) if bpms else None
    return sorted(melody), chords, jumps, sect_starts, bar, bpm


def passage_windows(passage, lengths, stride_of, threshold, stats):
    mode = MODE_FAMILY[tuple(passage[0][1]["annotations"]["keys"][0]["scale_degree_intervals"])]
    melody, chords, jumps, sect_starts, total_bars, bpm = passage_events(passage)
    split = passage[0][1]["split"].lower()
    first = passage[0][0]
    out = []
    for W in lengths:
        stride = stride_of(split, W)
        if W == 8:
            starts = window_starts(total_bars, stride)              # 4마디 이상 나머지도 살린다
        else:
            starts = [(s, W) for s in range(0, total_bars - W + 1, stride)]  # 꽉 찬 윈도우만
        for start, n in starts:
            lo, hi = start * 4, (start + n) * 4
            mel = events_in_window(melody, lo, hi, clip_start=False)
            chd = events_in_window(chords, lo, hi, clip_start=True)
            if not mel or not chd:
                stats["empty_window"] += 1
                continue
            if len(chd) > MAX_CHORDS_PER_BAR * n:
                stats["dense_window"] += 1
                continue
            ratio = sum(is_tension_chord(r, q, mode) for _, _, r, q in chd) / len(chd)
            out.append({
                "id": f"{first}~{len(passage)}@{W}b{start}", "split": split, "mode": mode, "n_bars": n,
                "start": start, "n_sections": len(passage),
                "boundaries": [b - start for b in jumps if start < b < start + n],
                "section_starts": [b - start for b in sect_starts if start < b < start + n],
                "tension_ratio": round(ratio, 4), "tension": "high" if ratio >= threshold else "low",
                "bpm": bpm, "melody": mel, "chords": chd,
            })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--train-stride", type=int, default=4)
    ap.add_argument("--lengths", type=int, nargs="+", default=[8, 16, 32])
    args = ap.parse_args()

    meta_path = args.out / "meta.json"
    threshold = json.loads(meta_path.read_text())["tension_threshold"] if meta_path.exists() else 0.25
    data = json.load(gzip.open(args.raw))
    stats = collections.Counter()
    groups = collections.defaultdict(list)
    for hid, e in data.items():
        if not keep_section(e) or MODE_FAMILY.get(tuple(e["annotations"]["keys"][0]["scale_degree_intervals"])) is None:
            continue
        if math.ceil(e["annotations"]["num_beats"] / 4) < 4:
            continue
        h = e["hooktheory"]
        groups[(h["artist"], h["song"], json.dumps(e["annotations"]["keys"][0], sort_keys=True))].append((hid, e))
    del data

    def stride_of(split, W):
        return args.train_stride if split == "train" else W

    files = {}
    counts = collections.Counter()
    passage_bars = []
    for entries in groups.values():
        for passage in build_passages(entries, stats):
            stats["passages"] += 1
            stats["jumps"] += sum(j for _, _, j in passage)
            ws = passage_windows(passage, args.lengths, stride_of, threshold, stats)
            passage_bars.append(sum(math.ceil(e["annotations"]["num_beats"] / 4) for _, e, _ in passage))
            for w in ws:
                name = "train_long" if w["split"] == "train" else f"{w['split']}{w['n_bars']}" \
                    if w["n_bars"] in (16, 32) else None
                if name is None:   # VALID·TEST 8마디는 기존 valid.jsonl·test.jsonl을 쓴다
                    continue
                if name not in files:
                    files[name] = open(args.out / f"{name}.jsonl", "w")
                files[name].write(json.dumps(w, separators=(",", ":")) + "\n")
                counts[(name, w["n_bars"])] += 1
    for f in files.values():
        f.close()

    passage_bars.sort()
    meta = {"tension_threshold": threshold, "train_stride": args.train_stride, "lengths": args.lengths,
            "join_gap_s": JOIN_GAP_S, "dup_overlap_s": DUP_OVERLAP_S, "stats": dict(stats),
            "passage_bars": {"median": passage_bars[len(passage_bars) // 2],
                             ">=16": sum(b >= 16 for b in passage_bars) / len(passage_bars),
                             ">=32": sum(b >= 32 for b in passage_bars) / len(passage_bars)},
            "windows": {f"{n}/{w}": c for (n, w), c in sorted(counts.items())}}
    (args.out / "meta_long.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
