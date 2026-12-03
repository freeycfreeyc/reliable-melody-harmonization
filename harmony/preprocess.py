"""Hooktheory JSON → 8마디 윈도우 JSONL (CLAUDE.md 6.1절).

실행: python -m harmony.preprocess
출력: data/processed/{train,valid,test}.jsonl, data/processed/meta.json

윈도우 한 줄의 형식 (시간 단위는 박, 윈도우 시작 = 0):
{
  "id": "<hooktheory_id>#<윈도우 번호>", "split": "train", "mode": "major"|"minor",
  "n_bars": 8, "tension_ratio": 0.25, "tension": "high"|"low", "bpm": 120.3 | null,
  "melody": [[onset, duration, midi_pitch], ...],       # 으뜸음 C 기준으로 조옮김됨
  "chords": [[onset, duration, root_pc, quality], ...]  # root_pc도 으뜸음 C 기준
}
"""
import argparse
import collections
import gzip
import json
import math
import statistics
from pathlib import Path

from harmony.music import (MODE_FAMILY, QUALITY_NAMES, is_tension_chord, map_quality,
                           to_midi_pitch, transpose_shift)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/Hooktheory.json.gz"
OUT = ROOT / "data/processed"

EXCLUDE_TAGS = {"KEY_CHANGES", "METER_CHANGES", "TEMPO_CHANGES", "SWING_CHANGES"}
WINDOW_BARS = 8
MIN_BARS = 4
MAX_CHORDS_PER_BAR = 8  # 이보다 촘촘하면 주석 오류로 보고 윈도우 제외
GRID = 4  # 박당 4칸 = 16분음표


def quantize(x):
    return round(x * GRID) / GRID


def section_bpm(entry):
    """원곡 영상과의 박 정렬(refined, 없으면 user)에서 BPM. 정렬 정보가 없으면 None.

    박 사이 시간 간격의 중앙값으로 계산한다 (2026-10-03, TRAIN의 86%에 있음).
    """
    al = entry.get("alignment") or {}
    t = al.get("refined") or al.get("user")
    if not t or len(t.get("beats") or []) < 2:
        return None
    spb = sorted((s1 - s0) / (b1 - b0) for b0, b1, s0, s1 in zip(t["beats"], t["beats"][1:], t["times"], t["times"][1:])
                 if b1 > b0)
    spb = spb[len(spb) // 2] if spb else 0
    return round(60 / spb, 1) if spb > 0 else None


def keep_section(entry):
    tags = set(entry["tags"])
    meter = entry["annotations"]["meters"][0]
    return ({"MELODY", "HARMONY"} <= tags and not tags & EXCLUDE_TAGS
            and (meter["beats_per_bar"], meter["beat_unit"]) == (4, 4))


def window_starts(total_bars, stride=WINDOW_BARS):
    """8마디씩 자르고, 4마디 이상 남는 나머지는 짧은 윈도우로 살린다.

    stride<8이면 윈도우가 겹친다 (TRAIN 데이터 증강용, 2026-10-03).
    stride=4는 4마디 프레이즈 정렬을 유지한다. 그보다 작으면 프레이즈 구조가 깨지므로 쓰지 않는다.
    VALID·TEST는 항상 stride=8로 둬서 이전 평가 수치와 비교 가능하게 한다.
    """
    starts = []
    for start in range(0, total_bars, stride):
        n = min(WINDOW_BARS, total_bars - start)
        if n >= MIN_BARS:
            starts.append((start, n))
    return starts


def events_in_window(events, lo, hi, clip_start):
    """[lo, hi) 박 구간의 이벤트를 윈도우 기준 시간으로 바꾼다.

    clip_start=True면 윈도우 시작 전에 시작해서 걸쳐 있는 이벤트(지속 중인 코드)도 포함한다.
    """
    out = []
    for onset, offset, *rest in events:
        if offset <= lo or onset >= hi or (onset < lo and not clip_start):
            continue
        on, off = max(onset, lo) - lo, min(offset, hi) - lo
        on, off = quantize(on), quantize(off)
        if on >= hi - lo:  # 윈도우 끝 직전 음이 반올림으로 밖으로 밀려난 경우
            continue
        if off <= on:
            off = on + 1 / GRID
        out.append([on, off - on, *rest])
    return out


def merge_repeated(chords):
    """연속된 같은 코드(전위·세부 구성음 차이가 매핑 후 사라진 경우)를 하나로 합친다.

    사이에 코드 없는 공백이 있어도 합친다. 토큰 표현에서는 공백이 사라지기 때문이다 (CLAUDE.md 6.2절).
    """
    merged = []
    for onset, offset, root, quality in chords:
        if merged and merged[-1][2:] == [root, quality]:
            merged[-1][1] = offset
        else:
            merged.append([onset, offset, root, quality])
    return merged


def section_to_windows(hid, entry, dropped, train_stride=WINDOW_BARS):
    a = entry["annotations"]
    key = a["keys"][0]
    mode = MODE_FAMILY.get(tuple(key["scale_degree_intervals"]))
    if mode is None:
        dropped["mode"] += 1
        return []
    total_bars = math.ceil(a["num_beats"] / 4)
    if total_bars < MIN_BARS:
        dropped["short"] += 1
        return []

    tonic = key["tonic_pitch_class"]
    shift = transpose_shift(tonic)
    melody = sorted(
        (m["onset"], m["offset"], to_midi_pitch(m["octave"], m["pitch_class"]) + shift) for m in a["melody"])
    chords = merge_repeated(sorted(
        (c["onset"], c["offset"], (c["root_pitch_class"] - tonic) % 12, map_quality(c["root_position_intervals"]))
        for c in a["harmony"]))

    windows = []
    bpm = section_bpm(entry)
    stride = train_stride if entry["split"].lower() == "train" else WINDOW_BARS
    for i, (start, n) in enumerate(window_starts(total_bars, stride)):
        lo, hi = start * 4, (start + n) * 4
        mel = events_in_window(melody, lo, hi, clip_start=False)
        chd = events_in_window(chords, lo, hi, clip_start=True)
        if not mel or not chd:
            dropped["empty_window"] += 1
            continue
        if len(chd) > MAX_CHORDS_PER_BAR * n:
            dropped["dense_window"] += 1
            continue
        ratio = sum(is_tension_chord(r, q, mode) for _, _, r, q in chd) / len(chd)
        windows.append({
            "id": f"{hid}#{i}", "split": entry["split"].lower(), "mode": mode, "n_bars": n, "start": start,
            "tension_ratio": round(ratio, 4), "bpm": bpm, "melody": mel, "chords": chd,
        })
    return windows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--train-stride", type=int, default=WINDOW_BARS,
                        help="TRAIN 윈도우 간격(마디). 4면 겹치는 윈도우로 데이터가 약 2배 (VALID·TEST는 항상 8)")
    args = parser.parse_args()

    data = json.load(gzip.open(args.raw))
    dropped = collections.Counter()
    windows = []
    for hid, entry in data.items():
        if not keep_section(entry):
            dropped["filter"] += 1
            continue
        windows.extend(section_to_windows(hid, entry, dropped, args.train_stride))
    del data

    # Tension 임계값 = TRAIN 윈도우 텐션 비율의 중앙값
    # 겹치는 윈도우가 임계값을 흔들지 않도록 stride 8 정렬 윈도우에서만 계산한다 (이전 수치와 비교 가능하게)
    threshold = statistics.median(w["tension_ratio"] for w in windows
                                  if w["split"] == "train" and w["start"] % WINDOW_BARS == 0)
    for w in windows:
        w["tension"] = "high" if w["tension_ratio"] >= threshold else "low"

    args.out.mkdir(parents=True, exist_ok=True)
    by_split = collections.defaultdict(list)
    for w in windows:
        by_split[w["split"]].append(w)
    for split, ws in by_split.items():
        with open(args.out / f"{split}.jsonl", "w") as f:
            for w in ws:
                f.write(json.dumps(w, separators=(",", ":")) + "\n")

    quality_counts = collections.Counter(c[3] for w in windows for c in w["chords"])
    meta = {
        "tension_threshold": threshold,
        "window_bars": WINDOW_BARS, "min_bars": MIN_BARS, "grid_per_beat": GRID,
        "qualities": QUALITY_NAMES,
        "dropped": dict(dropped),
        "splits": {
            s: {"windows": len(ws),
                "high": sum(w["tension"] == "high" for w in ws),
                "major": sum(w["mode"] == "major" for w in ws)}
            for s, ws in sorted(by_split.items())},
        "quality_counts": dict(quality_counts.most_common()),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    print(f"제외: {dict(dropped)} (filter·mode·short는 구간 단위, *_window는 윈도우 단위)")
    print(f"Tension 임계값 (TRAIN 중앙값): {threshold:.4f}")
    for s, v in meta["splits"].items():
        print(f"  {s:5}: 윈도우 {v['windows']:6,} | High {v['high'] / v['windows']:.1%} | 장조 {v['major'] / v['windows']:.1%}")
    notes = sorted(len(w["melody"]) for w in windows)
    chds = sorted(len(w["chords"]) for w in windows)
    print(f"윈도우당 멜로디 음: 중앙값 {notes[len(notes) // 2]}, p95 {notes[int(.95 * len(notes))]}, 최대 {notes[-1]}")
    print(f"윈도우당 코드: 중앙값 {chds[len(chds) // 2]}, p95 {chds[int(.95 * len(chds))]}, 최대 {chds[-1]}")
    print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
