"""Chordonomicon → 사전학습용 코드 진행 JSONL (CLAUDE.md 0절, 사전학습 계획).

실행: python -m harmony.chordonomicon [--limit N]
입력: data/raw/chordonomicon_v2.csv (scripts/download_chordonomicon.py)
출력: data/processed/pretrain/{train,valid}.jsonl, meta.json
  한 줄 = 한 곡의 한 구간(verse, chorus 등):
  {"song": id, "section": "verse", "mode": "major"|"minor", "tension": "high"|"low",
   "chords": [[root_pc, quality], ...]}   ← 으뜸음 C 기준, 연속된 같은 코드는 합침

처리:
1. 코드 기호 해석: 근음(+ 's' 샵 / 'b' 플랫) + 접미사 → 구성음 → harmony.music의 20가지 코드 종류.
   'Csus4'는 표기상 'C# + us4'와 겹치므로 'us'로 시작하면 sus로 본다. 슬래시 베이스(전위)는 버린다.
2. 키 추정: 두 추정기(KK 프로필 상관, 다이어토닉 적합도)가 같은 키를 낼 때만 곡을 쓴다.
   Hooktheory 곡 16,184개(정답 키 있음)로 검증 (2026-10-02): KK 단독 64.3%, 다이어토닉 단독 66.0%,
   두 추정기 일치 시 곡의 65.7%가 남고 정확도 79.3% (나머지: 나란한조 혼동 7.8%, 5도 차이 6.7%, 기타 5.5%).
   나란한조 혼동은 같은 음계라 진행 학습에 해가 작다. 데이터가 넉넉하므로 양보다 정확도를 택했다.
3. 조옮김: 추정 으뜸음을 C로.
4. 구간 분리: <verse_1> 같은 태그 단위. 4코드 미만 구간은 버리고, 같은 곡 안의 중복 구간은 하나만 남긴다.
5. 평가 누출 제거: Hooktheory VALID·TEST 구간에만 나오는(TRAIN에는 없는) 길이 NGRAM의 코드 n-gram을
   포함하는 곡은 통째로 뺀다. n-gram은 (코드 종류, 이전 근음과의 음정)으로 만들어 키·추정 오류와 무관하다.
   흔한 반복 진행은 TRAIN에도 나오므로 걸리지 않는다.
6. Tension 라벨: 구간의 텐션 코드 비율이 0.25(Hooktheory TRAIN 중앙값) 이상이면 high.
"""
import argparse
import collections
import csv
import gzip
import json
import re
import sys
import zlib
from pathlib import Path

from harmony.music import SCALE, chord_tones, is_tension_chord, map_quality

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/chordonomicon_v2.csv"
HOOKTHEORY = ROOT / "data/raw/Hooktheory.json.gz"
OUT = ROOT / "data/processed/pretrain"

MIN_CHORDS = 4
MAX_CHORDS = 96
NGRAM = 8
TENSION_THRESHOLD = 0.25
VALID_PERCENT = 1  # 곡 id 해시 기준으로 1%를 사전학습 검증용으로

NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
# 접미사 → 근음 기준 구성음 (mod 12). 표에 없는 접미사는 해석하지 않는다 (전체의 0.01% 미만).
SUFFIX = {
    "": (0, 4, 7), "min": (0, 3, 7), "7": (0, 4, 7, 10), "min7": (0, 3, 7, 10), "no3d": (0, 7),
    "maj7": (0, 4, 7, 11), "add9": (0, 2, 4, 7), "sus4": (0, 5, 7), "sus2": (0, 2, 7), "add13": (0, 4, 7, 9),
    "9": (0, 2, 4, 7, 10), "7sus4": (0, 5, 7, 10), "dim": (0, 3, 6), "add11": (0, 4, 5, 7),
    "min9": (0, 2, 3, 7, 10), "minadd13": (0, 3, 7, 9), "dim7": (0, 3, 6, 9), "maj9": (0, 2, 4, 7, 11),
    "aug": (0, 4, 8), "13": (0, 2, 4, 7, 9, 10), "min11": (0, 2, 3, 5, 7, 10), "11": (0, 2, 4, 5, 7, 10),
    "7sus2": (0, 2, 7, 10), "minadd9": (0, 2, 3, 7), "minmaj7": (0, 3, 7, 11), "7b9": (0, 1, 4, 7, 10),
    "maj7sus2": (0, 2, 7, 11), "augmaj7": (0, 4, 8, 11), "minadd11": (0, 3, 5, 7), "maj13": (0, 2, 4, 7, 9, 11),
    "maj911s": (0, 2, 4, 6, 7, 11), "min13": (0, 2, 3, 7, 9, 10), "maj7sus4": (0, 5, 7, 11),
    "maj11": (0, 2, 4, 5, 7, 11), "augmaj9": (0, 2, 4, 8, 11), "dim9": (0, 2, 3, 6, 9), "minmaj9": (0, 2, 3, 7, 11),
}
CHORD_RE = re.compile(r"^([A-G])(s|b)?(.*?)(?:/[A-G](?:s|b)?)?$")

# Krumhansl-Kessler 키 프로필 (C 기준)
KK_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
KK_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]


def _quality_of_pcs(pcs):
    """구성음 집합 → 20가지 코드 종류 (map_quality는 간격 목록을 받으므로 변환)."""
    s = sorted(set(pcs))
    return map_quality([b - a for a, b in zip(s, s[1:])])


QUALITY_OF_SUFFIX = {suf: _quality_of_pcs(pcs) for suf, pcs in SUFFIX.items()}


def parse_chord(symbol):
    """'Fs7', 'Amin', 'A/Cs', 'Csus4' → (근음 pc, 코드 종류). 해석 불가면 None."""
    m = CHORD_RE.match(symbol)
    if not m:
        return None
    letter, acc, suffix = m.groups()
    if acc == "s" and suffix.startswith("us"):  # 'Csus4' = C + sus4 (C# + us4가 아님)
        acc, suffix = None, "s" + suffix
    quality = QUALITY_OF_SUFFIX.get(suffix)
    if quality is None:
        return None
    return (NOTE[letter] + (acc == "s") - (acc == "b")) % 12, quality


def estimate_key(chords):
    """[(근음, 종류)] → (으뜸음 pc, "major"|"minor"). 코드 구성음 분포와 KK 프로필의 상관이 최대인 키."""
    hist = [0.0] * 12
    for root, quality in chords:
        for pc in chord_tones(root, quality):
            hist[pc] += 1.0
        hist[root] += 0.5  # 근음 가중
    mean_h = sum(hist) / 12
    best, best_r = (0, "major"), -2.0
    for mode, prof in (("major", KK_MAJOR), ("minor", KK_MINOR)):
        mean_p = sum(prof) / 12
        for tonic in range(12):
            p = [prof[(i - tonic) % 12] for i in range(12)]
            num = sum((h - mean_h) * (x - mean_p) for h, x in zip(hist, p))
            den = (sum((h - mean_h) ** 2 for h in hist) * sum((x - mean_p) ** 2 for x in p)) ** 0.5
            r = num / den if den else 0.0
            if r > best_r:
                best, best_r = (tonic, mode), r
    return best


TONIC_QUALITIES = {"major": ("maj", "maj7", "add9"), "minor": ("min", "m7", "madd9")}


def estimate_key_diatonic(chords):
    """다이어토닉 적합도: 그 키의 음계에 맞는 코드 수 + 으뜸화음 횟수 + 마지막 코드 2점 + 첫 코드 1점."""
    counts = collections.Counter(chords)
    best, best_s = None, float("-inf")
    for mode in ("major", "minor"):
        for t in range(12):
            scale = {(p + t) % 12 for p in SCALE[mode]}
            s = sum(n for (r, q), n in counts.items() if chord_tones(r, q) <= scale)
            s += sum(n for (r, q), n in counts.items() if r == t and q in TONIC_QUALITIES[mode])
            s += 2 * (chords[-1][0] == t) + (chords[0][0] == t)
            if s > best_s:
                best, best_s = (t, mode), s
    return best


def merge(chords):
    out = []
    for c in chords:
        if not out or out[-1] != c:
            out.append(c)
    return out


def ngrams(chords, n=NGRAM):
    """조옮김에 무관한 n-gram: (코드 종류, 이전 근음과의 음정) 나열."""
    if len(chords) < n:
        return set()
    steps = [(chords[0][1], None)] + [(q, (r - pr) % 12) for (pr, _), (r, q) in zip(chords, chords[1:])]
    # 첫 원소의 음정은 n-gram마다 달라지므로 n-gram 안에서는 첫 코드의 음정을 지운다
    return {((steps[i][0], None),) + tuple(steps[i + 1:i + n]) for i in range(len(steps) - n + 1)}


def hooktheory_ngrams():
    """(평가 전용 n-gram, TRAIN n-gram). 평가 = VALID+TEST 구간 전체 (필터 전 원본 기준)."""
    from harmony.music import map_quality as mq
    data = json.load(gzip.open(HOOKTHEORY))
    train, evalset = set(), set()
    for entry in data.values():
        harmony = (entry.get("annotations") or {}).get("harmony") or []
        chords = merge([(h["root_pitch_class"], mq(h["root_position_intervals"])) for h in sorted(
            harmony, key=lambda h: h["onset"])])
        (train if entry["split"] == "TRAIN" else evalset).update(ngrams(chords))
    return evalset - train, train


def parse_song(text):
    """'<verse_1> C F ...' → [(구간 이름, [(근음, 종류), ...]), ...]"""
    sections, name, cur = [], "intro", []
    for tok in text.split():
        if tok.startswith("<"):
            if cur:
                sections.append((name, cur))
            name, cur = re.sub(r"_\d+>$|>$", "", tok[1:]), []
        else:
            c = parse_chord(tok)
            if c is not None:
                cur.append(c)
    if cur:
        sections.append((name, cur))
    return sections


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=None, help="앞 N곡만 (개발용)")
    args = ap.parse_args()
    csv.field_size_limit(sys.maxsize)

    print("Hooktheory n-gram 색인 만드는 중 (누출 제거용)...")
    leak, train_ng = hooktheory_ngrams()
    print(f"  평가 전용 {NGRAM}-gram {len(leak):,}개 (TRAIN에도 있는 것은 제외, TRAIN {len(train_ng):,}개)")

    OUT.mkdir(parents=True, exist_ok=True)
    files = {s: open(OUT / f"{s}.jsonl", "w") for s in ("train", "valid")}
    stats = collections.Counter()
    for k, row in enumerate(csv.DictReader(open(RAW, newline=""))):
        if args.limit and k >= args.limit:
            break
        stats["songs"] += 1
        sections = parse_song(row["chords"])
        all_chords = [c for _, cs in sections for c in cs]
        if len(all_chords) < MIN_CHORDS:
            stats["drop_short_song"] += 1
            continue
        song_ng = set()
        for _, cs in sections:
            song_ng |= ngrams(merge(cs))
        if song_ng & leak:
            stats["drop_leak"] += 1
            continue
        key = estimate_key(all_chords)
        if key != estimate_key_diatonic(all_chords):
            stats["drop_key_disagree"] += 1
            continue
        tonic, mode = key
        split = "valid" if zlib.crc32(row["id"].encode()) % 100 < VALID_PERCENT else "train"
        seen = set()
        for name, cs in sections:
            chords = merge([((r - tonic) % 12, q) for r, q in cs])[:MAX_CHORDS]
            key = tuple(chords)
            if len(chords) < MIN_CHORDS or key in seen:
                stats["drop_section"] += 1
                continue
            seen.add(key)
            ratio = sum(is_tension_chord(r, q, mode) for r, q in chords) / len(chords)
            files[split].write(json.dumps({
                "song": row["id"], "section": name, "mode": mode,
                "tension": "high" if ratio >= TENSION_THRESHOLD else "low",
                "chords": [list(c) for c in chords]}, separators=(",", ":")) + "\n")
            stats[f"sections_{split}"] += 1
            stats[f"chords_{split}"] += len(chords)
            stats[f"mode_{mode}"] += 1
        if k % 100000 == 0 and k:
            print(f"  {k:,}곡 처리")
    for f in files.values():
        f.close()
    meta = {"source": "Chordonomicon v2 (CC BY-NC 4.0, arXiv:2410.22046)", "ngram": NGRAM,
            "min_chords": MIN_CHORDS, "max_chords": MAX_CHORDS, "tension_threshold": TENSION_THRESHOLD,
            "valid_percent": VALID_PERCENT, "leak_ngrams": len(leak), "stats": dict(stats)}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps(meta["stats"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
