"""평가 지표 (CLAUDE.md 6.5절).

모든 함수는 윈도우 형식 dict를 받는다 (melody: [[onset, dur, pitch]], chords: [[onset, dur, root, quality]],
시간 단위는 박, 으뜸음 C 기준). 생성 결과도 tokenizer.decode로 같은 형식이 된다.

- 신뢰성: clash_rate (멜로디-코드 충돌률), tension_ratio (조건 충실도 계산용)
- 화성화 품질 (Yeh et al., 2021): CHE, CC, CTD, CTnCTR, PCS, MCTD
- 진행 논리 (말뭉치 단위, refs와 비교): func_tvd (기능 전이 분포의 정답과의 거리), bigram_tvd (코드 바이그램
  분포의 거리), d_to_t (D 다음 T로 해결하는 비율), cadence (8마디 끝이 D→T로 끝나는 비율)
- 곡 흐름 (2026-10-03, 긴 문맥용): repeat_cons (같은 멜로디가 다시 나오는 마디 쌍 중 코드도 같은 비율, micro).
- 곡 구조 (2026-10-06): contrast (멜로디가 **다른** 마디 쌍 중 코드도 다른 비율), switch_at_sect
  (구간 경계에서의 코드 전환율 / 구간 내부 전환율). **repeat_cons는 단독으로 쓰면 안 된다** —
  모든 코드를 같게 내는 모델이 만점을 받는다 (규칙 베이스라인 0.99, 정답은 0.62~0.69).
  실제 음악은 같은 멜로디의 31~38%를 다른 코드로 답한다 (변주·모달 인터체인지). 세 지표 모두
  "정답과의 거리"로 해석하고, repeat_cons가 정답을 넘으면 앞 코드를 베끼는 지름길로 판정한다.
  정답에서도 100%는 아니므로(같은 멜로디에 다른 코드를 붙이는 변주) 정답과의 거리로 읽는다.
- 화성 리듬: chords_per_bar (마디당 코드 수), static_bar_ratio (새 코드가 시작되지 않는 마디 비율),
  long_hold (한 코드가 3마디 이상 이어지는 윈도우 비율)
- 참고: frame_accuracy (16분음표 단위 정답 코드 일치율)
"""
import math
from collections import Counter

from harmony.music import chord_tones, function_of, is_tension_chord

STEP = 0.25  # 16분음표 = 0.25박


# ---------------- 공통 도구 ----------------
def chord_at(chords, t):
    """시각 t(박)에 울리는 코드. 없으면 None."""
    for onset, dur, root, quality in chords:
        if onset <= t < onset + dur:
            return root, quality
    return None


def is_strong_beat(onset):
    """마디의 1박 또는 3박에서 시작하는 음."""
    return abs(onset % 2) < 1e-9


def is_clash(pitch_class, root, quality):
    """비화성음이 코드 구성음보다 반음 위에 있으면 충돌 (회피음, CLAUDE.md 6.4절)."""
    tones = chord_tones(root, quality)
    if pitch_class in tones:
        return False
    return any((pitch_class - t) % 12 == 1 for t in tones)


def _centroid(pcs):
    """Harte et al. (2006) tonal centroid: 피치 클래스 집합 → 6차원 벡터."""
    r = (1.0, 1.0, 0.5)
    v = [0.0] * 6
    for pc in pcs:
        for k, (radius, angle) in enumerate(zip(r, (7 * math.pi / 6, 3 * math.pi / 2, 2 * math.pi / 3))):
            v[2 * k] += radius * math.sin(pc * angle)
            v[2 * k + 1] += radius * math.cos(pc * angle)
    return [x / len(pcs) for x in v]


def _dist(a, b):
    return math.dist(a, b)


# ---------------- 신뢰성 지표 ----------------
def clash_counts(w):
    """(충돌한 강박 음 수, 코드가 울리는 중의 강박 음 수)."""
    clashes = total = 0
    for onset, _dur, pitch in w["melody"]:
        if not is_strong_beat(onset):
            continue
        c = chord_at(w["chords"], onset)
        if c is None:
            continue
        total += 1
        clashes += is_clash(pitch % 12, *c)
    return clashes, total


def tension_ratio(w):
    if not w["chords"]:
        return 0.0
    return sum(is_tension_chord(r, q, w["mode"]) for _, _, r, q in w["chords"]) / len(w["chords"])


# ---------------- Yeh et al. (2021) 지표 ----------------
def che(w):
    """코드 히스토그램 엔트로피 (높을수록 다양)."""
    counts = Counter((r, q) for _, _, r, q in w["chords"])
    n = sum(counts.values())
    return -sum(c / n * math.log(c / n) for c in counts.values()) if n else 0.0


def cc(w):
    """코드 커버리지: 서로 다른 코드 수."""
    return len({(r, q) for _, _, r, q in w["chords"]})


def ctd(w):
    """인접 코드 간 tonal distance 평균 (낮을수록 매끄러움)."""
    cs = [_centroid(chord_tones(r, q)) for _, _, r, q in w["chords"]]
    if len(cs) < 2:
        return 0.0
    return sum(_dist(a, b) for a, b in zip(cs, cs[1:])) / (len(cs) - 1)


def ctnctr(w):
    """(코드톤 + 적절한 비화성음) / (코드톤 + 비화성음). 적절한 비화성음 = 다음 음과 2반음 이내."""
    mel = w["melody"]
    nc = nn = np_ = 0
    for i, (onset, _dur, pitch) in enumerate(mel):
        c = chord_at(w["chords"], onset)
        if c is None:
            continue
        if pitch % 12 in chord_tones(*c):
            nc += 1
        else:
            nn += 1
            if i + 1 < len(mel) and abs(mel[i + 1][2] - pitch) <= 2:
                np_ += 1
    return (nc + np_) / (nc + nn) if nc + nn else 0.0


_PCS_SCORE = {0: 1, 3: 1, 4: 1, 7: 1, 8: 1, 9: 1, 5: 0}  # 협화 +1, 완전4도 0, 나머지 -1


def pcs(w):
    """피치 협화도: 16분음표마다 멜로디 음과 각 코드 구성음 사이 음정 점수의 평균."""
    total = n = 0
    for onset, dur, pitch in w["melody"]:
        steps = max(1, round(dur / STEP))
        for k in range(steps):
            c = chord_at(w["chords"], onset + k * STEP)
            if c is None:
                continue
            for t in chord_tones(*c):
                total += _PCS_SCORE.get((pitch - t) % 12, -1)
                n += 1
    return total / n if n else 0.0


def mctd(w):
    """멜로디 음과 코드 사이 tonal distance의 음길이 가중 평균 (낮을수록 잘 어울림)."""
    total = weight = 0.0
    for onset, dur, pitch in w["melody"]:
        c = chord_at(w["chords"], onset)
        if c is None:
            continue
        total += dur * _dist(_centroid([pitch % 12]), _centroid(chord_tones(*c)))
        weight += dur
    return total / weight if weight else 0.0


# ---------------- 화성 리듬 ----------------
def chords_per_bar(w):
    return len(w["chords"]) / w["n_bars"]


def static_bar_ratio(w):
    """새 코드가 시작되지 않는(이전 코드가 이어지거나 코드가 없는) 마디 비율."""
    started = {int(onset // 4) for onset, *_ in w["chords"]}
    return sum(b not in started for b in range(w["n_bars"])) / w["n_bars"]


def longest_hold(w):
    """같은 코드가 이어지는 가장 긴 구간의 마디 수 (연속된 같은 코드는 전처리·디코딩에서 합쳐져 있음).

    첫 코드가 나오기 전의 빈 마디는 세지 않는다.
    """
    started = {int(onset // 4) for onset, *_ in w["chords"]}
    best = run = 0
    for b in range(w["n_bars"]):
        if b in started:
            run = 1
        elif run:
            run += 1
        best = max(best, run)
    return best


LONG_HOLD_BARS = 3


# ---------------- 참고 지표 ----------------
def frame_accuracy(pred, ref):
    """16분음표 단위로 (근음, 품질)이 정답과 같은 비율. 정답 코드가 울리는 칸만 센다."""
    hit = n = 0
    for k in range(round(ref["n_bars"] * 4 / STEP)):
        t = k * STEP
        r = chord_at(ref["chords"], t)
        if r is None:
            continue
        n += 1
        hit += chord_at(pred["chords"], t) == r
    return hit / n if n else 0.0


# ---------------- 진행 논리 (말뭉치 단위) ----------------
def _distribution(counter):
    n = sum(counter.values())
    return {k: v / n for k, v in counter.items()} if n else {}


def _tvd(p, q):
    """두 분포의 total variation distance (0 = 같음, 1 = 완전히 다름)."""
    return 0.5 * sum(abs(p.get(k, 0) - q.get(k, 0)) for k in set(p) | set(q))


def progression_counts(windows):
    funcs, bigrams = Counter(), Counter()
    d_total = d_to_t = cadences = full = 0
    for w in windows:
        seq = [(r, q) for _, _, r, q in w["chords"]]
        fs = [function_of(r, w["mode"]) for r, _ in seq]
        for a, b in zip(fs, fs[1:]):
            funcs[(a, b)] += 1
            if a == "D":
                d_total += 1
                d_to_t += b == "T"
        bigrams.update(zip(seq, seq[1:]))
        if w["n_bars"] >= 8 and len(fs) >= 2:   # 8마디 이상 윈도우의 끝 (긴 문맥 윈도우 포함)
            full += 1
            cadences += fs[-2:] == ["D", "T"]
    return {"funcs": funcs, "bigrams": bigrams, "d_to_t": d_to_t / d_total if d_total else 0.0,
            "cadence": cadences / full if full else 0.0}


def progression_stats(preds, refs):
    p, r = progression_counts(preds), progression_counts(refs)
    return {"func_tvd": _tvd(_distribution(p["funcs"]), _distribution(r["funcs"])),
            "bigram_tvd": _tvd(_distribution(p["bigrams"]), _distribution(r["bigrams"])),
            "d_to_t": p["d_to_t"], "cadence": p["cadence"]}


# ---------------- 곡 흐름 (반복 일관성) ----------------
def _bar_melody(w, bar):
    lo = bar * 4
    return tuple((round(on - lo, 2), p, round(d, 2)) for on, d, p in w["melody"] if lo <= on < lo + 4)


def _bar_chords(w, bar):
    return tuple(chord_at(w["chords"], bar * 4 + beat) for beat in range(4))


def contrast_counts(w, min_notes=2):
    """(멜로디가 다른 마디 쌍 중 코드도 다른 쌍 수, 그 쌍 수). repeat_counts의 짝 (2026-10-06).

    `repeat_cons` 단독으로는 "모든 코드를 같게 내는 모델"이 만점을 받는다 (규칙 베이스라인 0.99).
    바뀌어야 할 때 바뀌는지를 함께 봐야 한다. 정답 값과의 거리로 해석한다.
    """
    bars = [(_bar_melody(w, b), _bar_chords(w, b)) for b in range(w["n_bars"])]
    bars = [(m, c) for m, c in bars if len(m) >= min_notes]
    diff = pairs = 0
    for i, (m1, c1) in enumerate(bars):
        for m2, c2 in bars[i + 1:]:
            if m1 != m2:
                pairs += 1
                diff += c1 != c2
    return diff, pairs


def switch_counts(w, min_notes=0):
    """(경계 마디에서 코드가 바뀐 수, 경계 수, 내부 마디에서 바뀐 수, 내부 마디 수).

    `switch_at_sect` = (경계 전환율) / (내부 전환율). 전환이 **제자리에서** 일어나는지 본다.
    1에 가까우면 구간 경계를 구분하지 못한다는 뜻이다 (예: 8마디마다 기계적으로 리셋하는 조각 생성).
    경계는 `section_starts`(모든 내부 구간 시작)를 쓴다.
    """
    sect = set(w.get("section_starts") or ())
    on = off = n_on = n_off = 0
    for bar in range(1, w["n_bars"]):
        prev, cur = _bar_chords(w, bar - 1), _bar_chords(w, bar)
        changed = prev != cur
        if bar in sect:
            n_on += 1
            on += changed
        else:
            n_off += 1
            off += changed
    return on, n_on, off, n_off


def repeat_counts(w, min_notes=2):
    """(같은 멜로디 마디 쌍 중 코드도 같은 쌍 수, 같은 멜로디 마디 쌍 수). 음 min_notes개 미만인 마디는 제외."""
    groups = {}
    for bar in range(w["n_bars"]):
        sig = _bar_melody(w, bar)
        if len(sig) >= min_notes:
            groups.setdefault(sig, []).append(bar)
    same = pairs = 0
    for bars in groups.values():
        for i, a in enumerate(bars):
            for b in bars[i + 1:]:
                pairs += 1
                same += _bar_chords(w, a) == _bar_chords(w, b)
    return same, pairs


# ---------------- 집계 ----------------
def evaluate(preds, refs=None):
    """윈도우 리스트에 대한 지표 평균. refs가 있으면 frame_accuracy와 진행 논리 지표도 계산한다.

    clash_rate는 전체 강박 음 기준(micro), 나머지는 윈도우 평균(macro).
    """
    clashes = strong = rep_same = rep_pairs = con_diff = con_pairs = 0
    sw_on = sw_n_on = sw_off = sw_n_off = 0
    sums = Counter()
    for i, w in enumerate(preds):
        c, t = clash_counts(w)
        clashes += c
        strong += t
        s, n = repeat_counts(w)
        rep_same += s
        rep_pairs += n
        d, dn = contrast_counts(w)
        con_diff += d
        con_pairs += dn
        a, an, b, bn = switch_counts(w if w.get("section_starts") else {**w, "section_starts": refs[i].get("section_starts") if refs else ()})
        sw_on += a
        sw_n_on += an
        sw_off += b
        sw_n_off += bn
        for name, fn in (("tension_ratio", tension_ratio), ("CHE", che), ("CC", cc), ("CTD", ctd),
                         ("CTnCTR", ctnctr), ("PCS", pcs), ("MCTD", mctd),
                         ("chords_per_bar", chords_per_bar), ("static_bars", static_bar_ratio),
                         ("long_hold", lambda w: float(longest_hold(w) >= LONG_HOLD_BARS))):
            sums[name] += fn(w)
        if refs is not None:
            sums["frame_acc"] += frame_accuracy(w, refs[i])
    on_rate = sw_on / sw_n_on if sw_n_on else float("nan")
    off_rate = sw_off / sw_n_off if sw_n_off else float("nan")
    out = {"clash_rate": clashes / strong if strong else 0.0,
           "repeat_cons": rep_same / rep_pairs if rep_pairs else float("nan"),
           "contrast": con_diff / con_pairs if con_pairs else float("nan"),
           "switch_at_sect": on_rate / off_rate if off_rate else float("nan")}
    out.update({k: v / len(preds) for k, v in sums.items()})
    if refs is not None:
        out.update(progression_stats(preds, refs))
    return out
