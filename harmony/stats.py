"""통계: 곡 단위(클러스터) 부트스트랩 신뢰구간 (CLAUDE.md 0.7절 4번).

한 곡에서 8마디 윈도우가 여러 개 나오므로 윈도우는 독립 표본이 아니다.
(VALID 8마디 150개 = 곡 119개, 31곡이 윈도우 2개씩 낸다.)
윈도우를 그대로 리샘플링하면 신뢰구간이 실제보다 좁아진다 → **곡을 리샘플링한다.**
"""
import random


def song_of(window_id):
    """윈도우 id에서 곡 id를 뽑는다. "<구간id>#<번호>"(8마디) 또는 "<첫 구간id>~<구간 수>@<길이>b<시작>"(긴 문맥)."""
    return window_id.split("#")[0].split("~")[0]


def bootstrap_ci(values, groups, n_boot=2000, alpha=0.05, seed=0):
    """곡 단위 부트스트랩으로 평균의 (lo, hi) 백분위 신뢰구간을 낸다.

    values: 윈도우별 값. groups: 같은 길이의 곡 id. nan은 버린다.
    """
    pairs = {}
    for v, g in zip(values, groups):
        if v == v:
            pairs.setdefault(g, []).append(v)
    songs = list(pairs)
    if len(songs) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        picked = [pairs[songs[rng.randrange(len(songs))]] for _ in songs]
        flat = [v for group in picked for v in group]
        means.append(sum(flat) / len(flat))
    means.sort()
    lo = means[int((alpha / 2) * (n_boot - 1))]
    hi = means[int((1 - alpha / 2) * (n_boot - 1))]
    return (lo, hi)


def mean_ci(values, groups, **kw):
    """(평균, lo, hi). 비교 시 두 구간이 겹치지 않으면 차이가 유의하다고 본다."""
    finite = [v for v in values if v == v]
    mean = sum(finite) / len(finite) if finite else float("nan")
    lo, hi = bootstrap_ci(values, groups, **kw)
    return mean, lo, hi


def ratio_ci(nums, dens, groups, n_boot=2000, alpha=0.05, seed=0):
    """비율 지표(분자합/분모합)의 곡 단위 부트스트랩 신뢰구간.

    clash_rate·repeat_cons처럼 micro 비율은 윈도우 평균이 아니라 합의 비라서
    윈도우별 (분자, 분모)를 곡 단위로 리샘플링해야 한다.
    """
    pairs = {}
    for a, b, g in zip(nums, dens, groups):
        cur = pairs.setdefault(g, [0.0, 0.0])
        cur[0] += a
        cur[1] += b
    songs = list(pairs)
    if len(songs) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    out = []
    for _ in range(n_boot):
        num = den = 0.0
        for _ in songs:
            a, b = pairs[songs[rng.randrange(len(songs))]]
            num += a
            den += b
        out.append(num / den if den else float("nan"))
    out = sorted(v for v in out if v == v)
    if not out:
        return (float("nan"), float("nan"))
    return (out[int((alpha / 2) * (len(out) - 1))], out[int((1 - alpha / 2) * (len(out) - 1))])
