"""곡 단위 부트스트랩 신뢰구간 단위 테스트 (harmony/stats.py)."""
from harmony.stats import bootstrap_ci, mean_ci, song_of


def test_song_of_strips_section():
    assert song_of("JNgq-aKWgrz#0") == "JNgq-aKWgrz"
    assert song_of("abc#12") == "abc"
    assert song_of("abc") == "abc"


def test_ci_brackets_the_mean():
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    songs = [f"s{i}" for i in range(6)]
    mean, lo, hi = mean_ci(values, songs, n_boot=500)
    assert mean == 3.5
    assert lo <= mean <= hi


def test_constant_values_give_zero_width_ci():
    values = [2.0] * 10
    songs = [f"s{i}" for i in range(10)]
    mean, lo, hi = mean_ci(values, songs, n_boot=200)
    assert (mean, lo, hi) == (2.0, 2.0, 2.0)


def test_clustered_ci_is_wider_than_independent_ci():
    """같은 값들이 한 곡에 묶여 있으면 유효 표본이 줄어 구간이 넓어져야 한다."""
    # 값이 곡 안에서는 같고 곡 사이에서 갈릴 때 클러스터링이 가장 크게 작용한다
    values = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    independent = [f"s{i}" for i in range(8)]
    clustered = ["a", "a", "b", "b", "c", "c", "d", "d"]
    lo_i, hi_i = bootstrap_ci(values, independent, n_boot=800)
    lo_c, hi_c = bootstrap_ci(values, clustered, n_boot=800)
    assert (hi_c - lo_c) > (hi_i - lo_i)


def test_nan_values_are_dropped():
    values = [1.0, float("nan"), 3.0]
    songs = ["a", "b", "c"]
    mean, lo, hi = mean_ci(values, songs, n_boot=200)
    assert mean == 2.0
    assert lo <= 2.0 <= hi


def test_single_song_cannot_be_bootstrapped():
    lo, hi = bootstrap_ci([1.0, 2.0], ["a", "a"], n_boot=100)
    assert lo != lo and hi != hi      # nan


def test_ci_is_deterministic_for_a_given_seed():
    values = [1.0, 5.0, 2.0, 8.0, 3.0]
    songs = [f"s{i}" for i in range(5)]
    assert bootstrap_ci(values, songs, n_boot=300, seed=7) == bootstrap_ci(values, songs, n_boot=300, seed=7)
