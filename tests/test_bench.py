import time

from kvlab.bench import _timed


def test_timed_is_the_median_so_one_slow_repeat_does_not_move_it():
    calls = []

    def fn():
        calls.append(1)
        time.sleep(0.2 if len(calls) == 3 else 0.01)

    assert _timed(fn, repeats=5) < 0.03
