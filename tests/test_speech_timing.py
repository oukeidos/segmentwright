"""Synthetic coverage and reading budgets for the shared editor."""

from types import SimpleNamespace

import pytest

from segmentwright.resegmentation.ja_runtime import display_rows
from segmentwright.speech_syntax.reading import allowance, validate_adjustments
from segmentwright.speech_syntax.runtime import prediction
from segmentwright.subtitle_spec import Layout


@pytest.fixture
def fit():
    pytest.importorskip("scipy")
    from segmentwright.speech_syntax._solver.fit_timing import fit_timing

    return fit_timing


def _source(*spans):
    return SimpleNamespace(text="a" * len(spans), voice=[[span] for span in spans])


def test_neighbors_limit_new_overlap_in_both_directions(fit):
    spec = Layout(20, 50)
    src = _source((500, 1500), (1350, 2600))
    cues = [(0, 1, 0, 1000, 0), (1, 2, 2000, 3000, 0)]
    assert fit(src, cues, 50, spec) == [(0, 1, 0, 1350, 0), (1, 2, 1500, 3000, 0)]


@pytest.mark.parametrize("lines", [1, 2])
def test_recovery_and_strict_speed(fit, lines):
    spec = Layout(20, 100, max_lines=lines)
    src = _source(*([(100, 2200)] * 20 + [(2500, 3700)] * 20))
    wrap = 10 if lines == 2 else 0
    path = [(0, 20, 0, 2000, wrap), (20, 40, 2000, 4000, 0)]
    fitted = fit(src, path, 100, spec)
    assert fitted == [(0, 20, 0, 2100, wrap), (20, 40, 2100, 4000, 0)]
    strict = spec._replace(strict_cps=True)
    assert fit(src, path, 100, strict) == path
    request = dict(text=src.text, duration_ms=4000)
    data = dict(t=fitted, turn=[], split=[], reading_shortfalls_ms=[0, 100])
    pred = prediction(request, "en", data, spec=spec)
    assert len(display_rows(pred, src.text, mode="speech-syntax", language="en", spec=spec)) == 2
    with pytest.raises(ValueError, match="adjustment"):
        prediction(request, "en", data, spec=strict)
    with pytest.raises(ValueError, match="adjustment"):
        display_rows(pred, src.text, mode="speech-syntax", language="en", spec=strict)
    data.pop("reading_shortfalls_ms")
    with pytest.raises(ValueError, match="timing"):
        prediction(request, "en", data, spec=spec)


def test_padding_alone_does_not_spend_reading_time(fit):
    path = [(0, 1, 0, 2000, 0)]
    assert fit(_source((600, 800)), path, 50, Layout(20, 50)) == path
    silent = SimpleNamespace(text="?", voice=[[(2000, 2300)]])
    assert fit(silent, path, 50, Layout(20, 50)) == path


def test_no_compounded_reduction_below_nominal_budget():
    spec = Layout(30, 100)
    assert allowance(30, 100, spec, edge=False) == 200
    assert allowance(30, 95, spec, edge=False) == 150
    assert allowance(30, 95, spec, edge=True) == 142
    assert allowance(30, 90, spec, edge=False) == 0
    assert allowance(30, 80, spec, edge=False) == 0


@pytest.mark.parametrize("losses", [[0, 130, 100, 0], [0, 160, 30, 150, 0], [101, 0]])
def test_adjacent_shortfalls_cannot_be_offset_by_longer_neighbor(losses):
    spec = Layout(20, 100)
    clock = [
        [20 * n, 20 * (n + 1), 0, n * 3000, n * 3000 + (2000 - loss if loss else 3000)]
        for n, loss in enumerate(losses)
    ]
    with pytest.raises(ValueError):
        validate_adjustments(clock, losses, 100, spec)


def test_short_screen_cannot_be_further_shortened():
    with pytest.raises(ValueError):
        validate_adjustments([[0, 10, 0, 0, 975]], [25], 100, Layout(20, 100))
