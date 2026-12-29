"""Synthetic checks for channel attribution and its layout-independent record."""

import json
from copy import deepcopy
from itertools import pairwise, product
from types import SimpleNamespace

import numpy as np
import pytest

from segmentwright.speech_syntax._solver import speaker_cost as roles
from segmentwright.speech_syntax._solver.speaker_cost_projection import projected_voice
from segmentwright.speech_syntax._solver.unicode import View


def test_switch_margins_agree_with_enumerating_channel_sequences():
    scores = np.array([[3.1, 0.5, 0], [0.3, 3.7, 0], [0.1, 1.2, 0], [2.5, 0, 0]])
    transitions = [1.0, 0.9, 1.4]
    paths = {}
    for labels in product(range(3), repeat=len(scores)):
        value = sum(row[label] for row, label in zip(scores, labels, strict=True))
        switches = []
        for (a, b), cost in zip(pairwise(labels), transitions, strict=True):
            switches.append(a != b and 2 not in (a, b))
            if a != b:
                value -= 0.65 if 2 in (a, b) else cost
        key = tuple(switches)
        paths[key] = max(value, paths.get(key, float("-inf")))
    expected = {}
    for i, changed in enumerate(max(paths, key=paths.get)):
        if changed:
            margin = max(paths.values()) - max(v for k, v in paths.items() if not k[i])
            expected[i] = round(roles.TURN * min(2, max(1, margin / roles._SWITCH)))
    assert expected.keys() == {0, 2}
    assert dict(roles._changes(scores, transitions)) == expected


def test_unknown_speaker_and_repeated_frames():
    frames = np.zeros((20, 2))
    frames[:10, 0] = frames[10:, 1] = 1
    units = [(0, 1), (1, 2), (2, 3)]
    voice = [[(0, 100)], [], [(100, 200)]]
    scores = roles._emissions(frames, units, voice)
    voice[0].append((0, 100))
    assert np.array_equal(scores, roles._emissions(frames, units, voice))
    assert list(roles._changes(scores, [1.0, 1.0])) == []


def test_moss_only_compares_adjacent_labels_from_the_same_window():
    def item(window, index, position):
        return dict(
            window=window,
            id=f"moss{window}.{index}",
            src="moss",
            speaker=f"s{position}",
            left=True,
            right=True,
            indices=[position],
            ambiguous=False,
        )

    view = View("Q? Y")
    start = item(1, 0, 0)
    assert not roles._observations(view, [start, item(2, 1, 3)])[1]
    assert not roles._observations(view, [start, item(1, 2, 3)])[1]
    assert roles._observations(view, [start, item(1, 1, 3)])[1][3] == 1


def test_evidence_uses_larger_charge_once_and_never_changes_fixed_boundaries():
    source = SimpleNamespace(
        text="Q? Y",
        N=4,
        D=1800,
        legal={2},
        turns=set(),
        split21=set(),
        obs={},
        raw={"turns": {}},
        join={},
        scores={2: {"L": 0}},
        left={2: 0},
        right={2: 3},
        Z={2: {"l": 900, "r": 900}},
        voice=[[(0, 900)], [], [], [(900, 1800)]],
        T=[[0, 900], [900, 900], [900, 900], [900, 1800]],
    )
    activity = np.zeros((180, 8), dtype=np.float32)
    activity[:90, 0] = activity[90:, 1] = 1
    before = deepcopy(source)
    evidence = roles.speaker_evidence(source, [], activity, [], [])
    roles.validate_evidence(json.loads(json.dumps(evidence)), source.N)
    assert source == before
    ((lo, hi, charge, limit),) = evidence
    assert charge > roles.TURN
    assert (lo, hi) == (1, 3)
    assert limit > 0
    for rate in (limit, limit + 1):
        assert roles.speaker_costs(evidence, rate) == [(1, 3, charge)]

    # Without aligned support only the independent local channel test fires.
    source.voice = [[], [], [], []]
    local = roles.speaker_evidence(source, [], activity, [], [])
    assert roles.speaker_costs(local, limit) == [(1, 3, roles.TURN)]
    assert roles.speaker_costs(local, limit + 1) == []
    source.split21.add(1)
    assert roles.speaker_evidence(source, [], activity, [], []) == []


@pytest.mark.parametrize(
    "text, cut, left, right",
    [
        ("A+", 1, 900, None),
        ("$5", 1, None, 900),
        ("Q? 😊", 2, 900, None),
        ("+? B", 2, None, 900),
        ("++", 1, None, None),
    ],
)
def test_untimed_symbols_do_not_supply_pause_or_local_channel_evidence(text, cut, left, right):
    source = SimpleNamespace(
        text=text,
        N=len(text),
        D=1800,
        legal={cut},
        turns=set(),
        split21=set(),
        obs={},
        raw={"turns": {}},
        join={},
        scores={cut: {}},
        left={cut: 0},
        right={cut: len(text) - 1},
        Z={cut: {"l": left, "r": right}},
        voice=[[] for _ in text],
        T=[[0, 900], *[[900, 900] for _ in text[1:-1]], [900, 1800]],
    )
    activity = np.zeros((180, 2))
    activity[:90, 0] = activity[90:, 1] = 1
    before = deepcopy(source)
    assert roles.speaker_evidence(source, [], activity, [], []) == []
    assert source == before

    # A missing boundary clock must not discard independent voiced channel evidence.
    source.voice[0] = [(0, 900)]
    source.voice[-1] = [(900, 1800)]
    ((lo, hi, charge, limit),) = roles.speaker_evidence(source, [], activity, [], [])
    assert (lo, hi) == (1, len(text) - 1)
    assert charge >= roles.TURN
    assert limit == 0


def test_punctuation_time_recovery_respects_speech_holes_and_prior_corrections():
    source = SimpleNamespace(
        text="A!",
        N=2,
        D=500,
        T=[[100, 200], [200, 300]],
        voice=[[(100, 200)], []],
        raw={
            "turns": {},
            "support": [{"start": 0, "end": 1, "support": [[100, 200]]}],
            "fixed_support": [],
            "holes": [[240, 250]],
        },
    )
    inputs = ([(0, 1)], [[0, 2, 100, 300]], [[180, 280]])
    before = deepcopy(source)
    voice, times = projected_voice(source, *inputs)
    assert voice[0] == [(100, 240), (250, 280)]
    assert times[0] == (100, 300)
    assert source == before
    source.raw["turns"]["1"] = [240, 300]
    assert projected_voice(source, *inputs) == (source.voice, source.T)
    source.raw["turns"].clear()
    source.T[1][1] = 299
    assert projected_voice(source, *inputs) == (source.voice, source.T)


@pytest.mark.parametrize(
    "record",
    [
        None,
        [None],
        [[]],
        [[1, 2, 0, True]],
        [[1, 2, 0, 0]],
        [[1, 2, -1, 2]],
        [[1, 2, 1 << 50, 1]],
        [[1, 2, 0, 1 << 55]],
        [[2, 1, 0, 1]],
        [[1, 2, 0, 1], [2, 3, 0, 1]],
        [[1, 4, 0, 1]],
        [[0, 1, 0, 1]],
    ],
)
def test_reject_invalid_saved_evidence(record):
    with pytest.raises(ValueError):
        roles.validate_evidence(record, 4)
