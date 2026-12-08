"""Probe helpers shared by train.py and external trainers."""

import pytest
import torch

from blinkmimic.eprobe import probe_tiles, sweep_bounds, sweep_decay


def test_tiles_and_bounds_match_the_trainer_formulas():
    clip_start, clip_end = torch.tensor([0, 30, 302]), torch.tensor([29, 301, 303])
    clip_id = torch.repeat_interleave(torch.arange(3), clip_end - clip_start + 1)
    tiles = probe_tiles(clip_start, clip_end, 100)
    # The last two frames of a clip never start a tile, so a 2-frame clip has none.
    assert tiles.tolist() == [0, 30, 130, 230]
    f0, stop, fcap = sweep_bounds(tiles, 50, clip_id[tiles], clip_start, clip_end, 100)
    assert f0.tolist() == [0, 30, 80, 180]
    assert stop.tolist() == [29, 130, 230, 301]
    assert fcap.tolist() == [28, 130, 230, 300]


def test_partial_decay_multiplies_to_the_full_decay_over_a_cycle():
    assert sweep_decay(.7, 3, 10, False) == .7
    cycle = [sweep_decay(.7, count, 10, True) for count in (4, 4, 2)]
    assert cycle[0] * cycle[1] * cycle[2] == pytest.approx(.7)

