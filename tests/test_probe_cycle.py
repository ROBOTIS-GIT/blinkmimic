import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from blinkmimic.eprobe import probe_tiles, sweep_bounds, sweep_decay

# train.py imports these; tests that execute its blocks provide them the same way.
EPROBE_HELPERS = dict(probe_tiles=probe_tiles, sweep_bounds=sweep_bounds, sweep_decay=sweep_decay)

from blinkmimic.sampling_bins import ProbeCycle, probe_distribution, record_probe_failures


@pytest.mark.parametrize("limit", [0, 100])
def test_unlimited_or_unneeded_limit_keeps_original_tiles_and_random_stream(limit):
    tree = ast.parse((Path(__file__).parents[1] / "src/blinkmimic/train.py").read_text())
    setup = next(n for n in tree.body if isinstance(n, ast.If)
                 and isinstance(n.test, ast.Name) and n.test.id == "EPROBE")
    motion = SimpleNamespace(names=["a", "b"], clip_start=torch.tensor([0, 30]),
                             clip_end=torch.tensor([29, 59]), num_bins=2, bin_clip=torch.tensor([0, 1]))
    ns = dict(**EPROBE_HELPERS, torch=torch, EPROBE=True, motion=motion, dev="cpu", ProbeCycle=ProbeCycle, start_it=0,
              args=SimpleNamespace(eprobe_tile=10, eprobe_max=limit, seed=0, eprobe_async=0),
              pi_avg=SimpleNamespace(module=object()), robot=None, mdp=None,
              TrackingSim=lambda *a, **k: None, make_sim=lambda r: None)
    rng = torch.get_rng_state().clone()
    exec(compile(ast.Module(body=[setup], type_ignores=[]), "train.py", "exec"), ns)
    assert ns["EP_CYCLE"] is None
    assert ns["EP_TILE"].tolist() == [0, 10, 20, 30, 40, 50]
    assert ns["P_EP"] == 6
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("total,capacity", [(10, 4), (8, 4), (7, 1)])
def test_cycle_covers_every_tile_once_and_masks_padding(total, capacity):
    rng = torch.get_rng_state().clone()
    cycle = ProbeCycle(total, capacity, "cpu", 12)
    first = None
    for _ in range(2):
        batches = []
        while sum(len(batch) for batch in batches) < total:
            indices, count = cycle.next()
            assert indices.shape == (capacity,)
            assert 0 < count <= capacity
            batches.append(indices[:count])
        order = torch.cat(batches)
        assert sorted(order.tolist()) == list(range(total))
        if first is None:
            first = order
        else:
            assert not torch.equal(first, order)
    assert torch.equal(rng, torch.get_rng_state())


def test_partial_sweep_discards_padding_and_decays_by_coverage():
    # Exercise the actual trainer's result path without starting a simulator.
    tree = ast.parse((Path(__file__).parents[1] / "src/blinkmimic/train.py").read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "eprobe_finish")
    counts = torch.tensor([10., 0.])
    motion = SimpleNamespace(frame_bin=torch.tensor([0, 1]), clip_id=torch.tensor([0, 1]),
                             names=["a", "b"], clip_start=torch.tensor([0, 1]))
    ns = dict(**EPROBE_HELPERS, torch=torch, motion=motion, EP_FAIL=counts, EP_COUNT=4, EP_CYCLE=object(),
              EP_TILE_ALL=torch.arange(10), EP_NEXT=torch.tensor([0, 1]), ITER_NOW=[0],
              args=SimpleNamespace(eprobe_decay=.7, eprobe_share=.15, eprobe_win=0, eprobe_async=0),
              time=SimpleNamespace(time=lambda: 0.), env=SimpleNamespace(set_focus=lambda *args: None),
              record_probe_failures=record_probe_failures, probe_distribution=probe_distribution)
    exec(compile(ast.Module(body=[function], type_ignores=[]), "train.py", "exec"), ns)
    for count in (4, 4, 2):
        ns["EP_COUNT"] = count
        # Padded slots falsely report failures: they must not enter the statistics.
        failures = torch.full((4,), -1)
        failures[count:] = 1
        ns["eprobe_finish"](0, 0, 0, failures)
    torch.testing.assert_close(counts, torch.tensor([7., 0.]))
    ns["EP_CYCLE"] = None
    ns["EP_COUNT"] = 2
    ns["eprobe_finish"](0, 0, 0, torch.tensor([-1, 1]))
    torch.testing.assert_close(counts, torch.tensor([4.9, 1.]))
