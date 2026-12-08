"""Stream selection must not change probe scheduling or failure delivery."""

import argparse
import ast
import copy
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from blinkmimic.eprobe import probe_tiles, sweep_bounds, sweep_decay

# train.py imports these; tests that execute its blocks provide them the same way.
EPROBE_HELPERS = dict(probe_tiles=probe_tiles, sweep_bounds=sweep_bounds, sweep_decay=sweep_decay)


TRAIN = ast.parse((Path(__file__).parents[1] / "src/blinkmimic/train.py").read_text())


def test_main_stream_is_opt_in():
    argument = next(n for n in TRAIN.body if isinstance(n, ast.Expr)
                    and isinstance(n.value, ast.Call) and n.value.args
                    and isinstance(n.value.args[0], ast.Constant)
                    and n.value.args[0].value == "--eprobe_main_stream")
    parser = argparse.ArgumentParser()
    exec(compile(ast.Module(body=[argument], type_ignores=[]), "train.py", "exec"), {"parser": parser})
    assert parser.parse_args([]).eprobe_main_stream is False
    assert parser.parse_args(["--eprobe_main_stream"]).eprobe_main_stream is True


@pytest.mark.parametrize("main_stream", [False, True])
@pytest.mark.parametrize("async_steps", [0, 2])
def test_stream_choice_and_deferred_failure_delivery(monkeypatch, main_stream, async_steps):
    streams, active, replayed, results = [], [], [], []

    class Stream:
        def __init__(self):
            self.waits, self.events = [], []
            streams.append(self)

        def wait_stream(self, other):
            self.waits.append(other)

        def wait_event(self, event):
            self.events.append(event)

    class Event:
        def record(self, stream):
            self.stream = stream

    @contextmanager
    def use_stream(stream):
        active.append(stream)
        yield
        active.pop()

    current = Stream()
    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    monkeypatch.setattr(torch.cuda, "stream", use_stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    setup = next(n for n in TRAIN.body if isinstance(n, ast.If)
                 and isinstance(n.test, ast.Name) and n.test.id == "EPROBE")
    tick = next(n for n in TRAIN.body if isinstance(n, ast.FunctionDef) and n.name == "eprobe_async_tick")
    failures = torch.tensor([3, -1])
    ns = dict(**EPROBE_HELPERS, torch=torch, copy=copy, EPROBE=True, dev="cpu", start_it=0,
              args=SimpleNamespace(eprobe_tile=10, eprobe_max=0, seed=0, eprobe_graph=True,
                                   eprobe_async=async_steps, eprobe_main_stream=main_stream),
              motion=SimpleNamespace(names=["a"], clip_start=torch.tensor([0]), clip_end=torch.tensor([20]),
                                     num_bins=1, bin_clip=torch.tensor([0])),
              pi_avg=SimpleNamespace(module=object()), robot=None, mdp=None,
              TrackingSim=lambda *a, **k: None, make_sim=lambda r: None,
              EPG={"graph": SimpleNamespace(replay=lambda: replayed.append(active[-1])), "fail_f": failures},
              eprobe_finish=lambda *args: results.append(args))
    exec(compile(ast.Module(body=[setup, tick], type_ignores=[]), "train.py", "exec"), ns)
    if not async_steps:
        assert ns["EP_SIDE"] is None
        assert streams == [current]
        return
    selected = ns["EP_SIDE"]
    assert (selected is current) == main_stream
    assert len(streams) == (1 if main_stream else 2)
    ns["EP_ASYNC"].update(it=10, lead=3, t0=0., left=5, first=True)
    for remaining in (3, 1, 0):
        ns["eprobe_async_tick"](False)
        assert not results
        ns["eprobe_async_tick"](True)
        assert ns["EP_ASYNC"]["left"] == remaining
    assert replayed == [selected] * 5
    assert selected.waits == ([] if main_stream else [current])
    event = ns["EP_ASYNC"]["done"]
    assert event.stream is selected
    ns["eprobe_async_tick"](False)
    ns["eprobe_async_tick"](False)
    assert not ns["EP_ASYNC"] and len(results) == 1
    assert current.events == [event]
    assert results[0][:3] == (10, 3, 0.)
    failures.fill_(999)
    assert results[0][3].tolist() == [3, -1]  # result is independent of the reusable graph buffer
