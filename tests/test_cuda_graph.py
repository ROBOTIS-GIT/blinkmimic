"""The extracted update wrapper must stay import-safe and preserve its lifecycle."""

from contextlib import contextmanager, nullcontext
import ast
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import torch

from blinkmimic.cuda_graph import Graphed


def test_import_does_not_parse_cli_or_start_simulation():
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    subprocess.run(
        [sys.executable, "-c", "import sys; sys.argv += ['--not-a-training-option']; "
         "from blinkmimic.cuda_graph import Graphed; "
         "assert 'blinkmimic.train' not in sys.modules; "
         "assert 'blinkmimic.env' not in sys.modules; "
         "assert not any(k == 'mjlab' or k.startswith('mjlab.') for k in sys.modules)"],
        env=env, check=True, capture_output=True, text=True,
    )


def test_ready_warmup_capture_replay_and_output_cloning(monkeypatch):
    streams, graphs, synchronized, emptied = [], [], [], []

    class Stream:
        def __init__(self):
            self.waits = []
            streams.append(self)

        def wait_stream(self, other):
            self.waits.append(other)

    class Graph:
        def __init__(self):
            self.replays = 0
            graphs.append(self)

        def replay(self):
            self.replays += 1

    current = Stream()
    captured = []

    @contextmanager
    def capture(graph):
        captured.append(graph)
        yield

    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", capture)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: synchronized.append(True))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(len(calls)))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    ready = False
    calls = []

    def update():
        calls.append(True)
        return (torch.tensor(float(len(calls))),)

    wrapped = Graphed(update, lambda: ready)
    assert wrapped()[0].item() == 1
    assert wrapped.calls == 0
    assert not synchronized and not emptied
    ready = True
    for expected in (2, 3, 4):
        assert wrapped()[0].item() == expected
        assert len(synchronized) == len(emptied) == 1
        assert emptied == [1]  # cleanup precedes the first warmup update
    assert len(streams) == 2  # one persistent warmup stream
    assert streams[1].waits == [current] * 3
    assert current.waits == [streams[1]] * 3
    first = wrapped()
    ready = False  # after capture, readiness no longer gates replay
    second = wrapped()
    assert len(calls) == 5
    assert len(graphs) == 1 and graphs[0].replays == 2
    assert captured == graphs
    assert len(synchronized) == 3 and len(emptied) == 2  # first warmup, then the original capture cleanup
    assert emptied == [1, 4]
    first[0].fill_(-1)
    assert second[0].item() == wrapped.out[0].item() == 5


def test_collection_clears_setup_cache_once_before_first_simulation_step(monkeypatch):
    tree = ast.parse((Path(__file__).parents[1] / "src/blinkmimic/train.py").read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "collect_graphed_step")
    # The simulator imports are only needed when the later capture branch runs.
    monkeypatch.setitem(sys.modules, "warp", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mjlab.sim.sim_data", SimpleNamespace(TorchArray=object))
    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("synchronize"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))

    def collect_core():
        events.append("simulate")
        return {"reward": torch.ones(1)}

    ns = dict(torch=torch, CG={"calls": 0}, obs_hist=torch.zeros(2, 3, 4),
              env=SimpleNamespace(f=torch.zeros(2), ep_step=torch.zeros(2), a_prev=torch.zeros(2, 23)),
              buffer=SimpleNamespace(advance_host=lambda: events.append("advance")), _collect_core=collect_core)
    exec(compile(ast.Module(body=[function], type_ignores=[]), "train.py", "exec"), ns)
    for _ in range(3):
        assert ns["collect_graphed_step"]()["reward"].item() == 1
    assert events == ["synchronize", "empty_cache", "simulate", "advance", "simulate", "advance", "simulate", "advance"]
