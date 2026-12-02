"""The extracted update wrapper must stay import-safe and preserve its lifecycle."""

from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
import subprocess
import sys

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
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(True))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    ready = False
    calls = []

    def update():
        calls.append(True)
        return (torch.tensor(float(len(calls))),)

    wrapped = Graphed(update, lambda: ready)
    assert wrapped()[0].item() == 1
    assert wrapped.calls == 0
    ready = True
    for expected in (2, 3, 4):
        assert wrapped()[0].item() == expected
    assert len(streams) == 2  # one persistent warmup stream
    assert streams[1].waits == [current] * 3
    assert current.waits == [streams[1]] * 3
    first = wrapped()
    ready = False  # after capture, readiness no longer gates replay
    second = wrapped()
    assert len(calls) == 5
    assert len(graphs) == 1 and graphs[0].replays == 2
    assert captured == graphs
    assert len(synchronized) == 2 and len(emptied) == 1
    first[0].fill_(-1)
    assert second[0].item() == wrapped.out[0].item() == 5
