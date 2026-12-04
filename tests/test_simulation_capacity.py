"""CCD workspace limits apply before capture without reducing contact capacity."""

from types import SimpleNamespace

import pytest
from mjlab.sim import Simulation

from blinkmimic.env import TrackingSimulation, TrackingSimulationCfg


@pytest.mark.parametrize("limit, expected", [(None, 512), (32, 128)])
def test_ccd_capacity_is_applied_before_initial_capture_and_recapture(monkeypatch, limit, expected):
    captures = []
    monkeypatch.setattr(Simulation, "create_graph", lambda self: captures.append(self.wp_data.naccdmax))
    sim = TrackingSimulation.__new__(TrackingSimulation)
    sim.cfg = TrackingSimulationCfg(nconmax=128, nccdmax=limit)
    sim.num_envs = 4
    for _ in range(2):
        sim._wp_data = SimpleNamespace(naconmax=512, naccdmax=512)
        sim.create_graph()
        assert sim.wp_data.naconmax == 512
    assert captures == [expected, expected]


@pytest.mark.parametrize("limit", [-1, 129])
def test_invalid_ccd_capacity_is_rejected_before_capture(monkeypatch, limit):
    monkeypatch.setattr(Simulation, "create_graph", lambda self: pytest.fail("capture must not start"))
    sim = TrackingSimulation.__new__(TrackingSimulation)
    sim.cfg = TrackingSimulationCfg(nconmax=128, nccdmax=limit)
    sim.num_envs = 4
    sim._wp_data = SimpleNamespace(naconmax=512, naccdmax=512)
    with pytest.raises(ValueError, match="nccdmax"):
        sim.create_graph()
