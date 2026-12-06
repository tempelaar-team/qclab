"""
This module contains tests of the execution of Tasks on a sub-batch of trajectories.
"""

import numpy as np
from qclab import Simulation, Algorithm, tasks
from qclab.models import SpinBoson


def test_execute_task_sub_batch_settings():
    """
    Simulation.execute_task_sub_batch executes the Task with a copy of the Simulation
    object whose batch size is that of the sub-batch, sharing the Model and Algorithm
    objects, and leaves the settings of the Simulation object unchanged.
    """
    sim = Simulation({"batch_size": 10})
    sim.model = SpinBoson()
    sim.algorithm = Algorithm()

    def probe_task(sub_batch_sim, state, parameters):
        state["batch_size"] = sub_batch_sim.settings.batch_size
        state["model"] = sub_batch_sim.model
        state["algorithm"] = sub_batch_sim.algorithm
        sub_batch_sim.settings.dt_update = 0.5
        return state, parameters

    state, _ = sim.execute_task_sub_batch(probe_task, {}, {}, 3)
    assert state["batch_size"] == 3
    assert state["model"] is sim.model
    assert state["algorithm"] is sim.algorithm
    assert sim.settings.batch_size == 10
    assert sim.settings.dt_update != 0.5


def test_execute_task_sub_batch():
    """
    Simulation.execute_task_sub_batch executes a Task for a sub-batch, giving the same
    result for the sub-batch as executing it for the full batch.
    """
    sim = Simulation({"batch_size": 6})
    sim.model = SpinBoson()
    sim.model.initialize_constants()
    sim.algorithm = Algorithm()
    rng = np.random.default_rng(31)
    num_classical_coordinates = sim.model.constants.num_classical_coordinates
    z = rng.normal(size=(6, num_classical_coordinates)) + 1j * rng.normal(
        size=(6, num_classical_coordinates)
    )
    sub_batch_ind = np.array([1, 4])
    for task in (tasks.update_h_q_tot, tasks.update_classical_force):
        full_state, _ = task(sim, {"z": z}, {})
        sub_batch_state, _ = sim.execute_task_sub_batch(
            task, {"z": z[sub_batch_ind]}, {}, len(sub_batch_ind)
        )
        key = "h_q_tot" if task is tasks.update_h_q_tot else "classical_force"
        assert np.allclose(
            sub_batch_state[key], full_state[key][sub_batch_ind], rtol=0.0, atol=1e-12
        )
    assert sim.settings.batch_size == 6
