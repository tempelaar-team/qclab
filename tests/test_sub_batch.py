"""
This module contains tests of the execution of Tasks on a sub-batch of trajectories.
"""

import numpy as np
from qclab import Simulation, Algorithm, tasks
from qclab.models import SpinBoson


def test_copy_sub_batch():
    """
    Simulation.copy_sub_batch returns a copy with its own batch size that shares the
    Model and Algorithm objects, and leaves the settings of the original unchanged.
    """
    sim = Simulation({"batch_size": 10})
    sim.model = SpinBoson()
    sim.algorithm = Algorithm()
    sub_batch_sim = sim.copy_sub_batch(3)
    assert sub_batch_sim.settings.batch_size == 3
    assert sim.settings.batch_size == 10
    assert sub_batch_sim.model is sim.model
    assert sub_batch_sim.algorithm is sim.algorithm
    sub_batch_sim.settings.dt_update = 0.5
    assert sim.settings.dt_update != 0.5


def test_execute_recipe_sub_batch():
    """
    Algorithm.execute_recipe_sub_batch executes a Recipe for a sub-batch, giving the
    same result for the sub-batch as executing it for the full batch.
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
    recipe = [tasks.update_h_q_tot, tasks.update_classical_force]
    full_state, _ = sim.algorithm.execute_recipe(sim, {"z": z}, {}, recipe)
    sub_batch_ind = np.array([1, 4])
    sub_batch_state, _ = sim.algorithm.execute_recipe_sub_batch(
        sim, {"z": z[sub_batch_ind]}, {}, recipe, len(sub_batch_ind)
    )
    for key in ("h_q_tot", "classical_force"):
        assert np.allclose(
            sub_batch_state[key], full_state[key][sub_batch_ind], rtol=0.0, atol=1e-12
        )
    assert sim.settings.batch_size == 6
