"""
This module tests the LandauZenerSurfaceHopping algorithm.
"""

from types import SimpleNamespace
import numpy as np
import pytest
from qclab import Simulation, ingredients, tasks
from qclab.models import (
    HolsteinLattice,
    HolsteinLatticeReciprocalSpace,
    TullyProblemOne,
)
from qclab.algorithms import LandauZenerSurfaceHopping
from qclab.dynamics import serial_driver

try:
    from tests.reference_settings import model_sim_settings, model_settings
except ImportError:
    from reference_settings import model_sim_settings, model_settings


def _count_accepted_hops(algorithm, counter):
    """
    Insert a test-only update Task after ``update_hop_vals_fssh`` that adds the number
    of accepted hops to ``counter[0]``.
    """

    def count(sim, state, parameters):
        counter[0] += int(np.sum(state["hop_successful"]))
        return state, parameters

    recipe = list(algorithm.update_recipe)
    ind = [getattr(task, "func", task) for task in recipe].index(
        tasks.update_hop_vals_fssh
    )
    algorithm.update_recipe = recipe[: ind + 1] + [count] + recipe[ind + 1 :]


def _lz_hop_prob(eigval_gaps, dt):
    """
    Landau–Zener hopping probability for a gap that is symmetric about the middle of
    three update time steps, so that the middle gap is the minimal gap.
    """
    eigval_gap_min = eigval_gaps[1]
    curvature = (eigval_gaps[0] - 2 * eigval_gaps[1] + eigval_gaps[2]) / dt**2
    return np.exp(-0.5 * np.pi * np.sqrt(eigval_gap_min**3 / curvature))


@pytest.mark.parametrize(
    "target_selection",
    ["maximum_curvature", "maximum_probability", "nearest", "normalized_probability"],
)
def test_lzsh_hop_probability(target_selection):
    """
    The Landau–Zener hopping probabilities of ``update_hop_prob_lzsh`` match the formula
    for gaps with a minimum at the middle of three update time steps, for every target
    selection rule. The three targets of the first trajectory are each chosen by a
    different rule. The second trajectory has no gap minimum and the third has its
    active surface at the top.
    """
    dt = 0.5
    # Gaps E_target - E_active at the update time steps t - 2 dt, t - dt and t.
    gaps = {
        1: (0.25, 0.20, 0.25),  # smallest gap: "nearest"
        2: (0.60, 0.30, 0.60),  # largest probability: "maximum_probability"
        3: (1.50, 0.50, 1.50),  # largest curvature: "maximum_curvature"
    }
    eigvals = np.zeros((3, 3, 4))  # (time step, trajectory, state)
    for state_ind, gap in gaps.items():
        eigvals[:, 0, state_ind] = gap
        eigvals[:, 2, 3 - state_ind] = -np.array(gap)
    # Gaps that grow linearly in time have no minimum.
    eigvals[:, 1, :] = np.array([0.0, 0.1, 0.2, 0.3]) * np.arange(1, 4)[:, np.newaxis]
    sim = SimpleNamespace(
        settings=SimpleNamespace(batch_size=3, dt_update=dt),
        model=SimpleNamespace(constants=SimpleNamespace(num_quantum_states=4)),
    )
    state = {
        "eigvals_previous_2": eigvals[0],
        "eigvals_previous": eigvals[1],
        "eigvals": eigvals[2],
        "act_surf_ind": np.array([0, 0, 3]),
    }
    state, _ = tasks.update_hop_prob_lzsh(
        sim, state, {}, target_selection=target_selection
    )
    hop_prob_all = np.array([_lz_hop_prob(gaps[ind], dt) for ind in (1, 2, 3)])
    expected = np.zeros((3, 4))
    if target_selection == "normalized_probability":
        expected[0, 1:] = hop_prob_all / np.sum(hop_prob_all)
    else:
        target_state_ind = {
            "nearest": 1,
            "maximum_probability": 2,
            "maximum_curvature": 3,
        }[target_selection]
        expected[0, target_state_ind] = hop_prob_all[target_state_ind - 1]
    # The third trajectory mirrors the first, with the active surface at the top.
    expected[2, :3] = expected[0, 1:][::-1]
    np.testing.assert_allclose(state["hop_prob"], expected, rtol=1e-12, atol=0.0)


def test_lzsh_hop_probability_needs_three_time_steps():
    """
    Before eigenvalues from three update time steps are available, the hopping
    probabilities are zero.
    """
    sim = SimpleNamespace(
        settings=SimpleNamespace(batch_size=2, dt_update=0.1),
        model=SimpleNamespace(constants=SimpleNamespace(num_quantum_states=3)),
    )
    state = {
        "eigvals": np.zeros((2, 3)),
        "eigvals_previous": np.zeros((2, 3)),
        "act_surf_ind": np.zeros(2, dtype=int),
    }
    state, _ = tasks.update_hop_prob_lzsh(sim, state, {})
    np.testing.assert_array_equal(state["hop_prob"], np.zeros((2, 3)))


def _hop_prob_two_states(eigval_gaps, dt):
    """
    Hopping probabilities of ``update_hop_prob_lzsh`` for two states, with the active
    surface on the lower state and one trajectory per row of ``eigval_gaps``, which
    holds the gaps at the update time steps t - 2 dt, t - dt and t.
    """
    eigval_gaps = np.atleast_2d(eigval_gaps)
    batch_size = len(eigval_gaps)
    sim = SimpleNamespace(
        settings=SimpleNamespace(batch_size=batch_size, dt_update=dt),
        model=SimpleNamespace(constants=SimpleNamespace(num_quantum_states=2)),
    )
    eigvals = np.zeros((3, batch_size, 2))
    eigvals[:, :, 1] = eigval_gaps.T
    state = {
        "eigvals_previous_2": eigvals[0],
        "eigvals_previous": eigvals[1],
        "eigvals": eigvals[2],
        "act_surf_ind": np.zeros(batch_size, dtype=int),
    }
    state, _ = tasks.update_hop_prob_lzsh(sim, state, {})
    return state["hop_prob"][:, 1]


def test_lzsh_hop_probability_one_window_per_minimum():
    """
    A minimum spread over two equal gaps is counted in one of the two overlapping
    windows of three update time steps only, so it gives one hopping attempt.
    """
    # Gaps 1, 0.5, 0.5, 1 at four update time steps, seen through both windows.
    hop_prob = _hop_prob_two_states([[1.0, 0.5, 0.5], [0.5, 0.5, 1.0]], dt=1.0)
    assert hop_prob[0] > 0
    assert hop_prob[1] == 0


def test_lzsh_hop_probability_zero_gap():
    """
    A minimal gap of zero gives a hopping probability of one, the limit of the
    Landau–Zener formula.
    """
    hop_prob = _hop_prob_two_states([1.0, 0.0, 1.0], dt=1.0)
    np.testing.assert_array_equal(hop_prob, [1.0])


def test_lzsh_independent_of_representation():
    """
    LZSH gives the same results for the Holstein lattice in real space and in reciprocal
    space, where both the quantum states and the classical coordinates are Fourier
    transformed. The reciprocal-space run starts from the transformed real-space
    initial conditions, so that trajectories can be compared one to one, including
    accepted hops.
    """
    num_sites = 4
    constants = dict(model_settings["HolsteinLattice"], N=num_sites)
    sites = np.arange(num_sites)
    k_inds = np.arange(-num_sites // 2, num_sites // 2)
    # A quantum state x in real space is V x in reciprocal space.
    quantum_unitary = np.exp(-2j * np.pi * np.outer(k_inds, sites) / num_sites)
    quantum_unitary /= np.sqrt(num_sites)
    # Classical coordinates z in real space are z @ U.T in reciprocal space.
    classical_unitary = np.exp(2j * np.pi * np.outer(sites, sites) / num_sites)
    classical_unitary /= np.sqrt(num_sites)
    real_space = HolsteinLattice(constants)
    real_space.initialize_constants()

    def init_classical_reciprocal(model, parameters, **kwargs):
        z = ingredients.init_classical_boltzmann_harmonic(
            real_space, parameters, **kwargs
        )
        return z @ classical_unitary.T

    reciprocal_space = HolsteinLatticeReciprocalSpace(constants)
    reciprocal_space.ingredients = reciprocal_space.ingredients + [
        ("init_classical", init_classical_reciprocal)
    ]
    wf_db = np.zeros(num_sites, dtype=complex)
    wf_db[0] = 1.0
    sim_settings = {
        "num_trajs": 8,
        "batch_size": 8,
        "tmax": 30,
        "dt_update": 0.01,
        "dt_collect": 0.1,
        "progress_bar": False,
    }
    data = []
    num_accepted_hops = []
    for model, wf_db_model in (
        (real_space, wf_db),
        (reciprocal_space, quantum_unitary @ wf_db),
    ):
        sim = Simulation(sim_settings)
        sim.model = model
        sim.algorithm = LandauZenerSurfaceHopping()
        num_accepted_hops.append([0])
        _count_accepted_hops(sim.algorithm, num_accepted_hops[-1])
        sim.initial_state["wf_db"] = wf_db_model
        data.append(serial_driver(sim).data_dict)
    assert num_accepted_hops[0][0] > 0
    assert num_accepted_hops[0][0] == num_accepted_hops[1][0]
    dm_db_real_space = np.einsum(
        "ki,tkl,lj->tij",
        np.conj(quantum_unitary),
        data[1]["dm_db"],
        quantum_unitary,
    )
    np.testing.assert_allclose(dm_db_real_space, data[0]["dm_db"], rtol=0.0, atol=1e-10)
    for key in ("classical_energy", "quantum_energy"):
        np.testing.assert_allclose(data[1][key], data[0][key], rtol=1e-10, atol=1e-10)


def test_lzsh_deterministic_matches_stochastic():
    """
    For trajectories started in a single adiabatic state, deterministic LZSH gives the
    same output as stochastic LZSH. Each trajectory of the stochastic run becomes one
    branch per adiabatic state, seeded so that the branches share its random numbers;
    only the branch on the initial adiabatic state carries weight.
    """
    model = TullyProblemOne(model_settings["TullyProblemOne"])
    model.initialize_constants()
    num_states = model.constants.num_quantum_states
    mass = model.constants.classical_coordinate_mass
    weight = model.constants.classical_coordinate_weight
    position = model_settings["TullyProblemOne"]["init_position"]
    momentum = model_settings["TullyProblemOne"]["init_momentum"]
    z = (
        np.sqrt(0.5 * mass * weight) * position
        + 1j * np.sqrt(0.5 / (mass * weight)) * momentum
    )
    h_q, _ = model.get("h_q")
    h_qc, _ = model.get("h_qc")
    h_q_tot = h_q(model, {}, batch_size=1) + h_qc(
        model, {}, z=np.atleast_2d(z), batch_size=1
    )
    wf_db = np.linalg.eigh(h_q_tot[0])[1][:, 0].astype(complex)
    num_trajs = 20
    seed_first = 3
    data = []
    num_accepted_hops = [0]
    for deterministic in (False, True):
        num_branches = num_states if deterministic else 1
        sim = Simulation(
            {
                **model_sim_settings["TullyProblemOne"],
                # The trajectories pass the avoided crossing at about t = 1000.
                "tmax": 1500,
                "num_trajs": num_trajs * num_branches,
                "batch_size": num_trajs * num_branches,
            }
        )
        sim.model = model
        sim.algorithm = LandauZenerSurfaceHopping({"fssh_deterministic": deterministic})
        if not deterministic:
            _count_accepted_hops(sim.algorithm, num_accepted_hops)
        sim.initial_state["wf_db"] = wf_db
        # Seed s of the stochastic run becomes N s, ..., N s + N - 1 (one per branch).
        seeds = num_branches * seed_first + np.arange(num_trajs * num_branches)
        data.append(serial_driver(sim, seeds=seeds).data_dict)
    assert num_accepted_hops[0] > 0
    for key in ("dm_db", "classical_energy", "quantum_energy"):
        np.testing.assert_allclose(data[1][key], data[0][key], rtol=1e-10, atol=1e-12)


def _collect_state_consistency(sim, state, parameters):
    """
    Test-only collect Task recording how far the stored eigenvalues and active-surface
    wavefunction are from a fresh diagonalization at the current classical coordinates.
    """
    h_q, _ = sim.model.get("h_q")
    h_qc, _ = sim.model.get("h_qc")
    h_q_tot = h_q(sim.model, parameters, batch_size=sim.settings.batch_size) + h_qc(
        sim.model, parameters, z=state["z"]
    )
    eigvals, eigvecs = np.linalg.eigh(h_q_tot)
    traj_inds = np.arange(sim.settings.batch_size)
    active = state["act_surf_ind"]
    overlap = np.abs(
        np.sum(np.conj(state["act_surf_wf"]) * eigvecs[traj_inds, :, active], axis=1)
    )
    state["output_dict"]["eigval_error"] = np.abs(state["eigvals"] - eigvals).max()
    state["output_dict"]["act_surf_wf_error"] = np.abs(overlap - 1.0).max()
    return state, parameters


def test_lzsh_state_consistency_after_hops():
    """
    After hops, the stored eigenvalues and active-surface wavefunction are consistent
    with the classical coordinates at every collect time step.
    """
    sim = Simulation(
        {
            "num_trajs": 8,
            "batch_size": 8,
            "tmax": 10,
            "dt_update": 0.01,
            "dt_collect": 0.01,
            "progress_bar": False,
        }
    )
    sim.model = HolsteinLattice(dict(model_settings["HolsteinLattice"], N=4))
    sim.algorithm = LandauZenerSurfaceHopping()
    num_accepted_hops = [0]
    _count_accepted_hops(sim.algorithm, num_accepted_hops)
    sim.algorithm.collect_recipe = sim.algorithm.collect_recipe + [
        _collect_state_consistency
    ]
    sim.initial_state["wf_db"] = np.zeros(4, dtype=complex)
    sim.initial_state["wf_db"][0] = 1.0
    data = serial_driver(sim).data_dict
    assert num_accepted_hops[0] > 0
    assert np.max(data["eigval_error"]) < 1e-10
    assert np.max(data["act_surf_wf_error"]) < 1e-10
