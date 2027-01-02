"""
This module tests the NonadiabaticField algorithm.
"""

from types import SimpleNamespace
import numpy as np
from qclab import Simulation, functions, tasks
from qclab.models import SpinBoson, FMOComplex, TullyProblemOne
from qclab.algorithms import NonadiabaticField
from qclab.dynamics import serial_driver

try:
    from tests.reference_settings import model_settings
except ImportError:
    from reference_settings import model_settings


# Strongly coupled spin-boson parameters for which hops, both accepted and frustrated,
# occur within the simulated time.
STRONG_COUPLING_SETTINGS = {
    "kBT": 0.1,
    "V": 0.5,
    "E": 0.5,
    "A": 10,
    "W": 0.5,
    "l_reorg": 0.25,
    "boson_mass": 1.0,
}


def _make_sim(model, sim_settings, wf_db=None):
    """
    Build a Simulation object with the Model, the NaF algorithm and the given initial
    diabatic wavefunction (default: the first diabatic state).
    """
    sim = Simulation({"progress_bar": False, **sim_settings})
    sim.model = model
    sim.model.initialize_constants()
    sim.algorithm = NonadiabaticField()
    if wf_db is None:
        wf_db = np.eye(sim.model.constants.num_quantum_states)[0]
    sim.initial_state["wf_db"] = np.asarray(wf_db, dtype=complex)
    return sim


def _rotate_quantum_ingredients(model, unitary):
    """
    Append Ingredients to the Model that transform h_q, h_qc and dh_qc_dzc as
    U^dagger O U.
    """
    h_q, _ = model.get("h_q")
    h_qc, _ = model.get("h_qc")
    dh_qc_dzc, _ = model.get("dh_qc_dzc")

    def rotate(mat):
        return unitary.conj().T @ mat @ unitary

    def h_q_rotated(model, parameters, **kwargs):
        return rotate(h_q(model, parameters, **kwargs))

    def h_qc_rotated(model, parameters, **kwargs):
        return rotate(h_qc(model, parameters, **kwargs))

    def dh_qc_dzc_rotated(model, parameters, **kwargs):
        inds, mels, shape = dh_qc_dzc(model, parameters, **kwargs)
        dense = np.zeros(shape, dtype=complex)
        np.add.at(dense, tuple(inds), mels)
        dense = rotate(dense)
        new_inds = np.where(dense != 0)
        return new_inds, dense[new_inds], shape

    model.ingredients = model.ingredients + [
        ("h_q", h_q_rotated),
        ("h_qc", h_qc_rotated),
        ("dh_qc_dzc", dh_qc_dzc_rotated),
    ]
    return model


def test_naf_initial_sampling():
    """
    Verify that the initial density matrix that determines the forces has a unit
    population of an unnormalized superposition and unit trace for every trajectory,
    that the commutator matrix is diagonal in the basis that contains the superposition,
    and that the trajectory weight averages to one and the density-matrix estimator to
    the initial density matrix.
    """
    batch_size = 20000
    wf_db = np.array([0.8, 0.5j, -0.3 + 0.1j])
    wf_db_normalized = wf_db / np.linalg.norm(wf_db)
    sim = SimpleNamespace(
        settings=SimpleNamespace(batch_size=batch_size),
        model=SimpleNamespace(constants=SimpleNamespace(num_quantum_states=3)),
    )
    state = {
        "seed": np.arange(batch_size),
        "wf_db_0": np.tile(2.5 * wf_db, (batch_size, 1)),
    }
    for task in (
        tasks.initialize_wf_db_uniform,
        tasks.initialize_dm_db_force_naf,
        tasks.initialize_dm_db_coefficients_naf,
        tasks.update_dm_db_wf_affine,
    ):
        state, _ = task(sim, state, {})
    dm_db_force = state["dm_db_force"]
    population = np.einsum(
        "i,tij,j->t", wf_db_normalized.conj(), dm_db_force, wf_db_normalized
    )
    np.testing.assert_allclose(population, 1.0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        np.trace(dm_db_force, axis1=1, axis2=2), 1.0, rtol=0.0, atol=1e-12
    )
    # The commutator matrix is diagonal in the basis that contains the superposition.
    basis, _ = functions.calc_wf_aligned_basis(wf_db)
    wf_db_sampled = state["wf_db"]
    commutator = (
        2.5 * wf_db_sampled[:, :, None] * wf_db_sampled[:, None, :].conj() - dm_db_force
    )
    commutator = functions.transform_mat(commutator, basis)
    commutator[:, np.arange(3), np.arange(3)] = 0.0
    np.testing.assert_allclose(commutator, 0.0, rtol=0.0, atol=1e-12)
    traj_weight = state["traj_weight"]
    weight_error = np.std(traj_weight) / np.sqrt(batch_size)
    assert np.abs(np.mean(traj_weight) - 1.0) < 4.0 * weight_error
    dm_db = np.mean(state["dm_db"], axis=0)
    dm_db_error = np.std(state["dm_db"], axis=0) / np.sqrt(batch_size)
    dm_db_exact = np.outer(wf_db_normalized, wf_db_normalized.conj())
    assert np.all(np.abs(dm_db - dm_db_exact) < 4.0 * dm_db_error)


def test_naf_wf_aligned_basis():
    """
    Verify that the basis that contains the initial wavefunction is orthonormal and
    contains that wavefunction to machine precision, also if the wavefunction is almost
    a diabatic basis state.
    """
    for other in (1.0, 1e-2, 1e-4, 1e-8, 1e-12, 1e-170, 1e-300):
        wf_db = 2.0 * np.array([0.5j * other, np.exp(0.7j), -other])
        basis, basis_ind = functions.calc_wf_aligned_basis(wf_db)
        wf_db_normalized = wf_db / np.linalg.norm(wf_db)
        np.testing.assert_allclose(
            basis.conj().T @ basis, np.eye(3), rtol=0.0, atol=1e-14
        )
        np.testing.assert_allclose(
            basis[:, basis_ind] * np.exp(1j * np.angle(wf_db[basis_ind])),
            wf_db_normalized,
            rtol=0.0,
            atol=1e-14,
        )


def test_naf_rotated_model():
    """
    Verify that a superposition start in a Model with a real-valued Hamiltonian gives
    the same dynamics as the corresponding basis-state start in the Model written in a
    complex-valued basis.
    """
    sim_settings = {
        "num_trajs": 4,
        "batch_size": 4,
        "tmax": 1,
        "dt_update": 0.01,
        "dt_collect": 0.1,
    }
    wf_db = np.zeros(7, dtype=complex)
    wf_db[:3] = 0.8, 0.5j, -0.3
    unitary, initial_state_ind = functions.calc_wf_aligned_basis(wf_db)

    def sample_rotated(sim, state, parameters):
        state, parameters = tasks.initialize_wf_db_uniform(sim, state, parameters)
        state["wf_db"] = functions.transform_vec(state["wf_db"], unitary[None])
        return state, parameters

    data = serial_driver(
        _make_sim(
            FMOComplex({**model_settings["FMOComplex"], "N": 20}), sim_settings, wf_db
        )
    ).data_dict
    sim = _make_sim(
        _rotate_quantum_ingredients(
            FMOComplex({**model_settings["FMOComplex"], "N": 20}), unitary
        ),
        sim_settings,
        np.eye(7)[initial_state_ind],
    )
    sim.algorithm.initialization_recipe = [
        sample_rotated if task is tasks.initialize_wf_db_uniform else task
        for task in sim.algorithm.initialization_recipe
    ]
    data_rotated = serial_driver(sim).data_dict
    np.testing.assert_allclose(
        unitary @ data_rotated["dm_db"] @ unitary.conj().T,
        data["dm_db"],
        rtol=0.0,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        data_rotated["classical_energy"], data["classical_energy"], rtol=1e-9
    )


def test_naf_energy_conservation():
    """
    Verify that the total energy of every trajectory is conserved up to a time-stepping
    error that decreases with the update time step, with both accepted and frustrated
    hops occurring, and that it is not conserved if the nonadiabatic force is not
    perpendicular to the physical momentum.
    """

    def add_unprojected_force(sim, state, parameters, **kwargs):
        state["quantum_classical_force"] = state[
            "quantum_classical_force"
        ] + functions.calc_sparse_trace(
            *state["dh_qc_dzc"], state["dm_db_coherences_adb"]
        )
        return state, parameters

    def run(dt_update, unprojected=False):
        sim = _make_sim(
            SpinBoson(STRONG_COUPLING_SETTINGS),
            {
                "num_trajs": 20,
                "batch_size": 20,
                "tmax": 5,
                "dt_update": dt_update,
                "dt_collect": 0.1,
            },
        )
        energies = []
        num_hops = {"accepted": 0, "frustrated": 0}

        def record_energies(sim, state, parameters):
            energies.append(
                (state["classical_energy"] + state["quantum_energy"])
                / state["traj_weight"]
            )
            return state, parameters

        def count_hops(sim, state, parameters):
            state, parameters = tasks.update_hop_vals(sim, state, parameters)
            num_hops["accepted"] += np.sum(state["hop_successful"])
            num_hops["frustrated"] += np.sum(~state["hop_successful"])
            return state, parameters

        update_recipe = [
            count_hops if task is tasks.update_hop_vals else task
            for task in sim.algorithm.update_recipe
        ]
        if unprojected:
            update_recipe = [
                (
                    add_unprojected_force
                    if getattr(task, "func", task) is tasks.add_nonadiabatic_force_naf
                    else task
                )
                for task in update_recipe
            ]
        sim.algorithm.update_recipe = update_recipe
        sim.algorithm.collect_recipe = sim.algorithm.collect_recipe + [record_energies]
        serial_driver(sim)
        energies = np.array(energies)
        return np.max(np.abs(energies - energies[0])), num_hops

    drift, _ = run(0.02)
    drift_fine, num_hops = run(0.005)
    drift_unprojected, _ = run(0.005, unprojected=True)
    assert num_hops["accepted"] > 0 and num_hops["frustrated"] > 0
    assert drift_fine < 0.4 * drift
    assert drift_unprojected > 10.0 * drift_fine


def test_naf_hop():
    """
    Verify that a hop rescales the physical momentum along itself and conserves the
    energy, that a frustrated hop leaves the trajectory unchanged, and that a hop is
    frustrated if the physical momentum is zero.
    """
    sim = _make_sim(
        SpinBoson(STRONG_COUPLING_SETTINGS), {"num_trajs": 5, "batch_size": 5}
    )
    rng = np.random.default_rng(0)
    num_coordinates = sim.model.constants.num_classical_coordinates
    z = rng.normal(size=(5, num_coordinates)) + 1j * rng.normal(
        size=(5, num_coordinates)
    )
    z[3] = z[3].real
    state = {
        "z": z.copy(),
        # Downward hop, upward hop, upward hop beyond the kinetic energy, downward hop
        # at zero physical momentum, and no hop.
        "act_surf_ind": np.array([1, 0, 0, 1, 1]),
        "max_population_ind": np.array([0, 1, 1, 0, 1]),
        "eigvals": np.array([[-0.2, 0.2]] * 2 + [[0.0, 1e4]] + [[-0.2, 0.2]] * 2),
        "physical_z_conj_matrix": np.eye(num_coordinates, dtype=complex),
    }
    for task in (
        tasks.initialize_act_surf_from_ind,
        tasks.update_hop_inds_max_population,
        tasks.update_resc_dir_z_isotropic,
        tasks.update_hop_vals,
        tasks.update_z_hop,
        tasks.update_act_surf_hop,
    ):
        state, _ = task(sim, state, {})
    np.testing.assert_array_equal(state["hop_ind"], [0, 1, 2, 3])
    np.testing.assert_array_equal(state["hop_successful"], [True, True, False, False])
    np.testing.assert_array_equal(state["act_surf_ind"], [0, 1, 0, 1, 1])
    np.testing.assert_array_equal(state["act_surf"], np.eye(2)[state["act_surf_ind"]])
    np.testing.assert_array_equal(state["z"][2:], z[2:])
    np.testing.assert_allclose(state["z"].real, z.real, rtol=0.0, atol=1e-13)
    scale = state["z"][:2].imag / z[:2].imag
    np.testing.assert_allclose(scale, scale[:, :1] * np.ones_like(scale), rtol=1e-10)
    assert scale[0, 0] > 1.0 > scale[1, 0] > 0.0
    h_c, _ = sim.model.get("h_c")
    energy_change = h_c(sim.model, {}, z=state["z"]) - h_c(sim.model, {}, z=z)
    np.testing.assert_allclose(
        energy_change, [0.4, -0.4, 0.0, 0.0, 0.0], rtol=0.0, atol=1e-10
    )


def test_naf_uncoupled_coordinates():
    """
    Verify that the density matrix and the density matrix that determines the forces
    follow the exact quantum dynamics when the classical coordinates are decoupled from
    the quantum subsystem.
    """
    sim = _make_sim(
        SpinBoson({**STRONG_COUPLING_SETTINGS, "l_reorg": 0.0}),
        {
            "num_trajs": 4,
            "batch_size": 4,
            "tmax": 5,
            "dt_update": 0.01,
            "dt_collect": 0.1,
        },
        [0.8, 0.6j],
    )
    dm_db_force = []

    def record_dm_db_force(sim, state, parameters):
        dm_db_force.append(state["dm_db_force"].copy())
        return state, parameters

    sim.algorithm.collect_recipe = sim.algorithm.collect_recipe + [record_dm_db_force]
    data = serial_driver(sim).data_dict
    dm_db_force = np.array(dm_db_force)
    h_q, _ = sim.model.get("h_q")
    eigvals, eigvecs = np.linalg.eigh(
        h_q(sim.model, {"batch_size": 1}, batch_size=1)[0]
    )
    propagator = np.einsum(
        "ij,tj,kj->tik",
        eigvecs,
        np.exp(-1j * np.outer(data["t"], eigvals)),
        eigvecs.conj(),
    )
    propagator_dag = propagator.conj().swapaxes(1, 2)
    dm_db_exact = propagator @ data["dm_db"][0] @ propagator_dag
    dm_db_force_exact = propagator[:, None] @ dm_db_force[0] @ propagator_dag[:, None]
    np.testing.assert_allclose(data["dm_db"], dm_db_exact, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(dm_db_force, dm_db_force_exact, rtol=0.0, atol=1e-10)
    assert np.max(np.abs(data["dm_db"] - data["dm_db"][0])) > 1e-1


def test_naf_single_coordinate():
    """
    Verify that the effective nonadiabatic force vanishes with a single classical
    coordinate, where the nonadiabatic force itself does not.
    """
    sim = _make_sim(
        TullyProblemOne({"init_position": -1.0, "init_momentum": 20.0}),
        {
            "num_trajs": 4,
            "batch_size": 4,
            "tmax": 200,
            "dt_update": 1.0,
            "dt_collect": 20,
        },
    )
    forces, forces_effective = [], []

    def record_forces(sim, state, parameters):
        forces.append(
            functions.calc_sparse_trace(
                *state["dh_qc_dzc"], state["dm_db_coherences_adb"]
            )
        )
        quantum_classical_force = state["quantum_classical_force"].copy()
        state, parameters = tasks.add_nonadiabatic_force_naf(sim, state, parameters)
        forces_effective.append(
            state["quantum_classical_force"] - quantum_classical_force
        )
        return state, parameters

    sim.algorithm.update_recipe = [
        record_forces if task is tasks.add_nonadiabatic_force_naf else task
        for task in sim.algorithm.update_recipe
    ]
    serial_driver(sim)
    max_force = np.max(np.abs(forces))
    assert max_force > 1e-4
    assert np.max(np.abs(forces_effective)) < 1e-12 * max_force
