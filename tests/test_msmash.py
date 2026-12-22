"""
This module tests the MultiStateMappingApproachToSurfaceHopping algorithm.
"""

import numpy as np
import pytest
from qclab import Simulation, functions, ingredients
from qclab.tasks import update_tasks
from qclab.models import (
    SpinBoson,
    ComplexAvoidedCrossingA,
    HolsteinLattice,
)
from qclab.algorithms import MultiStateMappingApproachToSurfaceHopping
from qclab.dynamics import serial_driver

try:
    from tests.reference_settings import model_sim_settings, model_settings
except ImportError:
    from reference_settings import model_sim_settings, model_settings


def _make_sim(model, sim_settings, algorithm=None):
    """
    Build a Simulation with the model, MSMASH algorithm, and the first diabatic state
    populated.
    """
    sim = Simulation(sim_settings)
    sim.model = model
    sim.model.initialize_constants()
    if algorithm is None:
        algorithm = MultiStateMappingApproachToSurfaceHopping()
    sim.algorithm = algorithm
    sim.initial_state["wf_db"] = np.zeros(
        sim.model.constants.num_quantum_states, dtype=complex
    )
    sim.initial_state["wf_db"][0] = 1j
    return sim


def _make_collect_state_consistency(errors):
    """
    Make a test-only collect Task that appends to ``errors`` how far the stored
    active-surface energy and wavefunction are from a fresh diagonalization at the
    current classical coordinates, as the largest deviation over the batch. The
    deviations are kept out of the Data object, which divides collected values by the
    number of trajectories.
    """

    def collect_state_consistency(sim, state, parameters):
        h_q, _ = sim.model.get("h_q")
        h_qc, _ = sim.model.get("h_qc")
        h_q_tot = h_q(sim.model, parameters, batch_size=sim.settings.batch_size) + h_qc(
            sim.model, parameters, z=state["z"]
        )
        eigvals, eigvecs = np.linalg.eigh(h_q_tot)
        traj_inds = np.arange(sim.settings.batch_size)
        act_surf_ind = state["act_surf_ind"]
        overlap = np.abs(
            np.sum(
                np.conj(state["act_surf_wf"]) * eigvecs[traj_inds, :, act_surf_ind],
                axis=1,
            )
        )
        errors["eigval"].append(
            np.abs(
                state["eigvals"][traj_inds, act_surf_ind]
                - eigvals[traj_inds, act_surf_ind]
            ).max()
        )
        errors["act_surf_wf"].append(np.abs(overlap - 1.0).max())
        return state, parameters

    return collect_state_consistency


def test_msmash_population_estimator():
    """
    Verify that the MASH density matrix has unit trace at every collected time and that
    the initial population estimator of the focused state equals one.
    """
    model_name = "SpinBoson"
    sim = _make_sim(
        SpinBoson(model_settings[model_name]), model_sim_settings[model_name]
    )
    data = serial_driver(sim)
    dm_db = data.data_dict["dm_db"]
    np.testing.assert_allclose(
        np.trace(dm_db, axis1=1, axis2=2), 1.0, rtol=0.0, atol=1e-10
    )
    np.testing.assert_allclose(dm_db[0, 0, 0].real, 1.0, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(
        functions.calc_alpha_n_msmash(2), 2.0, rtol=0.0, atol=1e-12
    )


def _householder(wf_db):
    """
    Return the Householder reflection U with U e_k equal to the normalized wf_db up to
    a global phase, with k its largest-population component, as used by
    functions.sample_wf_db_focused. The columns of U are the basis in which the sample
    is focused.
    """
    wf_db = wf_db / np.linalg.norm(wf_db)
    focused_ind = int(np.argmax(np.abs(wf_db) ** 2))
    reflection_vec = -wf_db * np.exp(-1j * np.angle(wf_db[focused_ind]))
    reflection_vec[focused_ind] += 1.0
    unitary = np.identity(len(wf_db), dtype=complex) - 2.0 * np.outer(
        reflection_vec, reflection_vec.conj()
    ) / np.vdot(reflection_vec, reflection_vec)
    return unitary, focused_ind


def _focusing_basis_populations(dm_db, wf_db):
    """
    Return the populations of dm_db in the basis in which a sample of wf_db is
    focused, and the index of the basis vector along wf_db.
    """
    unitary, focused_ind = _householder(wf_db)
    return np.diag(unitary.conj().T @ dm_db @ unitary).real, focused_ind


def test_msmash_focused_sampling_superposition():
    """
    Verify that focused sampling with the MSMASH squared magnitudes, for unnormalized
    real and complex superpositions that differ between the trajectories of a batch,
    gives normalized samples, a MASH population of exactly one for each trajectory's
    own superposition and zero for every other vector of the basis in which its sample
    is focused, and a result that does not depend on the normalization of the input.
    """
    rng = np.random.default_rng(5)
    for num_states in (2, 3, 7):
        alpha_n = functions.calc_alpha_n_msmash(num_states)
        sq_magnitude_focused = 1.0 / num_states + (num_states - 1) / (
            alpha_n * num_states
        )
        sq_magnitude_other = (alpha_n - 1.0) / (alpha_n * num_states)
        for is_complex in (False, True):
            num_trajs = 20
            wf_db = rng.normal(size=(num_trajs, num_states)).astype(complex)
            if is_complex:
                wf_db = wf_db + 1j * rng.normal(size=(num_trajs, num_states))
            wf_db_normalized = wf_db / np.linalg.norm(wf_db, axis=1, keepdims=True)
            scale = rng.uniform(0.5, 3.0, size=(num_trajs, 1))
            seeds = np.arange(num_trajs)
            sampled = functions.sample_wf_db_focused(
                scale * wf_db_normalized,
                seeds,
                sq_magnitude_focused,
                sq_magnitude_other,
            )
            sampled_normalized = functions.sample_wf_db_focused(
                wf_db_normalized, seeds, sq_magnitude_focused, sq_magnitude_other
            )
            np.testing.assert_allclose(
                sampled, sampled_normalized, rtol=0.0, atol=1e-13
            )
            np.testing.assert_allclose(
                np.linalg.norm(sampled, axis=1), 1.0, rtol=0.0, atol=1e-14
            )
            for traj in range(num_trajs):
                dm_db = alpha_n * np.outer(sampled[traj], sampled[traj].conj()) + (
                    1.0 - alpha_n
                ) / num_states * np.identity(num_states)
                populations, focused_ind = _focusing_basis_populations(
                    dm_db, wf_db_normalized[traj]
                )
                expected = np.zeros(num_states)
                expected[focused_ind] = 1.0
                np.testing.assert_allclose(populations, expected, rtol=0.0, atol=1e-13)


@pytest.mark.parametrize("model_name", ["SpinBoson", "HolsteinLattice"])
def test_msmash_superposition_start(model_name):
    """
    Verify that MSMASH started from an unnormalized complex superposition gives, at
    t = 0, a MASH population of exactly one for that superposition and zero for every
    other vector of the basis in which the sample is focused, through the Algorithm's
    own initialization Tasks.
    """
    model_class = {"SpinBoson": SpinBoson, "HolsteinLattice": HolsteinLattice}[
        model_name
    ]
    sim_settings = dict(model_sim_settings[model_name])
    sim_settings.update(num_trajs=10, batch_size=10, tmax=0.1)
    sim = _make_sim(model_class(model_settings[model_name]), sim_settings)
    num_states = sim.model.constants.num_quantum_states
    rng = np.random.default_rng(7)
    wf_db = rng.normal(size=num_states) + 1j * rng.normal(size=num_states)
    sim.initial_state["wf_db"] = 2.5 * wf_db / np.linalg.norm(wf_db)
    data = serial_driver(sim)
    populations, focused_ind = _focusing_basis_populations(
        data.data_dict["dm_db"][0], wf_db
    )
    expected = np.zeros(num_states)
    expected[focused_ind] = 1.0
    np.testing.assert_allclose(populations, expected, rtol=0.0, atol=1e-12)


def test_msmash_state_consistency_after_hops():
    """
    Verify that the stored eigenvalues and active-surface wavefunction are consistent with
    the current classical coordinates after hops are resolved.
    """
    model_name = "SpinBoson"
    sim = _make_sim(
        SpinBoson(model_settings[model_name]),
        {**model_sim_settings[model_name], "dt_collect": 0.01},
    )
    errors = {"eigval": [], "act_surf_wf": []}
    sim.algorithm.collect_recipe = sim.algorithm.collect_recipe + [
        _make_collect_state_consistency(errors)
    ]
    serial_driver(sim)
    assert np.max(errors["eigval"]) < 1e-10
    assert np.max(errors["act_surf_wf"]) < 1e-10


def test_msmash_complex_avoided_crossing():
    """
    Verify that MSMASH runs on a complex-valued Hamiltonian with derivative-coupling
    gauge fixing.
    """
    sim = _make_sim(
        ComplexAvoidedCrossingA(),
        {
            "num_trajs": 10,
            "batch_size": 10,
            "tmax": 0.5,
            "dt_update": 0.001,
            "dt_collect": 0.05,
            "progress_bar": False,
        },
        algorithm=MultiStateMappingApproachToSurfaceHopping(
            {"gauge_fixing": "phase_der_couple"}
        ),
    )
    data = serial_driver(sim)
    dm_db = data.data_dict["dm_db"]
    assert np.all(np.isfinite(dm_db))
    np.testing.assert_allclose(
        np.trace(dm_db, axis1=1, axis2=2), 1.0, rtol=0.0, atol=1e-10
    )


def _make_reciprocal_phonon_holstein(num_sites):
    """
    Holstein lattice Model with the phonons in reciprocal space and the electronic
    states in real space. Initial classical coordinates are the real-space samples,
    transformed, so that trajectories can be compared one to one.
    """
    sites = np.arange(num_sites)
    # z_n = sum_k U_nk z_k, written z_n = z_k @ U.T for row vectors.
    unitary = np.exp(-2j * np.pi * np.outer(sites, sites) / num_sites) / np.sqrt(
        num_sites
    )
    unitary_conj = unitary.conj()
    real_space = HolsteinLattice({"N": num_sites})
    h_c, _ = real_space.get("h_c")
    h_qc, _ = real_space.get("h_qc")
    dh_c_dzc, _ = real_space.get("dh_c_dzc")
    dh_qc_dzc, _ = real_space.get("dh_qc_dzc")
    init_classical, _ = real_space.get("init_classical")

    def h_c_reciprocal(model, parameters, **kwargs):
        return h_c(real_space, parameters, z=kwargs["z"] @ unitary.T)

    def h_qc_reciprocal(model, parameters, **kwargs):
        return h_qc(real_space, parameters, z=kwargs["z"] @ unitary.T)

    def dh_c_dzc_reciprocal(model, parameters, **kwargs):
        return dh_c_dzc(real_space, parameters, z=kwargs["z"] @ unitary.T) @ (
            unitary_conj
        )

    def dh_qc_dzc_reciprocal(model, parameters, **kwargs):
        inds, mels, shape = dh_qc_dzc(real_space, parameters, z=kwargs["z"] @ unitary.T)
        dense = np.zeros(shape, dtype=complex)
        dense[inds] = mels
        dense = np.einsum("bnij,nk->bkij", dense, unitary_conj)
        inds = np.nonzero(np.abs(dense) > 1e-14)
        return inds, dense[inds], shape

    def init_classical_reciprocal(model, parameters, **kwargs):
        return init_classical(real_space, parameters, seed=kwargs["seed"]) @ (
            unitary_conj
        )

    model = HolsteinLattice({"N": num_sites})
    # The hop_harmonic Ingredient is kept, since it is unchanged by the transformation
    # for phonon modes of equal frequency and weight.
    model.ingredients = model.ingredients + [
        ("h_c", h_c_reciprocal),
        ("h_qc", h_qc_reciprocal),
        ("dh_c_dzc", dh_c_dzc_reciprocal),
        ("dh_qc_dzc", dh_qc_dzc_reciprocal),
        ("init_classical", init_classical_reciprocal),
    ]
    return model


@pytest.mark.parametrize("use_hop_harmonic", [True, False])
def test_msmash_independent_of_classical_basis(monkeypatch, use_hop_harmonic):
    """
    MSMASH gives the same diabatic density matrix with the phonons of the Holstein
    lattice in real space and in reciprocal space, including accepted hops and
    frustrated-hop reversals of the physical momentum. The accepted hops are solved
    either with the hop_harmonic Ingredient or with numerical_fssh_hop.
    """
    num_accepted_hop_calls = []
    num_reversal_calls = []
    update_z_hop_msmash = update_tasks.update_z_hop_msmash
    calc_z_physical_momentum_reversal = functions.calc_z_physical_momentum_reversal

    def counting_update_z_hop_msmash(*args, **kwargs):
        state, parameters = update_z_hop_msmash(*args, **kwargs)
        num_accepted_hop_calls[-1] += int(state["hop_successful_traj"])
        return state, parameters

    def counting_reversal(*args, **kwargs):
        num_reversal_calls[-1] += 1
        return calc_z_physical_momentum_reversal(*args, **kwargs)

    monkeypatch.setattr(
        update_tasks, "update_z_hop_msmash", counting_update_z_hop_msmash
    )
    monkeypatch.setattr(
        functions, "calc_z_physical_momentum_reversal", counting_reversal
    )
    sim_settings = {
        "num_trajs": 10,
        "batch_size": 10,
        "tmax": 5,
        "dt_update": 0.01,
        "dt_collect": 0.1,
        "progress_bar": False,
    }
    dm_db = []
    for model in (HolsteinLattice({"N": 4}), _make_reciprocal_phonon_holstein(4)):
        if not use_hop_harmonic:
            model.ingredients = model.ingredients + [("hop", None)]
        num_accepted_hop_calls.append(0)
        num_reversal_calls.append(0)
        data = serial_driver(_make_sim(model, dict(sim_settings)))
        dm_db.append(data.data_dict["dm_db"])
    assert num_accepted_hop_calls[0] > 0
    assert num_accepted_hop_calls[0] == num_accepted_hop_calls[1]
    assert num_reversal_calls[0] > 0
    assert num_reversal_calls[0] == num_reversal_calls[1]
    np.testing.assert_allclose(dm_db[1], dm_db[0], rtol=0.0, atol=1e-10)


def test_msmash_physical_momentum_reversal_ingredient():
    """
    MSMASH uses a Model's physical_momentum_reversal Ingredient for frustrated hops.
    With physical_momentum_reversal_numerical, the Holstein lattice gives the same
    diabatic density matrix as with the default reversal, to the accuracy of the
    numerical solve.
    """
    num_calls = [0]

    def counting_reversal(model, parameters, **kwargs):
        num_calls[0] += 1
        return ingredients.physical_momentum_reversal_numerical(
            model, parameters, **kwargs
        )

    sim_settings = {
        "num_trajs": 10,
        "batch_size": 10,
        "tmax": 5,
        "dt_update": 0.01,
        "dt_collect": 0.1,
        "progress_bar": False,
    }
    dm_db = []
    for use_ingredient in (False, True):
        model = HolsteinLattice({"N": 4})
        if use_ingredient:
            model.constants.physical_momentum_reversal_numerical_threshold = 1e-12
            model.ingredients = model.ingredients + [
                ("physical_momentum_reversal", counting_reversal)
            ]
        data = serial_driver(_make_sim(model, dict(sim_settings)))
        dm_db.append(data.data_dict["dm_db"])
    assert num_calls[0] > 0
    np.testing.assert_allclose(dm_db[1], dm_db[0], rtol=0.0, atol=1e-10)


def _run_total_energy(monkeypatch, rescale):
    """
    Run MSMASH on the spin-boson Model and return, over the trajectories that hopped,
    the largest deviation of the total energy (classical plus quantum) from its initial
    value, and the number of those trajectories. Without rescaling, the hop Task leaves
    the classical coordinates unchanged.
    """
    if not rescale:
        update_z_hop_msmash = update_tasks.update_z_hop_msmash

        def update_z_hop_without_rescaling(sim, state, parameters, **kwargs):
            z_traj = state["z_traj"].copy()
            state, parameters = update_z_hop_msmash(sim, state, parameters, **kwargs)
            state["z_traj"] = z_traj
            return state, parameters

        monkeypatch.setattr(
            update_tasks, "update_z_hop_msmash", update_z_hop_without_rescaling
        )
    total_energy = []
    act_surf_ind = []

    def collect_total_energy(sim, state, parameters):
        total_energy.append(state["classical_energy"] + state["quantum_energy"])
        act_surf_ind.append(state["act_surf_ind"].copy())
        return state, parameters

    model_name = "SpinBoson"
    sim = _make_sim(
        SpinBoson(model_settings[model_name]),
        {**model_sim_settings[model_name], "dt_collect": 0.01},
    )
    sim.algorithm.collect_recipe = sim.algorithm.collect_recipe + [collect_total_energy]
    serial_driver(sim)
    total_energy = np.array(total_energy)
    act_surf_ind = np.array(act_surf_ind)
    hopped = np.any(act_surf_ind != act_surf_ind[0], axis=0)
    energy_drift = np.max(np.abs(total_energy - total_energy[0]), axis=0)
    return np.max(energy_drift[hopped], initial=0.0), np.sum(hopped)


@pytest.mark.parametrize("rescale", [True, False])
def test_msmash_total_energy_conserved_through_hops(monkeypatch, rescale):
    """
    The total energy (classical plus active-surface quantum energy) of trajectories that
    hop is conserved to the accuracy of the integrator, because each hop rescales the
    physical momentum; without the rescaling, it is not.
    """
    energy_drift, num_hopped = _run_total_energy(monkeypatch, rescale)
    assert num_hopped > 0
    if rescale:
        assert energy_drift < 1e-2
    else:
        assert energy_drift > 1e-1
