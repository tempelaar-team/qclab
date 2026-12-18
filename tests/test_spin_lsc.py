"""
This module tests the SpinMappingLinearizedSemiclassical algorithm.
"""

import numpy as np
from qclab import Simulation, functions, tasks
from qclab.models import SpinBoson, FMOComplex, TullyProblemOne
from qclab.algorithms import SpinMappingLinearizedSemiclassical
from qclab.dynamics import serial_driver

try:
    from tests.reference_settings import model_sim_settings, model_settings
except ImportError:
    from reference_settings import model_sim_settings, model_settings


def _make_sim(model, sim_settings, wf_db=None, algorithm=None):
    """
    Build a Simulation object with the Model, the spin-LSC algorithm and the given
    initial diabatic wavefunction (default: the first diabatic state).
    """
    sim = Simulation(sim_settings)
    sim.model = model
    sim.model.initialize_constants()
    if algorithm is None:
        algorithm = SpinMappingLinearizedSemiclassical()
    sim.algorithm = algorithm
    if wf_db is None:
        wf_db = np.zeros(sim.model.constants.num_quantum_states, dtype=complex)
        wf_db[0] = 1j
    sim.initial_state["wf_db"] = np.asarray(wf_db, dtype=complex)
    return sim


def _householder(wf_db):
    """
    Return the Householder reflection U with U e_k equal to the normalized wf_db up to
    a global phase, with k its largest-population component, as used by
    functions.sample_wf_db_focused.
    """
    wf_db = wf_db / np.linalg.norm(wf_db)
    focused_ind = int(np.argmax(np.abs(wf_db) ** 2))
    reflection_vec = -wf_db * np.exp(-1j * np.angle(wf_db[focused_ind]))
    reflection_vec[focused_ind] += 1.0
    unitary = np.identity(len(wf_db), dtype=complex) - 2.0 * np.outer(
        reflection_vec, reflection_vec.conj()
    ) / np.vdot(reflection_vec, reflection_vec)
    return unitary, focused_ind


def _rotate_quantum_ingredients(model, unitary):
    """
    Append Ingredients to the Model that transform h_q, h_qc and dh_qc_dzc as
    U^dagger O U.
    """
    h_q, _ = model.get("h_q")
    h_qc, _ = model.get("h_qc")
    dh_qc_dzc, _ = model.get("dh_qc_dzc")
    unitary_dag = unitary.conj().T

    def rotate(mat):
        return np.einsum("ij,...jk,kl->...il", unitary_dag, mat, unitary)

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


def _add_state_independent_term(model, where, amplitude=0.005):
    """
    Append Ingredients to a two-state Model that add a state-independent shift
    s(q) = a exp(-q^2/2), either as s(q) I to h_qc ("h_qc") or as s(q) to h_c ("h_c").
    """
    h_qc, _ = model.get("h_qc")
    dh_qc_dzc, _ = model.get("dh_qc_dzc")
    h_c, _ = model.get("h_c")
    dh_c_dzc, _ = model.get("dh_c_dzc")

    def calc_shift(model, z):
        mass = model.constants.classical_coordinate_mass[np.newaxis]
        weight = model.constants.classical_coordinate_weight[np.newaxis]
        q = functions.z_to_q(z, mass, weight)
        shift = amplitude * np.exp(-0.5 * q**2)
        # ds/dz* = s'(q) dq/dz*, with dq/dz* = 1 / sqrt(2 m h).
        dshift_dzc = (-q * shift) / np.sqrt(2.0 * mass * weight)
        return shift[:, 0], dshift_dzc

    def h_qc_shifted(model, parameters, **kwargs):
        shift, _ = calc_shift(model, kwargs["z"])
        out = np.array(h_qc(model, parameters, **kwargs), dtype=complex)
        return out + shift[:, np.newaxis, np.newaxis] * np.identity(2)[np.newaxis]

    def dh_qc_dzc_shifted(model, parameters, **kwargs):
        _, dshift_dzc = calc_shift(model, kwargs["z"])
        inds, mels, shape = dh_qc_dzc(model, parameters, **kwargs)
        dense = np.zeros(shape, dtype=complex)
        np.add.at(dense, tuple(inds), mels)
        dense = dense + dshift_dzc[:, :, np.newaxis, np.newaxis] * np.identity(2)
        new_inds = np.where(dense != 0)
        return new_inds, dense[new_inds], shape

    def h_c_shifted(model, parameters, **kwargs):
        shift, _ = calc_shift(model, kwargs["z"])
        return h_c(model, parameters, **kwargs) + shift

    def dh_c_dzc_shifted(model, parameters, **kwargs):
        _, dshift_dzc = calc_shift(model, kwargs["z"])
        out = np.array(dh_c_dzc(model, parameters, **kwargs), dtype=complex)
        return out + dshift_dzc

    if where == "h_qc":
        new_ingredients = [("h_qc", h_qc_shifted), ("dh_qc_dzc", dh_qc_dzc_shifted)]
    else:
        new_ingredients = [("h_c", h_c_shifted), ("dh_c_dzc", dh_c_dzc_shifted)]
    model.ingredients = model.ingredients + new_ingredients
    return model


def _collect_quantum_energy_wf(sim, state, parameters):
    """
    Test-only collect Task recording the spin-LSC quantum energy computed from the
    wavefunction, sqrt(N+1) <c|h_q_tot|c> - (gamma_W / 2) Tr h_q_tot.
    """
    num_states = sim.model.constants.num_quantum_states
    wf_db = state["wf_db"]
    h_q_tot = state["h_q_tot"]
    expectation = np.real(np.einsum("ti,tij,tj->t", wf_db.conj(), h_q_tot, wf_db))
    trace = np.real(np.einsum("tii->t", h_q_tot))
    state["output_dict"]["quantum_energy_wf"] = (
        np.sqrt(num_states + 1) * expectation
        - 0.5 * functions.calc_gamma_w(num_states) * trace
    )
    return state, parameters


def test_spin_lsc_population_estimator():
    """
    Verify that the spin-LSC density matrix has unit trace at every collected time and
    that the initial population estimator of the focused state equals one.
    """
    model_name = "SpinBoson"
    sim = _make_sim(
        SpinBoson(model_settings[model_name]), model_sim_settings[model_name]
    )
    data = serial_driver(sim)
    dm_db = data.data_dict["dm_db"]
    np.testing.assert_allclose(
        np.trace(dm_db, axis1=1, axis2=2), 1.0, rtol=0.0, atol=1e-8
    )
    np.testing.assert_allclose(dm_db[0, 0, 0].real, 1.0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(dm_db[0, 1, 1].real, 0.0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        functions.calc_gamma_w(2), np.sqrt(3.0) - 1.0, rtol=0.0, atol=1e-15
    )


def test_spin_lsc_focused_sampling_superposition():
    """
    Verify that the focused sampling of an unnormalized complex superposition gives a
    W population of exactly one for that superposition and normalized samples, and
    that the result does not depend on the normalization of the input.
    """
    rng = np.random.default_rng(3)
    for num_states in (2, 3, 7):
        gamma_w = functions.calc_gamma_w(num_states)
        sq_magnitude_focused = (2.0 + gamma_w) / (2.0 * np.sqrt(num_states + 1))
        sq_magnitude_other = gamma_w / (2.0 * np.sqrt(num_states + 1))
        wf_db = rng.normal(size=num_states) + 1j * rng.normal(size=num_states)
        wf_db = 2.5 * wf_db / np.linalg.norm(wf_db)
        seeds = np.arange(20)
        sampled = functions.sample_wf_db_focused(
            np.tile(wf_db, (len(seeds), 1)),
            seeds,
            sq_magnitude_focused,
            sq_magnitude_other,
        )
        sampled_normalized = functions.sample_wf_db_focused(
            np.tile(wf_db / 2.5, (len(seeds), 1)),
            seeds,
            sq_magnitude_focused,
            sq_magnitude_other,
        )
        np.testing.assert_allclose(sampled, sampled_normalized, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(
            np.linalg.norm(sampled, axis=1), 1.0, rtol=0.0, atol=1e-14
        )
        overlap = sampled @ (wf_db / np.linalg.norm(wf_db)).conj()
        population = np.sqrt(num_states + 1) * np.abs(overlap) ** 2 - 0.5 * gamma_w
        np.testing.assert_allclose(population, 1.0, rtol=0.0, atol=1e-13)


def test_spin_lsc_rotated_model():
    """
    Verify that a superposition start in a Model gives the same dynamics as the
    corresponding basis-state start in the Model rotated by the sampler's Householder
    reflection.
    """
    model_name = "FMOComplex"
    sim_settings = {
        "num_trajs": 4,
        "batch_size": 4,
        "tmax": 1,
        "dt_update": 0.01,
        "dt_collect": 0.1,
        "progress_bar": False,
    }
    num_states = 7
    wf_db = np.zeros(num_states, dtype=complex)
    wf_db[0], wf_db[1], wf_db[2] = 0.8, 0.5j, -0.3
    unitary, focused_ind = _householder(wf_db)
    wf_db_rotated = np.zeros(num_states, dtype=complex)
    wf_db_rotated[focused_ind] = 1.0
    data = serial_driver(
        _make_sim(FMOComplex(model_settings[model_name]), sim_settings, wf_db)
    )
    data_rotated = serial_driver(
        _make_sim(
            _rotate_quantum_ingredients(
                FMOComplex(model_settings[model_name]), unitary
            ),
            sim_settings,
            wf_db_rotated,
        )
    )
    dm_db_back = np.einsum(
        "ij,tjk,kl->til", unitary, data_rotated.data_dict["dm_db"], unitary.conj().T
    )
    np.testing.assert_allclose(
        dm_db_back, data.data_dict["dm_db"], rtol=0.0, atol=1e-10
    )
    np.testing.assert_allclose(
        data_rotated.data_dict["classical_energy"],
        data.data_dict["classical_energy"],
        rtol=1e-10,
        atol=1e-10,
    )


def test_spin_lsc_zero_point_force():
    """
    Verify that moving a state-independent shift s(q) I from h_qc to s(q) in h_c leaves
    the dynamics unchanged up to the time-stepping error, and that it does not without
    the zero-point correction.
    """
    sim_settings = {
        "num_trajs": 4,
        "batch_size": 4,
        "tmax": 3200,
        "dt_update": 1.0,
        "dt_collect": 100,
        "progress_bar": False,
    }
    without_correction = SpinMappingLinearizedSemiclassical()
    without_correction.update_recipe = [
        task
        for task in without_correction.update_recipe
        if task is not tasks.add_zero_point_force_spin_lsc
    ]
    dm_db = {}
    for name, algorithm in (
        ("with", None),
        ("without", without_correction),
    ):
        for where in ("h_qc", "h_c"):
            model = _add_state_independent_term(
                TullyProblemOne({"init_position": -8.0}), where
            )
            data = serial_driver(
                _make_sim(model, dict(sim_settings), algorithm=algorithm)
            )
            dm_db[name, where] = data.data_dict["dm_db"]
    assert np.max(np.abs(dm_db["with", "h_qc"] - dm_db["with", "h_c"])) < 1e-7
    assert np.max(np.abs(dm_db["without", "h_qc"] - dm_db["without", "h_c"])) > 1e-2


def test_spin_lsc_quantum_energy():
    """
    Verify that the quantum energy from the spin-LSC density matrix equals the one from
    the wavefunction, sqrt(N+1) <c|h_q_tot|c> - (gamma_W / 2) Tr h_q_tot.
    """
    model_name = "FMOComplex"
    sim = _make_sim(
        FMOComplex(model_settings[model_name]),
        {**model_sim_settings[model_name], "tmax": 2},
    )
    sim.algorithm.collect_recipe = sim.algorithm.collect_recipe + [
        _collect_quantum_energy_wf
    ]
    data = serial_driver(sim)
    np.testing.assert_allclose(
        data.data_dict["quantum_energy"],
        data.data_dict["quantum_energy_wf"],
        rtol=1e-12,
        atol=1e-10,
    )
