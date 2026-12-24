"""
This module tests the CoherentFewestSwitchesSurfaceHopping algorithm.
"""

from types import SimpleNamespace
import numpy as np
import pytest
from qclab import Model, Simulation, ingredients, tasks
from qclab.algorithms import CoherentFewestSwitchesSurfaceHopping
from qclab.dynamics import serial_driver


class _RotatedModel(Model):
    """
    Linear chain in which each state couples to its own harmonic coordinates, with the
    quantum basis rotated by ``rotation`` and each complex-valued classical coordinate
    multiplied by the corresponding element of ``z_phase``. The classical coordinate
    weights are the harmonic frequencies multiplied by ``weight_ratio``.
    """

    def __init__(self, num_states, rotation=None, z_phase=None, weight_ratio=1.0):
        num_modes = 5
        self.num_states = num_states
        self.num_coordinates = num_states * num_modes
        self.rotation = np.eye(num_states) if rotation is None else rotation
        self.z_phase = np.ones(self.num_coordinates) if z_phase is None else z_phase
        self.frequency = np.tile(np.linspace(0.2, 1.0, num_modes), num_states)
        self.weight_ratio = weight_ratio * np.ones(self.num_coordinates)
        # The Model constants are initialized here, from the attributes above.
        super().__init__({"kBT": 1.0}, {})
        self.update_dh_qc_dzc = False
        self.update_h_q = False

    def _init_model(self, parameters, **kwargs):
        self.constants.num_quantum_states = self.num_states
        self.constants.num_classical_coordinates = self.num_coordinates
        self.constants.harmonic_frequency = self.frequency
        self.constants.classical_coordinate_weight = self.frequency * self.weight_ratio
        self.constants.classical_coordinate_mass = np.ones(self.num_coordinates)
        coupling = np.zeros(
            (self.num_coordinates, self.num_states, self.num_states), dtype=complex
        )
        coordinates = np.arange(self.num_coordinates)
        states = coordinates // (self.num_coordinates // self.num_states)
        # The states couple to the positions, q = (z + z^*) / sqrt(2 * m * h).
        coupling[coordinates, states, states] = 0.3 / np.sqrt(self.weight_ratio)
        self.coupling = self.z_phase[:, np.newaxis, np.newaxis] * (
            self.rotation @ coupling @ self.rotation.conj().T
        )

    def h_q(self, parameters, **kwargs):
        h_q = np.diag(np.linspace(0.5, -0.5, self.num_states)) + 0.4 * (
            np.eye(self.num_states, k=1) + np.eye(self.num_states, k=-1)
        )
        h_q = self.rotation @ h_q.astype(complex) @ self.rotation.conj().T
        return np.broadcast_to(h_q, (kwargs["batch_size"], *h_q.shape))

    def h_qc(self, parameters, **kwargs):
        h_qc = np.einsum("tc,cij->tij", kwargs["z"].conj(), self.coupling)
        return h_qc + h_qc.conj().swapaxes(-1, -2)

    def dh_qc_dzc(self, parameters, **kwargs):
        dh_qc_dzc = np.broadcast_to(
            self.coupling, (len(kwargs["z"]), *self.coupling.shape)
        )
        inds = np.where(dh_qc_dzc != 0)
        return inds, dh_qc_dzc[inds], dh_qc_dzc.shape

    def init_classical(self, parameters, **kwargs):
        return self.z_phase * ingredients.init_classical_boltzmann_harmonic(
            self, parameters, **kwargs
        )

    ingredients = [
        ("h_q", h_q),
        ("h_qc", h_qc),
        ("h_c", ingredients.h_c_harmonic),
        ("dh_qc_dzc", dh_qc_dzc),
        ("dh_c_dzc", ingredients.dh_c_dzc_harmonic),
        ("init_classical", init_classical),
        ("hop", ingredients.hop_harmonic),
        ("_init_model", _init_model),
    ]


def _run(
    model, wf_db, algorithm=None, settings=None, num_trajs=20, num_trajs_per_batch=20
):
    """
    Return the diabatic density matrix of a C-FSSH simulation.
    """
    num_branches = num_trajs * model.num_states
    sim = Simulation(
        {
            "tmax": 5.0,
            "dt_update": 0.01,
            "dt_collect": 0.1,
            "num_trajs": num_branches,
            "batch_size": num_trajs_per_batch * model.num_states,
            "progress_bar": False,
        }
    )
    sim.model = model
    if algorithm is None:
        algorithm = CoherentFewestSwitchesSurfaceHopping(settings)
    sim.algorithm = algorithm
    sim.initial_state["wf_db"] = np.asarray(wf_db, dtype=complex)
    return serial_driver(sim).data_dict["dm_db"]


def _first_state(num_states):
    return np.eye(num_states)[0]


def _random_unitary(num_states, is_complex):
    rng = np.random.default_rng(1)
    matrix = rng.normal(size=(num_states, num_states)).astype(complex)
    if is_complex:
        matrix += 1j * rng.normal(size=(num_states, num_states))
    return np.linalg.qr(matrix)[0]


def _task_ind(recipe, task, **keywords):
    """
    Index of the first entry of a Recipe that is the Task ``task``, with ``keywords``
    among its keyword arguments.
    """
    for ind, item in enumerate(recipe):
        item_keywords = getattr(item, "keywords", {})
        if getattr(item, "func", item) is task and all(
            item_keywords.get(key) == val for key, val in keywords.items()
        ):
            return ind
    raise ValueError("Task not found in the Recipe.")


def test_cfssh_dm_db_matches_formula():
    """
    The density matrix equals a loop over branches and branch pairs written directly
    from Eqs. (18), (20) and (21) of Bondarenko and Tempelaar (2023).
    """
    rng = np.random.default_rng(2)
    num_trajs, num_states, num_coordinates = 4, 3, 5
    batch_size = num_trajs * num_states
    m = rng.uniform(1, 2, num_coordinates)
    h = rng.uniform(1, 2, num_coordinates)

    def random_eigvecs(num):
        matrix = rng.normal(size=(num, 3, 3)) + 1j * rng.normal(size=(num, 3, 3))
        return np.linalg.qr(matrix)[0]

    q = 0.3 * rng.normal(size=(batch_size, num_coordinates))
    p = 0.3 * rng.normal(size=(batch_size, num_coordinates))
    wf_adb = random_eigvecs(num_trajs)[:, 0]
    dm_adb_0 = np.einsum("ti,tj->tij", wf_adb, wf_adb.conj())
    # The first trajectory has all branches on their initial active surface, the second
    # has one branch that has hopped, the third has two, and in the fourth two branches
    # have exchanged active surfaces.
    act_surf_ind = np.array([[0, 1, 2], [0, 0, 2], [1, 1, 1], [1, 0, 2]])
    eigvecs = random_eigvecs(batch_size)
    eigvecs_branch_pair = random_eigvecs(num_trajs * 3)
    phase_adb = rng.uniform(0, 6, (batch_size, num_states))
    state = {
        "z": np.sqrt(m * h / 2) * q + 1j * p / np.sqrt(2 * m * h),
        "act_surf_ind": act_surf_ind.flatten(),
        "act_surf_wf": eigvecs[np.arange(batch_size), :, act_surf_ind.flatten()],
        "dm_adb_0": np.repeat(dm_adb_0, num_states, axis=0),
        "phase_adb": phase_adb,
        "eigvecs_branch_pair": eigvecs_branch_pair,
        "physical_z_conj_matrix": np.eye(num_coordinates),
    }
    sim = SimpleNamespace(
        settings=SimpleNamespace(batch_size=batch_size),
        model=SimpleNamespace(constants=SimpleNamespace(num_quantum_states=num_states)),
    )
    state, _ = tasks.update_dm_db_cfssh(sim, state, {})
    dm_db = state["dm_db"].reshape((num_trajs, num_states, 3, 3)).mean(axis=1)

    expected = np.zeros((num_trajs, 3, 3), dtype=complex)
    for traj in range(num_trajs):
        for k in range(num_states):
            i = traj * num_states + k
            vec = eigvecs[i, :, act_surf_ind[traj, k]]
            expected[traj] += dm_adb_0[traj, k, k] * np.outer(vec, vec.conj())
        for pair, (k, l) in enumerate([(0, 1), (0, 2), (1, 2)]):
            i, j = traj * num_states + k, traj * num_states + l
            if act_surf_ind[traj, k] != k or act_surf_ind[traj, l] != l:
                continue
            overlap = np.exp(-0.5 * np.sum(np.abs((p[i] - p[j]) * (q[i] - q[j]))))
            coherence = (
                dm_adb_0[traj, k, l]
                * overlap
                * np.exp(-1j * (phase_adb[i, k] - phase_adb[j, l]))
            )
            vecs = eigvecs_branch_pair[traj * 3 + pair]
            term = coherence * np.outer(vecs[:, k], vecs[:, l].conj())
            expected[traj] += term + term.conj().T
    np.testing.assert_allclose(dm_db, expected, atol=1e-13)


def test_cfssh_initial_dm_db():
    """
    The initial density matrix is that of the supplied superposition, and the density
    matrix keeps unit trace and stays Hermitian.
    """
    wf_db = np.array([0.6, 0.48j, -0.64])
    dm_db = _run(_RotatedModel(3), wf_db)
    np.testing.assert_allclose(dm_db[0], np.outer(wf_db, wf_db.conj()), atol=1e-12)
    np.testing.assert_allclose(np.trace(dm_db, axis1=1, axis2=2), 1.0, atol=1e-12)
    np.testing.assert_allclose(dm_db, dm_db.conj().swapaxes(1, 2), atol=1e-12)


@pytest.mark.parametrize("num_states", [2, 3, 4])
@pytest.mark.parametrize("gauge_fixing", ["sign_overlap", "phase_overlap"])
def test_cfssh_quantum_basis_independence(num_states, gauge_fixing):
    """
    The density matrix does not depend on the quantum basis. The unitary is real for
    "sign_overlap" and complex for "phase_overlap". As a control, rotating the Model but
    not the initial state changes the result.
    """
    settings = {"gauge_fixing": gauge_fixing}
    wf_db = _first_state(num_states)
    rotation = _random_unitary(num_states, gauge_fixing == "phase_overlap")
    model = _RotatedModel(num_states, rotation=rotation)
    dm_db = _run(_RotatedModel(num_states), wf_db, settings=settings)
    dm_db_rotated = _run(model, rotation @ wf_db, settings=settings)
    dm_db_control = _run(model, wf_db, settings=settings)
    back = rotation.conj().T
    np.testing.assert_allclose(back @ dm_db_rotated @ rotation, dm_db, atol=1e-9)
    assert np.max(np.abs(back @ dm_db_control @ rotation - dm_db)) > 0.05


def test_cfssh_classical_basis_independence():
    """
    The density matrix does not change if each complex-valued classical coordinate is
    redefined by a constant phase factor. As a control, it does if the physical
    z-conjugation matrix is replaced by the identity.
    """
    z_phase = np.exp(1j * np.random.default_rng(3).uniform(0, 2 * np.pi, 15))
    wf_db = _first_state(3)
    dm_db = _run(_RotatedModel(3), wf_db)
    dm_db_rotated = _run(_RotatedModel(3, z_phase=z_phase), wf_db)
    np.testing.assert_allclose(dm_db_rotated, dm_db, atol=1e-9)

    def set_identity(sim, state, parameters):
        state["physical_z_conj_matrix"] = np.eye(15)
        return state, parameters

    algorithm = CoherentFewestSwitchesSurfaceHopping()
    ind = _task_ind(
        algorithm.initialization_recipe, tasks.initialize_physical_z_conj_matrix
    )
    algorithm.initialization_recipe.insert(ind + 1, set_identity)
    dm_db_control = _run(_RotatedModel(3, z_phase=z_phase), wf_db, algorithm)
    assert np.max(np.abs(dm_db_control - dm_db)) > 1e-3


def test_cfssh_classical_coordinate_weight_independence():
    """
    The density matrix does not depend on the classical coordinate weights.
    """
    weight_ratio = np.random.default_rng(5).uniform(0.5, 2, 15)
    model = _RotatedModel(3, weight_ratio=weight_ratio)
    dm_db = _run(_RotatedModel(3), _first_state(3))
    dm_db_weight = _run(model, _first_state(3))
    # The weights are not reset by the Dynamics Driver.
    np.testing.assert_array_equal(
        model.constants.classical_coordinate_weight, model.frequency * weight_ratio
    )
    np.testing.assert_allclose(dm_db_weight, dm_db, atol=1e-9)


def test_cfssh_batch_size_independence():
    """
    The density matrix does not depend on how the trajectories are divided into batches.
    """
    dm_db = _run(_RotatedModel(3), _first_state(3))
    dm_db_batches = _run(_RotatedModel(3), _first_state(3), num_trajs_per_batch=5)
    np.testing.assert_allclose(dm_db_batches, dm_db, atol=1e-12)


def test_cfssh_branch_pair_gauge():
    """
    Random phases of the branch-pair eigenvectors returned by the diagonalization do not
    affect the density matrix. As a control, they do without the gauge update.
    """

    def run_with_random_phases(update_gauge):
        rng = np.random.default_rng(4)

        def add_random_phase(sim, state, parameters):
            eigvecs = state["eigvecs_branch_pair"]
            phases = np.exp(2j * np.pi * rng.random((len(eigvecs), 1, 3)))
            state["eigvecs_branch_pair"] = eigvecs * phases
            return state, parameters

        algorithm = CoherentFewestSwitchesSurfaceHopping()
        recipe = algorithm.update_recipe
        if not update_gauge:
            del recipe[
                _task_ind(
                    recipe,
                    tasks.update_eigvecs_gauge,
                    eigvecs_name="eigvecs_branch_pair",
                )
            ]
        ind = _task_ind(
            recipe, tasks.diagonalize_matrix, eigvecs_name="eigvecs_branch_pair"
        )
        recipe.insert(ind + 1, add_random_phase)
        return _run(_RotatedModel(3), _first_state(3), algorithm)

    dm_db = _run(_RotatedModel(3), _first_state(3))
    np.testing.assert_allclose(run_with_random_phases(True), dm_db, atol=1e-9)
    assert np.max(np.abs(run_with_random_phases(False) - dm_db)) > 0.05


def test_cfssh_state_consistency():
    """
    At each collect time step, the eigenvalues, the active surface wavefunction and the
    branch-pair eigenvectors match a recomputation from the classical coordinates.
    """
    errors = []

    def check(sim, state, parameters):
        h_q, _ = sim.model.get("h_q")
        h_qc, _ = sim.model.get("h_qc")
        batch_size = sim.settings.batch_size
        z = state["z"]
        h_q_tot = h_q(sim.model, parameters, batch_size=batch_size) + h_qc(
            sim.model, parameters, z=z
        )
        errors.append(np.abs(np.linalg.eigvalsh(h_q_tot) - state["eigvals"]).max())
        act_surf_wf = state["eigvecs"][np.arange(batch_size), :, state["act_surf_ind"]]
        errors.append(np.abs(act_surf_wf - state["act_surf_wf"]).max())
        z = z.reshape((-1, 3, z.shape[-1]))
        z_branch_pair = np.stack(
            [(z[:, 0] + z[:, 1]) / 2, (z[:, 0] + z[:, 2]) / 2, (z[:, 1] + z[:, 2]) / 2],
            axis=1,
        ).reshape((-1, z.shape[-1]))
        h_q_tot = h_q(sim.model, parameters, batch_size=len(z_branch_pair)) + h_qc(
            sim.model, parameters, z=z_branch_pair
        )
        eigvecs = state["eigvecs_branch_pair"]
        h_adb = eigvecs.conj().swapaxes(-1, -2) @ h_q_tot @ eigvecs
        errors.append(np.abs(h_adb * (1 - np.eye(3))).max())
        return state, parameters

    algorithm = CoherentFewestSwitchesSurfaceHopping()
    algorithm.collect_recipe.append(check)
    _run(_RotatedModel(3), _first_state(3), algorithm)
    assert len(errors) == 3 * 51
    assert max(errors) < 1e-12


def test_cfssh_single_state():
    """
    A single quantum state, for which there are no branch pairs, keeps its population.
    """
    np.testing.assert_allclose(_run(_RotatedModel(1), [1.0]), 1.0, atol=1e-12)


def test_cfssh_requires_deterministic():
    """
    C-FSSH cannot be used with ``fssh_deterministic`` set to ``False``.
    """
    with pytest.raises(ValueError):
        CoherentFewestSwitchesSurfaceHopping({"fssh_deterministic": False})
