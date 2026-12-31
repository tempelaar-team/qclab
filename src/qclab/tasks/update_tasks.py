"""
This module contains tasks that update the state and parameters objects
during propagation.
"""

import logging
from functools import partial
import numpy as np
import copy
from qclab import functions, Simulation
import qclab.numerical_constants as numerical_constants

logger = logging.getLogger(__name__)


def update_t(sim: Simulation, state: dict, parameters: dict, t_name: str = "t"):
    """
    Updates the time in the State object with the time index in each trajectory
    multiplied by the update timestep.

    Optional Keyword Arguments
    --------------------------
    t_name:
        Name of the time variable in the State object.

    Writes
    ------
    state[t_name]: ndarray of shape (B,) dtype=float64
        Time variable in each trajectory.

    Notes
    -----
    * B = sim.settings.batch_size

    """
    batch_size = sim.settings.batch_size
    state[t_name] = np.broadcast_to(sim.t_ind * sim.settings.dt_update, (batch_size,))
    return state, parameters


def update_dh_c_dzc_finite_differences(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    dh_c_dzc_name: str = "dh_c_dzc",
):
    """
    Updates the gradient of the classical Hamiltonian using finite differences.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of the classical coordinates in the State object.
    dh_c_dzc_name:
        Name under which to store the finite-difference gradient in the State object.

    Constants and Settings
    ----------------------
    sim.model.constants.dh_c_dzc_finite_difference_delta: float, default: numerical_constants.FINITE_DIFFERENCE_DELTA
        Finite-difference step size.

    Ingredients
    -----------
    h_c:
        Classical Hamiltonian.

    Reads
    -----
    state[z_name] : ndarray, (batch_size, num_classical_coordinates), complex
        Classical coordinates.

    Writes
    ------
    state[dh_c_dzc_name] : ndarray, (batch_size, num_classical_coordinates), complex
        Gradient of the classical Hamiltonian.

    """
    z = state[z_name]
    delta_z = sim.model.constants.get(
        "dh_c_dzc_finite_difference_delta", numerical_constants.FINITE_DIFFERENCE_DELTA
    )
    batch_size = len(z)
    num_classical_coordinates = sim.model.constants.num_classical_coordinates
    # Calculate increments in the real and imaginary directions.
    dz_re = delta_z * np.eye(num_classical_coordinates, dtype=z.dtype)
    dz_im = 1j * dz_re
    # Stack real/imag offset z coordinates.
    z_offset = z[:, None, :]
    z_offset_all = np.concatenate((z_offset + dz_re, z_offset + dz_im), axis=1).reshape(
        -1, num_classical_coordinates
    )
    # Get the quantum-classical Hamiltonian function.
    h_c, _ = sim.model.get("h_c")
    # Calculate it at the original z coordinate.
    h_c_0 = h_c(sim.model, parameters, z=z)
    # Calculate h_c at the offset coordinates.
    h_c_all = h_c(sim.model, parameters, z=z_offset_all).reshape(
        batch_size, 2 * num_classical_coordinates
    )
    # Split real/imag blocks of the offset h_c.
    h_c_re = h_c_all[:, :num_classical_coordinates]
    h_c_im = h_c_all[:, num_classical_coordinates:]
    # Calculate finite-difference derivatives.
    h_c_0_new_ind = h_c_0[:, None]
    dh_c_dzc_re = (h_c_re - h_c_0_new_ind) / delta_z
    dh_c_dzc_im = (h_c_im - h_c_0_new_ind) / delta_z
    dh_c_dzc = 0.5 * (dh_c_dzc_re + 1j * dh_c_dzc_im)
    state[dh_c_dzc_name] = dh_c_dzc
    return state, parameters


def update_classical_force(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    classical_force_name: str = "classical_force",
):
    """
    Updates the gradient of the classical Hamiltonian w.r.t. the conjugate classical
    coordinate.

    Optional Keyword Arguments
    --------------------------
    z_name : str, default:
        Name of the classical coordinates in the State object.
    classical_force_name:
        Name under which to store the classical force in the State object.

    Ingredients
    -----------
    dh_c_dzc:
        Gradient of the classical Hamiltonian with respect to the conjugate classical
        coordinate.

    Reads
    -----
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinate.

    Writes
    ------
    state[classical_force_name]: ndarray of shape (B, C), dtype=complex128
        Force arising from the classical Hamiltonian.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    """
    z = state[z_name]
    dh_c_dzc, has_dh_c_dzc = sim.model.get("dh_c_dzc")
    if has_dh_c_dzc:
        state[classical_force_name] = dh_c_dzc(sim.model, parameters, z=z)
    else:
        if sim.settings.debug:
            logger.info("dh_c_dzc not found; using finite differences.")
        state, parameters = update_dh_c_dzc_finite_differences(
            sim, state, parameters, dh_c_dzc_name=classical_force_name, z_name=z_name
        )
    return state, parameters


def update_dh_qc_dzc_finite_differences(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    dh_qc_dzc_name: str = "dh_qc_dzc",
):
    """
    Updates the gradient of the quantum-classical Hamiltonian using finite
    differences.

    .. rubric:: Required Constants

    dh_qc_dzc_finite_difference_delta : float, default : numerical_constants.FINITE_DIFFERENCE_DELTA
        Finite-difference step size.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of classical coordinates in the State object.
    dh_qc_dzc_name:
        Name under which to store the gradient of the quantum-classical Hamiltonian in the State object.

    Constants and Settings
    sim.model.constants.dh_qc_dzc_finite_difference_delta: float, default: numerical_constants.FINITE_DIFFERENCE_DELTA
        Finite-difference step size.

    Ingredients
    -----------
    h_qc:
        Quantum-classical Hamiltonian.

    Reads
    -----
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinates.

    Writes
    ------
    state[dh_qc_dzc_name]: tuple
        Gradient of the quantum-classical Hamiltonian in sparse matrix format.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    """
    z = state[z_name]
    batch_size = len(z)
    delta_z = sim.model.constants.get(
        "dh_qc_dzc_finite_difference_delta", numerical_constants.FINITE_DIFFERENCE_DELTA
    )
    num_classical_coordinates = sim.model.constants.num_classical_coordinates
    num_quantum_states = sim.model.constants.num_quantum_states
    # Calculate increments in the real and imaginary directions.
    dz_re = delta_z * np.eye(num_classical_coordinates, dtype=z.dtype)
    dz_im = 1j * dz_re
    # Stack real/imag offset z coordinates.
    z_offset = z[:, None, :]
    z_offset_all = np.concatenate((z_offset + dz_re, z_offset + dz_im), axis=1).reshape(
        -1, num_classical_coordinates
    )
    # Get the quantum-classical Hamiltonian function.
    h_qc, _ = sim.model.get("h_qc")
    # Calculate it at the original z coordinate.
    h_qc_0 = h_qc(sim.model, parameters, z=z)
    # Calculate h_qc at the offset coordinates.
    h_qc_all = h_qc(sim.model, parameters, z=z_offset_all).reshape(
        batch_size,
        2 * num_classical_coordinates,
        num_quantum_states,
        num_quantum_states,
    )
    # Split real/imag blocks of the offset h_qc.
    h_qc_re = h_qc_all[:, :num_classical_coordinates, :, :]
    h_qc_im = h_qc_all[:, num_classical_coordinates:, :, :]
    # Calculate finite-difference derivatives.
    h_qc_0_new_ind = h_qc_0[:, None, :, :]
    dh_qc_dzc_re = (h_qc_re - h_qc_0_new_ind) / delta_z
    dh_qc_dzc_im = (h_qc_im - h_qc_0_new_ind) / delta_z
    dh_qc_dzc = 0.5 * (dh_qc_dzc_re + 1j * dh_qc_dzc_im)
    # Get sparse representation of dh_qc_dzc.
    inds = np.where(dh_qc_dzc != 0)
    mels = dh_qc_dzc[inds]
    shape = np.shape(dh_qc_dzc)
    # Update it in the State object.
    state[dh_qc_dzc_name] = (inds, mels, shape)
    return state, parameters


def update_dh_qc_dzc(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    dh_qc_dzc_name: str = "dh_qc_dzc",
):
    """
    Updates the gradient of the quantum-classical Hamiltonian w.r.t. the conjugate
    classical coordinate.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of classical coordinates in State object.
    dh_qc_dzc_name:
        Name under which to store the gradient of the quantum-classical Hamiltonian in the State object.

    Ingredients
    -----------
    dh_qc_dzc:
        Gradient of the quantum-classical Hamiltonian.

    Reads
    -----
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinates.

    Writes
    ------
    state[dh_qc_dzc_name]: tuple
        Gradient of the quantum-classical Hamiltonian in spare format.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    """
    z = state[z_name]
    if not (dh_qc_dzc_name in state) or sim.model.update_dh_qc_dzc:
        # If dh_qc_dzc has not been calculated yet, or if the
        # model requires it to be updated, calculate it.
        dh_qc_dzc, has_dh_qc_dzc = sim.model.get("dh_qc_dzc")
        if has_dh_qc_dzc:
            state[dh_qc_dzc_name] = dh_qc_dzc(sim.model, parameters, z=z)
        else:
            if sim.settings.debug:
                logger.info("dh_qc_dzc not found; using finite differences.")
            state, parameters = update_dh_qc_dzc_finite_differences(
                sim, state, parameters, z_name=z_name, dh_qc_dzc_name=dh_qc_dzc_name
            )
    # If dh_qc_dzc has already been calculated and does not need to be updated,
    # return the existing parameters and State objects.
    return state, parameters


def update_derivative_coupling_dzc(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    derivative_coupling_dzc_name: str = "derivative_coupling_dzc",
):
    """
    Updates the derivative coupling matrix.

    .. math::

        d^{\\xi}_{\\alpha\\beta}(z) = \\langle\\alpha(z)\\vert\\frac{\\partial}{\\partial z_{\\xi}^{*}}\\vert\\beta(z)\\rangle

    Raises

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of the classical coordinates in the State object.

    Constants and Settings
    ----------------------
    sim.model.update_dh_qc_dzc: Bool, default: False
        Model flag indicating if the quantum-classical interaction Hamiltonian is to be updated at each time step.
    sim.algorithm.settings.use_gauge_field_force: Bool, default: False
        Boolean indicating if a gauge field force is to be added to the quantum-classical force.

    Ingredients
    -----------
    derivative_coupling_dzc:
        Derivative coupling tensor.

    Reads
    -----
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinates.

    Writes
    ------
    state[derivative_coupling_dzc_name]: ndarray of shape (B, C, N, N), dtype=complex128
        Quantum-classical force.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    * C = sim.model.constants.num_classical_coordinates
    """
    z = state[z_name]
    derivative_coupling_dzc_func, has_derivative_coupling_dzc = sim.model.get(
        "derivative_coupling_dzc"
    )
    if has_derivative_coupling_dzc:
        state[derivative_coupling_dzc_name] = derivative_coupling_dzc_func(
            sim.model, parameters, z=z
        )
    else:
        raise AttributeError(
            "Model class must have a derivative_coupling_dzc ingredint."
        )
    return state, parameters


def update_quantum_classical_force(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    wf_db_name: str = "wf_db",
    dh_qc_dzc_name: str = "dh_qc_dzc",
    quantum_classical_force_name: str = "quantum_classical_force",
    state_ind_name: str = "act_surf_ind",
    wf_changed: bool = True,
    h_q_tot_name: str = "h_q_tot",
    derivative_coupling_dzc_name: str = "derivative_coupling_dzc",
    update_dh_qc_dzc_flag: bool = True,
    quantum_classical_force_base_name: str = None,
):
    """
    Updates the quantum-classical force w.r.t. the wavefunction defined by ``wf_db``.

    If ``sim.algorithm.settings.use_gauge_field_force`` is ``True``, 
    the gauge field force will be included in the quantum-classical force.

    If the model has a ``derivative_coupling_dzc`` ingredient, this contribution will
    be added to the quantum-classical force.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of classical coordinates in the State object.
    wf_db_name:
        Name of the wavefunction (in the diabatic basis) in the State object.
    dh_qc_dzc_name:
        Name of the gradient of the quantum-classical Hamiltonian in the State object.
    quantum_classical_force_name:
        Name under which to store the quantum-classical force in the State object.
    state_ind_name:
        Name in the State object of the state index for which to obtain the gauge field force.
        Required if ``algorithm.settings.use_gauge_field_force`` is ``True``.
    wf_changed:
        If ``True``, the wavefunction has changed since the last time the force were calculated.
    h_q_tot_name:
        Name under which to store the total Hamiltonian in the State object.
    derivative_coupling_dzc_name:
        Name of the derivative coupling tensor in the State object.
    update_dh_qc_dzc_flag:
        If ``True``, the gradient of the quantum-classical Hamiltonian is updated.
    quantum_classical_force_base_name:
        Name under which to store the quantum-classical force excluding the gauge
        field force in the State object. Defaults to
        ``quantum_classical_force_name + "_base"``.

    Constants and Settings
    ----------------------
    sim.model.update_dh_qc_dzc: Bool, default: False
        Model flag indicating if the quantum-classical interaction Hamiltonian is to be updated at each time step.
    sim.algorithm.settings.use_gauge_field_force: Bool, default: False
        Boolean indicating if a gauge field force is to be added to the quantum-classical force.

    Ingredients
    -----------
    derivative_coupling_dzc:
        Derivative coupling tensor.
    gauge_field_force:
        Gauge field force. Only used if ``use_gauge_field_force`` is ``True``.

    Reads
    -----
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinates.
    state[wf_db_name]: ndarray of shape (B, N), dtype=complex128
        Wavefunction coefficients in the diabatic basis.
    state[dh_qc_dzc_name]: tuple
        Gradient of the quantum-classical Hamiltonian in sparse format.
    state[h_qc_tot_name]: ndarray of shape (B, N, N), dtype=complex128
        Total quantum Hamiltonian.
    state[derivative_coupling_dzc_name]: ndarray of shape (B, C, N, N), dtype=complex128 (optional)
        The derivative coupling tensor.
    state[state_ind_name]: ndarray of shape (B,), dtype=int (optional)
        Index of the adiabatic state for the gauge field force. Only read if
        ``use_gauge_field_force`` is ``True``.

    Writes
    ------
    state[quantum_classical_force_base_name]: ndarray of shape (B, C), dtype=complex128
        Quantum-classical force excluding the gauge field force.
    state[quantum_classical_force_name]: ndarray of shape (B, C), dtype=complex128
        Quantum-classical force.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    """
    if quantum_classical_force_base_name is None:
        quantum_classical_force_base_name = quantum_classical_force_name + "_base"
    z = state[z_name]
    wf_db = state[wf_db_name]
    if update_dh_qc_dzc_flag:
        # Update the gradient of h_qc.
        state, parameters = update_dh_qc_dzc(
            sim, state, parameters, z_name=z_name, dh_qc_dzc_name=dh_qc_dzc_name
        )
    # Calculate the expectation value w.r.t. the wavefunction.
    # If not(wf_changed) and sim.model.update_dh_qc_dzc then recalculate.
    # If wf_changed then recalculate.
    # If quantum_classical_force_base_name not in state then recalculate.
    # The gauge field force is excluded from the base force because it depends
    # explicitly on z and so must be evaluated at every call.
    if (
        not (quantum_classical_force_base_name in state)
        or wf_changed
        or (not (wf_changed) and sim.model.update_dh_qc_dzc)
    ):
        if not (quantum_classical_force_base_name in state):
            state[quantum_classical_force_base_name] = np.zeros_like(z)
        state[quantum_classical_force_base_name] = functions.calc_sparse_inner_product(
            *state[dh_qc_dzc_name],
            wf_db.conj(),
            wf_db,
            out=state[quantum_classical_force_base_name].reshape(-1),
        ).reshape(np.shape(z))
        # Add force arising from derivative coupling if it is defined in the model.
        if derivative_coupling_dzc_name in state:
            derivative_coupling_dzc = state[derivative_coupling_dzc_name]
            diag_e = np.einsum("tii->ti", state[h_q_tot_name])
            diff_e = diag_e[:, None, :] - diag_e[:, :, None]  # e_{ji}
            derivative_coupling_force = np.einsum(
                "ti,tcij,tj->tc",
                np.conj(wf_db),
                diff_e[:, np.newaxis, :, :] * derivative_coupling_dzc,
                wf_db,
                optimize="greedy",
            )
            state[quantum_classical_force_base_name] += derivative_coupling_force
    if sim.algorithm.settings.get("use_gauge_field_force"):
        # Rebuild the total force from the base force so that the gauge field
        # force is not accumulated when the base force is reused.
        state[quantum_classical_force_name] = state[
            quantum_classical_force_base_name
        ].copy()
        state, parameters = add_gauge_field_force(
            sim,
            state,
            parameters,
            z_name=z_name,
            adb_state_ind_name=state_ind_name,
            quantum_classical_force_name=quantum_classical_force_name,
        )
    else:
        state[quantum_classical_force_name] = state[quantum_classical_force_base_name]
    return state, parameters


def add_gauge_field_force(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    adb_state_ind_name: str = "act_surf_ind",
    quantum_classical_force_name: str = "quantum_classical_force",
):
    """
    Adds the quantum-classical force with the gauge field force if the model has a
    ``gauge_field_force`` ingredient.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of classical coordinates in State object.
    adb_state_ind_name:
        Name of the adiabatic state index for which to obtain the gauge field force.
    quantum_classical_force_name:
        Name of the quantum-classical force in the State object.

    Ingredients
    -----------
    gauge_field_force:
        Forse originating from the gauge field.

    Reads
    -----
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinates.
    state[adb_state_ind_name]: ndarray of shape (B,), dtype=int
        Index of the adiabatic state from which the gauge field originates.

    Writes
    ------
    state[quantum_classical_force_name]: ndarray of shape (B, C), dtype=complex128
        Quantum-classical force.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    """
    z = state[z_name]
    adb_state_ind = state[adb_state_ind_name]
    gauge_field_force, has_gauge_field_force = sim.model.get("gauge_field_force")
    if has_gauge_field_force:
        gauge_field_force_val = gauge_field_force(
            sim.model, parameters, z=z, state_ind=adb_state_ind
        )
        state[quantum_classical_force_name] += gauge_field_force_val
    else:
        if sim.settings.debug:
            logger.warning("gauge_field_force not found; skipping.")
    return state, parameters


def diagonalize_matrix(
    sim: Simulation,
    state: dict,
    parameters: dict,
    matrix_name: str,
    eigvals_name: str,
    eigvecs_name: str,
):
    """
    Diagonalizes a given matrix from the State object and stores the eigenvalues and
    eigenvectors in the State object.

    Optional Keyword Arguments
    --------------------------
    matrix_name:
        Name of the matrix to diagonalize in the State object.
    eigvals_name:
        Name of the eigenvalues in the State object.
    eigvecs_name:
        Name of the eigenvectors in the State object.

    Reads
    -----
    state[matrix_name]: ndarray
        A Hermitian matrix.

    Writes
    ------
    state[eigvals_name]: ndarray
        Eigenvalues.
    state[eigvecs_name]: ndarray
        Eigenvectors.
    """
    matrix = state[matrix_name]
    state[eigvals_name], state[eigvecs_name] = np.linalg.eigh(matrix)
    return state, parameters


def update_eigvecs_gauge(
    sim: Simulation,
    state: dict,
    parameters: dict,
    eigvals_name: str = "eigvals",
    eigvecs_name: str = "eigvecs",
    eigvecs_previous_name: str = "eigvecs_previous",
    output_eigvecs_name: str = "eigvecs",
    z_name: str = "z",
    gauge_fixing: str = None,
    dh_qc_dzc_name: str = "dh_qc_dzc",
):
    """
    Updates the gauge of the eigenvectors as specified by the gauge_fixing parameter.

    Note that as implemented both state[eigvecs_name] and state[output_eigvecs_name] 
    will be updated with the gauge-fixed eigenvectors. This is a known issue and will be fixed in a future release.


    if gauge_fixing == "sign_overlap":
        The sign of the eigenvector is changed so the real part of its
        overlap with the previous eigenvector is positive.

    if gauge_fixing == "phase_overlap":
        The phase of the eigenvector is determined from its overlap
        with the previous eigenvector and used to maximize the real
        part of the overlap. The sign is then changed so the real
        part of the overlap is positive.

    if gauge_fixing == "phase_der_couple":
        The phase of the eigenvector is determined by calculating the
        derivative couplings and changed so that all the derivative
        couplings are real-valued.

    Optional Keyword Arguments
    --------------------------
    eigvals_name:
        Name of the eigenvalues in the State object.
    eigvecs_name:
        Name of the eigenvectors in the State object.
    eigvecs_previous_name:
        Name of the previous eigenvectors in the State object.
    output_eigvecs_name:
        Name of the output gauge-fixed eigenvectors in the State object.
    z_name:
        Name of classical coordinates in the State object.
    gauge_fixing: default: ``sim.algorithm.settings.gauge_fixing``
        Gauge-fixing method to use.
    dh_qc_dzc_name:
        Name of the gradient of the quantum-classical Hamiltonian in the State object.

    Constants and Settings
    ----------------------
    sim.algorithm.settings.gauge_fixing: str
        Gauge fixing method to use.

    Reads
    -----
    state[eigvals_name]: ndarray of shape (B, N), dtype=float64
        Eigenvalues of the total quantum Hamiltonian.
    state[eigvecs_name]: ndarray of shape (B, N, N), dtype=complex128
        Eigenvectors of the total quantum Hamiltonian.
    state[eigvecs_previous_name]: ndarray of shape (B, N, N), dtype=complex128
        Eigenvectors of the total quantum Hamiltonian at the prior timestep.
    state[dh_qc_dzc_name]: tuple

    Writes
    ------
    state[output_eigvecs_name]: ndarray of shape (B, N, N), dtype=complex128
        Gauge-fixed eigenvectors of the total quantum Hamiltonian.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    eigvals = state[eigvals_name]
    eigvecs = state[eigvecs_name].copy()
    eigvecs_previous = state[eigvecs_previous_name].copy()
    if gauge_fixing is None:
        gauge_fixing = sim.algorithm.settings.gauge_fixing
    gauge_fixing_numerical_values = {
        "sign_overlap": 0,
        "phase_overlap": 1,
        "phase_der_couple": 2,
    }
    try:
        gauge_fixing_value = gauge_fixing_numerical_values[gauge_fixing]
    except KeyError:
        logger.critical("Invalid gauge_fixing value: %s", gauge_fixing)
        raise ValueError(f"Invalid gauge_fixing value: {gauge_fixing}")
    if gauge_fixing_value == 1:
        # Maximize the real part of the overlap (guaranteed to be positive).
        overlap = np.sum(np.conj(eigvecs_previous) * eigvecs, axis=-2)
        phase = np.exp(-1j * np.angle(overlap))
        eigvecs *= phase[:, None, :]
    if gauge_fixing_value == 2:
        # Make the derivative couplings real-valued (but not necessarily positive).
        state, parameters = update_dh_qc_dzc(sim, state, parameters, z_name=z_name)
        der_couple_dq_phase, _ = functions.analytic_der_couple_phase(
            sim, state[dh_qc_dzc_name], eigvals, eigvecs
        )
        eigvecs *= np.conj(der_couple_dq_phase)[:, None, :]
    if gauge_fixing_value == 0 or gauge_fixing_value == 2:
        # Make the real part positive based on the sign of the real part of the overlap.
        overlap = np.sum(np.conj(eigvecs_previous) * eigvecs, axis=-2)
        signs = np.sign(np.real(overlap))
        if sim.settings.debug:
            if np.any(np.abs(signs) < numerical_constants.SMALL):
                logger.error(
                    "Zero overlap encountered when fixing gauge.\n"
                    "This may indicate a trivial crossing or degeneracy.\n"
                    "Normalization will be broken and results will be incorrect."
                )
        eigvecs *= signs[:, None, :]
    if gauge_fixing_value == 2 and sim.settings.debug:
        der_couple_dq_phase_new, der_couple_dp_phase_new = (
            functions.analytic_der_couple_phase(
                sim, state[dh_qc_dzc_name], eigvals, eigvecs
            )
        )
        if (
            np.sum(
                np.abs(np.imag(der_couple_dq_phase_new)) ** 2
                + np.abs(np.imag(der_couple_dp_phase_new)) ** 2
            )
            > numerical_constants.SMALL
        ):
            logger.error(
                "Phase error encountered when fixing gauge analytically. %s",
                np.sum(
                    np.abs(np.imag(der_couple_dq_phase_new)) ** 2
                    + np.abs(np.imag(der_couple_dp_phase_new)) ** 2
                ),
            )
    state[output_eigvecs_name] = eigvecs
    return state, parameters


def update_vector_basis(
    sim: Simulation,
    state: dict,
    parameters: dict,
    input_vec_name: str,
    basis_name: str,
    output_vec_name: str,
    adb_to_db: bool = False,
):
    """
    Transforms a vector to a new basis.

    Optional Keyword Arguments
    --------------------------
    input_vec_name:
        Name of the vector to transform in the State object.
    basis_name:
        Name of the basis to transform to in the State object.
        Assumed to be column vectors corresponding to adiabatic
        states.
    output_vec_name:
        Name of the output vector in the State object.
    adb_to_db:
        If True, transforms from adiabatic to diabatic. If False, transforms from
        adiabatic to diabatic.

    Reads
    -----
    state[input_vec_name]: ndarray
        Vector to be transformed
    state[basis_name]: ndarray
        Column vectors that form the new basis.

    Writes
    ------
    state[output_vec_name]: ndarray
        Vector expressed in the new basis.
    """
    input_vec = state[input_vec_name]
    basis = state[basis_name]
    state[output_vec_name] = functions.transform_vec(
        input_vec, basis, adb_to_db=adb_to_db
    )
    return state, parameters


def update_act_surf_wf(
    sim: Simulation,
    state: dict,
    parameters: dict,
    act_surf_wf_name: str = "act_surf_wf",
    act_surf_ind_name: str = "act_surf_ind",
    eigvecs_name: str = "eigvecs",
):
    """
    Updates the wavefunction corresponding to the active surface.

    Optional Keyword Arguments
    --------------------------
    act_surf_wf_name:
        Name of the active surface wavefunction in the State object.
    act_surf_ind_name:
        Name of the active surface index in the State object.
    eigvecs_name:
        Name of the eigenvectors in the State object.

    Reads
    -----
    state[eigvecs_name]: ndarray of shape (B, N), dtype=complex128
        Eigenvectors of the total quantum Hamiltonian.
    state[act_surf_ind_name]: ndarray of shape (B,), dtype=int
        Active surface index in each trajectory.

    Writes
    ------
    state[act_surf_wf_name] : ndarray of shape (B, N), dtype=complex128
        Wavefunction of the active surface in each trajectory.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    state[act_surf_wf_name] = state[eigvecs_name][
        np.arange(sim.settings.batch_size, dtype=int), :, state[act_surf_ind_name]
    ]
    return state, parameters


def update_wf_db_propagator(
    sim: Simulation,
    state: dict,
    parameters: dict,
    wf_db_name: str = "wf_db",
    eigvals_name: str = "eigvals",
    eigvecs_name: str = "eigvecs",
):
    """
    Updates the diabatic wavefunction by calculating and applying the propagator.

    Optional Keyword Arguments
    --------------------------
    wf_db_name:
        Name of the diabatic wavefunction in the State object.
    eigvals_name:
        Name of the eigenvalues in the State object.
    eigvecs_name:
        Name of the eigenvectors in the State object.

    Reads
    -----
    state[wf_db_name]: ndarray of shape (B, N), dtype=complex128
        Wavefunction coefficients in the diabatic basis.
    state[eigvals_name]: ndarray of shape (B, N), dtype=float64
        Eigenvalues of the total quantum Hamiltonian.
    state[eigvecs_name]: ndarray of shape (B, N, N), dtype=complex128
        Eigenvectors of the total quantum Hamiltonian.

    Writes
    ------
    state[wf_db_name]: ndarray of shape (B, N), dtype=complex128
        Propagated wavefunction coefficients in the diabatic basis.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    wf_db = state[wf_db_name]
    eigvals = state[eigvals_name]
    eigvecs = state[eigvecs_name]
    batch_size = sim.settings.batch_size
    num_quantum_states = sim.model.constants.num_quantum_states
    # Calculate the propagator in the adiabatic basis.
    prop_adb = np.zeros(
        (batch_size, num_quantum_states, num_quantum_states), dtype=complex
    )
    idx = np.arange(num_quantum_states)
    prop_adb[:, idx, idx] = np.exp(-1j * eigvals * sim.settings.dt_update)
    # Transform propagator to the diabatic basis.
    prop_db = functions.transform_mat(prop_adb, eigvecs, adb_to_db=True)
    state[wf_db_name] = functions.batch_matvec(prop_db, wf_db)
    return state, parameters


def update_wf_db_rk4(
    sim: Simulation,
    state: dict,
    parameters: dict,
    wf_db_name: str = "wf_db",
    h_q_tot_name: str = "h_q_tot",
):
    """
    Updates the wavefunction using the 4th-order Runge-Kutta method.

    Optional Keyword Arguments
    --------------------------
    wf_db_name:
        Name of the diabatic wavefunction in the State object.
    h_q_tot_name:
        Name of the quantum Hamiltonian in the State object.

    Reads
    -----
    state[wf_db_name]: ndarray of shape (B, N), dtype=complex128
        Wavefunction coefficients in the diabatic basis.
    state[h_q_tot_name]: ndarray of shape (B, N, N), dtype=complex128
        Total quantum Hamiltonian.

    Writes
    ------
    state[wf_db_name]: ndarray of shape (B, N), dtype=complex128
        Updated wavefunction coefficients.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    dt_update = sim.settings.dt_update
    wf_db = state[wf_db_name]
    h_q_tot = state[h_q_tot_name]
    k1 = -1j * functions.batch_matvec(h_q_tot, wf_db)
    k2 = -1j * functions.batch_matvec(h_q_tot, (wf_db + 0.5 * dt_update * k1))
    k3 = -1j * functions.batch_matvec(h_q_tot, (wf_db + 0.5 * dt_update * k2))
    k4 = -1j * functions.batch_matvec(h_q_tot, (wf_db + dt_update * k3))
    wf_db += dt_update * 0.16666666666666666 * k1
    wf_db += dt_update * 0.3333333333333333 * k2
    wf_db += dt_update * 0.3333333333333333 * k3
    wf_db += dt_update * 0.16666666666666666 * k4
    return state, parameters


def update_hop_prob_fssh(
    sim: Simulation,
    state: dict,
    parameters: dict,
    act_surf_ind_name: str = "act_surf_ind",
    wf_adb_name: str = "wf_adb",
    eigvecs_name: str = "eigvecs",
    eigvecs_previous_name: str = "eigvecs_previous",
    hop_prob_name: str = "hop_prob",
    adb_connection_name: str = "adb_connection",
):
    """
    Calculates the hopping probabilities according to the FSSH algorithm.

    :math:`P_{a \\rightarrow \\beta} = -2 \\Re \\left( (C_{\\beta}/C_{a}) \\langle a(t) | \\beta(t-dt) \\rangle \\right)`

    Optional Keyword Arguments
    --------------------------
    act_surf_ind_name:
        Name of the active surface index in the State object.
    wf_adb_name:
        Name of the adiabatic wavefunction in the State object.
    eigvecs_name:
        Name of the eigenvectors in the State object.
    eigvecs_previous_name:
        Name of the previous eigenvectors in the State object.
    hop_prob_name:
        Name under which to store the hopping probabilities in the State object.
    adb_connection_name:
        Name of the adiabatic connection in the State object.

    Constants and Settings
    ----------------------
    sim.algorithm.settings.fssh_deterministic: Bool
        Boolean indicating if the FSSH simulation is deterministic.

    Reads
    -----
    state[act_surf_ind_name]: ndarray of shape (B,), dtype=int
        Active surface index in each trajectory.
    state[wf_adb_name]: ndarray of shape (B, N), dtype=complex128
        Wavefunction coefficients in the adiabatic basis.
    state[eigvecs_name]: ndarray of shape (B, N, N), dtype=complex128
        Eigenvectors of the total quantum Hamiltonian.
    state[eigvecs_previous_name]: ndarray of shape (B, N, N), dtype=complex128
        Eigenvectors of the total quantum Hamiltonian at the previous timestep.
    state[adb_connection_name]: ndarray of shape (B, C, N, N), dtype=complex128

    Writes
    ------
    state[hop_prob_name]: ndarray of shape (B, N), dtype=float64
        Hopping probabilities between the active surface and all other surfaces.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    act_surf_ind = state[act_surf_ind_name]
    wf_adb = state[wf_adb_name]
    eigvecs = state[eigvecs_name]
    eigvecs_previous = state[eigvecs_previous_name]
    if sim.algorithm.settings.fssh_deterministic:
        num_branches = sim.model.constants.num_quantum_states
    else:
        num_branches = 1
    num_trajs = sim.settings.batch_size // num_branches
    # Check if any of the coefficients on the active surface are zero.
    if sim.settings.debug:
        if np.any(
            np.abs(wf_adb[np.arange(num_trajs * num_branches), act_surf_ind]) == 0.0
        ):
            logger.warning(
                "Zero coefficient on active surface encountered when calculating hopping probabilities."
            )
    if adb_connection_name in state.keys():
        # Calculates < act_surf(t) | b(t-dt)> = - A_{act_surf, b} * dt
        adb_connection = state[adb_connection_name]
        nac_prod = (
            -adb_connection[
                np.arange(num_trajs * num_branches, dtype=int), act_surf_ind, :
            ]
            * sim.settings.dt_update
        )

    else:
        # Calculates < act_surf(t) | b(t-dt) > = -\dot{q} \cdot d_{act_surf,b} dt
        nac_prod = functions.batch_matvec(
            np.swapaxes(eigvecs_previous, -1, -2),
            np.conj(
                eigvecs[np.arange(num_trajs * num_branches, dtype=int), :, act_surf_ind]
            ),
        )
    # Calculates -2 Re( (C_b / C_act_surf) < act_surf(t) | b(t-dt) > )
    hop_prob = -2.0 * np.real(
        nac_prod
        * wf_adb
        / wf_adb[np.arange(num_trajs * num_branches), act_surf_ind][:, np.newaxis]
    )
    hop_prob[np.arange(num_branches * num_trajs), act_surf_ind] = 0.0
    # Check for singular values.
    if sim.settings.debug:
        if np.any(np.isnan(hop_prob)):
            logger.warning("Singluar value encountered in hopping probabilities.")
    state[hop_prob_name] = hop_prob
    return state, parameters


def update_hop_prob_lzsh(
    sim: Simulation,
    state: dict,
    parameters: dict,
    eigvals_name: str = "eigvals",
    eigvals_previous_name: str = "eigvals_previous",
    eigvals_previous_2_name: str = "eigvals_previous_2",
    act_surf_ind_name: str = "act_surf_ind",
    hop_prob_name: str = "hop_prob",
    target_selection: str = "maximum_curvature",
):
    """
    Updates the Landau–Zener hopping probabilities from the active surface.

    For each pair of the active surface :math:`a` and another state :math:`\\beta`, the
    gap :math:`\\Delta E = \\lvert E_\\beta - E_a \\rvert` over the last three update
    time steps is tested for a minimum; a parabola through the three points gives the
    minimal gap :math:`\\Delta E_{\\min}` and the second time derivative
    :math:`\\Delta\\ddot{E}` of the gap. The hopping probability is then

    .. math::

        P_{a \\rightarrow \\beta} = \\exp\\left(-\\frac{\\pi}{2}\\sqrt{\\frac{\\Delta E_{\\min}^3}{\\Delta\\ddot{E}}}\\right).

    With more than two states, only one target keeps its probability, chosen by
    ``target_selection``. Probabilities summing to more than one are normalized. The
    probabilities are zero until eigenvalues from three update time steps are available.

    Optional Keyword Arguments
    --------------------------
    eigvals_name:
        Name of the current eigenvalues in the State object.
    eigvals_previous_name:
        Name of the eigenvalues of the previous update time step in the State object.
    eigvals_previous_2_name:
        Name of the eigenvalues of two update time steps ago in the State object.
    act_surf_ind_name:
        Name of the active surface index in the State object.
    hop_prob_name:
        Name under which to store the hopping probabilities in the State object.
    target_selection: default: ``"maximum_curvature"``
        Rule for the hopping probabilities when more than two states are present:
        ``"maximum_curvature"``, ``"maximum_probability"`` or ``"nearest"``, which keep
        only the target with the largest :math:`\\Delta\\ddot{E}`, the largest
        probability or the smallest gap, or ``"normalized_probability"``, which keeps
        every target (see Notes).

    Constants and Settings
    ----------------------
    sim.settings.dt_update: float
        Update time step.

    Reads
    -----
    state[eigvals_name]: ndarray of shape (B, N), dtype=float64
        Eigenvalues of the total quantum Hamiltonian at the current update time step.
    state[eigvals_previous_name]: ndarray of shape (B, N), dtype=float64 (optional)
        Eigenvalues of the total quantum Hamiltonian at the previous update time step.
    state[eigvals_previous_2_name]: ndarray of shape (B, N), dtype=float64 (optional)
        Eigenvalues of the total quantum Hamiltonian two update time steps ago.
    state[act_surf_ind_name]: ndarray of shape (B,), dtype=int
        Active surface index.

    Writes
    ------
    state[hop_prob_name]: ndarray of shape (B, N), dtype=float64
        Hopping probability to each state.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    * ``"normalized_probability"`` is the multi-state extension of Smith & Akimov
      (J. Phys. Chem. Lett. 2020, 11 (4), 1456–1465.
      https://doi.org/10.1021/acs.jpclett.9b03687). Jíra et al. (2025) found it to give
      incorrect results for their three-state model systems and recommend
      ``"maximum_curvature"``.
    """
    num_quantum_states = sim.model.constants.num_quantum_states
    batch_size = sim.settings.batch_size
    if eigvals_previous_2_name not in state:
        state[hop_prob_name] = np.zeros((batch_size, num_quantum_states))
        return state, parameters
    dt = sim.settings.dt_update
    act_surf_ind = state[act_surf_ind_name]
    traj_inds = np.arange(batch_size)
    state_inds = np.arange(num_quantum_states)[np.newaxis, :]
    act_surf_ind_col = np.asarray(act_surf_ind)[:, np.newaxis]

    # Gap E_upper - E_lower for each pair (active surface, state), at the three
    # update time steps.
    eigval_gap, eigval_gap_previous, eigval_gap_previous_2 = (
        np.where(
            state_inds > act_surf_ind_col,
            eigvals_step - eigvals_step[traj_inds, act_surf_ind][:, np.newaxis],
            eigvals_step[traj_inds, act_surf_ind][:, np.newaxis] - eigvals_step,
        )
        for eigvals_step in (
            state[eigvals_name],
            state[eigvals_previous_name],
            state[eigvals_previous_2_name],
        )
    )
    with np.errstate(all="ignore"):
        # A minimum needs the slope to go from negative to non-negative, which counts
        # each minimum in one window only, and a positive curvature.
        slope = (eigval_gap - eigval_gap_previous) / dt
        slope_previous = (eigval_gap_previous - eigval_gap_previous_2) / dt
        curvature = (
            (eigval_gap - 2 * eigval_gap_previous + eigval_gap_previous_2) / dt / dt
        )
        minimum_bool = (state_inds != act_surf_ind_col) & ~(
            (slope * slope_previous > 0) | (slope_previous == 0) | (curvature <= 0)
        )
        # The vertex of the parabola through the three gaps gives the minimal gap.
        coeff_a = curvature / 2
        coeff_b = (eigval_gap - eigval_gap_previous_2) / (2 * dt)
        t_min = -coeff_b / (2 * coeff_a)
        eigval_gap_min = coeff_a * t_min * t_min + coeff_b * t_min + eigval_gap_previous
        # A negative radicand gives zero hopping probability, and a zero minimal gap
        # gives a hopping probability of one.
        positive_bool = minimum_bool & ~(eigval_gap_min * curvature < 0)
        sqrt_eigval_gap_curvature = np.sqrt(
            np.where(positive_bool, eigval_gap_min * curvature, 0.0)
        )
        adiabaticity = np.where(
            sqrt_eigval_gap_curvature != 0,
            0.25 * (eigval_gap_min * eigval_gap_min) / sqrt_eigval_gap_curvature,
            np.where(eigval_gap_min == 0, 0.0, np.inf),
        )
    # P from the formula above, as exp(-2 pi adiabaticity); NaN entries give zero.
    hop_prob_all = np.zeros((batch_size, num_quantum_states))
    hop_prob_all[positive_bool] = np.nan_to_num(
        np.exp(-2 * np.pi * adiabaticity[positive_bool]), nan=0.0
    )
    # With more than two states, only the target chosen by the selection rule keeps its
    # probability.
    if num_quantum_states > 2 and target_selection != "normalized_probability":
        if target_selection == "maximum_curvature":
            score = np.where(minimum_bool & ~np.isnan(curvature), curvature, -np.inf)
            keep_bool = score > -np.inf
        elif target_selection == "maximum_probability":
            score = np.where(minimum_bool, hop_prob_all, -np.inf)
            keep_bool = score > 0
        elif target_selection == "nearest":
            score = np.where(minimum_bool & ~np.isnan(eigval_gap), -eigval_gap, -np.inf)
            keep_bool = score > -np.inf
        else:
            raise ValueError(f"Unknown target selection {target_selection!r}.")
        target_state_ind = np.argmax(score, axis=1)
        hop_prob = np.zeros((batch_size, num_quantum_states))
        target_bool = keep_bool[traj_inds, target_state_ind]
        hop_prob[traj_inds[target_bool], target_state_ind[target_bool]] = hop_prob_all[
            traj_inds[target_bool], target_state_ind[target_bool]
        ]
    else:
        hop_prob = np.where(minimum_bool, hop_prob_all, 0.0)
    # Normalize probabilities that sum to more than one.
    hop_prob_sum = np.sum(hop_prob, axis=1)
    normalize_bool = hop_prob_sum > 1
    hop_prob[normalize_bool] = (
        hop_prob[normalize_bool] / hop_prob_sum[normalize_bool, np.newaxis]
    )
    state[hop_prob_name] = hop_prob
    return state, parameters


def update_hop_inds_fssh(
    sim: Simulation,
    state: dict,
    parameters: dict,
    act_surf_ind_name: str = "act_surf_ind",
    hop_prob_name: str = "hop_prob",
    hop_prob_rand_vals_name: str = "hop_prob_rand_vals",
    hop_ind_name: str = "hop_ind",
    hop_dest_name: str = "hop_dest",
    hop_bool_name: str = "hop_bool",
    hop_pairs_name: str = "hop_pairs",
):
    """
    Updates indices of trajectories that hop according to their probabilities (but may later be frustrated) and their destination state indices.

    Optional Keyword Arguments
    --------------------------
    act_surf_ind_name:
        Name of the active surface in the State object.
    hop_prob_name:
        Name of the hopping probabilities in the State object.
    hop_prob_rand_vals_name:
        Name of the random values for hopping probabilities in the State object.
    hop_ind_name:
        Name under which to store the indices of the hopping trajectories in the State object.
    hop_dest_name:
        Name under which to store the destination indices of the hopping trajectories in the State object.
    hop_pairs_name:
        Name under which to store the pairs of initial and final indices of hopping trajectories in the
        State object.

    Constants and Settings
    ----------------------
    sim.algorithm.settings.fssh_deterministic: Bool
        Boolean indicating if the FSSH simulation is deterministic.

    Reads
    -----
    state[act_surf_ind_name]: ndarray of shape (B,) dtype=int
        Active surface indices.
    state[hop_prob_name]: ndarray of shape (B, N), dtype=float64
        Hopping probabilities between the active surface and all other surfaces.
    state[hop_prob_rand_vals_name]: ndarray of shape (B//b, t), dtype=float64
        Random numbers for hop decisions.

    Writes
    ------
    state[hop_ind_name]: ndarray of shape (H,), dtype=int
        Indices of trajectories that hop.
    state[hop_dest_name]: ndarray of shape (H,), dtype=int
        Destination surface for each hop.
    state[hop_bool_name]: ndarray of shape (B,), dtype=bool
        Boolean indicating if the trajectory hops.
    state[hop_paris_name]: ndarray of shape (B, 2), dtype=int
        Indices of initial/final states of hops. Zero for trajectories that don't hop.

    Notes
    -----
    * H = The number of trajectories that hop.
    * B = sim.settings.batch_size
    * b = sim.model.constants.num_quantum_states if fssh_deterministic == True, b = 1 otherwise.
    * t = The number of update timesteps.
    """
    if sim.algorithm.settings.fssh_deterministic:
        num_branches = sim.model.constants.num_quantum_states
    else:
        num_branches = 1
    num_trajs = sim.settings.batch_size // num_branches
    hop_prob = state[hop_prob_name]
    # Create a copy of hop_prob and set negative values to 0.
    hop_prob_positive = np.copy(hop_prob)
    hop_prob_positive[np.where(hop_prob < 0)] *= 0
    rand = state[hop_prob_rand_vals_name][:, sim.t_ind]
    cumulative_probs = np.cumsum(
        np.nan_to_num(hop_prob_positive, nan=0, posinf=100e100, neginf=0, copy=False),
        axis=1,
    )
    rand_branch = (rand[:, np.newaxis] * np.ones((num_trajs, num_branches))).flatten()
    hop_bool = (
        np.sum((cumulative_probs > rand_branch[:, np.newaxis]).astype(int), axis=1) > 0
    )
    hop_ind = np.where(hop_bool == True)[0]
    hop_dest = np.argmax(
        (cumulative_probs > rand_branch[:, np.newaxis]).astype(int), axis=1
    )[hop_ind]
    state[hop_ind_name] = hop_ind
    state[hop_dest_name] = hop_dest
    state[hop_bool_name] = hop_bool
    hop_pairs = np.zeros((sim.settings.batch_size, 2), dtype=int)
    hop_pairs[hop_ind, 0] = state[act_surf_ind_name][hop_ind]
    hop_pairs[hop_ind, 1] = hop_dest
    state[hop_pairs_name] = hop_pairs
    return state, parameters


def update_z_shift_fssh(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_traj_name: str = "z_traj",
    resc_dir_z_traj_name: str = "resc_dir_z_traj",
    eigval_diff_traj_name: str = "eigval_diff_traj",
    hop_successful_traj_name: str = "hop_successful_traj",
    z_shift_traj_name: str = "z_shift_traj",
):
    """
    Determines if a hop occurs and calculates the shift in the classical coordinate
    at the single trajectory level.

    Optional Keyword Arguments
    --------------------------
    z_traj_name:
        Name of the classical coordinates for this trajectory in the State object.
    resc_dir_z_traj_name:
        Name of the rescaling direction for this trajectory in the State object.
    eigval_diff_traj_name:
        Name of the difference in eigenvalues between the initial and final states
        ``(e_final - e_initial)`` for this trajectory in the State object.
    hop_successful_traj_name:
        Name under which to store whether the hop was successful for this trajectory in the State object.
    z_shift_traj_name:
        Name under which to store the shift in classical coordinates for this trajectory in the State object.

    Ingredients
    -----------
    hop: optional, default: ``functions.numerical_fssh_hop``
        Hopping ingredient that determines the energy conservation criterion for a given classical Hamiltonian.

    Reads
    -----
    state[z_traj_name]: ndarray of shape (C,), dtype=complex128
        Complex-valued classical coordinates in a single trajectory.

    Writes
    ------
    state[hop_successful_traj_name]: Bool
        Boolean value indicating if the hop was successful.
    state[z_shift_traj_name]: ndarray of shape (C,), dtype=complex128
        Shift of the classical coordinate required to conserve energy.

    Notes
    -----
    * C = sim.settings.batch_size
    """
    z = state[z_traj_name]
    resc_dir_z = state[resc_dir_z_traj_name]
    eigval_diff = state[eigval_diff_traj_name]
    hop, has_hop = sim.model.get("hop")
    if has_hop:
        z_shift, hopped = hop(
            sim.model,
            parameters,
            z=z,
            resc_dir_z=resc_dir_z,
            eigval_diff=eigval_diff,
        )
    else:
        z_shift, hopped = functions.numerical_fssh_hop(
            sim.model,
            parameters,
            z=z,
            resc_dir_z=resc_dir_z,
            eigval_diff=eigval_diff,
        )
    state[hop_successful_traj_name] = hopped
    state[z_shift_traj_name] = z_shift
    return state, parameters


def update_resc_dir_z_pairs_isotropic(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    physical_z_conj_matrix_name: str = "physical_z_conj_matrix",
    resc_dir_z_pairs_name: str = "resc_dir_z_pairs",
):
    """
    Updates the isotropic momentum rescaling directions for every pair of states.

    The directions are stored in the layout ``update_hop_vals_fssh`` accepts
    through ``derivative_coupling_dzc_name``. QC Lab's hop Ingredients return a
    coordinate shift of :math:`-i\\gamma` times the direction, where :math:`\\gamma` is
    the rescaling factor the hop Ingredient solves for. The direction is
    :math:`(z - S z^{*})/(2i)`, the physical momentum component of :math:`z` divided
    by :math:`i`, with :math:`S` the physical z-conjugation matrix (see
    ``initialize_physical_z_conj_matrix``). The shift then scales all physical
    momenta by a common factor and leaves all physical positions fixed.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of the complex-valued classical coordinates in the State object.
    physical_z_conj_matrix_name:
        Name of the physical z-conjugation matrix in the State object.
    resc_dir_z_pairs_name:
        Name under which to store the rescaling directions in the State object.

    Reads
    -----
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinates.
    state[physical_z_conj_matrix_name]: ndarray of shape (C, C), dtype=complex128
        Physical z-conjugation matrix.

    Writes
    ------
    state[resc_dir_z_pairs_name]: ndarray of shape (B, C, N, N), dtype=complex128
        Rescaling direction of each trajectory, the same for every pair of states.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    * N = sim.model.constants.num_quantum_states
    * ``update_hop_vals_fssh`` gives precedence to a Model's
      ``rescaling_direction_fssh`` Ingredient, if present, over these directions.
    """
    num_quantum_states = sim.model.constants.num_quantum_states
    resc_dir_z = (
        functions.calc_z_physical_momentum_component(
            state[z_name], state[physical_z_conj_matrix_name]
        )
        / 1j
    )
    state[resc_dir_z_pairs_name] = np.broadcast_to(
        resc_dir_z[:, :, np.newaxis, np.newaxis],
        (*resc_dir_z.shape, num_quantum_states, num_quantum_states),
    )
    return state, parameters


def update_hop_vals_fssh(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_shift_name: str = "z_shift",
    hop_successful_name: str = "hop_successful",
    hop_ind_name: str = "hop_ind",
    hop_dest_name: str = "hop_dest",
    eigvals_name: str = "eigvals",
    eigvecs_name: str = "eigvecs",
    z_name: str = "z",
    act_surf_ind_name: str = "act_surf_ind",
    dh_qc_dzc_name: str = "dh_qc_dzc",
    z_traj_name: str = "z_traj",
    resc_dir_z_traj_name: str = "resc_dir_z_traj",
    eigval_diff_traj_name: str = "eigval_diff_traj",
    hop_successful_traj_name: str = "hop_successful_traj",
    z_shift_traj_name: str = "z_shift_traj",
    derivative_coupling_dzc_name: str = None,
):
    """
    Updates trajectory hopping information for FSSH.

    Executes the hopping function for the hopping trajectories and stores the rescaled
    coordinates in ``state.z_rescaled`` and a Boolean registering if the hop was
    successful in ``state.hop_successful``.

    If the model has a ``rescaling_direction_fssh`` ingredient, it will be used to
    determine the direction in which to rescale the coordinates. Otherwise, the
    direction will be calculated with ``functions.calc_resc_dir_z_fssh``.

    .. rubric:: Required Constants

    None

    Optional Keyword Arguments
    --------------------------
    z_shift_name:
        Name under which to store the shift in coordinates for each hopping trajectory in the State object.
    hop_successful_name:
        Name under which to store flags indicating if each hop was successful in the State object.
    hop_ind_name:
        Name of the indices of the trajectories that are attempting to hop in the State object.
    hop_dest_name:
        Name of the destination states of the trajectories that are attempting to hop in the State object.
    eigvals_name:
        Name of the eigenvalues in the State object.
    eigvecs_name:
        Name of the eigenvectors in the State object.
    z_name:
        Name of classical coordinates in the State object.
    act_surf_ind_name:
        Name of the active surface index in the State object.
    dh_qc_dzc_name :
        Name of the gradient of the quantum-classical Hamiltonian in the State object.
    z_traj_name:
        Name of the classical coordinates for the intermediate hopping trajectory in the State object.
    resc_dir_z_traj_name:
        Name of the rescaling direction for the intermediate hopping trajectory in the State object.
    eigval_diff_traj_name:
        Name of the difference in eigenvalues between the initial and final states
        ``(e_final - e_initial)`` for the intermediate hopping trajectory in the State object.
    hop_successful_traj_name:
        Name under which to store whether the hop was successful for the intermediate hopping trajectory in the State object.
    z_shift_traj_name:
        Name under which to store the shift in classical coordinates for the intermediate hopping trajectory in the State object.
    derivative_coupling_dzc_name:
        Name of the derivative coupling in the State object.

    Ingredients
    -----------
    rescaling_direction_fssh: optional, default: derivative coupling
        Rescaling direction for FSSH.

    Reads
    -----
    state[hop_ind_name]: ndarray of shape (h,), dtype=int
        Trajectory indices of trajectories that could hop.
    state[hop_dest_name]: ndarray of shape (h,), dtype=int
        Destination states of trajectories that hop.
    state[eigvals_name]: ndarray of shape (B, N), dtype=float64
        Eigenvalues of the total quantum Hamiltonian.
    state[eigvecs_name]: ndarray of shape (B, N, N), dtype=complex128
        Eigenvectors of the total quantum Hamiltonian.
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinate.
    state[act_surf_ind_name]: ndarray of shape (B,), dtype=int
        Active surface index in each trajectory.
    state[derivative_couplign_dzc_name]: ndarray of shape (B, C, N, N), dtype=complex128
        Derivative coupling tensor.

    Writes
    ------
    state[hop_successful_name]: ndarray of shape (h,), dtype=Bool
        Boolean indicating if the hop was successful or frustrated in the trajectories that could hop.
    state[z_shift_name]: ndarray of shape (h,C), dtype=complex128
        Shift in classical coordinates in trajectories that could hop. 0 for frustrated hops, nonzero otherwise.

    Notes
    -----
    * h is the number of trajectories that could hop as determined by the hopping probabilities
        and random number, which are now being evaluated for energy conservation.
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    * N = sim.model.constants.num_quantum_states
    """
    hop_ind = state[hop_ind_name]
    hop_dest = state[hop_dest_name]
    state[z_shift_name] = np.zeros(
        (len(hop_ind), sim.model.constants.num_classical_coordinates), dtype=complex
    )
    state[hop_successful_name] = np.zeros(len(hop_ind), dtype=bool)
    eigvals = state[eigvals_name]
    eigvecs = state[eigvecs_name]
    z = state[z_name]
    act_surf_ind = state[act_surf_ind_name]
    state_hop_successful = state[hop_successful_name]
    state_z_shift = state[z_shift_name]
    hop_traj_ind = 0
    for traj_ind in hop_ind:
        final_state_ind = hop_dest[hop_traj_ind]
        init_state_ind = act_surf_ind[traj_ind]
        eigval_init_state = eigvals[traj_ind][init_state_ind]
        eigval_final_state = eigvals[traj_ind][final_state_ind]
        eigval_diff = eigval_final_state - eigval_init_state
        eigvec_init_state = eigvecs[traj_ind, :, init_state_ind]
        eigvec_final_state = eigvecs[traj_ind, :, final_state_ind]
        rescaling_direction_fssh, has_rescaling_direction_fssh = sim.model.get(
            "rescaling_direction_fssh"
        )
        if has_rescaling_direction_fssh:
            resc_dir_z = rescaling_direction_fssh(
                sim.model,
                parameters,
                z=z[traj_ind],
                init_state_ind=init_state_ind,
                final_state_ind=final_state_ind,
            )
        elif derivative_coupling_dzc_name in state.keys():
            derivative_coupling_dzc = state[derivative_coupling_dzc_name]
            resc_dir_z = derivative_coupling_dzc[
                traj_ind, :, init_state_ind, final_state_ind
            ]
        else:
            inds, mels, shape = state[dh_qc_dzc_name]
            dh_qc_dzc_traj_ind = inds[0] == traj_ind
            inds_traj = (
                inds[0][dh_qc_dzc_traj_ind],
                inds[1][dh_qc_dzc_traj_ind],
                inds[2][dh_qc_dzc_traj_ind],
                inds[3][dh_qc_dzc_traj_ind],
            )
            mels_traj = mels[dh_qc_dzc_traj_ind]
            shape_traj = (1, shape[1], shape[2], shape[3])
            dh_qc_dzc_traj = (inds_traj, mels_traj, shape_traj)
            resc_dir_z = functions.calc_resc_dir_z_fssh(
                sim, eigval_diff, eigvec_init_state, eigvec_final_state, dh_qc_dzc_traj
            )
        state[z_traj_name] = z[traj_ind]
        state[resc_dir_z_traj_name] = resc_dir_z
        state[eigval_diff_traj_name] = eigval_diff
        state, parameters = update_z_shift_fssh(
            sim,
            state,
            parameters,
            z_traj_name,
            resc_dir_z_traj_name,
            eigval_diff_traj_name,
            hop_successful_traj_name,
            z_shift_traj_name,
        )
        state_hop_successful[hop_traj_ind] = state[hop_successful_traj_name]
        state_z_shift[hop_traj_ind] = state[z_shift_traj_name]
        hop_traj_ind += 1
    return state, parameters


def update_z_hop(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_shift_name: str = "z_shift",
    hop_ind_name: str = "hop_ind",
    z_name: str = "z",
):
    """
    Updates the classical coordinates in trajectories that have hopped.

    Optional Keyword Arguments
    --------------------------
    z_shift_name:
        Name of the shift in coordinates for each hopping trajectory in the State object.
    hop_ind_name:
        Name of the indices of the trajectories that are attempting to hop in the State object.
    z_name: ndarray of shape (B, C), dtype=complex128
        Name of classical coordinates in the State object.

    Reads
    -----
    state[z_shift_name]: ndarray of shape (h, C), dtype=complex128
        Shift in classical coordinates for trajectories that could hop. Zero for frustrated hops, nonzero otherwise.
    state[hop_ind_name]: ndarray of shape (h,), dtype=int
        Trajectory indices of trajectories that could hop.

    Writes
    ------
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinates.

    Notes
    -----
    * h is the number of trajectories that could hop as determined by the hopping probabilities
        and random number, which are now being evaluated for energy conservation.
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    * N = sim.model.constants.num_quantum_states
    """
    z = state[z_name]
    hop_ind = state[hop_ind_name]
    z_shift = state[z_shift_name]
    z[hop_ind] += z_shift
    state[z_name] = z
    return state, parameters


def update_act_surf_hop(
    sim: Simulation,
    state: dict,
    parameters: dict,
    hop_ind_name: str = "hop_ind",
    hop_dest_name: str = "hop_dest",
    hop_successful_name: str = "hop_successful",
    act_surf_name: str = "act_surf",
    act_surf_ind_name: str = "act_surf_ind",
):
    """
    Updates the active surface, active surface index, and active surface wavefunction
    following a hop.

    Optional Keyword Arguments
    --------------------------
    hop_ind_name:
        Name of the indices of the trajectories that are attempting to hop in the State object.
    hop_dest_name:
        Name of the destination states of the trajectories that are attempting to hop in the State object.
    hop_successful_name:
        Name of the flags indicating if each hop was successful in the State object.
    act_surf_name:
        Name of the active surface wavefunction in the State object.
    act_surf_ind_name:
        Name of the active surface index in the State object.

    Reads
    -----
    state[hop_successful_name]: ndarray of shape (h,), dtype=Bool
        Boolean indicating if the hop was successful or frustrated in the trajectories that could hop.
    state[hop_ind_name]: ndarray of shape (h,), dtype=int
        Trajectory indices of trajectories that could hop.
    state[hop_dest_name]: ndarray of shape (h,), dtype=int
        Destination states of trajectories that hop.

    Writes
    ------
    state[act_surf_name]: ndarray of shape (B, N), dtype=int
        Active surface vector in adiabatic basis: 1 if active 0 if not.
    state[act_surf_ind_name]: ndarray of shape (B,), dtype=int
        Active surface index.

    Notes
    -----
    * h is the number of trajectories that could hop as determined by the hopping probabilities
        and random number, which are now being evaluated for energy conservation.
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    hop_successful = state[hop_successful_name]
    hop_ind = state[hop_ind_name]
    hop_dest = state[hop_dest_name]
    act_surf = state[act_surf_name]
    act_surf_ind = state[act_surf_ind_name]
    # Get the index of the trajectories that successfully hopped.
    hop_successful_traj_ind = hop_ind[hop_successful]
    # Get their destination states.
    hop_dest_ind = hop_dest[hop_successful]
    # Zero out the active surface in the ones that hopped.
    act_surf[hop_successful_traj_ind] = 0
    # Set the new active surface to 1.
    act_surf[hop_successful_traj_ind, hop_dest_ind] = 1
    # Update the active surface index.
    act_surf_ind[hop_successful_traj_ind] = hop_dest_ind
    return state, parameters


def update_h_q_tot(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    h_q_name: str = "h_q",
    h_qc_name: str = "h_qc",
    h_q_tot_name: str = "h_q_tot",
):
    """
    Updates the Hamiltonian matrix of the quantum subsystem.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of classical coordinates in State object.
    h_q_name:
        Name of the quantum Hamiltonian in the State object.
    h_qc_name:
        Name of the quantum-classical interaction Hamiltonian in the State object.
    h_q_tot_name:
        Name of the total Hamiltonian of the quantum subsystem in the State object.
        (``h_q + h_qc``)

    Constants and Settings
    ----------------------
    sim.model.update_h_q: Bool
        Flag used to determine if the quantum Hamiltonian should be updated at each timestep.

    Ingredients
    -----------
    h_q:
        Quantum Hamiltonian.
    h_qc:
        Quantum-classical Hamiltonian.

    Reads
    -----
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinate.

    Writes
    ------
    state[h_q_name]: ndarray of shape (B, N, N), dtype=complex128
        Quantum Hamiltonian.
    state[h_qc_name]: ndarray of shape (B, N, N), dtype=complex128
        Quantum-classical Hamiltonian.
    state[h_q_tot_name]: ndarray of shape (B, N, N), dtype=complex128
        Total quantum Hamiltonian (quantum plus quantum-classical).

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    * N = sim.model.constants.num_quantum_states
    """
    z = state[z_name]
    h_q, _ = sim.model.get("h_q")
    h_qc, _ = sim.model.get("h_qc")
    if sim.model.update_h_q or not (h_q_name in state):
        # Update the quantum Hamiltonian if required or if it is not set.
        state[h_q_name] = h_q(sim.model, parameters, batch_size=sim.settings.batch_size)
    # Update the quantum-classical Hamiltonian.
    state[h_qc_name] = h_qc(sim.model, parameters, z=z)
    # Update the total Hamiltonian of the quantum subsystem.
    state[h_q_tot_name] = state[h_q_name] + state[h_qc_name]
    return state, parameters


def update_phase_adb(
    sim: Simulation,
    state: dict,
    parameters: dict,
    phase_adb_name: str = "phase_adb",
    eigvals_name: str = "eigvals",
):
    """
    Updates the accumulated phase of each adiabatic state.

    The phase is the time integral of the eigenvalue. Each update time step contributes
    the eigenvalue at its end multiplied by the update time step.

    Optional Keyword Arguments
    --------------------------
    phase_adb_name:
        Name of the accumulated phases in the State object.
    eigvals_name:
        Name of the eigenvalues in the State object.

    Constants and Settings
    ----------------------
    sim.settings.dt_update: float
        Update time step.

    Reads
    -----
    state[phase_adb_name]: ndarray of shape (B, N), dtype=float64
        Accumulated phase of each adiabatic state.
    state[eigvals_name]: ndarray of shape (B, N), dtype=float64
        Eigenvalues of the total quantum Hamiltonian.

    Writes
    ------
    state[phase_adb_name]: ndarray of shape (B, N), dtype=float64
        Updated accumulated phase of each adiabatic state.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    state[phase_adb_name] = (
        state[phase_adb_name] + state[eigvals_name] * sim.settings.dt_update
    )
    return state, parameters


def update_h_q_tot_branch_pair(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    h_q_name: str = "h_q",
    h_q_tot_branch_pair_name: str = "h_q_tot_branch_pair",
):
    """
    Updates the total Hamiltonian of the quantum subsystem of each branch pair.

    The quantum–classical interaction Hamiltonian is evaluated at the average of the
    classical coordinates of the two branches. The quantum Hamiltonian is taken to be
    the same for all branches of a trajectory.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of the classical coordinates in the State object.
    h_q_name:
        Name of the quantum Hamiltonian in the State object.
    h_q_tot_branch_pair_name:
        Name of the total quantum Hamiltonian of the branch pairs in the State object.

    Constants and Settings
    ----------------------
    sim.model.constants.num_quantum_states: int
        Number of quantum states.

    Ingredients
    -----------
    h_qc:
        Quantum–classical interaction Hamiltonian.

    Reads
    -----
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinates.
    state[h_q_name]: ndarray of shape (B, N, N), dtype=complex128
        Quantum Hamiltonian.

    Writes
    ------
    state[h_q_tot_branch_pair_name]: ndarray of shape (P, N, N), dtype=complex128
        Total quantum Hamiltonian (quantum plus quantum–classical) of each branch pair.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    * N = sim.model.constants.num_quantum_states
    * P = (B // N) * N * (N - 1) // 2, the number of branch pairs in the batch
    * The batch is ordered by trajectory, with the N branches of each trajectory
      consecutive and in the order of their initial active surface.
    * Branch pairs are ordered as in ``np.triu_indices(N, 1)``.
    """
    num_states = sim.model.constants.num_quantum_states
    num_branches = num_states
    num_trajs = sim.settings.batch_size // num_branches
    branch_ind_1, branch_ind_2 = np.triu_indices(num_branches, 1)
    z = state[z_name].reshape((num_trajs, num_branches, -1))
    z_branch_pair = 0.5 * (z[:, branch_ind_1] + z[:, branch_ind_2])
    z_branch_pair = z_branch_pair.reshape((num_trajs * len(branch_ind_1), z.shape[-1]))
    h_q = state[h_q_name].reshape((num_trajs, num_branches, num_states, num_states))
    h_q_branch_pair = h_q[:, branch_ind_1].reshape((-1, num_states, num_states))
    h_qc, _ = sim.model.get("h_qc")
    state[h_q_tot_branch_pair_name] = h_q_branch_pair + h_qc(
        sim.model, parameters, z=z_branch_pair
    )
    return state, parameters


def update_z_rk4_k123(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    z_k_name: str = "z_1",
    k_name: str = "z_rk4_k1",
    classical_force_name: str = "classical_force",
    quantum_classical_force_name: str = "quantum_classical_force",
    dt_factor: float = 0.5,
):
    """
    Computes the first three RK4 intermediates for evolving the classical coordinates.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of input coordinates in State object.
    z_k_name:
        Name of the output coordinates in the State object.
    k_name:
        Name of the k-th RK4 slope in the State object.
    classical_force_name:
        Name of the classical force in the State object.
    quantum_classical_force_name:
        Name of the quantum-classical force in the State object.
    dt_factor:
        Factor to multiply the time step by. Typical values are 0.5 (for k1 and k2)
        and 1.0 (for k3).

    Reads
    -----
    state[classical_force_name]: ndarray of shape (B, C), dtype=complex128
        Force on the classical coordinates arising from the classical Hamiltonian.
    state[quantum_classical_force_name]: ndarray of shape (B, C), dtype=complex128
        Force on the classical coordinates arising from the quantum-classical Hamiltonian.
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinates.

    Writes
    ------
    state[z_k_name]: ndarray of shape (B, C), dtype=complex128
        Intermediate classical coordinate after the k-th step of the RK4 algorithm.
    state[k_name]: ndarray of shape (B, C), dtype=complex128
        Slope of the k-th step of the RK4 algorithm.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    """
    if sim.settings.debug:
        if dt_factor not in [0.5, 1.0]:
            logger.warning(
                "Unusual dt_factor %s passed to update_z_rk4_k123_sum. Typical values are 0.5 or 1.0.",
                dt_factor,
            )
    classical_force = state[classical_force_name]
    quantum_classical_force = state[quantum_classical_force_name]
    dt_update = sim.settings.dt_update
    z = state[z_name]
    z_k, k = functions.update_z_rk4_k123_sum(
        z, classical_force, quantum_classical_force, dt_factor * dt_update
    )
    state[z_k_name] = z_k
    state[k_name] = k
    return state, parameters


def update_z_rk4_k4(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    k1_name: str = "z_rk4_k1",
    k2_name: str = "z_rk4_k2",
    k3_name: str = "z_rk4_k3",
    classical_force_name: str = "classical_force",
    quantum_classical_force_name: str = "quantum_classical_force",
):
    """
    Computes the final RK4 update for evolving the classical coordinates.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of input coordinates in State object.
    k1_name:
        Name of the first RK4 slope in the State object.
    k2_name:
        Name of the second RK4 slope in the State object.
    k3_name:
        Name of the third RK4 slope in the State object.
    classical_force_name:
        Name of the classical force in the State object.
    quantum_classical_force_name:
        Name of the quantum-classical force in the State object.

    Reads
    -----
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinates.
    state[k1_name]: ndarray of shape (B, C), dtype=complex128
        First RK4 slope.
    state[k2_name]: ndarray of shape (B, C), dtype=complex128
        Second RK4 slope.
    state[k3_name]: ndarray of shape (B, C), dtype=complex128
        Third RK4 slope.
    state[classical_force_name]: ndarray of shape (B, C), dtype=complex128
        Force on the classical coordinates arising from the classical Hamiltonian.
    state[quantum_classical_force_name]: ndarray of shape (B, C), dtype=complex128
        Force on the classical coordinates arising from the quantum-classical Hamiltonian.

    Writes
    ------
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Updated complex-valued classical coordinates.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    """
    z = state[z_name]
    k1 = state[k1_name]
    k2 = state[k2_name]
    k3 = state[k3_name]
    classical_force = state[classical_force_name]
    quantum_classical_force = state[quantum_classical_force_name]
    out = functions.update_z_rk4_k4_sum(
        z,
        k1,
        k2,
        k3,
        classical_force,
        quantum_classical_force,
        sim.settings.dt_update,
    )
    state[z_name] = out
    return state, parameters


def update_dm_db_wf(
    sim: Simulation,
    state: dict,
    parameters: dict,
    wf_db_name: str = "wf_db",
    dm_db_name: str = "dm_db",
):
    """
    Updates the diabatic density matrix based on the wavefunction.

    Optional Keyword Arguments
    --------------------------
    wf_db_name:
        Name of the diabatic wavefunction in the State object.
    dm_db_name:
        Name of the diabatic density matrix in the State object.

    Reads
    -----
    state[wf_db_name]: ndarray of shape (B, N), dtype=complex128
        Wavefunction coefficients in the diabatic basis.

    Writes
    ------
    state[dm_db_name]: ndarray of shape (B, N, N), dtype=complex128
        Density matrix elements in the diabatic basis.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    wf_db = state[wf_db_name]
    state[dm_db_name] = np.einsum(
        "ti,tj->tij", wf_db, np.conj(wf_db), optimize="greedy"
    )
    return state, parameters


def update_dm_db_wf_affine(
    sim: Simulation,
    state: dict,
    parameters: dict,
    wf_db_name: str = "wf_db",
    dm_db_name: str = "dm_db",
    dm_db_scale_name: str = "dm_db_scale",
    dm_db_shift_name: str = "dm_db_shift",
):
    """
    Updates the diabatic density matrix as an affine function of the outer product of
    the wavefunction,

    .. math::
        \\rho_{\\zeta\\zeta'} = a\\, c_{\\zeta} c_{\\zeta'}^{*}
            + b\\, \\delta_{\\zeta\\zeta'},

    with :math:`c` the diabatic wavefunction and the scale :math:`a` and shift
    :math:`b` set by the Algorithm, through a Task that writes them to the State object
    before this one.

    Optional Keyword Arguments
    --------------------------
    wf_db_name:
        Name of the diabatic wavefunction in the State object.
    dm_db_name:
        Name of the diabatic density matrix in the State object.
    dm_db_scale_name:
        Name of the scale of the outer product in the State object.
    dm_db_shift_name:
        Name of the shift along the identity in the State object.

    Constants and Settings
    ----------------------
    sim.model.constants.num_quantum_states: int
        Number of quantum states N.

    Reads
    -----
    state[wf_db_name]: ndarray of shape (B, N), dtype=complex128
        Wavefunction coefficients in the diabatic basis.
    state[dm_db_scale_name]: float or ndarray of shape (B, 1, 1), dtype=float64
        Scale of the outer product.
    state[dm_db_shift_name]: float or ndarray of shape (B, 1, 1), dtype=float64
        Shift along the identity.

    Writes
    ------
    state[dm_db_name]: ndarray of shape (B, N, N), dtype=complex128
        Density matrix elements in the diabatic basis.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    state, parameters = update_dm_db_wf(
        sim, state, parameters, wf_db_name=wf_db_name, dm_db_name=dm_db_name
    )
    num_states = sim.model.constants.num_quantum_states
    state[dm_db_name] = (
        state[dm_db_scale_name] * state[dm_db_name]
        + np.eye(num_states)[None, :, :] * state[dm_db_shift_name]
    )
    return state, parameters


def update_classical_energy(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    classical_energy_name: str = "classical_energy",
):
    """
    Updates the classical energy.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of the classical coordinates in the State object.
    classical_energy_name:
        Name under which to store the classical energy in the State object.

    Ingredients
    -----------
    h_c:
        Classical Hamiltonian.

    Reads
    -----
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinates.

    Writes
    ------
    state[classical_energy_name]: ndarray of shape (B,), dtype=float64
        Classical energy in each trajectory.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    """
    h_c, _ = sim.model.get("h_c")
    state[classical_energy_name] = np.real(h_c(sim.model, parameters, z=state[z_name]))
    return state, parameters


def update_classical_energy_fssh(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    classical_energy_name: str = "classical_energy",
    dm_adb_0_name: str = "dm_adb_0",
    branch_ind_name: str = "branch_ind",
):
    """
    Updates the classical energy for FSSH simulations.

    If deterministic, the energy in
    each branch is summed together with weights determined by the initial adiabatic
    populations. If not deterministic (and so there is only one branch), the energy is
    computed for the single branch.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of classical coordinates in State object.
    dm_adb_0_name:
        Name of the initial adiabatic density matrix in the State object.
    branch_ind_name:
        Name of the branch indices in the State object.
    classical_energy_name:
        Name under which to store the classical energy in the State object.

    Constants and Settings
    ----------------------
    sim.algorithm.settings.fssh_deterministic: Bool
        Boolean indicating if the FSSH simulation is deterministic.


    Ingredients
    -----------
    h_c:
        Classical Hamiltonian.

    Reads
    -----
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinates.
    state[dm_adb_0_name]: ndarray of shape (B, N, N), dtype=complex128
        Initial adiabatic density matrix.
    state[branch_ind_name]: ndarray of shape (B,), dtype=int
        Branch index.

    Writes
    state[classical_energy_name]: ndarray of shape (B,), dtype=float64
        Classical energy in each trajectory.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    * C = sim.model.constants.num_classical_coordinates
    """
    z = state[z_name]
    dm_adb_0 = state[dm_adb_0_name]
    branch_ind = state[branch_ind_name]
    if sim.algorithm.settings.fssh_deterministic:
        num_branches = sim.model.constants.num_quantum_states
    else:
        num_branches = 1
    batch_size = sim.settings.batch_size // num_branches
    num_states = sim.model.constants.num_quantum_states
    h_c, _ = sim.model.get("h_c")
    if sim.algorithm.settings.fssh_deterministic:
        classical_energy = 0.0
        branch_weights = num_branches * np.einsum(
            "tbbb->tb",
            dm_adb_0.reshape((batch_size, num_branches, num_states, num_states)),
        )
        for branch_num in range(num_branches):
            z_branch = z[branch_ind == branch_num]
            classical_energy += np.real(
                branch_weights[:, branch_num]
                * h_c(
                    sim.model,
                    parameters,
                    z=z_branch,
                )
            )
    else:
        z_branch = z[branch_ind == 0]
        classical_energy = np.real(
            h_c(
                sim.model,
                parameters,
                z=z_branch,
            )
        )
    state[classical_energy_name] = classical_energy
    return state, parameters


def update_quantum_energy_wf(
    sim: Simulation,
    state: dict,
    parameters: dict,
    wf_db_name: str = "wf_db",
    h_q_tot_name: str = "h_q_tot",
    quantum_energy_name: str = "quantum_energy",
):
    """
    Updates the quantum energy w.r.t. the wavefunction.

    Optional Keyword Arguments
    --------------------------
    wf_db_name:
        Name of the wavefunction in the State object.
    h_q_tot_name:
        Name of the total Hamiltonian of the quantum subsystem in the State object.
        (``h_q + h_qc``)
    quantum_energy_name:
        Name under which to store the quantum energy in the State object.

    Reads
    -----
    state[wf_db_name]: ndarray of shape (B, N), dtype=complex128
        Wavefunction coefficients in the diabatic basis.
    state[h_q_tot_name]: ndarray of shape (B, N, N), dtype=complex128
        Total quantum Hamiltonian.

    Writes
    ------
    state[quantum_energy_name]: ndarray of shape (B,) dtype=float64
        Quantum energy in each trajectory.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    wf_db = state[wf_db_name]
    h_q_tot = state[h_q_tot_name]
    quantum_energy = np.real(
        np.einsum("ti,tij,tj->t", np.conj(wf_db), h_q_tot, wf_db, optimize="greedy")
    )
    state[quantum_energy_name] = quantum_energy
    return state, parameters


def update_quantum_energy_act_surf(
    sim: Simulation,
    state: dict,
    parameters: dict,
    wf_db_name: str = "act_surf_wf",
    h_q_tot_name: str = "h_q_tot",
    quantum_energy_name: str = "quantum_energy",
    dm_adb_0_name: str = "dm_adb_0",
):
    """
    Updates the quantum energy using the active surface wavefunction.

    Accounts for both stochastic and deterministic FSSH modes.

    Optional Keyword Arguments
    --------------------------
    wf_db_name:
        Name of the wavefunction in the State object.
    h_q_tot_name:
        Name of the total Hamiltonian of the quantum subsystem in the State object.
        (``h_q + h_qc``)
    quantum_energy_name:
        Name under which to store the quantum energy in the State object.
    dm_adb_0_name:
        Name of the initial adiabatic density matrix in the State object.

    Constants and Settings
    ----------------------
    sim.algorithm.settings.fssh_deterministic: Bool
        Boolean indicating if the FSSH simulation is deterministic.

    Reads
    -----
    state[h_q_tot_name]: ndarray of shape (B, N, N), dtype=complex128
        Total quantum Hamiltonian.
    state[wf_db_name]: ndarray of shape (B, N), dtype=complex128
        Wavefunction coefficients in the diabatic basis.
    state[dm_adb_0_name]: ndarray of shape (B, N, N), dtype=complex128
        Initial density matrix in the adiabatic basis.

    Writes
    ------
    state[quantum_energy_name]: ndarray of shape (B,), dtype=float64
        Quantum energy in each trajectory.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    h_q_tot = state[h_q_tot_name]
    wf_db = state[wf_db_name]
    dm_adb_0 = state[dm_adb_0_name]
    if sim.algorithm.settings.fssh_deterministic:
        num_branches = sim.model.constants.num_quantum_states
        batch_size = sim.settings.batch_size // num_branches
        num_states = sim.model.constants.num_quantum_states
        wf_db = wf_db * np.sqrt(
            num_branches
            * np.einsum(
                "tbbb->tb",
                dm_adb_0.reshape((batch_size, num_branches, num_states, num_states)),
                optimize="greedy",
            ).flatten()[:, np.newaxis]
        )
        quantum_energy = np.real(
            np.einsum("ti,tij,tj->t", np.conj(wf_db), h_q_tot, wf_db, optimize="greedy")
        )
    else:
        quantum_energy = np.real(
            np.einsum("ti,tij,tj->t", np.conj(wf_db), h_q_tot, wf_db, optimize="greedy")
        )
    state[quantum_energy_name] = quantum_energy
    return state, parameters


def update_quantum_energy_dm(
    sim: Simulation,
    state: dict,
    parameters: dict,
    dm_db_name: str = "dm_db",
    h_q_tot_name: str = "h_q_tot",
    quantum_energy_name: str = "quantum_energy",
):
    """
    Updates the quantum energy w.r.t. the density matrix.

    Optional Keyword Arguments
    --------------------------
    dm_db_name:
        Name of the diabatic density matrix in the State object.
    h_q_tot_name:
        Name of the total Hamiltonian of the quantum subsystem in the State object.
        (``h_q + h_qc``)
    quantum_energy_name:
        Name under which to store the quantum energy in the State object.

    Reads
    -----
    state[dm_db_name]: ndarray of shape (B, N, N), dtype=complex128
        Density matrix elements in the diabatic basis.
    state[h_q_tot_name]: ndarray of shape (B, N, N), dtype=complex128
        Total quantum Hamiltonian.

    Writes
    ------
    state[quantum_energy_name]: ndarray of shape (B,) dtype=float64
        Quantum energy in each trajectory.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    state[quantum_energy_name] = np.real(
        np.einsum("tij,tji->t", state[dm_db_name], state[h_q_tot_name])
    )
    return state, parameters


def update_dm_db_fssh(
    sim: Simulation,
    state: dict,
    parameters: dict,
    wf_adb_name: str = "wf_adb",
    dm_adb_0_name: str = "dm_adb_0",
    act_surf_name: str = "act_surf",
    dm_db_name: str = "dm_db",
    dm_adb_name: str = "dm_adb",
    eigvecs_name: str = "eigvecs",
):
    """
    Updates the diabatic density matrix for FSSH.

    Accounts for both stochastic and deterministic FSSH modes.

    Optional Keyword Arguments
    --------------------------
    wf_adb_name:
        Name of the adiabatic wavefunction in the State object.
    dm_adb_0_name:
        Name of the initial adiabatic density matrix in the State object.
    act_surf_name:
        Name of the active surface wavefunction in the State object.
    dm_db_name:
        Name of the diabatic density matrix in the State object.
    dm_adb_name:
        Name of the adiabatic density matrix in the State object.
    eigvecs_name:
        Name of the eigenvectors in the State object.

    Constants and Settings
    ----------------------
    sim.algorithm.settings.fssh_deterministic: Bool
        Boolean indicating if the FSSH simulation is deterministic.

    Reads
    -----
    state[wf_adb_name]: ndarray of shape (B, N), dtype=complex128
        Wavefunction coefficients in the adiabatic basis.
    state[dm_adb_0_name]: ndarray of shape (B, N, N), dtype=complex128
        Initial density matrix in the adiabatic basis.
    state[act_surf_name]: ndarray of shape (B, N), dtype=complex128
        Active surface.
    state[eigvecs_name]: ndarray of shape (B, N, N), dtype=complex128
        Eigenvectors of the total quantum Hamiltonian.

    Writes
    ------
    state[dm_adb_name]: ndarray of shape (B, N, N), dtype=complex128
        Density matrix in the adiabatic basis.
    state[dm_db_name]: ndarray of shape (B, N, N), dtype=complex128
        Density matrix in the diabatic basis.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    wf_adb = state[wf_adb_name]
    dm_adb_0 = state[dm_adb_0_name]
    act_surf = state[act_surf_name]
    eigvecs = state[eigvecs_name]
    dm_adb = np.einsum(
        "ti,tj->tij",
        wf_adb,
        np.conj(wf_adb),
        optimize="greedy",
    )
    if sim.algorithm.settings.fssh_deterministic:
        num_branches = sim.model.constants.num_quantum_states
    else:
        num_branches = 1
    batch_size = sim.settings.batch_size // num_branches
    num_quantum_states = sim.model.constants.num_quantum_states
    for nt, _ in enumerate(dm_adb):
        np.einsum("jj->j", dm_adb[nt])[...] = act_surf[nt]
    if sim.algorithm.settings.fssh_deterministic:
        # This reweighting by num_branches simplifies the subsequent averaging.
        dm_adb = num_branches * (
            np.einsum(
                "tbbb->tb",
                dm_adb_0.reshape(
                    (batch_size, num_branches, num_quantum_states, num_quantum_states)
                ),
            ).flatten()[:, np.newaxis, np.newaxis]
            * dm_adb
        )
    dm_db = functions.transform_mat(dm_adb, eigvecs, adb_to_db=True)
    state[dm_adb_name] = dm_adb
    state[dm_db_name] = dm_db
    return state, parameters


def update_dm_db_cfssh(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    act_surf_ind_name: str = "act_surf_ind",
    act_surf_wf_name: str = "act_surf_wf",
    dm_adb_0_name: str = "dm_adb_0",
    phase_adb_name: str = "phase_adb",
    eigvecs_branch_pair_name: str = "eigvecs_branch_pair",
    physical_z_conj_matrix_name: str = "physical_z_conj_matrix",
    dm_db_name: str = "dm_db",
):
    """
    Updates the diabatic density matrix for C-FSSH.

    .. math::

        \\hat{\\rho} = \\sum_{\\alpha} \\rho_{0,\\alpha\\alpha}
            \\vert a_{\\alpha} \\rangle\\langle a_{\\alpha} \\vert
            + \\sum_{\\alpha < \\beta} \\left( \\rho_{0,\\alpha\\beta}
            \\delta_{\\alpha a_{\\alpha}} \\delta_{\\beta a_{\\beta}} F_{\\alpha\\beta}
            e^{-i(\\phi_{\\alpha} - \\phi_{\\beta})}
            \\vert \\alpha \\rangle\\langle \\beta \\vert + \\mathrm{H.c.} \\right)

    Here, :math:`\\rho_{0}` is the initial adiabatic density matrix, :math:`a_{\\alpha}`
    is the active surface of branch :math:`\\alpha`, and :math:`\\phi_{\\alpha}` is the
    accumulated phase of adiabatic state :math:`\\alpha` in branch :math:`\\alpha`. In
    the second term, the adiabatic states are those of the branch pair. The overlap of
    the classical wavepackets of the two branches is

    .. math::

        F_{\\alpha\\beta} = \\exp\\left( -\\frac{1}{2} \\sum_{\\xi}
            \\vert \\Delta p_{\\xi} \\Delta q_{\\xi} \\vert \\right),

    with :math:`\\Delta q_{\\xi}` and :math:`\\Delta p_{\\xi}` the differences of the
    physical positions and momenta. This is the parameter-free form of Bondarenko &
    Tempelaar, J. Chem. Phys. 2023, 158 (5), 054117,
    https://doi.org/10.1063/5.0135456. For a Model not defined in a physical basis, the
    components of these differences along each of the Model's classical coordinates are
    used. The overlap depends on the choice of classical coordinates: it changes if
    these are replaced by linear combinations of them.

    The term of a branch pair is stored with its first branch. All terms are multiplied
    by the number of branches, which simplifies the subsequent averaging.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of the classical coordinates in the State object.
    act_surf_ind_name:
        Name of the active surface index in the State object.
    act_surf_wf_name:
        Name of the active surface wavefunction in the State object.
    dm_adb_0_name:
        Name of the initial adiabatic density matrix in the State object.
    phase_adb_name:
        Name of the accumulated phases in the State object.
    eigvecs_branch_pair_name:
        Name of the eigenvectors of the branch pairs in the State object.
    physical_z_conj_matrix_name:
        Name of the physical z-conjugation matrix in the State object.
    dm_db_name:
        Name of the diabatic density matrix in the State object.

    Constants and Settings
    ----------------------
    sim.model.constants.num_quantum_states: int
        Number of quantum states.

    Reads
    -----
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinates.
    state[act_surf_ind_name]: ndarray of shape (B,), dtype=int
        Active surface index in each branch.
    state[act_surf_wf_name]: ndarray of shape (B, N), dtype=complex128
        Wavefunction of the active surface in each branch.
    state[dm_adb_0_name]: ndarray of shape (B, N, N), dtype=complex128
        Initial density matrix in the adiabatic basis.
    state[phase_adb_name]: ndarray of shape (B, N), dtype=float64
        Accumulated phase of each adiabatic state.
    state[eigvecs_branch_pair_name]: ndarray of shape (P, N, N), dtype=complex128
        Eigenvectors of the total quantum Hamiltonian of each branch pair.
    state[physical_z_conj_matrix_name]: ndarray of shape (C, C), dtype=complex128
        Physical z-conjugation matrix.

    Writes
    ------
    state[dm_db_name]: ndarray of shape (B, N, N), dtype=complex128
        Density matrix in the diabatic basis.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    * N = sim.model.constants.num_quantum_states
    * P = (B // N) * N * (N - 1) // 2, the number of branch pairs in the batch
    * The batch is ordered by trajectory, with the N branches of each trajectory
      consecutive and in the order of their initial active surface.
    * Branch pairs are ordered as in ``np.triu_indices(N, 1)``.
    * The gauge of the branch-pair eigenvectors must be continued from the initial
      eigenvectors, which define the phases of the initial density matrix.
    """
    num_states = sim.model.constants.num_quantum_states
    num_branches = num_states
    batch_size = sim.settings.batch_size
    num_trajs = batch_size // num_branches
    act_surf_ind = state[act_surf_ind_name].reshape((num_trajs, num_branches))
    act_surf_wf = state[act_surf_wf_name]
    # The initial density matrix is the same for all branches of a trajectory.
    dm_adb_0 = state[dm_adb_0_name][::num_branches]
    physical_z_conj_matrix = state[physical_z_conj_matrix_name]
    # Calculate the populations.
    branch_weights = np.real(np.einsum("tbb->tb", dm_adb_0)).flatten()
    dm_db = np.einsum(
        "t,ti,tj->tij",
        branch_weights,
        act_surf_wf,
        np.conj(act_surf_wf),
        optimize="greedy",
    ).reshape((num_trajs, num_branches, num_states, num_states))
    # Calculate the overlap of the classical wavepackets of each branch pair.
    branch_ind_1, branch_ind_2 = np.triu_indices(num_branches, 1)
    z = state[z_name].reshape((num_trajs, num_branches, -1))
    z_diff = z[:, branch_ind_1] - z[:, branch_ind_2]
    z_diff_physical_position = functions.calc_z_physical_position_component(
        z_diff, physical_z_conj_matrix
    )
    z_diff_physical_momentum = functions.calc_z_physical_momentum_component(
        z_diff, physical_z_conj_matrix
    )
    # The product of the physical position and momentum differences is twice the product
    # of the magnitudes of the corresponding components of z, which cancels the
    # prefactor of 1/2.
    wavepacket_overlap = np.exp(
        -np.sum(
            np.abs(z_diff_physical_position) * np.abs(z_diff_physical_momentum), axis=-1
        )
    )
    # Calculate the coherences.
    on_init_surf_bool = act_surf_ind == np.arange(num_branches)
    phase_adb_branch = np.einsum(
        "tbb->tb",
        state[phase_adb_name].reshape((num_trajs, num_branches, num_states)),
    )
    coherence = (
        dm_adb_0[:, branch_ind_1, branch_ind_2]
        * (on_init_surf_bool[:, branch_ind_1] & on_init_surf_bool[:, branch_ind_2])
        * wavepacket_overlap
        * np.exp(
            -1j
            * (phase_adb_branch[:, branch_ind_1] - phase_adb_branch[:, branch_ind_2])
        )
    )
    num_branch_pairs = len(branch_ind_1)
    eigvecs_branch_pair = state[eigvecs_branch_pair_name].reshape(
        (num_trajs, num_branch_pairs, num_states, num_states)
    )
    # Branch indices repeat across pairs, so accumulate pair by pair.
    for branch_pair_ind in range(num_branch_pairs):
        dm_db_branch_pair = np.einsum(
            "t,ti,tj->tij",
            coherence[:, branch_pair_ind],
            eigvecs_branch_pair[:, branch_pair_ind, :, branch_ind_1[branch_pair_ind]],
            np.conj(
                eigvecs_branch_pair[
                    :, branch_pair_ind, :, branch_ind_2[branch_pair_ind]
                ]
            ),
            optimize="greedy",
        )
        dm_db[:, branch_ind_1[branch_pair_ind]] += dm_db_branch_pair + np.conj(
            np.swapaxes(dm_db_branch_pair, -1, -2)
        )
    # This reweighting by the number of branches simplifies the subsequent averaging.
    state[dm_db_name] = num_branches * dm_db.reshape(
        (batch_size, num_states, num_states)
    )
    return state, parameters


def update_adb_connection(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    adb_connection_name: str = "adb_connection",
    classical_force_name: str = "classical_force",
    quantum_classical_force_name: str = "quantum_classical_force",
    derivative_coupling_dzc_name: str = "derivative_coupling_dzc",
    wf_overlaps_name: str = "aip_wf_overlaps",
    update_derivative_coupling: bool = False,
    gauge_signs_adb_name: str = "gauge_signs_adb",
):
    """
    Updates the adiabatic connection matrix.


    This matrix describes the coupling between different adiabatic states.

    .. math::

        A = U^{\\dagger}\\partial_{t}U = B - B^{\\dagger}

    where

    .. math::

        B = \\dot{z}^{*}\\cdot U^{\\dagger}\\partial_{z^{*}} U

    and :math:`U` is a matrix of adiabatic states (column vectors).

    If ``use_wf_overlaps_for_adb_connection`` is True and wavefunction overlaps are
    present, the adiabatic connection follows from the overlaps by finite difference.
    Otherwise it follows from the derivative coupling tensor, which is calculated if
    absent or if ``update_derivative_coupling`` is True. A newly calculated derivative
    coupling tensor is brought into the tracked gauge (see
    ``update_wf_overlaps_gauge``). Wavefunction overlaps must already be in the tracked
    gauge.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of classical coordinates in the State object.
    adb_connection_name:
        Name under which to store the adiabatic connection in the State object.
    classical_force_name:
        Name of the classical force in the State object.
    quantum_classical_force_name:
        Name of the quantum-classical force in the State object.
    derivative_coupling_dzc_name:
        Name of the derivative coupling tensor in the State object.
    wf_overlaps_name:
        Name of the wavefunction overlaps in the State object.
    update_derivative_coupling:
        If True, recalculates the derivative coupling tensor when the adiabatic
        connection follows from it.
    gauge_signs_adb_name:
        Name of the adiabatic gauge signs in the State object.

    Constants and Settings
    ----------------------
    sim.settings.dt_update: float
        Update time step.
    sim.model.constants.num_quantum_states: int
        Number of quantum states N.
    sim.algorithm.settings.use_wf_overlaps_for_adb_connection: bool, default: False
        If True, uses a finite difference formula to construct the adiabatic connection
        from wavefunction overlaps. If False, uses the derivative coupling tensor.

    Ingredients
    -----------
    derivative_coupling_dzc:
        Derivative coupling tensor, through ``update_derivative_coupling_dzc``.

    Reads
    -----
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinates.
    state[classical_force_name]: ndarray of shape (B, C), dtype=complex128
        Classical force.
    state[quantum_classical_force_name]: ndarray of shape (B, C), dtype=complex128
        Quantum-classical force.
    state[derivative_coupling_dzc_name]: ndarray of shape (B, C, N, N), dtype=complex128 (optional)
        Derivative coupling tensor.
    state[wf_overlaps_name]: ndarray of shape (B, M, M), dtype=float64 (optional)
        Wavefunction overlaps in the tracked gauge, of which the first N states are
        used.
    state[gauge_signs_adb_name]: ndarray of shape (B, M), dtype=float64 (optional)
        Adiabatic gauge signs, applied to a newly calculated derivative coupling tensor.

    Writes
    ------
    state[adb_connection_name]: ndarray of shape (B, N, N), dtype=complex128
        Adiabatic connection.
    state[derivative_coupling_dzc_name]: ndarray of shape (B, C, N, N), dtype=complex128
        Derivative coupling tensor in the tracked gauge, if newly calculated.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    * C = sim.model.constants.num_classical_coordinates
    * M >= N is the number of states in the wavefunction overlaps.
    """

    use_wf_overlaps = sim.algorithm.settings.get(
        "use_wf_overlaps_for_adb_connection", False
    )

    if wf_overlaps_name in state.keys() and use_wf_overlaps:
        num_quantum_states = sim.model.constants.num_quantum_states
        A = state[wf_overlaps_name][:, :num_quantum_states, :num_quantum_states]
        state[adb_connection_name] = (1 / (2 * sim.settings.dt_update)) * (
            A - np.transpose(A, axes=(0, 2, 1))
        )
    else:
        dz_dt = -1j * (
            state[classical_force_name] + state[quantum_classical_force_name]
        )
        need_derivative_coupling = True
        if derivative_coupling_dzc_name in state:
            derivative_coupling_dzc = state[derivative_coupling_dzc_name]
            need_derivative_coupling = False
        if update_derivative_coupling or need_derivative_coupling:
            state, parameters = update_derivative_coupling_dzc(
                sim,
                state,
                parameters,
                z_name=z_name,
                derivative_coupling_dzc_name=derivative_coupling_dzc_name,
            )
            state, parameters = update_derivative_coupling_dzc_gauge(
                sim,
                state,
                parameters,
                derivative_coupling_dzc_name=derivative_coupling_dzc_name,
                gauge_signs_adb_name=gauge_signs_adb_name,
            )
            derivative_coupling_dzc = state[derivative_coupling_dzc_name]
        B = np.sum(
            np.conj(dz_dt)[:, :, np.newaxis, np.newaxis] * derivative_coupling_dzc,
            axis=1,
        )
        state[adb_connection_name] = B - np.conj(B).transpose((0, 2, 1))
    return state, parameters


def update_wf_adb_rk4(
    sim: Simulation,
    state: dict,
    parameters: dict,
    wf_adb_name: str = "wf_adb",
    h_q_tot_name: str = "h_q_tot",
    adb_connection_name: str = "adb_connection",
):
    """
    Updates the adiabatic wavefunction using the 4th-order Runge-Kutta method.

    Optional Keyword Arguments
    --------------------------
    wf_adb_name:
        Name of the diabatic wavefunction in the State object.
    h_q_tot_name:
        Name of the quantum Hamiltonian in the State object.
    adb_connection_name:
        Name of the adiabatic connection in the State object.

    Reads
    -----
    state[wf_adb_name]: ndarray of shape (B, N), dtype=complex128
        Wavefunction coefficients in the adiabatic basis.
    state[h_q_tot_name]: ndarray of shape (B, N, N), dtype=complex128
        Total quantum Hamiltonian in the adiabatic basis.
    state[adb_connection_name]: ndarray of shape (B, N, N), dtype=complex128
        Adiabatic connection matrix.

    Writes
    ------
    state[wf_adb_name]: ndarray of shape (B, N), dtype=complex128
        Updated wavefunction coefficients in the adiabatic basis.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    dt_update = sim.settings.dt_update
    wf_adb = state[wf_adb_name]
    h_q_tot = state[h_q_tot_name]
    adb_connection = state[adb_connection_name]
    # Include the adiabatic connection in the Hamiltonian.
    h_q_tot_adb = h_q_tot - 1j * adb_connection
    k1 = -1j * functions.batch_matvec(h_q_tot_adb, wf_adb)
    k2 = -1j * functions.batch_matvec(h_q_tot_adb, (wf_adb + 0.5 * dt_update * k1))
    k3 = -1j * functions.batch_matvec(h_q_tot_adb, (wf_adb + 0.5 * dt_update * k2))
    k4 = -1j * functions.batch_matvec(h_q_tot_adb, (wf_adb + dt_update * k3))
    wf_adb += dt_update * 0.16666666666666666 * k1
    wf_adb += dt_update * 0.3333333333333333 * k2
    wf_adb += dt_update * 0.3333333333333333 * k3
    wf_adb += dt_update * 0.16666666666666666 * k4
    return state, parameters


def update_wf_adb_hop_prob(
    sim: Simulation,
    state: dict,
    parameters: dict,
    h_q_tot_name: str = "h_q_tot",
    adb_connection_name: str = "adb_connection",
    h_q_tot_previous_name: str = "h_q_tot_previous",
    adb_connection_previous_name: str = "adb_connection_previous",
    wf_adb_name: str = "wf_adb",
    update_hopping_probabilities: bool = False,
    hop_prob_name: str = "hop_prob",
):
    """
    Updates the adiabatic wavefunction by diagonalizing the Hamiltonian.

    Optionally integrates the hopping probability over the time interval.

    Hopping probability formula is taken from:

    Hammes‐Schiffer, S.; Tully, J. C. Proton Transfer in Solution: Molecular Dynamics with Quantum Transitions. J. Chem. Phys. 1994, 101 (6), 4657–4667. https://doi.org/10.1063/1.467455.

    .. math::

        g_{a \\to \\beta} = ( \\int_{t}^{t+\\Delta} b_{\\beta a}(t') dt' ) / (c^{*}_{a}(t)c_{a}(t))

    .. math::

        b_{\\beta a}(t) = -2\\Re(c_{\\beta}^{*}(t)c_{a}(t) A_{\\beta a}(t))

    .. math::

        A_{\\beta a}(t) = \\dot{q}(t) \\cdot d_{\\beta a}(t)

    Note that this is consistent with Eq. 19-21 for real and complex :math:`d_{\beta a}`.

    Eq. 30 (following) is equivalent to the above expression for :math:`b_{\beta a}` when :math:`d_{\beta a}` is real-valued:

    .. math::

        b_{\\beta a}(t) = -2\\Re(c_{\\beta}(t)c_{a}^{*}(t) A_{\\beta a}(t))

    Optional Keyword Arguments
    --------------------------
    h_q_tot_name:
        Name of the quantum Hamiltonian in the State object.
    adb_connection_name:
        Name of the adiabatic connection in the State object.
    h_q_tot_previous_name:
        Name of the quantum Hamiltonian from the previous time step in the State object.
    adb_connection_previous_name:
        Name of the adiabatic connection from the previous time step in the State object.
    wf_adb_name:
        Name of the adiabatic wavefunction in the State object.
    update_hopping_probabilities:
        Boolean indicating if to update the hopping probabilities.
    hop_prob_name:
        Name of the hopping probabilities in the State object.

    Constants and Settings
    ----------------------
    sim.algorithm.settings.update_wf_adb_eig_num_substeps: int, default: 1
        Number of substeps to use when updating the adiabatic wavefunction.

    Reads
    -----
    state[wf_adb_name]: ndarray of shape (B, N), dtype=complex128
        Wavefunction coefficients in the adiabatic basis.
    state[h_q_tot_name]: ndarray of shape (B, N, N), dtype=complex128
        Total quantum Hamiltonian in the adiabatic basis.
    state[adb_connection_name]: ndarray of shape (B, N, N), dtype=complex128
        Adiabatic connection matrix.
    state[h_q_tot_previous_name]: ndarray of shape (B, N, N), dtype=complex128
        Total quantum Hamiltonian in the adiabatic basis at the previous timestep.
    state[adb_connection_previous_name]: ndarray of shape (B, N, N), dtype=complex128
        Adiabatic connection matrix at the previous timestep.

    Writes
    ------
    state[wf_adb_name]: ndarray of shape (B, N), dtype=complex128
        Wavefunction coefficients in the adiabatic basis.
    state[hop_prob_name]: ndarray of shape (B, N), dtype=float64
        Hopping probabilities.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    num_substeps = sim.algorithm.settings.get("update_wf_adb_eig_num_substeps", 1)
    wf_adb = state[wf_adb_name]
    h_q_tot = state[h_q_tot_name]
    adb_connection = state[adb_connection_name]
    h_q_tot_previous = state[h_q_tot_previous_name]
    adb_connection_previous = state[adb_connection_previous_name]
    dt_update = sim.settings.dt_update
    num_branches = 1
    num_trajs = sim.settings.batch_size // num_branches
    if update_hopping_probabilities:
        hop_prob_numerator = np.zeros(
            (sim.settings.batch_size, sim.model.constants.num_quantum_states)
        )
        act_surf_ind = state["act_surf_ind"]
        if sim.algorithm.settings.fssh_deterministic:
            num_branches = sim.model.constants.num_quantum_states

        num_trajs = sim.settings.batch_size // num_branches
        act_surf_population = (
            np.abs(
                wf_adb[np.arange(num_trajs * num_branches), act_surf_ind][:, np.newaxis]
            )
            ** 2
        )
    num_quantum_states = sim.model.constants.num_quantum_states
    for substep_ind in range(num_substeps):
        h_q_tot_interp = (substep_ind / num_substeps) * (
            h_q_tot - h_q_tot_previous
        ) + h_q_tot_previous
        adb_connection_interp = (substep_ind / num_substeps) * (
            adb_connection - adb_connection_previous
        ) + adb_connection_previous
        h_q_tot_adb_interp = h_q_tot_interp - 1j * adb_connection_interp
        eigvals, eigvecs = np.linalg.eigh(h_q_tot_adb_interp)
        if update_hopping_probabilities:
            hop_prob_numerator += -2 * np.real(
                np.conj(wf_adb)
                * wf_adb[np.arange(num_trajs * num_branches), act_surf_ind][
                    :, np.newaxis
                ]
                * adb_connection_interp[
                    np.arange(num_trajs * num_branches, dtype=int), :, act_surf_ind
                ].reshape((num_trajs * num_branches, num_quantum_states))
                * dt_update
                / num_substeps
            )
        wf_adb = np.einsum(
            "tia,ta,tja,tj->ti",
            eigvecs,
            np.exp(-1j * eigvals * dt_update / num_substeps),
            np.conj(eigvecs),
            wf_adb,
            optimize="greedy",
        )
    if update_hopping_probabilities:
        state[hop_prob_name] = hop_prob_numerator / act_surf_population
    state[wf_adb_name] = wf_adb
    return state, parameters


def update_q_velocity_verlet(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    classical_force_name: str = "classical_force",
    quantum_classical_force_name: str = "quantum_classical_force",
):
    """
    Updates the position component of the classical coordinates using velocity Verlet.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of classical coordinates in the State object.
    classical_force_name:
        Name of the classical force in the State object.
    quantum_classical_force_name:
        Name of the quantum-classical force in the State object.

    Reads
    -----
    state[z_name] : ndarray of shape (B, C), dtype=complex128
        Updated classical coordinates.
    state[classical_force_name]: ndarray of shape (B, C), dtype=complex128
        Force arising from the classical Hamiltonian.
    state[quantum_classical_force_name]: ndarray of shape (B, C), dtype=complex128
        Force arising from the quantum-classical Hamiltonian.

    Writes
    ------
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Updated complex-valued classical coordinates.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    """
    dt_update = sim.settings.dt_update
    z = state[z_name]
    classical_force = state[classical_force_name]
    quantum_classical_force = state[quantum_classical_force_name]
    m = sim.model.constants.classical_coordinate_mass
    h = sim.model.constants.classical_coordinate_weight
    q = functions.z_to_q(z, m[np.newaxis], h[np.newaxis])
    p = functions.z_to_p(z, m[np.newaxis], h[np.newaxis])
    f = classical_force + quantum_classical_force
    f_dq, f_dp = functions.dzdzc_to_dqdp(None, f, m[np.newaxis], h[np.newaxis])
    q_dt = q + f_dp * dt_update - 0.5 * (f_dq / m[np.newaxis]) * dt_update**2
    z_dt = functions.qp_to_z(q_dt, p, m[np.newaxis], h[np.newaxis])
    state[z_name] = z_dt
    return state, parameters


def update_p_velocity_verlet(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    classical_force_name: str = "classical_force",
    classical_force_previous_name: str = "classical_force_previous",
    quantum_classical_force_name: str = "quantum_classical_force",
    quantum_classical_force_previous_name: str = "quantum_classical_force_previous",
):
    """
    Updates the momentum component of the classical coordinates using velocity Verlet.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of classical coordinates in the State object.
    classical_force_name:
        Name of the classical force in the State object.
    quantum_classical_force_name:
        Name of the quantum-classical force in the State object.
    quantum_classical_force_previous_name:
        Name of the quantum-classical force from the previous time step in the State object.

    Reads
    -----
    state[z_name] : ndarray of shape (B, C), dtype=complex128
        Updated classical coordinates.
    state[classical_force_name]: ndarray of shape (B, C), dtype=complex128
        Force arising from the classical Hamiltonian.
    state[classical_force_previous_name]: ndarray of shape (B, C), dtype=complex128
        Force arising from the classical Hamiltonian at the previous timestep.
    state[quantum_classical_force_name]: ndarray of shape (B, C), dtype=complex128
        Force arising from the quantum-classical Hamiltonian.
    state[quantum_classical_force_previous_name]: ndarray of shape (B, C), dtype=complex128
        Force arising from the quantum-classical Hamiltonian at the previous timestep.

    Writes
    ------
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Updated complex-valued classical coordinates.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    """
    dt_update = sim.settings.dt_update
    z = state[z_name]
    classical_force = state[classical_force_name]
    classical_force_previous = state[classical_force_previous_name]
    quantum_classical_force = state[quantum_classical_force_name]
    quantum_classical_force_previous = state[quantum_classical_force_previous_name]
    m = sim.model.constants.classical_coordinate_mass
    h = sim.model.constants.classical_coordinate_weight
    p = functions.z_to_p(z, m[np.newaxis], h[np.newaxis])

    f_previous = classical_force_previous + quantum_classical_force_previous
    f_dq_previous, _ = functions.dzdzc_to_dqdp(
        None, f_previous, m[np.newaxis], h[np.newaxis]
    )
    f = classical_force + quantum_classical_force
    f_dq, _ = functions.dzdzc_to_dqdp(None, f, m[np.newaxis], h[np.newaxis])
    p_dt = p - 0.5 * (f_dq + f_dq_previous) * dt_update
    q_dt = functions.z_to_q(z, m[np.newaxis], h[np.newaxis])
    z_dt = functions.qp_to_z(q_dt, p_dt, m[np.newaxis], h[np.newaxis])
    state[z_name] = z_dt
    return state, parameters


def update_derivative_coupling_dzc_gauge(
    sim: Simulation,
    state: dict,
    parameters: dict,
    derivative_coupling_dzc_name: str = "derivative_coupling_dzc",
    gauge_signs_adb_name: str = "gauge_signs_adb",
):
    """
    Updates the gauge of the derivative coupling tensor using the adiabatic gauge signs.

    The derivative coupling tensor must come from the same electronic-structure
    calculation as the most recent wavefunction overlaps, so that the adiabatic gauge
    signs determined by ``update_wf_overlaps_gauge`` bring it into the tracked gauge.
    Call this Task once for each newly calculated derivative coupling tensor; a second
    call reverses the first.

    Optional Keyword Arguments
    --------------------------
    derivative_coupling_dzc_name:
        Name of the derivative coupling tensor in the State object.
    gauge_signs_adb_name:
        Name of the adiabatic gauge signs in the State object.

    Constants and Settings
    ----------------------
    sim.model.constants.num_quantum_states: int
        Number of quantum states N.

    Reads
    -----
    state[gauge_signs_adb_name]: ndarray of shape (B, M), dtype=float64 (optional)
        Signs that bring the current adiabatic states into the tracked gauge.
    state[derivative_coupling_dzc_name]: ndarray of shape (B, C, N, N), dtype=complex128
        Derivative coupling tensor.

    Writes
    ------
    state[derivative_coupling_dzc_name]: ndarray of shape (B, C, N, N), dtype=complex128
        Derivative coupling tensor in the tracked gauge.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    * C = sim.model.constants.num_classical_coordinates
    * M >= N is the number of states in the wavefunction overlaps.
    * Without gauge signs, i.e. before the first wavefunction overlaps, the derivative
      coupling tensor is left unchanged.
    """
    if gauge_signs_adb_name in state.keys():
        num_quantum_states = sim.model.constants.num_quantum_states
        signs = state[gauge_signs_adb_name][:, :num_quantum_states]
        state[derivative_coupling_dzc_name] = np.einsum(
            "ti,tcij,tj->tcij",
            signs,
            state[derivative_coupling_dzc_name],
            signs,
            optimize="greedy",
        )
    return state, parameters


def update_wf_overlaps_gauge(
    sim: Simulation,
    state: dict,
    parameters: dict,
    wf_overlaps_name: str = "aip_wf_overlaps",
    gauge_signs_adb_name: str = "gauge_signs_adb",
):
    """
    Updates the gauge of the wavefunction overlaps and the adiabatic gauge signs.

    Electronic-structure codes return adiabatic states with arbitrary signs at each
    geometry. The tracked gauge is the sign convention of the adiabatic states carried
    over from one update time step to the next: the sign of each adiabatic state is
    chosen such that its overlap with itself at the previous update time step is
    positive. The adiabatic gauge signs hold these signs relative to the output of the
    electronic-structure code. The overlaps
    :math:`S_{\\alpha\\beta} = \\langle \\alpha(t - \\Delta t) | \\beta(t) \\rangle`
    are brought into the tracked gauge: the rows are multiplied by the gauge signs of
    the previous adiabatic states, and the columns by the gauge signs of the current
    adiabatic states, chosen such that the diagonal becomes positive.

    Call this Task once for each newly calculated overlap matrix; a second call would
    carry the gauge signs over twice.

    Optional Keyword Arguments
    --------------------------
    wf_overlaps_name:
        Name of the wavefunction overlaps in the State object.
    gauge_signs_adb_name:
        Name of the adiabatic gauge signs in the State object.

    Reads
    -----
    state[wf_overlaps_name]: ndarray of shape (B, M, M), dtype=float64
        Wavefunction overlaps between the previous and current adiabatic states.
    state[gauge_signs_adb_name]: ndarray of shape (B, M), dtype=float64 (optional)
        Gauge signs of the previous adiabatic states. All signs are positive if absent.

    Writes
    ------
    state[wf_overlaps_name]: ndarray of shape (B, M, M), dtype=float64
        Wavefunction overlaps in the tracked gauge.
    state[gauge_signs_adb_name]: ndarray of shape (B, M), dtype=float64
        Gauge signs of the current adiabatic states.

    Notes
    -----
    * B = sim.settings.batch_size
    * M >= sim.model.constants.num_quantum_states is the number of states in the
      wavefunction overlaps.
    * Assumes real-valued wavefunction overlaps; the gauge freedom of each adiabatic
      state is then a sign.
    """
    if wf_overlaps_name in state.keys():
        wf_overlaps = state[wf_overlaps_name]
        signs_previous = state.get(
            gauge_signs_adb_name, np.ones(np.shape(wf_overlaps)[:2])
        )
        wf_overlaps = signs_previous[:, :, np.newaxis] * wf_overlaps
        signs = np.where(np.real(np.einsum("tii->ti", wf_overlaps)) < 0, -1.0, 1.0)
        state[wf_overlaps_name] = wf_overlaps * signs[:, np.newaxis, :]
        state[gauge_signs_adb_name] = signs
    return state, parameters


def update_ab_initio_property(
    sim: Simulation,
    state: dict,
    parameters: dict,
    ab_initio_property_name: str = "ab_initio_property",
    property_dict: dict = {
        "energy": {"z": "z", "excited_amplitudes": True},
        "gradient": {"z": "z", "state_inds_gradient": None},
        "derivative_coupling": {"z": "z", "state_inds_derivative_coupling": None},
        "wf_overlaps": {"z": "z", "z_previous": "z_previous"},
    },
):
    """
    Calculates *ab initio* properties using the *ab initio* property calculator Ingredient.

    Stores the properties as a list of dictionaries in the Parameters object, a dictionary
    in the State object containing vectorized properties, and as new variables in the State object
    with the same name in property_dict appended with ``aip_`` where ``aip`` stands for *ab initio* property.

    Optional Keyword Arguments
    --------------------------
    ab_initio_property_name:
        The name under which to store the *ab initio* properties in the State and Parameters objects.
    property_dict:
        A dictionary of properties and associated argument dictionaries, i.e. {property_name:{arg1:arg1_name,...}}.
        The argument dictionaries contain names of objects in the State object, Booleans, or None.

    Ingredients
    -----------
    ab_initio_property_calculator:
        *Ab initio* property calculator.

    Reads
    -----

    Writes
    ------
    parameters[ab_initio_property_name]: List
        A List of dictionaries containing the *ab initio* properties calculated for each
        trajectory.
    state[ab_initio_property_name]: Dict
        A dictionary containing the calculated *ab initio* properties restructured into a
        ndarray where the first index corresponds to the trajectory index.
    state["aip_" + property]: ndarray of shape (B, shape(property)), dtype=type(property)
        A new variable in the State object giving the result of the calculation of property.

    Notes
    -----
    * B = sim.settings.batch_size
    """
    parameters[ab_initio_property_name] = np.array(
        [{} for _ in range(sim.settings.batch_size)]
    )
    state[ab_initio_property_name] = {}

    ab_initio_property_calculator, has_ab_intio_property_calculator = sim.model.get(
        "ab_initio_property_calculator"
    )
    if has_ab_intio_property_calculator:
        new_property_dict = copy.deepcopy(property_dict)
        for property_key in new_property_dict.keys():
            args_dict = new_property_dict[property_key]
            for args_key in args_dict.keys():
                if args_dict[args_key] is None:
                    args_dict[args_key] = None
                elif type(args_dict[args_key]) is bool:
                    args_dict[args_key] = args_dict[args_key]
                else:
                    args_dict[args_key] = state[args_dict[args_key]]
            new_property_dict[property_key] = args_dict
        new_ab_initio_property = ab_initio_property_calculator(
            sim.model,
            parameters,
            batch_size=sim.settings.batch_size,
            property_dict=new_property_dict,
        )
        parameters[ab_initio_property_name] = new_ab_initio_property
        new_results_dict = {}
        ab_initio_property = parameters[ab_initio_property_name]
        for key in ab_initio_property[0].keys():
            new_results_dict[key] = np.array(
                [ab_initio_property[n][key] for n in range(len(ab_initio_property))]
            )
        state[ab_initio_property_name] = new_results_dict
        for key in new_results_dict.keys():
            state["aip_" + key] = new_results_dict[key]

    return state, parameters


def update_z_wf_db_sub_step_msmash(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    wf_db_name: str = "wf_db",
    eigvals_name: str = "eigvals",
    eigvecs_name: str = "eigvecs",
    quantum_classical_force_name: str = "quantum_classical_force",
    act_surf_ind_name: str = "act_surf_ind",
    dt_sub_step_name: str = "dt_sub_step",
):
    """
    Updates the classical coordinates and the diabatic wavefunction over sub-steps.

    Each trajectory is advanced by its own sub-step of the update time step, for the hop
    loop of MSMASH. The classical coordinates are integrated by RK4 on the active
    surface, with the force re-evaluated at each stage, and the diabatic wavefunction is
    advanced by the exact propagator in the adiabatic basis at the start of the
    sub-step. The eigenvalues, the eigenvectors (gauge-fixed against those at the start)
    and the quantum–classical force on the active surface are then recomputed at the new
    classical coordinates.

    This Task repeats the RK4 arithmetic of ``update_z_rk4_k123`` and
    ``update_z_rk4_k4``, because those advance all trajectories by the update time step,
    whereas locating the crossing times needs a different sub-step for each trajectory.
    It is executed on the sub-batch of crossing trajectories through
    ``Simulation.execute_task_sub_batch``.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of the classical coordinates in the State object.
    wf_db_name:
        Name of the diabatic wavefunction in the State object.
    eigvals_name:
        Name of the eigenvalues in the State object.
    eigvecs_name:
        Name of the eigenvectors in the State object.
    quantum_classical_force_name:
        Name of the quantum–classical force on the active surface in the State object.
    act_surf_ind_name:
        Name of the active-surface index in the State object.
    dt_sub_step_name:
        Name of the length of the sub-step of each trajectory in the State object.

    Constants and Settings
    ----------------------
    sim.algorithm.settings.gauge_fixing: str, default: None
        Eigenvector gauge-fixing mode; without it, the eigenvectors are not gauge-fixed.
    sim.algorithm.settings.use_gauge_field_force: Bool, default: False
        Whether ``update_quantum_classical_force`` adds the gauge-field term.

    Ingredients
    -----------
    h_q: required
        Quantum Hamiltonian, via ``update_h_q_tot``.
    h_qc: required
        Quantum–classical interaction Hamiltonian, via ``update_h_q_tot``.
    dh_c_dzc: optional, default: finite-difference estimate
        Gradient of the classical Hamiltonian, for the classical force.
    dh_qc_dzc: optional, default: finite-difference estimate
        Gradient of the quantum–classical interaction Hamiltonian, for the
        quantum–classical force.
    gauge_field_force: optional, used only when use_gauge_field_force is True
        Gauge-field contribution to the quantum–classical force, via
        ``update_quantum_classical_force``.

    Reads
    -----
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Classical coordinates at the start of the sub-step.
    state[wf_db_name]: ndarray of shape (B, N), dtype=complex128
        Diabatic wavefunction at the start of the sub-step.
    state[eigvals_name]: ndarray of shape (B, N), dtype=float64
        Eigenvalues at the start of the sub-step.
    state[eigvecs_name]: ndarray of shape (B, N, N), dtype=complex128
        Eigenvectors at the start of the sub-step.
    state[quantum_classical_force_name]: ndarray of shape (B, C), dtype=complex128
        Quantum–classical force on the active surface at the start of the sub-step.
    state[act_surf_ind_name]: ndarray of shape (B,), dtype=int
        Active-surface index, fixed during the sub-step.
    state[dt_sub_step_name]: ndarray of shape (B,), dtype=float64
        Length of the sub-step of each trajectory.

    Writes
    ------
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Classical coordinates at the end of the sub-step.
    state[wf_db_name]: ndarray of shape (B, N), dtype=complex128
        Diabatic wavefunction at the end of the sub-step.
    state[eigvals_name]: ndarray of shape (B, N), dtype=float64
        Eigenvalues at the end of the sub-step.
    state[eigvecs_name]: ndarray of shape (B, N, N), dtype=complex128
        Eigenvectors at the end of the sub-step.
    state[quantum_classical_force_name]: ndarray of shape (B, C), dtype=complex128
        Quantum–classical force on the active surface at the end of the sub-step.

    Notes
    -----
    * B = sim.settings.batch_size, the number of trajectories in the sub-batch
    * C = sim.model.constants.num_classical_coordinates
    * N = sim.model.constants.num_quantum_states
    """
    z = state[z_name]
    eigvecs = state[eigvecs_name]
    act_surf_ind = state[act_surf_ind_name]
    dt_sub_step = state[dt_sub_step_name]
    dt_sub_step_col = dt_sub_step[:, None]

    def calc_classical_force(z_eval):
        force_state, _ = update_classical_force(sim, {"z": z_eval}, parameters)
        return force_state["classical_force"]

    def calc_quantum_classical_force(z_eval, eigvecs_eval):
        force_state = {
            "z": z_eval,
            "eigvecs": eigvecs_eval,
            "act_surf_ind": act_surf_ind,
        }
        force_state, _ = update_act_surf_wf(sim, force_state, parameters)
        force_state, _ = partial(
            update_quantum_classical_force, wf_db_name="act_surf_wf"
        )(sim, force_state, parameters)
        return force_state["quantum_classical_force"]

    def calc_total_force(z_eval):
        return calc_classical_force(z_eval) + calc_quantum_classical_force(
            z_eval, eigvecs
        )

    k1 = -1j * (calc_classical_force(z) + state[quantum_classical_force_name])
    k2 = -1j * calc_total_force(z + k1 * dt_sub_step_col / 2.0)
    k3 = -1j * calc_total_force(z + k2 * dt_sub_step_col / 2.0)
    k4 = -1j * calc_total_force(z + k3 * dt_sub_step_col)
    z_new = z + (dt_sub_step_col / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    # Exact propagator over the sub-step in the adiabatic basis at its start.
    wf_db_new = functions.propagate_wf_db_adb(
        state[wf_db_name], state[eigvals_name], eigvecs, dt_sub_step
    )
    # Recompute the adiabatic quantities at the new classical coordinates.
    diagonalization_state, _ = update_h_q_tot(sim, {"z": z_new}, parameters)
    diagonalization_state, _ = partial(
        diagonalize_matrix,
        matrix_name="h_q_tot",
        eigvals_name="eigvals",
        eigvecs_name="eigvecs",
    )(sim, diagonalization_state, parameters)
    eigvals_new = diagonalization_state["eigvals"]
    eigvecs_new = diagonalization_state["eigvecs"]
    gauge_fixing = sim.algorithm.settings.get("gauge_fixing", None)
    if gauge_fixing is not None:
        gauge_state = {
            "z": z_new,
            "eigvals": eigvals_new,
            "eigvecs": eigvecs_new,
            "eigvecs_previous": eigvecs,
        }
        gauge_state, _ = partial(
            update_eigvecs_gauge,
            gauge_fixing=gauge_fixing,
            output_eigvecs_name="eigvecs",
        )(sim, gauge_state, parameters)
        eigvecs_new = gauge_state["eigvecs"]
    state[quantum_classical_force_name] = calc_quantum_classical_force(
        z_new, eigvecs_new
    )
    state[z_name] = z_new
    state[wf_db_name] = wf_db_new
    state[eigvals_name] = eigvals_new
    state[eigvecs_name] = eigvecs_new
    return state, parameters


def update_z_hop_msmash(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_traj_name: str = "z_traj",
    wf_adb_traj_name: str = "wf_adb_traj",
    act_surf_ind_traj_name: str = "act_surf_ind_traj",
    hop_dest_traj_name: str = "hop_dest_traj",
    eigvals_traj_name: str = "eigvals_traj",
    eigvecs_traj_name: str = "eigvecs_traj",
    physical_z_conj_matrix_name: str = "physical_z_conj_matrix",
    hop_successful_traj_name: str = "hop_successful_traj",
):
    """
    Updates the classical coordinates of a single trajectory on a hop in MSMASH.

    If the classical energy allows it, the physical momentum is rescaled so that the
    energy is conserved and the hop is successful; otherwise the hop is frustrated, and
    the physical momentum is reversed. The rescaling and the reversal act along the
    direction given by ``functions.calc_resc_dir_z_msmash``. The rescaling uses the FSSH
    Task ``update_z_shift_fssh`` (the Model's ``hop`` Ingredient if it supplies one,
    otherwise ``functions.numerical_fssh_hop``). The reversal is gated by the
    ``reverse_frustrated_hops`` setting and conserves the classical energy, by default
    under the assumption given in the Notes.

    Optional Keyword Arguments
    --------------------------
    z_traj_name:
        Name of the classical coordinates of the trajectory in the State object.
    wf_adb_traj_name:
        Name of the adiabatic wavefunction of the trajectory in the State object.
    act_surf_ind_traj_name:
        Name of the active-surface index of the trajectory in the State object.
    hop_dest_traj_name:
        Name of the index of the hop destination of the trajectory in the State object.
    eigvals_traj_name:
        Name of the eigenvalues of the trajectory in the State object.
    eigvecs_traj_name:
        Name of the eigenvectors of the trajectory in the State object.
    physical_z_conj_matrix_name:
        Name of the physical z-conjugation matrix in the State object.
    hop_successful_traj_name:
        Name under which to store whether the hop was successful in the State object.

    Constants and Settings
    ----------------------
    sim.algorithm.settings.reverse_frustrated_hops: Bool, default: True
        Whether to reverse the physical momentum on a frustrated hop.

    Ingredients
    -----------
    h_c: required
        Classical Hamiltonian, for ``functions.numerical_fssh_hop`` and the default
        reversal of the physical momentum.
    dh_qc_dzc: optional, default: finite-difference estimate
        Gradient of the quantum–classical interaction Hamiltonian, for the direction
        of the rescaling and the reversal, via ``update_dh_qc_dzc``.
    hop: optional, default: ``functions.numerical_fssh_hop``
        Model hop Ingredient for the energy-conservation solve.
    physical_momentum_reversal: optional
        Model Ingredient for the frustrated-hop reversal of the physical momentum, for
        example ``physical_momentum_reversal_numerical``; by default,
        ``functions.calc_z_physical_momentum_reversal`` is used.

    Reads
    -----
    state[z_traj_name]: ndarray of shape (C,), dtype=complex128
        Classical coordinates of the trajectory before the hop.
    state[wf_adb_traj_name]: ndarray of shape (N,), dtype=complex128
        Adiabatic wavefunction of the trajectory.
    state[act_surf_ind_traj_name]: int
        Active-surface index of the trajectory.
    state[hop_dest_traj_name]: int
        Index of the hop destination of the trajectory.
    state[eigvals_traj_name]: ndarray of shape (N,), dtype=float64
        Eigenvalues of the trajectory.
    state[eigvecs_traj_name]: ndarray of shape (N, N), dtype=complex128
        Eigenvectors of the trajectory.
    state[physical_z_conj_matrix_name]: ndarray of shape (C, C), dtype=complex128
        Physical z-conjugation matrix.

    Writes
    ------
    state[z_traj_name]: ndarray of shape (C,), dtype=complex128
        Classical coordinates of the trajectory after the rescaling or reversal.
    state[hop_successful_traj_name]: bool
        Whether the hop was successful.

    Notes
    -----
    * C = sim.model.constants.num_classical_coordinates
    * N = sim.model.constants.num_quantum_states
    * Without the ``physical_momentum_reversal`` Ingredient, the frustrated-hop
      reversal of the physical momentum assumes that the classical Hamiltonian is the
      sum of a kinetic energy that is quadratic in the physical momenta and a potential
      energy that depends on the physical positions only.
    """
    z = state[z_traj_name]
    eigvals = state[eigvals_traj_name]
    act_surf_ind = state[act_surf_ind_traj_name]
    hop_dest = state[hop_dest_traj_name]
    physical_z_conj_matrix = state[physical_z_conj_matrix_name]
    reverse_frustrated_hops = sim.algorithm.settings.get(
        "reverse_frustrated_hops", True
    )
    dh_state, _ = update_dh_qc_dzc(sim, {"z": z[None]}, parameters)
    resc_dir_z = functions.calc_resc_dir_z_msmash(
        sim,
        state[wf_adb_traj_name],
        eigvals,
        state[eigvecs_traj_name],
        act_surf_ind,
        hop_dest,
        dh_state["dh_qc_dzc"],
        physical_z_conj_matrix,
    )
    hop_state = {
        "z_traj": z,
        "resc_dir_z_traj": resc_dir_z,
        "eigval_diff_traj": eigvals[hop_dest] - eigvals[act_surf_ind],
    }
    hop_state, _ = update_z_shift_fssh(sim, hop_state, parameters)
    hop_successful = hop_state["hop_successful_traj"]
    if hop_successful:
        z_new = z + hop_state["z_shift_traj"]
    elif not reverse_frustrated_hops:
        z_new = z
    else:
        physical_momentum_reversal, has_physical_momentum_reversal = sim.model.get(
            "physical_momentum_reversal"
        )
        if has_physical_momentum_reversal:
            z_new = physical_momentum_reversal(
                sim.model,
                parameters,
                z=z,
                reversal_dir_z=resc_dir_z,
                physical_z_conj_matrix=physical_z_conj_matrix,
            )
        else:
            z_new = functions.calc_z_physical_momentum_reversal(
                sim.model, parameters, z, resc_dir_z, physical_z_conj_matrix
            )
    state[z_traj_name] = z_new
    state[hop_successful_traj_name] = hop_successful
    return state, parameters


def update_act_surf_hop_msmash(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    wf_db_name: str = "wf_db",
    eigvecs_name: str = "eigvecs",
    act_surf_ind_name: str = "act_surf_ind",
    eigvals_name: str = "eigvals",
    eigvecs_previous_name: str = "eigvecs_previous",
    z_previous_name: str = "z_previous",
    wf_db_previous_name: str = "wf_db_previous",
    act_surf_ind_previous_name: str = "act_surf_ind_previous",
    act_surf_wf_name: str = "act_surf_wf",
    h_q_tot_name: str = "h_q_tot",
    physical_z_conj_matrix_name: str = "physical_z_conj_matrix",
):
    """
    Updates the active surface of the trajectories whose largest population changed.

    These crossing trajectories are evolved together as a sub-batch from the start of
    the update time step. For each crossing, the crossing time is located by bisection,
    with the sub-steps advanced by ``update_z_wf_db_sub_step_msmash``, and the hop is
    resolved by ``update_z_hop_msmash``; up to 10 crossings are resolved per update time
    step. Processing only the crossing trajectories, rather than the full batch, keeps
    the cost proportional to the number of hops.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of the classical coordinates in the State object.
    wf_db_name:
        Name of the diabatic wavefunction in the State object.
    eigvecs_name:
        Name of the eigenvectors in the State object.
    act_surf_ind_name:
        Name of the active-surface index in the State object.
    eigvals_name:
        Name of the eigenvalues in the State object.
    eigvecs_previous_name:
        Name of the gauge reference eigenvectors in the State object.
    z_previous_name:
        Name of the start-of-step classical coordinate snapshot in the State object.
    wf_db_previous_name:
        Name of the start-of-step diabatic wavefunction snapshot in the State object.
    act_surf_ind_previous_name:
        Name of the start-of-step active-surface index snapshot in the State object.
    act_surf_wf_name:
        Name of the active-surface wavefunction in the State object.
    h_q_tot_name:
        Name of the total quantum Hamiltonian in the State object.
    physical_z_conj_matrix_name:
        Name of the physical z-conjugation matrix in the State object.

    Constants and Settings
    ----------------------
    sim.settings.dt_update: float
        Update time step, divided into sub-steps to locate the crossing times.
    sim.algorithm.settings.gauge_fixing: str, default: None
        Eigenvector gauge-fixing mode.
    sim.algorithm.settings.reverse_frustrated_hops: Bool, default: True
        Whether to reverse the physical momentum on a frustrated hop. The reversal
        conserves the classical energy, by default under the assumption given in the
        Notes.
    sim.algorithm.settings.use_gauge_field_force: Bool, default: False
        Whether ``update_quantum_classical_force`` adds the gauge-field term.

    Ingredients
    -----------
    h_q: required
        Quantum Hamiltonian, via ``update_h_q_tot``.
    h_qc: required
        Quantum–classical interaction Hamiltonian, via ``update_h_q_tot``.
    h_c: required
        Classical Hamiltonian, for the ``numerical_fssh_hop`` energy-conservation solve
        and the frustrated-hop reversal of the physical momentum.
    dh_qc_dzc: optional, default: finite-difference estimate
        Gradient of the quantum–classical interaction Hamiltonian, for the direction
        of the rescaling and reversal; falls back to a finite-difference estimate when
        the Model omits it.
    dh_c_dzc: optional, default: finite-difference estimate
        Gradient of the classical Hamiltonian, for the classical force; falls back to a
        finite-difference estimate when the Model omits it.
    hop: optional, default: ``functions.numerical_fssh_hop``
        Model hop Ingredient for the accepted-hop energy-conservation solve.
    physical_momentum_reversal: optional
        Model Ingredient for the frustrated-hop reversal of the physical momentum, for
        example ``physical_momentum_reversal_numerical``; by default,
        ``functions.calc_z_physical_momentum_reversal`` is used.
    gauge_field_force: optional, used only when use_gauge_field_force is True
        Gauge-field contribution to the quantum–classical force, via
        ``update_quantum_classical_force``.

    Reads
    -----
    state[wf_db_name]: ndarray of shape (B, N), dtype=complex128
        Diabatic wavefunction; its adiabatic transform gives the candidate surface.
    state[eigvecs_name]: ndarray of shape (B, N, N), dtype=complex128
        Current eigenvectors, used to form the candidate surface.
    state[act_surf_ind_previous_name]: ndarray of shape (B,), dtype=int
        Start-of-step active-surface index; crossers differ from the candidate.
    state[z_previous_name]: ndarray of shape (B, C), dtype=complex128
        Start-of-step classical coordinates the rescale solves from.
    state[wf_db_previous_name]: ndarray of shape (B, N), dtype=complex128
        Start-of-step diabatic wavefunction the rescale solves from.
    state[eigvecs_previous_name]: ndarray of shape (B, N, N), dtype=complex128
        Gauge reference for the recomputed post-hop eigenvectors.
    state[physical_z_conj_matrix_name]: ndarray of shape (C, C), dtype=complex128
        Physical z-conjugation matrix, for the rescaling and reversal of the physical
        momentum.

    Writes
    ------
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Crosser classical coordinates after the hop or frustrated reversal.
    state[wf_db_name]: ndarray of shape (B, N), dtype=complex128
        Crosser diabatic wavefunction after the hop.
    state[act_surf_ind_name]: ndarray of shape (B,), dtype=int
        Crosser active-surface index after the hop.
    state[h_q_tot_name]: ndarray of shape (B, N, N), dtype=complex128
        Crosser total quantum Hamiltonian recomputed at the post-hop z.
    state[eigvals_name]: ndarray of shape (B, N), dtype=float64
        Crosser eigenvalues recomputed at the post-hop z.
    state[eigvecs_name]: ndarray of shape (B, N, N), dtype=complex128
        Crosser eigenvectors at the post-hop z, gauge-fixed against
        state[eigvecs_previous_name].
    state[act_surf_wf_name]: ndarray of shape (B, N), dtype=complex128
        Active-surface wavefunction rebuilt for the post-hop surface.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    * N = sim.model.constants.num_quantum_states
    * Without the ``physical_momentum_reversal`` Ingredient, the frustrated-hop
      reversal of the physical momentum assumes that the classical Hamiltonian is the
      sum of a kinetic energy that is quadratic in the physical momenta and a potential
      energy that depends on the physical positions only.
    """
    physical_z_conj_matrix = state[physical_z_conj_matrix_name]
    act_surf_ind_previous = state[act_surf_ind_previous_name].astype(int)
    act_surf_ind_candidate = np.argmax(
        np.abs(functions.transform_vec(state[wf_db_name], state[eigvecs_name])) ** 2,
        axis=1,
    ).astype(int)
    crossing_ind = np.nonzero(act_surf_ind_candidate != act_surf_ind_previous)[0]
    if len(crossing_ind) == 0:
        return state, parameters
    num_crossing = len(crossing_ind)
    idx = np.arange(num_crossing)
    # Cap on crossings resolved per update time step; 10 matches the reference
    # implementation.
    max_hops = 10
    batch_size = len(act_surf_ind_previous)
    sub_parameters = functions.slice_parameters(parameters, crossing_ind, batch_size)

    z = state[z_previous_name][crossing_ind].copy()
    wf_db = state[wf_db_previous_name][crossing_ind].copy()
    act_surf_ind = act_surf_ind_previous[crossing_ind].copy()
    dt = np.full(num_crossing, sim.settings.dt_update)
    done = np.zeros(num_crossing, dtype=bool)
    diagonalize_h_q_tot = partial(
        diagonalize_matrix,
        matrix_name="h_q_tot",
        eigvals_name="eigvals",
        eigvecs_name="eigvecs",
    )
    update_quantum_classical_force_act_surf = partial(
        update_quantum_classical_force, wf_db_name="act_surf_wf"
    )

    def diagonalize_sub_batch(z_from):
        # Total quantum Hamiltonian, eigenvalues and eigenvectors of the crossers at
        # z_from.
        diagonalization_state, _ = sim.execute_task_sub_batch(
            update_h_q_tot, {"z": z_from}, sub_parameters, num_crossing
        )
        diagonalization_state, _ = sim.execute_task_sub_batch(
            diagonalize_h_q_tot, diagonalization_state, sub_parameters, num_crossing
        )
        return diagonalization_state

    def calc_adb_quantities(z_from):
        # Eigenvalues, eigenvectors and the quantum–classical force on the active
        # surface of the crossers at z_from.
        diagonalization_state = diagonalize_sub_batch(z_from)
        force_state, _ = sim.execute_task_sub_batch(
            update_act_surf_wf,
            {
                "z": z_from,
                "eigvecs": diagonalization_state["eigvecs"],
                "act_surf_ind": act_surf_ind,
            },
            sub_parameters,
            num_crossing,
        )
        force_state, _ = sim.execute_task_sub_batch(
            update_quantum_classical_force_act_surf,
            force_state,
            sub_parameters,
            num_crossing,
        )
        return (
            diagonalization_state["eigvals"],
            diagonalization_state["eigvecs"],
            force_state["quantum_classical_force"],
        )

    def advance_sub_step(
        z_from, wf_db_from, eigvals_from, eigvecs_from, force_from, dt_sub_step
    ):
        # Advance the crossers from the given start by their own sub-step.
        sub_step_state, _ = sim.execute_task_sub_batch(
            update_z_wf_db_sub_step_msmash,
            {
                "z": z_from,
                "wf_db": wf_db_from,
                "eigvals": eigvals_from,
                "eigvecs": eigvecs_from,
                "quantum_classical_force": force_from,
                "act_surf_ind": act_surf_ind,
                "dt_sub_step": dt_sub_step,
            },
            sub_parameters,
            num_crossing,
        )
        return (
            sub_step_state["z"],
            sub_step_state["wf_db"],
            sub_step_state["eigvals"],
            sub_step_state["eigvecs"],
        )

    def resolve_hop(
        traj_ind, z_traj, wf_adb_traj, hop_dest_traj, eigvals_traj, eigvecs_traj
    ):
        # Resolve the hop of a single crosser with update_z_hop_msmash. Like
        # update_z_shift_fssh in FSSH, this single-trajectory Task is executed with the
        # Simulation object itself; the Tasks and Ingredients it uses take the number of
        # trajectories from the classical coordinates, not from the batch size.
        hop_state, _ = update_z_hop_msmash(
            sim,
            {
                "z_traj": z_traj,
                "wf_adb_traj": wf_adb_traj,
                "act_surf_ind_traj": int(act_surf_ind[traj_ind]),
                "hop_dest_traj": int(hop_dest_traj),
                "eigvals_traj": eigvals_traj,
                "eigvecs_traj": eigvecs_traj,
                "physical_z_conj_matrix": physical_z_conj_matrix,
            },
            functions.slice_parameters(
                sub_parameters, np.array([traj_ind]), num_crossing
            ),
        )
        return hop_state["z_traj"], hop_state["hop_successful_traj"]

    for hop_attempt in range(1, max_hops + 1):
        if done.all():
            break
        z_start = z.copy()
        wf_db_start = wf_db.copy()
        eigvals_start, eigvecs_start, force_start = calc_adb_quantities(z_start)
        start = (z_start, wf_db_start, eigvals_start, eigvecs_start, force_start)
        z_full, wf_db_full, _, eigvecs = advance_sub_step(*start, dt)
        wf_adb = functions.transform_vec(wf_db_full, eigvecs)
        act_surf_ind_candidate = np.argmax(np.abs(wf_adb) ** 2, axis=1).astype(int)
        settled = (~done) & (act_surf_ind_candidate == act_surf_ind)
        crossing = (~done) & (act_surf_ind_candidate != act_surf_ind)
        z = np.where(settled[:, None], z_full, z)
        wf_db = np.where(settled[:, None], wf_db_full, wf_db)
        done = done | settled

        # Bisect each crosser's sub-step to bracket the instant its active-surface
        # population is overtaken; 10 bisection iterations match the reference
        # implementation.
        t_lower = np.zeros(num_crossing)
        t_upper = dt.copy()
        for _ in range(10):
            t_mid = 0.5 * (t_lower + t_upper)
            z_bisect, wf_db_bisect, eigvals_bisect, eigvecs_bisect = advance_sub_step(
                *start, t_mid
            )
            wf_adb_bisect = functions.transform_vec(wf_db_bisect, eigvecs_bisect)
            populations = np.abs(wf_adb_bisect) ** 2
            nonactive_populations = populations.copy()
            nonactive_populations[idx, act_surf_ind] = -np.inf
            population_gap = populations[idx, act_surf_ind] - np.max(
                nonactive_populations, axis=1
            )
            t_lower = np.where(crossing & (population_gap > 0), t_mid, t_lower)
            t_upper = np.where(crossing & ~(population_gap > 0), t_mid, t_upper)
        hop_dest = functions.calc_hop_dest_msmash(wf_adb_bisect, act_surf_ind)

        # Probe each crosser at the bracket ends to choose its crossing time: t_upper if
        # the hop is accepted, t_lower if frustrated (the returned z is discarded here).
        t_cross = dt.copy()
        for traj_ind in np.nonzero(crossing)[0]:
            _, accepted = resolve_hop(
                traj_ind,
                z_bisect[traj_ind],
                wf_adb_bisect[traj_ind],
                hop_dest[traj_ind],
                eigvals_bisect[traj_ind],
                eigvecs_bisect[traj_ind],
            )
            t_cross[traj_ind] = t_upper[traj_ind] if accepted else t_lower[traj_ind]

        # Advance all crossers to their chosen crossing time, then resolve the hop.
        z_cross, wf_db_cross, eigvals_cross, eigvecs_cross = advance_sub_step(
            *start, t_cross
        )
        wf_adb_cross = functions.transform_vec(wf_db_cross, eigvecs_cross)
        z = np.where(crossing[:, None], z_cross, z)
        wf_db = np.where(crossing[:, None], wf_db_cross, wf_db)
        for traj_ind in np.nonzero(crossing)[0]:
            z_new, accepted = resolve_hop(
                traj_ind,
                z[traj_ind],
                wf_adb_cross[traj_ind],
                hop_dest[traj_ind],
                eigvals_cross[traj_ind],
                eigvecs_cross[traj_ind],
            )
            z[traj_ind] = z_new
            if accepted:
                act_surf_ind[traj_ind] = int(hop_dest[traj_ind])
        # Carry the time left after the crossing forward to the next hop attempt.
        dt = np.where(crossing, dt - t_cross, dt)

        # Final attempt: one last sub-step over the remaining time, resolving any
        # crossing that remains.
        if hop_attempt == max_hops and crossing.any():
            final_crossing = crossing
            eigvals_last, eigvecs_last, force_last = calc_adb_quantities(z)
            z_last, wf_db_last, eigvals_last_step, eigvecs_last_step = advance_sub_step(
                z, wf_db, eigvals_last, eigvecs_last, force_last, dt
            )
            wf_adb_last = functions.transform_vec(wf_db_last, eigvecs_last_step)
            act_surf_ind_candidate_last = np.argmax(
                np.abs(wf_adb_last) ** 2, axis=1
            ).astype(int)
            z = np.where(final_crossing[:, None], z_last, z)
            wf_db = np.where(final_crossing[:, None], wf_db_last, wf_db)
            for traj_ind in np.nonzero(
                final_crossing & (act_surf_ind_candidate_last != act_surf_ind)
            )[0]:
                z_new, accepted = resolve_hop(
                    traj_ind,
                    z[traj_ind],
                    wf_adb_last[traj_ind],
                    act_surf_ind_candidate_last[traj_ind],
                    eigvals_last_step[traj_ind],
                    eigvecs_last_step[traj_ind],
                )
                z[traj_ind] = z_new
                if accepted:
                    act_surf_ind[traj_ind] = int(act_surf_ind_candidate_last[traj_ind])

    state[z_name][crossing_ind] = z
    state[wf_db_name][crossing_ind] = wf_db
    state[act_surf_ind_name][crossing_ind] = act_surf_ind

    # Refresh the crossers' adiabatic quantities at their post-hop z so the State is
    # consistent at the end of the update time step (the next update time step relies
    # on this instead of re-diagonalizing). Only the crosser subset is diagonalized.
    # h_q_tot is written back as well, because the next update time step reads it
    # (e.g., for the derivative-coupling force) before recomputing it.
    refresh_state = diagonalize_sub_batch(z)
    eigvecs_new = refresh_state["eigvecs"]
    gauge_fixing = sim.algorithm.settings.get("gauge_fixing", None)
    if gauge_fixing is not None:
        gauge_state, _ = sim.execute_task_sub_batch(
            partial(
                update_eigvecs_gauge,
                gauge_fixing=gauge_fixing,
                output_eigvecs_name="eigvecs",
            ),
            {
                "z": z,
                "eigvals": refresh_state["eigvals"],
                "eigvecs": eigvecs_new,
                "eigvecs_previous": state[eigvecs_previous_name][crossing_ind],
            },
            sub_parameters,
            num_crossing,
        )
        eigvecs_new = gauge_state["eigvecs"]
    state[h_q_tot_name][crossing_ind] = refresh_state["h_q_tot"]
    state[eigvals_name][crossing_ind] = refresh_state["eigvals"]
    state[eigvecs_name][crossing_ind] = eigvecs_new
    state, parameters = update_act_surf_wf(
        sim,
        state,
        parameters,
        act_surf_wf_name=act_surf_wf_name,
        act_surf_ind_name=act_surf_ind_name,
        eigvecs_name=eigvecs_name,
    )
    return state, parameters


def update_wf_db_force_spin_lsc(
    sim: Simulation,
    state: dict,
    parameters: dict,
    wf_db_name: str = "wf_db",
    wf_db_force_name: str = "wf_db_force_spin_lsc",
):
    """
    Updates the wavefunction that weights the quantum–classical force.

    In spin-LSC, the force wavefunction is :math:`\\psi = (N+1)^{1/4} c`, with
    :math:`c` the diabatic wavefunction, so that

    .. math::
        \\langle\\psi|\\frac{\\partial \\hat{H}_{\\mathrm{q-c}}}{\\partial z_{\\xi}^{*}}
        |\\psi\\rangle = \\sqrt{N+1}\\,
        \\langle c|\\frac{\\partial \\hat{H}_{\\mathrm{q-c}}}{\\partial z_{\\xi}^{*}}|c\\rangle.

    Optional Keyword Arguments
    --------------------------
    wf_db_name:
        Name of the diabatic wavefunction in the State object.
    wf_db_force_name:
        Name under which to store the force wavefunction in the State object.

    Constants and Settings
    ----------------------
    sim.model.constants.num_quantum_states: int
        Number of quantum states N.

    Reads
    -----
    state[wf_db_name]: ndarray of shape (B, N), dtype=complex128
        Wavefunction coefficients in the diabatic basis.

    Writes
    ------
    state[wf_db_force_name]: ndarray of shape (B, N), dtype=complex128
        Scaled wavefunction for the quantum–classical force.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    num_states = sim.model.constants.num_quantum_states
    state[wf_db_force_name] = state[wf_db_name] * (num_states + 1) ** 0.25
    return state, parameters


def add_zero_point_force_spin_lsc(
    sim: Simulation,
    state: dict,
    parameters: dict,
    dh_qc_dzc_name: str = "dh_qc_dzc",
    quantum_classical_force_name: str = "quantum_classical_force",
    zero_point_force_name: str = "zero_point_force_spin_lsc",
):
    """
    Adds the spin-LSC zero-point correction to the quantum–classical force.

    In spin-LSC, the correction is

    .. math::
        -\\frac{\\gamma_{\\mathrm{W}}}{2}\\,\\mathrm{Tr}\\,
        \\frac{\\partial \\hat{H}_{\\mathrm{q-c}}}{\\partial z_{\\xi}^{*}},

    with :math:`\\gamma_{\\mathrm{W}}` the zero-point energy parameter (see
    ``functions.calc_gamma_w``).

    Optional Keyword Arguments
    --------------------------
    dh_qc_dzc_name:
        Name of the gradient of the quantum–classical interaction Hamiltonian in the
        State object.
    quantum_classical_force_name:
        Name of the quantum–classical force in the State object.
    zero_point_force_name:
        Name under which to store the zero-point correction in the State object.

    Constants and Settings
    ----------------------
    sim.model.constants.num_quantum_states: int
        Number of quantum states N.
    sim.model.constants.num_classical_coordinates: int
        Number of classical coordinates C.
    sim.model.update_dh_qc_dzc: bool
        If ``False``, the gradient of the quantum–classical interaction Hamiltonian
        does not change, so the stored correction is reused.

    Reads
    -----
    state[dh_qc_dzc_name]: tuple
        Gradient of the quantum–classical interaction Hamiltonian in sparse format.
    state[quantum_classical_force_name]: ndarray of shape (B, C), dtype=complex128
        Quantum–classical force.
    state[zero_point_force_name]: ndarray of shape (B, C), dtype=complex128
        Stored zero-point correction, with a positive sign (reused if
        ``sim.model.update_dh_qc_dzc`` is ``False``).

    Writes
    ------
    state[zero_point_force_name]: ndarray of shape (B, C), dtype=complex128
        Zero-point correction with a positive sign, :math:`\\gamma_{\\mathrm{W}}/2`
        times the trace of the gradient, which is subtracted from the
        quantum–classical force.
    state[quantum_classical_force_name]: ndarray of shape (B, C), dtype=complex128
        Quantum–classical force including the zero-point correction.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    * A new array is written because ``update_quantum_classical_force`` stores
      the same array under its ``_base`` name.
    """
    if zero_point_force_name not in state or sim.model.update_dh_qc_dzc:
        num_states = sim.model.constants.num_quantum_states
        gamma_w = functions.calc_gamma_w(num_states)
        inds, mels, _ = state[dh_qc_dzc_name]
        diag_mask = inds[2] == inds[3]
        trace = np.zeros(
            (sim.settings.batch_size, sim.model.constants.num_classical_coordinates),
            dtype=complex,
        )
        np.add.at(trace, (inds[0][diag_mask], inds[1][diag_mask]), mels[diag_mask])
        state[zero_point_force_name] = 0.5 * gamma_w * trace
    # Write a new array: update_quantum_classical_force stores the same array under
    # its _base name, which must not be modified.
    state[quantum_classical_force_name] = (
        state[quantum_classical_force_name] - state[zero_point_force_name]
    )
    return state, parameters


def update_max_population_ind(
    sim: Simulation,
    state: dict,
    parameters: dict,
    dm_db_name: str = "dm_db",
    eigvecs_name: str = "eigvecs",
    max_population_ind_name: str = "max_population_ind",
):
    """
    Updates the index of the adiabatic state with the largest population in a density
    matrix.

    Optional Keyword Arguments
    --------------------------
    dm_db_name:
        Name of the diabatic density matrix in the State object.
    eigvecs_name:
        Name of the eigenvectors in the State object.
    max_population_ind_name:
        Name under which to store the index in the State object.

    Reads
    -----
    state[dm_db_name]: ndarray of shape (B, N, N), dtype=complex128
        Density matrix in the diabatic basis.
    state[eigvecs_name]: ndarray of shape (B, N, N), dtype=complex128
        Eigenvectors of the total quantum Hamiltonian.

    Writes
    ------
    state[max_population_ind_name]: ndarray of shape (B,), dtype=int
        Index of the adiabatic state with the largest population.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    dm_adb = functions.transform_mat(state[dm_db_name], state[eigvecs_name])
    state[max_population_ind_name] = np.argmax(
        np.real(np.diagonal(dm_adb, axis1=-2, axis2=-1)), axis=-1
    )
    return state, parameters


def update_dm_db_coherences_adb(
    sim: Simulation,
    state: dict,
    parameters: dict,
    dm_db_name: str = "dm_db",
    eigvecs_name: str = "eigvecs",
    dm_db_coherences_adb_name: str = "dm_db_coherences_adb",
):
    """
    Updates the part of a density matrix that is off-diagonal in the adiabatic basis.

    Optional Keyword Arguments
    --------------------------
    dm_db_name:
        Name of the diabatic density matrix in the State object.
    eigvecs_name:
        Name of the eigenvectors in the State object.
    dm_db_coherences_adb_name:
        Name under which to store the off-diagonal part in the State object.

    Constants and Settings
    ----------------------
    sim.model.constants.num_quantum_states: int
        Number of quantum states N.

    Reads
    -----
    state[dm_db_name]: ndarray of shape (B, N, N), dtype=complex128
        Density matrix in the diabatic basis.
    state[eigvecs_name]: ndarray of shape (B, N, N), dtype=complex128
        Eigenvectors of the total quantum Hamiltonian.

    Writes
    ------
    state[dm_db_coherences_adb_name]: ndarray of shape (B, N, N), dtype=complex128
        Part of the density matrix that is off-diagonal in the adiabatic basis,
        expressed in the diabatic basis.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    idx = np.arange(sim.model.constants.num_quantum_states)
    eigvecs = state[eigvecs_name]
    dm_adb = functions.transform_mat(state[dm_db_name], eigvecs)
    dm_adb[:, idx, idx] = 0.0
    state[dm_db_coherences_adb_name] = functions.transform_mat(
        dm_adb, eigvecs, adb_to_db=True
    )
    return state, parameters


def add_nonadiabatic_force_naf(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    dm_db_coherences_adb_name: str = "dm_db_coherences_adb",
    dh_qc_dzc_name: str = "dh_qc_dzc",
    classical_force_name: str = "classical_force",
    quantum_classical_force_name: str = "quantum_classical_force",
    physical_z_conj_matrix_name: str = "physical_z_conj_matrix",
):
    """
    Adds the effective nonadiabatic force of NaF to the quantum–classical force.

    The nonadiabatic force :math:`f` arises from the coherences of the density matrix
    between adiabatic states. Its component along the physical momentum is removed, so
    that it conserves the kinetic energy,

    .. math::
        f \\rightarrow f + i \\lambda z_{p}, \\qquad
        \\lambda = \\frac{\\mathrm{Re} \\sum_{\\xi} F_{\\xi}^{*} i f_{\\xi}}
            {\\mathrm{Re} \\sum_{\\xi} F_{\\xi}^{*} z_{p,\\xi}}, \\qquad
        f_{\\xi} = \\mathrm{Tr} \\left[ \\rho^{\\mathrm{coh}}
            \\frac{\\partial \\hat{H}_{\\mathrm{q\\text{-}c}}}{\\partial z_{\\xi}^{*}}
            \\right],

    with :math:`z_p` the physical momentum component of :math:`z`, :math:`F` the
    classical force, and :math:`\\rho^{\\mathrm{coh}}` the part of the density matrix
    that is off-diagonal in the adiabatic basis. Since a displacement along a physical
    momentum changes only the kinetic energy, the numerator and denominator are half
    the rates at which it changes under :math:`i f` and :math:`z_p`.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of the classical coordinates in the State object.
    dm_db_coherences_adb_name:
        Name of the off-diagonal part of the density matrix in the State object.
    dh_qc_dzc_name:
        Name of the gradient of the quantum–classical interaction Hamiltonian in the
        State object.
    classical_force_name:
        Name of the classical force in the State object.
    quantum_classical_force_name:
        Name of the quantum–classical force in the State object.
    physical_z_conj_matrix_name:
        Name of the physical z-conjugation matrix in the State object.

    Reads
    -----
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinates.
    state[dm_db_coherences_adb_name]: ndarray of shape (B, N, N), dtype=complex128
        Part of the density matrix that is off-diagonal in the adiabatic basis,
        expressed in the diabatic basis.
    state[dh_qc_dzc_name]: tuple
        Gradient of the quantum–classical interaction Hamiltonian in sparse format,
        at ``state[z_name]``.
    state[classical_force_name]: ndarray of shape (B, C), dtype=complex128
        Classical force at ``state[z_name]``.
    state[quantum_classical_force_name]: ndarray of shape (B, C), dtype=complex128
        Quantum–classical force on the active surface.
    state[physical_z_conj_matrix_name]: ndarray of shape (C, C), dtype=complex128
        Physical z-conjugation matrix.

    Writes
    ------
    state[quantum_classical_force_name]: ndarray of shape (B, C), dtype=complex128
        Quantum–classical force including the effective nonadiabatic force.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    * N = sim.model.constants.num_quantum_states
    * The classical Hamiltonian is assumed to be the sum of a kinetic energy that
      depends on the physical momenta only and a potential energy that depends on the
      physical positions only, and the quantum–classical interaction Hamiltonian to
      depend on the physical positions only.
    * The effective nonadiabatic force is zero with a single classical coordinate, and
      is set to zero where the physical momentum vanishes.
    """
    nonadiabatic_force = functions.calc_sparse_trace(
        *state[dh_qc_dzc_name], state[dm_db_coherences_adb_name]
    )
    z_physical_momentum = functions.calc_z_physical_momentum_component(
        state[z_name], state[physical_z_conj_matrix_name]
    )
    classical_force_conj = np.conj(state[classical_force_name])
    numerator = np.real(np.sum(classical_force_conj * 1j * nonadiabatic_force, axis=-1))
    denominator = np.real(np.sum(classical_force_conj * z_physical_momentum, axis=-1))
    has_physical_momentum = denominator != 0
    projection_factor = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=has_physical_momentum,
    )
    # Not in place: the quantum–classical force can share its array with the base force
    # that update_quantum_classical_force reuses.
    state[quantum_classical_force_name] = state[quantum_classical_force_name] + (
        has_physical_momentum[:, None]
        * (nonadiabatic_force + 1j * projection_factor[:, None] * z_physical_momentum)
    )
    return state, parameters


def update_dm_db_propagator(
    sim: Simulation,
    state: dict,
    parameters: dict,
    dm_db_name: str = "dm_db",
    eigvals_name: str = "eigvals",
    eigvecs_name: str = "eigvecs",
):
    """
    Updates a diabatic density matrix by applying the propagator.

    Optional Keyword Arguments
    --------------------------
    dm_db_name:
        Name of the diabatic density matrix in the State object.
    eigvals_name:
        Name of the eigenvalues in the State object.
    eigvecs_name:
        Name of the eigenvectors in the State object.

    Constants and Settings
    ----------------------
    sim.settings.dt_update: float
        Update time step.

    Reads
    -----
    state[dm_db_name]: ndarray of shape (B, N, N), dtype=complex128
        Density matrix in the diabatic basis.
    state[eigvals_name]: ndarray of shape (B, N), dtype=float64
        Eigenvalues of the total quantum Hamiltonian.
    state[eigvecs_name]: ndarray of shape (B, N, N), dtype=complex128
        Eigenvectors of the total quantum Hamiltonian.

    Writes
    ------
    state[dm_db_name]: ndarray of shape (B, N, N), dtype=complex128
        Propagated density matrix in the diabatic basis.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    eigvals = state[eigvals_name]
    eigvecs = state[eigvecs_name]
    phase = np.exp(-1j * eigvals * sim.settings.dt_update)
    dm_adb = functions.transform_mat(state[dm_db_name], eigvecs)
    dm_adb = phase[:, :, None] * dm_adb * np.conj(phase)[:, None, :]
    state[dm_db_name] = functions.transform_mat(dm_adb, eigvecs, adb_to_db=True)
    return state, parameters


def update_hop_inds_max_population(
    sim: Simulation,
    state: dict,
    parameters: dict,
    act_surf_ind_name: str = "act_surf_ind",
    max_population_ind_name: str = "max_population_ind",
    hop_ind_name: str = "hop_ind",
    hop_dest_name: str = "hop_dest",
):
    """
    Updates the indices of the hopping trajectories and their destination states, for
    hops to the adiabatic state with the largest population.

    A trajectory attempts to hop if its active surface is not the adiabatic state with
    the largest population (see ``update_max_population_ind``).

    Optional Keyword Arguments
    --------------------------
    act_surf_ind_name:
        Name of the active-surface index in the State object.
    max_population_ind_name:
        Name of the index of the adiabatic state with the largest population in the
        State object.
    hop_ind_name:
        Name under which to store the indices of the trajectories that attempt to hop
        in the State object.
    hop_dest_name:
        Name under which to store the destination states of the trajectories that
        attempt to hop in the State object.

    Reads
    -----
    state[act_surf_ind_name]: ndarray of shape (B,), dtype=int
        Active-surface index.
    state[max_population_ind_name]: ndarray of shape (B,), dtype=int
        Index of the adiabatic state with the largest population.

    Writes
    ------
    state[hop_ind_name]: ndarray of shape (h,), dtype=int
        Indices of the trajectories that attempt to hop.
    state[hop_dest_name]: ndarray of shape (h,), dtype=int
        Destination states of the trajectories that attempt to hop.

    Notes
    -----
    * B = sim.settings.batch_size
    * h = number of trajectories that attempt to hop
    """
    max_population_ind = state[max_population_ind_name]
    hop_ind = np.nonzero(max_population_ind != state[act_surf_ind_name])[0]
    state[hop_ind_name] = hop_ind
    state[hop_dest_name] = max_population_ind[hop_ind]
    return state, parameters


def update_resc_dir_z_isotropic(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    hop_ind_name: str = "hop_ind",
    physical_z_conj_matrix_name: str = "physical_z_conj_matrix",
    resc_dir_z_name: str = "resc_dir_z",
):
    """
    Updates the isotropic rescaling direction of each trajectory that attempts to hop.

    The direction is the physical momentum component of :math:`z` divided by :math:`i`.
    The hop Ingredients return a shift of the classical coordinates along :math:`-i`
    times the direction, which then scales all physical momenta by a common factor and
    leaves all physical positions unchanged.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of the classical coordinates in the State object.
    hop_ind_name:
        Name of the indices of the trajectories that attempt to hop in the State object.
    physical_z_conj_matrix_name:
        Name of the physical z-conjugation matrix in the State object.
    resc_dir_z_name:
        Name under which to store the rescaling directions in the State object.

    Reads
    -----
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinates.
    state[hop_ind_name]: ndarray of shape (h,), dtype=int
        Indices of the trajectories that attempt to hop.
    state[physical_z_conj_matrix_name]: ndarray of shape (C, C), dtype=complex128
        Physical z-conjugation matrix.

    Writes
    ------
    state[resc_dir_z_name]: ndarray of shape (h, C), dtype=complex128
        Rescaling direction of each trajectory that attempts to hop.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    * h = number of trajectories that attempt to hop
    """
    state[resc_dir_z_name] = -1j * functions.calc_z_physical_momentum_component(
        state[z_name][state[hop_ind_name]], state[physical_z_conj_matrix_name]
    )
    return state, parameters


def update_hop_vals(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    act_surf_ind_name: str = "act_surf_ind",
    eigvals_name: str = "eigvals",
    hop_ind_name: str = "hop_ind",
    hop_dest_name: str = "hop_dest",
    resc_dir_z_name: str = "resc_dir_z",
    z_shift_name: str = "z_shift",
    hop_successful_name: str = "hop_successful",
):
    """
    Updates the shift of the classical coordinates that conserves the energy, for each
    trajectory that attempts to hop, along a given rescaling direction.

    If no such shift exists, or if the rescaling direction is zero, the hop is
    frustrated and the shift is zero.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of the classical coordinates in the State object.
    act_surf_ind_name:
        Name of the active-surface index in the State object.
    eigvals_name:
        Name of the eigenvalues in the State object.
    hop_ind_name:
        Name of the indices of the trajectories that attempt to hop in the State object.
    hop_dest_name:
        Name of the destination states of the trajectories that attempt to hop in the
        State object.
    resc_dir_z_name:
        Name of the rescaling directions in the State object.
    z_shift_name:
        Name under which to store the shifts of the classical coordinates in the State
        object.
    hop_successful_name:
        Name under which to store whether each hop is successful in the State object.

    Constants and Settings
    ----------------------
    sim.settings.batch_size: int
        Number of trajectories in the batch.

    Ingredients
    -----------
    h_c: required
        Classical Hamiltonian, for ``functions.numerical_fssh_hop``.
    hop: optional, default: ``functions.numerical_fssh_hop``
        Model hop Ingredient for the energy-conservation solve.

    Reads
    -----
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinates.
    state[act_surf_ind_name]: ndarray of shape (B,), dtype=int
        Active-surface index.
    state[eigvals_name]: ndarray of shape (B, N), dtype=float64
        Eigenvalues of the total quantum Hamiltonian.
    state[hop_ind_name]: ndarray of shape (h,), dtype=int
        Indices of the trajectories that attempt to hop.
    state[hop_dest_name]: ndarray of shape (h,), dtype=int
        Destination states of the trajectories that attempt to hop.
    state[resc_dir_z_name]: ndarray of shape (h, C), dtype=complex128
        Rescaling direction of each trajectory that attempts to hop.

    Writes
    ------
    state[z_shift_name]: ndarray of shape (h, C), dtype=complex128
        Shift of the classical coordinates, zero for frustrated hops.
    state[hop_successful_name]: ndarray of shape (h,), dtype=bool
        Whether each hop is successful.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    * N = sim.model.constants.num_quantum_states
    * h = number of trajectories that attempt to hop
    """
    z = state[z_name]
    act_surf_ind = state[act_surf_ind_name]
    eigvals = state[eigvals_name]
    hop_ind = state[hop_ind_name]
    hop_dest = state[hop_dest_name]
    resc_dir_z = state[resc_dir_z_name]
    z_shift = np.zeros_like(resc_dir_z)
    hop_successful = np.zeros(len(hop_ind), dtype=bool)
    for hop_traj_ind, traj_ind in enumerate(hop_ind):
        if not np.any(resc_dir_z[hop_traj_ind]):
            continue
        hop_state = {
            "z_traj": z[traj_ind],
            "resc_dir_z_traj": resc_dir_z[hop_traj_ind],
            "eigval_diff_traj": eigvals[traj_ind, hop_dest[hop_traj_ind]]
            - eigvals[traj_ind, act_surf_ind[traj_ind]],
        }
        hop_state, _ = update_z_shift_fssh(
            sim,
            hop_state,
            functions.slice_parameters(
                parameters, np.array([traj_ind]), sim.settings.batch_size
            ),
        )
        if hop_state["hop_successful_traj"]:
            z_shift[hop_traj_ind] = hop_state["z_shift_traj"]
            hop_successful[hop_traj_ind] = True
    state[z_shift_name] = z_shift
    state[hop_successful_name] = hop_successful
    return state, parameters


def update_quantity_traj_weight(
    sim: Simulation,
    state: dict,
    parameters: dict,
    quantity_name: str = "classical_energy",
    traj_weight_name: str = "traj_weight",
):
    """
    Updates a scalar quantity by multiplying it by the trajectory weight.

    Optional Keyword Arguments
    --------------------------
    quantity_name:
        Name of the quantity in the State object.
    traj_weight_name:
        Name of the trajectory weight in the State object.

    Reads
    -----
    state[quantity_name]: ndarray of shape (B,), dtype=float64
        Quantity in each trajectory.
    state[traj_weight_name]: ndarray of shape (B,), dtype=float64
        Trajectory weight.

    Writes
    ------
    state[quantity_name]: ndarray of shape (B,), dtype=float64
        Quantity multiplied by the trajectory weight.

    Notes
    -----
    * B = sim.settings.batch_size
    """
    state[quantity_name] = state[traj_weight_name] * state[quantity_name]
    return state, parameters
