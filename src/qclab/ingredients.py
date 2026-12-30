"""
This module contains ingredients for use in Model classes.
"""

import numpy as np
import copy
from qclab import constants, functions
from qclab import numerical_constants
from qclab.utils import DISABLE_PYSCF

from qclab.interfaces import QChemInterface
if not (DISABLE_PYSCF):
    from qclab.interfaces import PySCFInterface



def h_c_harmonic(model, parameters, **kwargs):
    """
    Harmonic oscillator classical Hamiltonian function.

    :math:`H_{\\mathrm{c}} = \\frac{1}{2}\\sum_{\\xi} \\left( \\frac{p_\\xi^2}{m_\\xi} + m_\\xi \\omega_\\xi^2 q_\\xi^2 \\right)`

    .. rubric:: Keyword Args

    z : ndarray
        complex-valued classical coordinates.

    .. rubric:: Model Constants

    harmonic_frequency : ndarray
        Harmonic frequency of each classical coordinate.

    .. rubric:: Returns

    h_c : ndarray
        Classical Hamiltonian.
        ``(batch_size,)``.
    """
    z = kwargs["z"]
    w = model.constants.harmonic_frequency[np.newaxis, :]
    m = model.constants.classical_coordinate_mass[np.newaxis, :]
    h = model.constants.classical_coordinate_weight[np.newaxis, :]
    q = functions.z_to_q(z, m, h)
    p = functions.z_to_p(z, m, h)
    h_c = np.sum(0.5 * (((p**2) / m) + m * (w**2) * (q**2)), axis=-1)
    return h_c


def h_c_free(model, parameters, **kwargs):
    """
    Free particle classical Hamiltonian function.

    :math:`H_{\\mathrm{c}} = \\sum_{\\xi} \\left( \\frac{p_\\xi^2}{2m_\\xi} \\right)`

    .. rubric:: Keyword Args

    z : ndarray
        complex-valued classical coordinates.

    .. rubric:: Model Constants

    None

    .. rubric:: Returns

    h_c : ndarray
        Classical Hamiltonian.
        ``(batch_size,)``.
    """
    z = kwargs["z"]
    m = model.constants.classical_coordinate_mass[np.newaxis, :]
    h = model.constants.classical_coordinate_weight[np.newaxis, :]
    p = functions.z_to_p(z, m, h)
    h_c = np.sum((0.5 / m) * (p**2), axis=-1)
    return h_c


def dh_c_dzc_harmonic(model, parameters, **kwargs):
    """
    Derivative of the harmonic oscillator classical Hamiltonian function with respect to
    the conjugate :math:`z` coordinate. This is an ingredient that calls the low-level
    function ``dh_c_dzc_harmonic_jit``.

    .. rubric:: Keyword Args

    z : ndarray
        complex-valued classical coordinates.

    .. rubric:: Model Constants

    harmonic_frequency : ndarray
        Harmonic frequency of each classical coordinate.

    .. rubric:: Returns

    dh_c_dzc : ndarray
        Gradient of the classical Hamiltonian with respect to the conjugate classical
        coordinate.
        ``(batch_size, num_classical_coordinates)``.
    """
    z = kwargs["z"]
    h = model.constants.classical_coordinate_weight
    w = model.constants.harmonic_frequency
    return functions.dh_c_dzc_harmonic_jit(z, h, w)


def dh_c_dzc_free(model, parameters, **kwargs):
    """
    Derivative of the free particle classical Hamiltonian function with respect to the
    conjugate :math:`z` coordinate.

    .. rubric:: Keyword Args

    z : ndarray
        complex-valued classical coordinates.

    .. rubric:: Model Constants

    None

    .. rubric:: Returns

    dh_c_dzc : ndarray
        Gradient of the classical Hamiltonian with respect to the conjugate classical
        coordinate.
        ``(batch_size, num_classical_coordinates)``.
    """
    z = kwargs["z"]
    h = model.constants.classical_coordinate_weight[np.newaxis, :]
    return 1j * h * z.imag


def h_q_two_level(model, parameters, **kwargs):
    """
    Quantum Hamiltonian for a two-level system.

    :math:`H_{nm} = \\delta_{nm}\\mathrm{two\\_level\\_nn}+(1-\\delta_{nm})(\\mathrm{two\\_level\\_nm\\_re} + i\, \\mathrm{two\\_level\\_nm\\_im})`

    .. rubric:: Keyword Args

    batch_size : int
        Number of trajectories in a batch.

    .. rubric:: Model Constants

    two_level_00 : float
        Energy of the first level.
    two_level_11 : float
        Energy of the second level.
    two_level_01_re : float
        Real part of the off-diagonal coupling.
    two_level_01_im : float
        Imaginary part of the off-diagonal coupling.

    .. rubric:: Returns

    h_q : ndarray
        Quantum Hamiltonian.
        ``(batch_size, num_states, num_states)``.
    """
    batch_size = kwargs["batch_size"]
    h_q = np.zeros((2, 2), dtype=complex)
    h_q[0, 0] = model.constants.get("two_level_00", 0.0)
    h_q[1, 1] = model.constants.get("two_level_11", 0.0)
    h_q[0, 1] = model.constants.get("two_level_01_re", 0.0) + 1j * model.constants.get(
        "two_level_01_im", 0.0
    )
    h_q[1, 0] = model.constants.get("two_level_01_re", 0.0) - 1j * model.constants.get(
        "two_level_01_im", 0.0
    )
    # We use np.broadcast_to because each trajectory is identical.
    return np.broadcast_to(h_q, (batch_size, 2, 2))


def h_q_nearest_neighbor(model, parameters, **kwargs):
    """
    Quantum Hamiltonian for a nearest-neighbor lattice.

    :math:`H_{nm} = -t (\\delta_{n,m+1} + \\delta_{n,m-1})`

    .. rubric:: Keyword Args

    batch_size : int
        Number of trajectories in a batch.

    .. rubric:: Model Constants

    nearest_neighbor_hopping_energy : float
        Hopping energy between sites :math:`t`.
    nearest_neighbor_periodic : bool
        Whether to apply periodic boundary conditions.

    .. rubric:: Returns

    h_q : ndarray
        Quantum Hamiltonian.
        ``(batch_size, num_states, num_states)``.
    """
    batch_size = kwargs["batch_size"]
    num_sites = model.constants.num_quantum_states
    hopping_energy = model.constants.nearest_neighbor_hopping_energy
    periodic = model.constants.nearest_neighbor_periodic
    h_q = np.zeros((num_sites, num_sites), dtype=complex)
    # Fill the Hamiltonian matrix with hopping energies.
    for n in range(num_sites - 1):
        h_q[n, n + 1] = -hopping_energy
        h_q[n + 1, n] = np.conj(h_q[n, n + 1])
    # Apply periodic boundary conditions if specified.
    # Note that for num_sites = 2 the off-diagonal is
    # hopping_energy, not 2*hopping_energy.
    if periodic:
        h_q[0, num_sites - 1] = -hopping_energy
        h_q[num_sites - 1, 0] = np.conj(h_q[0, num_sites - 1])
    # We use np.broadcast_to because each trajectory is identical.
    return np.broadcast_to(h_q, (batch_size, num_sites, num_sites))


def h_qc_diagonal_linear(model, parameters, **kwargs):
    """
    Diagonal linear quantum-classical interaction Hamiltonian.

    :math:`H_{nm} = \\delta_{nm}\\sum_{\\xi} \\gamma_{n\\xi} (z_{\\xi} + z_{\\xi}^*)`

    .. rubric:: Keyword Args

    z : ndarray
        complex-valued classical coordinates.

    .. rubric:: Model Constants

    diagonal_linear_coupling : ndarray
        Coupling constants :math:`\\gamma`.

    .. rubric:: Returns

    h_qc : ndarray
        Quantum-classical interaction Hamiltonian.
        ``(batch_size, num_states, num_states)``.
    """
    z = kwargs["z"]
    gamma = model.constants.diagonal_linear_coupling
    return functions.h_qc_diagonal_linear_jit(z, gamma)


def dh_qc_dzc_diagonal_linear(model, parameters, **kwargs):
    """
    Gradient of the diagonal linear quantum-classical interaction Hamiltonian
    in sparse format.

    :math:`[\\partial_{z} H_{qc}]_{\\xi nm} = \\delta_{nm}\\gamma_{n\\xi}`

    .. rubric:: Keyword Args

    z : ndarray
        complex-valued classical coordinates.

    .. rubric:: Model Constants

    diagonal_linear_coupling : ndarray
        Coupling constants :math:`\\gamma`.

    .. rubric:: Returns

    inds : tuple of ndarray
        Indices of the non-zero elements of the gradient.
        ``(batch_index, coordinate_index, row_index, column_index)``.
    mels : ndarray
        Values of the non-zero elements of the gradient.
    shape : tuple
        Shape of the full gradient array.
        ``(batch_size, num_classical_coordinates, num_states, num_states)``.
    """
    z = kwargs["z"]
    batch_size = len(z)
    num_states = model.constants.num_quantum_states
    num_classical_coordinates = model.constants.num_classical_coordinates
    gamma = model.constants.diagonal_linear_coupling
    dh_qc_dzc = np.zeros(
        (num_classical_coordinates, num_states, num_states), dtype=complex
    )
    for i in range(num_states):
        for j in range(num_classical_coordinates):
            dh_qc_dzc[j, i, i] = gamma[i, j]
    dh_qc_dzc = dh_qc_dzc[np.newaxis, :, :, :] + np.zeros(
        (batch_size, num_classical_coordinates, num_states, num_states),
        dtype=complex,
    )
    inds = np.where(dh_qc_dzc != 0)
    mels = dh_qc_dzc[inds]
    shape = np.shape(dh_qc_dzc)
    return inds, mels, shape


def hop_harmonic(model, parameters, **kwargs):
    """
    FSSH hop function for taking the classical coordinates to represent harmonic
    oscillators.

    Determines the shift in the classical coordinates required to conserve energy
    following a hop between quantum states.

    If enough energy is available, the function returns the shift in the classical
    coordinates such that the new classical coordinates are ``z + shift`` and a Boolean
    equaling ``True`` if the hop has occurred. If not enough energy is available,
    the shift becomes zero and the Boolean is ``False``.

    Solves the equation:

    .. math::

        H_{\\mathrm{c}}(z) + \\epsilon_{\\mathrm{initial}} = H_{\\mathrm{c}}(z + \\mathrm{shift}) +
        \\epsilon_{\\mathrm{final}}

    .. rubric:: Keyword Args

    z : ndarray
        Current classical coordinates.
    resc_dir_z : ndarray
        Rescaling directions of :math:`z`.
    eigval_diff : float
        Energy difference between final and initial states.

    .. rubric:: Model Constants

    harmonic_frequency : ndarray
        Harmonic frequency of each classical coordinate.

    .. rubric:: Returns

    shift : ndarray
        Shift in the classical coordinates.
    hop : bool
        Whether the hop has occurred.
    """
    z = kwargs["z"]
    resc_dir_z = kwargs["resc_dir_z"]
    eigval_diff = kwargs["eigval_diff"]
    w = model.constants.harmonic_frequency
    h = model.constants.classical_coordinate_weight
    resc_dir_zc = np.conj(resc_dir_z)
    a_const = 0.25 * (((w**2) / h) - h)
    b_const = 0.25 * (((w**2) / h) + h)
    # Here, akj_z, bkj_z, ckj_z are the coefficients of the quadratic equation
    # akj_z * gamma^2 - bkj_z * gamma + ckj_z = 0.
    akj_z = np.sum(
        2.0 * resc_dir_zc * resc_dir_z * b_const
        - a_const * (resc_dir_z**2 + resc_dir_zc**2)
    )
    bkj_z = 2.0 * np.sum(
        h * z.imag * resc_dir_z.real - (w**2 / h) * z.real * resc_dir_z.imag
    )
    ckj_z = eigval_diff
    disc = bkj_z**2 - 4.0 * akj_z * ckj_z
    if disc >= 0:
        if bkj_z < 0:
            gamma = bkj_z + np.sqrt(disc)
        else:
            gamma = bkj_z - np.sqrt(disc)
        if akj_z == 0:
            gamma = 0
        else:
            gamma = 0.5 * gamma / akj_z
        shift = -1j * gamma * resc_dir_z
        return shift, True
    shift = np.zeros_like(z)
    return shift, False


def hop_free(model, parameters, **kwargs):
    """
    FSSH hop function taking the classical coordinates to represent free particles.

    Determines the shift in the classical coordinates required to conserve energy
    following a hop between quantum states.

    If enough energy is available, the function returns the shift in the classical
    coordinates such that the new classical coordinates are ``z + shift`` and a Boolean
    equaling ``True`` if the hop has occurred. If not enough energy is available,
    the shift becomes zero and the Boolean is ``False``.

    Solves the equation:

    .. math::

        H_{\\mathrm{c}}(z) + \\epsilon_{\\mathrm{initial}} = H_{\\mathrm{c}}(z + \\mathrm{shift}) +
        \\epsilon_{\\mathrm{final}}

    .. rubric:: Keyword Args

    z : ndarray
        Current classical coordinates.
    resc_dir_z : ndarray
        Rescaling directions of :math:`z`.
    eigval_diff : float
        Energy difference between final and initial states.

    .. rubric:: Model Constants

    None

    .. rubric:: Returns

    shift : ndarray
        Shift in the classical coordinates.
    hop : bool
        Whether the hop has occurred.
    """
    z = kwargs["z"]
    resc_dir_z = kwargs["resc_dir_z"]
    eigval_diff = kwargs["eigval_diff"]
    h = model.constants.classical_coordinate_weight
    # Here, akj_z, bkj_z, ckj_z are the coefficients of the quadratic equation
    # akj_z * gamma^2 - bkj_z * gamma + ckj_z = 0.
    f = 1j * 2.0 * resc_dir_z.real
    g = -2.0j * z.imag
    akj_z = np.sum(0.25 * h * f * f)
    bkj_z = -np.sum(0.5 * h * f * g)
    ckj_z = -eigval_diff
    disc = bkj_z**2 - 4.0 * akj_z * ckj_z
    if disc >= 0:
        if bkj_z < 0:
            gamma = bkj_z + np.sqrt(disc)
        else:
            gamma = bkj_z - np.sqrt(disc)
        if akj_z == 0:
            gamma = 0
        else:
            gamma = 0.5 * gamma / akj_z
        shift = -1j * gamma * resc_dir_z
        return shift, True
    shift = np.zeros_like(z)
    return shift, False


def init_classical_boltzmann_harmonic(model, parameters, **kwargs):
    """
    Initialize classical coordinates according to Boltzmann statistics taking the
    classical coordinates to represent harmonic oscillators.


    :math:`P(z) \\propto \\exp(-H_{\\mathrm{c}}/k_{\\mathrm{B}}T)`

    .. rubric:: Keyword Args

    seed : ndarray, int
        Random seeds for each trajectory.

    .. rubric:: Model Constants

    kBT : float
        Thermal quantum.
    harmonic_frequency : ndarray
        Harmonic frequency of each classical coordinate.

    .. rubric:: Returns

    z : ndarray
        complex-valued classical coordinates.
    """
    seed = kwargs["seed"]
    kBT = model.constants.kBT
    w = model.constants.harmonic_frequency
    m = model.constants.classical_coordinate_mass
    h = model.constants.classical_coordinate_weight
    out = np.ascontiguousarray(
        np.zeros((len(seed), model.constants.num_classical_coordinates), dtype=complex)
    )
    # Calculate the standard deviations for q and p.
    std_q = np.sqrt(kBT / (m * (w**2)))
    std_p = np.sqrt(m * kBT)
    for s, seed_value in enumerate(seed):
        np.random.seed(seed_value)
        # Generate random q and p values.
        q = np.random.normal(
            loc=0, scale=std_q, size=model.constants.num_classical_coordinates
        )
        p = np.random.normal(
            loc=0, scale=std_p, size=model.constants.num_classical_coordinates
        )
        # Calculate the complex-valued classical coordinates.
        out[s] = functions.qp_to_z(q, p, m, h)
    return out


def init_classical_wigner_harmonic(model, parameters, **kwargs):
    """
    Initialize classical coordinates according to the Wigner distribution of the ground
    state of a harmonic oscillator.

    .. rubric:: Keyword Args

    seed : ndarray, int
        Random seeds for each trajectory.

    .. rubric:: Model Constants

    kBT : float
        Thermal quantum.
    harmonic_frequency : ndarray
        Harmonic frequency of each classical coordinate.

    .. rubric:: Returns

    z : ndarray
        complex-valued classical coordinates.
    """
    seed = kwargs["seed"]
    w = model.constants.harmonic_frequency
    m = model.constants.classical_coordinate_mass
    h = model.constants.classical_coordinate_weight
    kBT = model.constants.kBT
    out = np.zeros(
        (len(seed), model.constants.num_classical_coordinates), dtype=complex
    )
    # Calculate the standard deviations for q and p.
    if kBT > 0:
        std_q = np.sqrt(0.5 / (w * m * np.tanh(0.5 * w / kBT)))
        std_p = np.sqrt(0.5 * m * w / np.tanh(0.5 * w / kBT))
    else:
        std_q = np.sqrt(0.5 / (w * m))
        std_p = np.sqrt(0.5 * m * w)
    for s, seed_value in enumerate(seed):
        np.random.seed(seed_value)
        # Generate random q and p values.
        q = np.random.normal(
            loc=0, scale=std_q, size=model.constants.num_classical_coordinates
        )
        p = np.random.normal(
            loc=0, scale=std_p, size=model.constants.num_classical_coordinates
        )
        # Calculate the complex-valued classical coordinates.
        out[s] = functions.qp_to_z(q, p, m, h)
    return out


def init_classical_definite_position_momentum(model, parameters, **kwargs):
    """
    Initialize classical coordinates with definite position and momentum.

    .. rubric:: Keyword Args

    seed : ndarray, int
        Random seeds for each trajectory.

    .. rubric:: Model Constants

    init_position : ndarray
        Initial position of the classical coordinates.
    init_momentum : ndarray
        Initial momentum of the classical coordinates.

    .. rubric:: Returns

    z : ndarray
        complex-valued classical coordinates.
    """
    seed = kwargs["seed"]
    q = model.constants.init_position
    p = model.constants.init_momentum
    m = model.constants.classical_coordinate_mass
    h = model.constants.classical_coordinate_weight
    z = np.zeros((len(seed), model.constants.num_classical_coordinates), dtype=complex)
    for s, seed_value in enumerate(seed):
        np.random.seed(seed_value)
        z[s] = functions.qp_to_z(q, p, m, h)
    return z


def init_classical_wigner_coherent_state(model, parameters, **kwargs):
    """
    Initialize classical coordinates according to the Wigner distribution of a coherent
    state of a harmonic oscillator.

    :math:`\\vert a\\rangle = \\exp(a\\hat{b}^{\\dagger} - a^{*}\\hat{b})\\vert 0\\rangle`

    where :math:`a` is the complex displacement parameter of the coherent state. The Wigner
    distribution is given by

    :math:`P(z) \\propto \\exp(-2\\vert(z - a)\\vert^{2})`.

    .. rubric:: Keyword Args

    seed : ndarray, int
        Random seeds for each trajectory.

    .. rubric:: Model Constants

    coherent_state_displacement : ndarray
        Complex displacement parameter of the coherent state.
    harmonic_frequency : ndarray
        Harmonic frequency of each classical coordinate.

    .. rubric:: Returns

    z : ndarray
        complex-valued classical coordinates.
    """
    seed = kwargs["seed"]
    a = model.constants.coherent_state_displacement
    w = model.constants.harmonic_frequency
    m = model.constants.classical_coordinate_mass
    h = model.constants.classical_coordinate_weight
    out = np.zeros(
        (len(seed), model.constants.num_classical_coordinates), dtype=complex
    )
    # Calculate the standard deviations for q and p.
    std_q = np.sqrt(0.5 / (w * m))
    std_p = np.sqrt(0.5 * m * w)
    mu_q = np.sqrt(2.0 / (m * w)) * np.real(a)
    mu_p = np.sqrt(2.0 * m * w) * np.imag(a)
    for s, seed_value in enumerate(seed):
        np.random.seed(seed_value)
        # Generate random q and p values.
        q = np.random.normal(
            loc=mu_q, scale=std_q, size=model.constants.num_classical_coordinates
        )
        p = np.random.normal(
            loc=mu_p, scale=std_p, size=model.constants.num_classical_coordinates
        )
        # Calculate the z coordinate.
        z = functions.qp_to_z(q, p, m, h)
        out[s] = z
    return out


def rescaling_direction_random(model, parameters, **kwargs):
    """
    Random rescaling direction function.

    This function returns a random array for the rescaling direction.
    It is only included for use in code tests.

    Note that this is not a vectorized ingredient, as it is only called on
    the per-trajectory level.

    .. rubric:: Keyword Args

    z_traj : ndarray
        Current classical coordinates in the trajectory being rescaled.
    init_state_ind : int
        Index of the initial quantum state.
    final_state_ind : int
        Index of the final quantum state.

    .. rubric:: Model Constants

    None

    .. rubric:: Returns

    resc_dir_z : ndarray
        Direction in which to rescale coordinates.
    """
    z_traj = kwargs["z_traj"]
    init_state_ind = kwargs["init_state_ind"]
    final_state_ind = kwargs["final_state_ind"]
    return np.random.normal(size=z_traj.shape)


def gauge_field_force_zero(model, parameters, **kwargs):
    """
    Gauge field force function.

    This function returns a zero array for the gauge field force.
    It is only included for use in code tests.

    .. rubric:: Keyword Args

    z : ndarray
        Current classical coordinates.
    state_ind : int
        Index of the state for which the gauge field force is calculated.


    .. rubric:: Model Constants

    None

    .. rubric:: Returns

    gauge_force : ndarray
        Gauge field force.
    """
    z = kwargs["z"]
    state_ind = kwargs["state_ind"]
    return np.zeros_like(z)


def ab_initio_property_calculator(model, parameters, **kwargs):
    """Dispatch ab initio property requests to the selected calculator.

    The ``calculator`` model constant selects ``qchem`` (the default) or
    ``pyscf``. Custom calculator ingredients can still replace this dispatcher.
    """
    calculator = model.constants.get("calculator", "qchem")
    if calculator == "qchem":
        return ab_initio_property_calculator_qchem(model, parameters, **kwargs)
    if calculator == "pyscf":
        return ab_initio_property_calculator_pyscf(model, parameters, **kwargs)
    raise ValueError("calculator must be 'qchem' or 'pyscf'.")


def _slice_property_argument(argument, traj_ind):
    """Extract batched property arguments while preserving opaque snapshots."""
    if isinstance(argument, np.ndarray):
        return copy.deepcopy(argument[traj_ind])
    if isinstance(argument, dict):
        return {
            key: _slice_property_argument(value, traj_ind)
            for key, value in argument.items()
        }
    return copy.deepcopy(argument)


def _calculator_config_signature(value):
    """Make nested calculator configuration comparable without array equality."""
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return (value.shape, _calculator_config_signature(value.tolist()))
        return (value.shape, value.dtype.str, value.tobytes())
    if isinstance(value, dict):
        return tuple(
            (key, _calculator_config_signature(value[key]))
            for key in sorted(value, key=repr)
        )
    if isinstance(value, (tuple, list)):
        return tuple(_calculator_config_signature(item) for item in value)
    return value


@functions.vectorize_ingredient
def ab_initio_property_calculator_pyscf(model, parameters, **kwargs):
    """Calculate ab initio properties with one cached PySCF interface per trajectory."""
    if DISABLE_PYSCF:
        raise ImportError(
            "The PySCF calculator requires PySCF. "
            "Install it with `pip install qclab[pyscf]`."
        )
    traj_ind = kwargs["traj_ind"]
    cache_traj_ind = kwargs.get("cache_traj_ind", traj_ind)
    constants = model.constants
    property_dict = kwargs["property_dict"]
    properties = {name: None for name in property_dict}
    active_properties = {}

    num_coordinates = constants.num_classical_coordinates
    masses = constants.classical_coordinate_mass
    weights = constants.classical_coordinate_weight
    atom_positions = None

    for property_name, property_args in property_dict.items():
        arguments = _slice_property_argument(property_args, traj_ind) or {}
        if not arguments.get("calc_property", True):
            continue

        arguments = copy.deepcopy(arguments)
        if property_name == "gradient":
            # The PySCF interface expects this key even when all states are requested.
            arguments.setdefault("state_inds_gradient", None)
        z = arguments.get("z")

        if z is not None:
            if np.shape(z) != (num_coordinates,):
                raise ValueError(
                    "Property coordinates must have one value per classical coordinate."
                )

            positions = np.asarray(
                functions.z_to_q(z, masses, weights)
            ).reshape(-1, 3)

            # PySCF nuclear coordinates must be real.
            if np.iscomplexobj(positions):
                if not np.allclose(positions.imag, 0.0):
                    raise ValueError("Converted atom positions must be real.")
                positions = positions.real

            positions = np.asarray(positions, dtype=float)
            if not np.all(np.isfinite(positions)):
                raise ValueError("Property atom positions must be finite.")

            if atom_positions is None:
                atom_positions = positions
            elif not np.allclose(positions, atom_positions):
                raise ValueError(
                    "All properties in one PySCF request must use the same geometry."
                )

        if property_name == "wf_overlaps":
            z_previous = arguments.get("z_previous")
            if z_previous is not None:
                if np.shape(z_previous) != (num_coordinates,):
                    raise ValueError("Previous property coordinates have the wrong shape.")
                arguments["atom_positions_previous"] = np.asarray(
                    functions.z_to_q(z_previous, masses, weights)
                ).reshape(-1, 3)

        active_properties[property_name] = arguments

    if not active_properties:
        return properties

    if atom_positions is None:
        atom_positions = np.asarray(constants.atom_positions, dtype=float).reshape(-1, 3)

    if len(atom_positions) != len(constants.atom_names):
        raise ValueError("The geometry and atom_names have different atom counts.")

    calculator_args = copy.deepcopy(constants.calculator_args)
    for name in ("atom_positions", "atom_masses", "atom_names"):
        calculator_args.pop(name, None)

    signature = _calculator_config_signature(
        {
            "calculator_args": calculator_args,
            "atom_names": constants.atom_names,
            "atom_masses": constants.atom_masses,
            "num_quantum_states": constants.num_quantum_states,
        }
    )

    cache = parameters.setdefault("_pyscf_calculators", {})
    cached = cache.get(cache_traj_ind)

    # Validation of number of quantum states.
    _validate_state_capacity(constants.num_quantum_states, calculator_args.get("nroots"), "PySCF")
    if cached is None or cached["signature"] != signature:
        calculator = PySCFInterface(
            atom_masses=constants.atom_masses,
            atom_names=constants.atom_names,
            num_quantum_states=constants.num_quantum_states,
            **calculator_args,
        )
        cache[cache_traj_ind] = {
            "signature": signature,
            "calculator": calculator,
        }
    else:
        calculator = cached["calculator"]

    try:
        # This interface method must update the molecule to atom_positions.
        if hasattr(calculator, "results"):
            calculator.results = {}

        returned = calculator.compute(atom_positions,active_properties)

        if isinstance(returned, dict):
            calculated = returned
        else:
            calculated = getattr(calculator, "results", None)

        if not isinstance(calculated, dict):
            raise RuntimeError(
                "The PySCF interface must return a results dictionary "
                "or populate calculator.results."
            )

        # Like the Q-Chem wrapper, place requested gradients at their state indices.
        if calculated.get("gradient") is not None:
            state_inds_gradient = active_properties["gradient"]["state_inds_gradient"]
            if state_inds_gradient is None:
                state_inds_gradient = range(constants.num_quantum_states)
            elif isinstance(state_inds_gradient, (int, np.integer)):
                state_inds_gradient = [int(state_inds_gradient)]

            selected_gradient = np.asarray(calculated["gradient"])
            expected_shape = (len(constants.atom_names), 3, len(state_inds_gradient))
            if selected_gradient.shape != expected_shape:
                raise RuntimeError(
                    "PySCF gradient has shape %s; expected %s."
                    % (selected_gradient.shape, expected_shape)
                )

            gradient = np.zeros(
                (len(constants.atom_names), 3, constants.num_quantum_states),
                dtype=selected_gradient.dtype,
            )
            for ind, state_ind in enumerate(state_inds_gradient):
                gradient[:, :, state_ind] = selected_gradient[:, :, ind]
            calculated["gradient"] = gradient

        properties.update(calculated)

    except RuntimeError as error:
        seeds = parameters.get("seed")
        seed_context = (
            ", seed %s" % seeds[cache_traj_ind]
            if seeds is not None
            and 0 <= cache_traj_ind < len(seeds)
            else ""
        )
        raise RuntimeError(
            "PySCF calculation failed for trajectory %s%s at atom_positions=%s: %s"
            % (
                cache_traj_ind,
                seed_context,
                np.array2string(atom_positions, precision=10, separator=","),
                error,
            )
        ) from error

    return properties

@functions.vectorize_ingredient
def ab_initio_property_calculator_qchem(model, parameters, **kwargs):
    """
    Ab initio property calculator for Q-Chem.

    """
    property_dict = kwargs["property_dict"]
    traj_ind = kwargs["traj_ind"]
    properties = {}
    num_classical_coordinates = model.constants.num_classical_coordinates
    num_quantum_states = model.constants.num_quantum_states
    m = model.constants.classical_coordinate_mass
    h = model.constants.classical_coordinate_weight
    atom_names = model.constants.atom_names
    atom_masses = model.constants.atom_masses
    atom_positions = model.constants.atom_positions
    calculator_args = copy.deepcopy(model.constants.calculator_args)
    qchem_gs_args = calculator_args.pop("qchem_gs_args", {})
    qchem_es_args = calculator_args.pop("qchem_es_args", {})
    calculator_args = {**qchem_gs_args, **qchem_es_args, **calculator_args}
    calculator_args.setdefault("num_quantum_states", num_quantum_states)
    # Validation of number of quantum states.
    _validate_state_capacity(num_quantum_states, calculator_args.get("nroots"), "Q-Chem")
    # Nested single-trajectory requests retain their original batch identity.
    cache_traj_ind = kwargs.get("cache_traj_ind", traj_ind)
    file_label = str(parameters["seed"][cache_traj_ind])

    new_property_dict = copy.deepcopy(property_dict)
    properties = {}
    for property in property_dict.keys():
        property_args = copy.deepcopy(property_dict[property])
        for arg_key in property_args.keys():
            if type(property_args[arg_key]) is np.ndarray:
                property_args[arg_key] = property_args[arg_key][traj_ind]
        if property_args.get("z") is not None:
            # Update nuclear configuration if z is provided.
            # Assumes all z are the same.
            z = property_args["z"]
            q = functions.z_to_q(z, m, h)
            atom_positions = q.reshape((num_classical_coordinates // 3, 3))
        if property == "wf_overlaps" and property_args.get("z_previous") is not None:
            # Update previous nuclear configuration if z_previous is provided.
            # Assumes all z_previous are the same.
            z_previous = property_args["z_previous"]
            q_previous = functions.z_to_q(z_previous, m, h)
            atom_positions_previous = q_previous.reshape(
                (num_classical_coordinates // 3, 3)
            )
            property_args["atom_positions_previous"] = atom_positions_previous
        calc_property = True
        if "calc_property" in property_args:
            calc_property = property_args["calc_property"]
        new_property_dict[property] = property_args
        if not(calc_property):
            # Delete the entry if we are to skip that property.
            del new_property_dict[property]
        properties[property] = None
    if len(new_property_dict.keys()) > 0:
        calc = QChemInterface(
            atom_masses=atom_masses,
            atom_names=atom_names,
            label="qchem_job_" + file_label,
            folder_scratch="qclab_job_" + file_label,
            **calculator_args,
        )
        calc.compute(atom_positions, new_property_dict)
        # Anything not calculated gets overwritten with the result.
        properties = {**properties, **calc.results}
        if calc.results.get("gradient") is not None:
            state_inds_gradient = new_property_dict["gradient"].get("state_inds_gradient")
            if isinstance(state_inds_gradient, (int, np.integer)):
                state_inds_gradient = [state_inds_gradient]
            if state_inds_gradient is None:
                state_inds_gradient = np.arange(num_quantum_states, dtype=int)
            gradient = np.zeros((num_classical_coordinates // 3, 3, num_quantum_states))
            if state_inds_gradient is None:
                state_inds_gradient = np.arange(num_quantum_states, dtype=int)
            ind = 0
            for state_ind in state_inds_gradient:
                gradient[:, :, state_ind] = calc.results["gradient"][:, :, ind]
                ind += 1
            properties["gradient"] = gradient
    return properties


def _validate_state_capacity(num_quantum_states, nroots, calculator_name):
    if nroots is None:
        raise ValueError(f"{calculator_name} requires nroots to be set.")

    if (
        isinstance(nroots, bool)
        or not isinstance(nroots, (int, np.integer))
        or nroots < 1
    ):
        raise ValueError("nroots must be a positive integer.")
    
    available_states = int(nroots) + 1

    if num_quantum_states > available_states:
        raise ValueError(
            f"{calculator_name} can provide at most {available_states} states "
            f"with nroots={nroots}, but num_quantum_states="
            f"{num_quantum_states}."
        )