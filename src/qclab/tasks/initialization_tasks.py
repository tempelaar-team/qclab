"""
This module contains the tasks that initialize quantities in the state and parameters
objects.

These are typically used in the initialization recipe of the Algorithm object.
"""

import logging
import numpy as np
import copy
from qclab import functions, Simulation
import qclab.numerical_constants as numerical_constants

logger = logging.getLogger(__name__)


def initialize_variable_objects(sim: Simulation, state: dict, parameters: dict):
    """
    Populates the State object with non-private variables in ``sim.initial_state``, and an empty
    dictionary for storing output quantities.

    For any non-private (i.e., not beginning with "_") ndarray in ``sim.initial_state``,
    a new array is created in ``state`` with shape ``(batch_size, *original_shape)`` where
    ``original_shape`` is the shape of the array in ``sim.initial_state``.
    The new array is initialized by copying the original array into each slice along the first axis.

    Reads
    -----
    sim.initial_state[name]: ndarray of shape original_shape with dtype=original_dtype
        Any ndarray in initial_state that does not have a key beginning with "_".

    Writes
    ------
    state[name]: ndarray of shape (B, *original_shape) and dtype=original_dtype
        Corresponding ndarray with a shape expanded over a new trajecgtory index.
    state["output_dict"]: dict
        Dictionary to store output quantities during a simulation.

    Notes
    -----
    * B = sim.settings.batch_size
    """
    for name in sim.initial_state.keys():
        obj = sim.initial_state[name]
        if isinstance(obj, np.ndarray) and name[0] != "_":
            initial_shape = np.shape(obj)
            new_obj = np.ascontiguousarray(
                np.zeros((sim.settings.batch_size, *initial_shape), dtype=obj.dtype)
                + obj[np.newaxis]
            )
            logger.info(
                "Initializing state variable %s with shape %s.", name, new_obj.shape
            )
            state[name] = new_obj
        elif name[0] != "_":
            logger.warning(
                "Variable %s in sim.initial_state is not a numpy.ndarray, "
                "skipping initialization in state variable object.",
                name,
            )
    state["output_dict"] = {}
    return state, parameters


def initialize_norm_factor(
    sim: Simulation,
    state: dict,
    parameters: dict,
    norm_factor_name: str = "norm_factor",
):
    """
    Assigns the normalization factor to the State object.

    When collected values are summed in the Data object the normalization factor
    is used to normalize the sum to a trajectory average. In all algorithms in
    QC Lab this is equivalent to the batch size.

    Optional Keyword Arguments
    --------------------------
    norm_factor_name:
        Name of the normalization factor in the State object.

    Writes
    ------
    state[norm_factor_name]:
        Normalization factor for trajectory averages.
    """
    state[norm_factor_name] = sim.settings.batch_size
    return state, parameters


def initialize_branch_seeds(
    sim: Simulation,
    state: dict,
    parameters: dict,
    seed_name: str = "seed",
    branch_ind_name: str = "branch_ind",
):
    """
    Distributes random seeds over branches for deterministic surface hopping.

    This is done by first assuming that the number of branches is equal to the number of quantum states.
    Then, a branch index is created which gives the branch index of each seed in the batch.
    Then a new set of seeds is created by floor dividing the original seeds by the number
    of branches so that the seeds corresponding to different branches within the same
    trajectory are the same.

    Notably, this leads to the number of unique classical initial conditions
    being equal to the number of trajectories divided by the number of
    branches in deterministic surface hopping.

    Optional Keyword Arguments
    --------------------------
    seed_name:
        Name of seed array in State object.
    branch_ind_name:
        Name of the branch index array in ``state``.

    Reads
    -----
    state[seed_name]: ndarray of shape (B,), dtype=int
        Seed for each trajectory.

    Writes
    ------
    state[seed_name]
        Seed for each trajectory remapped for the number of branches.
    state[branch_ind_name]
        Branch index for each trajectory.

    Notes
    -----
    * B = sim.settings.batch_size
    """
    # First ensure that the number of branches is correct.
    if sim.algorithm.settings.fssh_deterministic:
        num_branches = sim.model.constants.num_quantum_states
    else:
        num_branches = 1
    batch_size = sim.settings.batch_size

    if batch_size % num_branches != 0:
        logger.error(
            "Batch size must be an integer multiple of sim.model.constants.num_quantum_states"
        )
        raise ValueError(
            "Batch size must be an integer multiple of sim.model.constants.num_quantum_states"
        )

    # Next, determine the number of trajectories that have been run by assuming that
    # the minimum seed in the current batch of seeds is the number of trajectories
    # that have been run modulo num_branches.
    orig_seed = state[seed_name]
    # Now construct a branch index for each trajectory in the expanded batch.
    state[branch_ind_name] = np.tile(
        np.arange(num_branches), batch_size // num_branches
    )
    # Now generate the new seeds for each trajectory in the expanded batch.
    new_seeds = orig_seed // num_branches
    state[seed_name] = new_seeds
    return state, parameters


def initialize_z_mcmc(
    sim: Simulation,
    state: dict,
    parameters: dict,
    seed_name: str = "seed",
    z_name: str = "z",
):
    """
    Initializes :ref:`complex-valued classical coordinates <coordinates>` according to Boltzmann statistics using Markov
    Chain Monte Carlo with a Metropolis-Hastings algorithm.

    The algorithm has two modes, separable and non-separable. In the separable
    mode, each classical coordinate is evolved as an independent random walker.
    In the non-separable mode, the full classical coordinate vector is evolved as a
    single random walker. The separable mode converges much faster but assumes that
    the classical Hamiltonian can be written as a sum of independent terms depending
    on each classical coordinate.

    Optional Keyword Arguments
    --------------------------
    seed_name:
        Name of seed array in State object.
    z_name:
        Name of destination attribute in ``state``.

    Constants and Settings
    ----------------------
    sim.model.constants.mcmc_burn_in_size: int, default: 1000
        Burn-in step count.
    sim.model.constants.mcmc_sample_size: int, default: 10000
        Number of retained samples.
    sim.model.constants.mcmc_std: float, default: 1.0
        Sampling standard deviation.
    sim.model.constants.mcmc_init_z: ndarray, default: random sample generated by ``functions.gen_sample_gaussian``
        Initial value of the coordinate at the outset of sampling.
    sim.model.constants.kBT: float
        Thermal energy.

    Ingredients
    -----------
    h_c:
        Classical Hamiltonian.

    Reads
    -----
    state[seed_name]: ndarray of shape (B,), dtype=int
        Seed for each trajectory.

    Writes
    ------
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Classical coordinate in each trajectory.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    """
    seed = state[seed_name]
    burn_in_size = sim.model.constants.get("mcmc_burn_in_size", 1000)
    sample_size = sim.model.constants.get("mcmc_sample_size", 10000)
    mcmc_h_c_separable = sim.model.constants.get("mcmc_h_c_separable", True)
    burn_in_seeds = np.arange(burn_in_size)
    sample_seeds = np.arange(sample_size)
    save_inds = np.zeros(len(seed), dtype=int)
    out_tmp = np.zeros(
        (sample_size, sim.model.constants.num_classical_coordinates), dtype=complex
    )
    for s, seed_s in enumerate(seed):
        np.random.seed(seed_s)
        save_inds[s] = np.random.randint(0, sample_size)
    mcmc_z_initial, _ = functions.gen_sample_gaussian(
        sim.model.constants, z_initial=None, seed=0, separable=False
    )
    sample = sim.model.constants.get("mcmc_initial_z", mcmc_z_initial)
    h_c, _ = sim.model.get("h_c")
    if mcmc_h_c_separable:
        for s, seed_s in enumerate(burn_in_seeds):
            previous_sample = np.copy(sample)
            previous_z = np.diag(previous_sample)
            previous_energy = h_c(
                sim.model, parameters, z=previous_z, batch_size=len(previous_z)
            )
            proposed_sample, rand = functions.gen_sample_gaussian(
                sim.model.constants,
                z_initial=previous_sample,
                seed=seed_s,
                separable=True,
            )
            new_z = np.diag(proposed_sample)
            new_energy = h_c(sim.model, parameters, z=new_z, batch_size=len(new_z))
            thresh = np.minimum(
                np.ones(sim.model.constants.num_classical_coordinates),
                np.exp(-(new_energy - previous_energy) / sim.model.constants.kBT),
            )
            sample[rand < thresh] = proposed_sample[rand < thresh]
        for s, seed_s in enumerate(sample_seeds):
            previous_sample = np.copy(sample)
            previous_z = np.diag(previous_sample)
            previous_energy = h_c(
                sim.model, parameters, z=previous_z, batch_size=len(previous_z)
            )
            proposed_sample, rand = functions.gen_sample_gaussian(
                sim.model.constants,
                z_initial=previous_sample,
                seed=seed_s,
                separable=True,
            )
            new_z = np.diag(proposed_sample)
            new_energy = h_c(sim.model, parameters, z=new_z, batch_size=len(new_z))
            thresh = np.minimum(
                np.ones(sim.model.constants.num_classical_coordinates),
                np.exp(-(new_energy - previous_energy) / sim.model.constants.kBT),
            )
            sample[rand < thresh] = proposed_sample[rand < thresh]
            out_tmp[s] = sample
            state[z_name] = out_tmp[save_inds]
    else:
        # If not separable, do the full MCMC.
        for s, seed_s in enumerate(burn_in_seeds):
            previous_sample = np.copy(sample)
            previous_energy = h_c(
                sim.model,
                parameters,
                z=previous_sample,
                batch_size=len(previous_sample),
            )
            proposed_sample, rand = functions.gen_sample_gaussian(
                sim.model.constants,
                z_initial=previous_sample,
                seed=seed_s,
                separable=False,
            )
            new_energy = h_c(
                sim.model,
                parameters,
                z=proposed_sample,
                batch_size=len(proposed_sample),
            )
            thresh = min(
                1, np.exp(-(new_energy - previous_energy) / sim.model.constants.kBT)
            )
            if rand < thresh:
                sample = proposed_sample
        for s, seed_s in enumerate(sample_seeds):
            previous_sample = np.copy(sample)
            previous_energy = h_c(
                sim.model,
                parameters,
                z=previous_sample,
                batch_size=len(previous_sample),
            )
            proposed_sample, rand = functions.gen_sample_gaussian(
                sim.model.constants,
                z_initial=previous_sample,
                seed=seed_s,
                separable=False,
            )
            new_energy = h_c(
                sim.model,
                parameters,
                z=proposed_sample,
                batch_size=len(proposed_sample),
            )
            thresh = min(
                1, np.exp(-(new_energy - previous_energy) / sim.model.constants.kBT)
            )
            if rand < thresh:
                sample = proposed_sample
            out_tmp[s] = sample
        state[z_name] = out_tmp[save_inds]
    return state, parameters


def initialize_z(
    sim: Simulation,
    state: dict,
    parameters: dict,
    seed_name: str = "seed",
    z_name: str = "z",
):
    """
    Initializes the classical coordinate by using the init_classical function from the
    Model object.

    Optional Keyword Arguments
    --------------------------
    seed_name:
        Name of seed array in State object.
    z_name:
        Name of classical coordinate in State object.

    Ingredients
    -----------
    init_classical:
        Classical coordinate initialization.

    Reads
    -----
    state[seed_name]: ndarray of shape (B,), dtype=int
        Seed in each trajectory.

    Writes
    ------
    state[z_name] : ndarray of shape (B, C), dtype=complex128
        Initialized classical coordinates.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    """
    seed = state[seed_name]
    init_classical, has_init_classical = sim.model.get("init_classical")
    if has_init_classical:
        state[z_name] = init_classical(sim.model, parameters, seed=seed)
    else:
        state, parameters = initialize_z_mcmc(
            sim, state, parameters, seed_name=seed_name, z_name=z_name
        )
    return state, parameters


def copy_in_state(
    sim: Simulation, state: dict, parameters: dict, orig_name: str, copy_name: str
):
    """
    Creates a copy of a variable in the State object with a new name.


    Optional Keyword Arguments
    --------------------------
    orig_name:
        Name of the original in the State object.
    copy_name:
        Name of the copy in the State object.

    Reads
    -----
    state[orig_name]:
        Object to be copied.

    Writes
    ------
    state[copy_name]:
        Copy of object.
    """
    if orig_name in state.keys():
        state[copy_name] = copy.copy(state[orig_name])
    return state, parameters


def copy_in_parameters(
    sim: Simulation, state: dict, parameters: dict, orig_name: str, copy_name: str
):
    """
    Creates a copy of a variable in the Parameters object with a new name.


    Optional Keyword Arguments
    --------------------------
    orig_name:
        Name of the original in the Parameters object.
    copy_name:
        Name of the copy in the Parameters object.

    Reads
    -----
    parameters[orig_name]:
        Object to be copied.

    Writes
    ------
    parameters[copy_name]:
        Copy of object.
    """
    parameters[copy_name] = copy.copy(parameters[orig_name])
    return state, parameters


def copy_to_parameters(
    sim: Simulation,
    state: dict,
    parameters: dict,
    state_name: str,
    parameters_name: str,
):
    """
    Copies an object from the State object to the Parameters object.

    Optional Keyword Arguments
    --------------------------
    state_name:
        Name of the object in the State object.
    parameters_name:
        Name of the object in the Parameters object.

    Reads
    -----
    state[state_name]:
        Object to be copied.

    Writes
    ------
    parameters[parameters_name]:
        Copy of object.
    """
    parameters[parameters_name] = copy.copy(state[state_name])
    return state, parameters


def initialize_active_surface(
    sim: Simulation,
    state: dict,
    parameters: dict,
    act_surf_ind_0_name: str = "act_surf_ind_0",
    act_surf_ind_name: str = "act_surf_ind",
    act_surf_name: str = "act_surf",
    init_act_surf_rand_vals_name: str = "init_act_surf_rand_vals",
    wf_adb_name: str = "wf_adb",
):
    """
    Initializes the active surface, active surface index, and initial active
    surface index for FSSH.

    If ``fssh_deterministic=True`` it will set the initial active surface index
    to be the same as the branch index and assert that the number of branches is
    equal to the number of quantum states.

    If ``fssh_deterministic=False`` it will stochastically sample the active
    surface from the density corresponding to the initial quantum wavefunction
    in the adiabatic basis.

    Optional Keyword Arguments
    --------------------------
    act_surf_ind_0_name:
        Name of the initial active surface index in the State object.
    act_surf_ind_name:
        Name of the active surface index in the State object.
    act_surf_name:
        Name of the active surface in the State object.
    init_act_surf_rand_vals_name: str, default:
        Name of the random numbers for active surface initialization in FSSH.
    wf_adb_name: str, default:
        Name of the adiabatic wavefunction in the State object.

    Constants and Settings
    ----------------------
    sim.algorithm.settings.fssh_deterministic: Bool
        Boolean indicating if the FSSH simulation is deterministic.

    Reads
    -----
    state[wf_adb_name]: ndarray of shape (B, N), dtype=complex128
        Wavefunction coefficients in the adiabatic basis.

    Writes
    ------
    state[act_surf_ind_0_name]: ndarray of shape (B,), dtype=int
        Active surface index at the start of the simulation.
    state[act_surf_ind_name]: ndarray of shape (B,), dtype=int
        Active surface index.
    state[act_surf_name]: ndarray of shape (B, N), dtype=int
        Active surface vector in adiabatic basis: 1 if active 0 if not.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    wf_adb = state[wf_adb_name]
    init_act_surf_rand_vals = state[init_act_surf_rand_vals_name]
    if sim.algorithm.settings.fssh_deterministic:
        num_branches = sim.model.constants.num_quantum_states
    else:
        num_branches = 1
    num_states = sim.model.constants.num_quantum_states
    num_trajs = sim.settings.batch_size // num_branches
    if sim.algorithm.settings.fssh_deterministic:
        act_surf_ind_0 = np.tile(np.arange(num_branches, dtype=int), (num_trajs, 1))
    else:
        cumulative_pops = np.cumsum(
            np.real(np.abs(wf_adb.reshape((num_trajs, num_branches, num_states))) ** 2),
            axis=-1,
        )
        act_surf_ind_0 = np.argmax(
            cumulative_pops > init_act_surf_rand_vals[:, :, np.newaxis], axis=-1
        ).astype(int)
    act_surf_ind_0 = act_surf_ind_0.reshape(-1)
    state[act_surf_ind_0_name] = np.copy(act_surf_ind_0)
    state[act_surf_ind_name] = np.copy(act_surf_ind_0)
    act_surf = np.zeros((num_trajs * num_branches, num_states), dtype=int)
    traj_inds = np.repeat(np.arange(num_trajs), num_branches)
    branch_inds = np.tile(np.arange(num_branches), num_trajs)
    traj_branch_ind = traj_inds * num_branches + branch_inds
    act_surf[traj_branch_ind, act_surf_ind_0] = 1
    state[act_surf_name] = act_surf
    return state, parameters


def initialize_random_values_fssh(
    sim: Simulation,
    state: dict,
    parameters: dict,
    hop_prob_rand_vals_name: str = "hop_prob_rand_vals",
    init_act_surf_rand_vals_name: str = "init_act_surf_rand_vals",
    seed_name: str = "seed",
):
    """
    Initializes a set of random numbers using the trajectory seeds for FSSH.

    .. rubric:: Required Constants

    None

    Optional Keyword Arguments
    --------------------------
    hop_prob_rand_vals_name:
        Name of the random numbers for hop decisions in the State object.
    init_act_surf_rand_vals_name:
        Name of the random numbers for active surface initialization in FSSH.
    seed_name:
        Name of seed array in State object.

    Constants and Settings
    ----------------------
    sim.algorithm.settings.fssh_deterministic: Bool
        Boolean indicating if the FSSH simulation is deterministic.

    Reads
    -----
    state[seed_name]

    Writes
    ------
    state[hop_prob_rand_vals_name]: ndarray of shape (B//b, t), dtype=float64
        Random numbers for hop decisions.
    state[init_act_surf_rand_vals_name]
        Random numbers for active surface selection in stochastic FSSH.

    Notes
    -----
    * B = sim.settings.batch_size
    * b = sim.model.constants.num_quantum_states if fssh_deterministic == True, b = 1 otherwise.
    * t is the number of update timesteps.
    """
    seed = state[seed_name]
    if sim.algorithm.settings.fssh_deterministic:
        num_branches = sim.model.constants.num_quantum_states
    else:
        num_branches = 1
    num_trajs = sim.settings.batch_size // num_branches
    hop_prob_rand_vals = np.zeros((num_trajs, len(sim.settings.t_update)))
    init_act_surf_rand_vals = np.zeros((num_trajs, num_branches))
    for nt in range(num_trajs):
        np.random.seed(seed[int(nt * num_branches)])
        hop_prob_rand_vals[nt] = np.random.rand(len(sim.settings.t_update))
        init_act_surf_rand_vals[nt] = np.random.rand(num_branches)
    state[hop_prob_rand_vals_name] = hop_prob_rand_vals
    state[init_act_surf_rand_vals_name] = init_act_surf_rand_vals
    return state, parameters


def initialize_dm_adb_0_fssh(
    sim: Simulation,
    state: dict,
    parameters: dict,
    dm_adb_0_name: str = "dm_adb_0",
    wf_adb_name: str = "wf_adb",
):
    """
    Initializes the initial adiabatic density matrix for FSSH.

    Optional Keyword Arguments
    --------------------------
    dm_adb_0_name:
        Name of the initial adiabatic density matrix in the State object.
    wf_adb_name:
        Name of the adiabatic wavefunction in the State object.

    Reads
    -----
    state[wf_adb_name]: ndarray of shape (B, N), dtype=complex128
        Wavefunction coefficients in the adiabatic basis.


    Writes
    ------
    state[dm_adb_0_name]: ndarray of shape (B, N, N), dtype=complex128
        Initial density matrix in the adiabatic basis.


    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    wf_adb = state[wf_adb_name]
    state[dm_adb_0_name] = np.einsum(
        "ti,tj->tij",
        wf_adb,
        np.conj(wf_adb),
        optimize="greedy",
    )
    return state, parameters


def initialize_phase_adb(
    sim: Simulation,
    state: dict,
    parameters: dict,
    phase_adb_name: str = "phase_adb",
):
    """
    Initializes the accumulated phase of each adiabatic state to zero.

    Optional Keyword Arguments
    --------------------------
    phase_adb_name:
        Name of the accumulated phases in the State object.

    Constants and Settings
    ----------------------
    sim.model.constants.num_quantum_states: int
        Number of quantum states.

    Writes
    ------
    state[phase_adb_name]: ndarray of shape (B, N), dtype=float64
        Accumulated phase of each adiabatic state.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    state[phase_adb_name] = np.zeros(
        (sim.settings.batch_size, sim.model.constants.num_quantum_states)
    )
    return state, parameters


def initialize_eigvecs_branch_pair(
    sim: Simulation,
    state: dict,
    parameters: dict,
    eigvecs_name: str = "eigvecs",
    eigvecs_branch_pair_name: str = "eigvecs_branch_pair",
):
    """
    Initializes the eigenvectors of each branch pair.

    All branches of a trajectory share the initial classical coordinates, so the
    eigenvectors of a branch pair are initially those of its branches.

    Optional Keyword Arguments
    --------------------------
    eigvecs_name:
        Name of the eigenvectors of the branches in the State object.
    eigvecs_branch_pair_name:
        Name of the eigenvectors of the branch pairs in the State object.

    Constants and Settings
    ----------------------
    sim.model.constants.num_quantum_states: int
        Number of quantum states.

    Reads
    -----
    state[eigvecs_name]: ndarray of shape (B, N, N), dtype=complex128
        Eigenvectors of the total quantum Hamiltonian.

    Writes
    ------
    state[eigvecs_branch_pair_name]: ndarray of shape (P, N, N), dtype=complex128
        Eigenvectors of the total quantum Hamiltonian of each branch pair.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    * P = (B // N) * N * (N - 1) // 2, the number of branch pairs in the batch
    * The batch is ordered by trajectory, with the N branches of each trajectory
      consecutive and in the order of their initial active surface.
    * Branch pairs are ordered as in ``np.triu_indices(N, 1)``.
    """
    num_branches = sim.model.constants.num_quantum_states
    num_branch_pairs = num_branches * (num_branches - 1) // 2
    state[eigvecs_branch_pair_name] = np.repeat(
        state[eigvecs_name][::num_branches], num_branch_pairs, axis=0
    )
    return state, parameters


def initialize_act_surf_ind_msmash(
    sim: Simulation,
    state: dict,
    parameters: dict,
    wf_db_name: str = "wf_db",
    eigvecs_name: str = "eigvecs",
    act_surf_ind_name: str = "act_surf_ind",
):
    """
    Set the initial active surface to the argmax adiabatic population.

    Optional Keyword Arguments
    --------------------------
    wf_db_name:
        Name of the diabatic wavefunction in the State object.
    eigvecs_name:
        Name of the eigenvectors in the State object.
    act_surf_ind_name:
        Name of the active-surface index in the State object.

    Reads
    -----
    state[wf_db_name]: ndarray of shape (B, N), dtype=complex128
        Diabatic wavefunction.
    state[eigvecs_name]: ndarray of shape (B, N, N), dtype=complex128
        Eigenvectors of h_q_tot.

    Writes
    ------
    state[act_surf_ind_name]: ndarray of shape (B,), dtype=int
        Active-surface index.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    state[act_surf_ind_name] = np.argmax(
        np.abs(functions.transform_vec(state[wf_db_name], state[eigvecs_name])) ** 2,
        axis=1,
    ).astype(int)
    return state, parameters


def initialize_dm_db_coefficients_msmash(
    sim: Simulation,
    state: dict,
    parameters: dict,
    dm_db_scale_name: str = "dm_db_scale",
    dm_db_shift_name: str = "dm_db_shift",
):
    """
    Initializes the scale and shift of the MASH density-matrix estimator,

    .. math::
        \\rho_{\\zeta\\zeta'} = \\alpha_N\\, c_{\\zeta} c_{\\zeta'}^{*}
            + \\delta_{\\zeta\\zeta'}\\,(1 - \\alpha_N) / N,

    whose diagonal is the MASH population estimator
    :math:`\\Phi_{\\zeta} = 1/N + \\alpha_N\\,(|c_{\\zeta}|^2 - 1/N)`, with
    :math:`c` the diabatic wavefunction and :math:`\\alpha_N` the population-estimator
    scaling factor (see ``functions.calc_alpha_n_msmash``). The density matrix itself
    is formed by ``update_dm_db_wf_affine``.

    Optional Keyword Arguments
    --------------------------
    dm_db_scale_name:
        Name under which to store the scale of the outer product in the State object.
    dm_db_shift_name:
        Name under which to store the shift along the identity in the State object.

    Constants and Settings
    ----------------------
    sim.model.constants.num_quantum_states: int
        Number of quantum states N.

    Writes
    ------
    state[dm_db_scale_name]: float
        Scale of the outer product, :math:`\\alpha_N`.
    state[dm_db_shift_name]: float
        Shift along the identity, :math:`(1 - \\alpha_N) / N`.
    """
    num_states = sim.model.constants.num_quantum_states
    alpha_n = functions.calc_alpha_n_msmash(num_states)
    state[dm_db_scale_name] = alpha_n
    state[dm_db_shift_name] = (1.0 - alpha_n) / num_states
    return state, parameters


def initialize_sq_magnitudes_focused_msmash(
    sim: Simulation,
    state: dict,
    parameters: dict,
    sq_magnitude_focused_name: str = "sq_magnitude_focused",
    sq_magnitude_other_name: str = "sq_magnitude_other",
):
    """
    Initializes the squared magnitudes of the MSMASH focused sampling.

    .. math::
        |c_{\\zeta'}|^2 = \\frac{1}{N} + \\frac{N - 1}{\\alpha_N N}, \\qquad
        |c_{\\zeta}|^2 = \\frac{\\alpha_N - 1}{\\alpha_N N}\\ \\ (\\zeta \\neq \\zeta'),

    with :math:`c` the wavefunction in the basis in which the sample is focused (see
    ``functions.sample_wf_db_focused``), :math:`\\zeta'` its focused component and
    :math:`\\alpha_N` the population-estimator scaling factor (see
    ``functions.calc_alpha_n_msmash``), so that the MASH population estimator gives
    exactly 1 for the focused state and 0 for the others.

    Optional Keyword Arguments
    --------------------------
    sq_magnitude_focused_name:
        Name under which to store the squared magnitude of the focused component in
        the State object.
    sq_magnitude_other_name:
        Name under which to store the squared magnitude of the other components in
        the State object.

    Constants and Settings
    ----------------------
    sim.model.constants.num_quantum_states: int
        Number of quantum states N.

    Writes
    ------
    state[sq_magnitude_focused_name]: float
        Squared magnitude of the focused component.
    state[sq_magnitude_other_name]: float
        Squared magnitude of the other components.
    """
    num_states = sim.model.constants.num_quantum_states
    alpha_n = functions.calc_alpha_n_msmash(num_states)
    state[sq_magnitude_focused_name] = 1.0 / num_states + (num_states - 1) / (
        alpha_n * num_states
    )
    state[sq_magnitude_other_name] = (alpha_n - 1) / (alpha_n * num_states)
    return state, parameters


def initialize_dm_db_coefficients_spin_lsc(
    sim: Simulation,
    state: dict,
    parameters: dict,
    dm_db_scale_name: str = "dm_db_scale",
    dm_db_shift_name: str = "dm_db_shift",
):
    """
    Initializes the scale and shift of the spin-LSC density-matrix estimator,

    .. math::
        \\rho_{\\zeta\\zeta'} = \\sqrt{N+1}\\, c_{\\zeta} c_{\\zeta'}^{*}
            - \\delta_{\\zeta\\zeta'}\\, \\gamma_{\\mathrm{W}} / 2,

    with :math:`c` the diabatic wavefunction and :math:`\\gamma_{\\mathrm{W}}` the
    zero-point energy parameter (see ``functions.calc_gamma_w``). The density matrix
    itself is formed by ``update_dm_db_wf_affine``.

    Optional Keyword Arguments
    --------------------------
    dm_db_scale_name:
        Name under which to store the scale of the outer product in the State object.
    dm_db_shift_name:
        Name under which to store the shift along the identity in the State object.

    Constants and Settings
    ----------------------
    sim.model.constants.num_quantum_states: int
        Number of quantum states N.

    Writes
    ------
    state[dm_db_scale_name]: float
        Scale of the outer product, :math:`\\sqrt{N+1}`.
    state[dm_db_shift_name]: float
        Shift along the identity, :math:`-\\gamma_{\\mathrm{W}} / 2`.
    """
    num_states = sim.model.constants.num_quantum_states
    state[dm_db_scale_name] = np.sqrt(num_states + 1)
    state[dm_db_shift_name] = -0.5 * functions.calc_gamma_w(num_states)
    return state, parameters


def initialize_sq_magnitudes_focused_spin_lsc(
    sim: Simulation,
    state: dict,
    parameters: dict,
    sq_magnitude_focused_name: str = "sq_magnitude_focused",
    sq_magnitude_other_name: str = "sq_magnitude_other",
):
    """
    Initializes the squared magnitudes of the spin-LSC focused sampling.

    .. math::
        |c_{\\zeta'}|^2 = \\frac{2 + \\gamma_{\\mathrm{W}}}{2\\sqrt{N+1}}, \\qquad
        |c_{\\zeta}|^2 = \\frac{\\gamma_{\\mathrm{W}}}{2\\sqrt{N+1}}\\ \\ (\\zeta \\neq \\zeta'),

    with :math:`c` the wavefunction in the basis in which the sample is focused (see
    ``functions.sample_wf_db_focused``), :math:`\\zeta'` its focused component and
    :math:`\\gamma_{\\mathrm{W}}` the zero-point energy parameter (see
    ``functions.calc_gamma_w``), so that the W-representation population estimator
    gives exactly 1 for the focused state and 0 for the others.

    Optional Keyword Arguments
    --------------------------
    sq_magnitude_focused_name:
        Name under which to store the squared magnitude of the focused component in
        the State object.
    sq_magnitude_other_name:
        Name under which to store the squared magnitude of the other components in
        the State object.

    Constants and Settings
    ----------------------
    sim.model.constants.num_quantum_states: int
        Number of quantum states N.

    Writes
    ------
    state[sq_magnitude_focused_name]: float
        Squared magnitude of the focused component.
    state[sq_magnitude_other_name]: float
        Squared magnitude of the other components.
    """
    num_states = sim.model.constants.num_quantum_states
    gamma_w = functions.calc_gamma_w(num_states)
    state[sq_magnitude_focused_name] = (2.0 + gamma_w) / (2.0 * np.sqrt(num_states + 1))
    state[sq_magnitude_other_name] = gamma_w / (2.0 * np.sqrt(num_states + 1))
    return state, parameters


def initialize_wf_db_focused(
    sim: Simulation,
    state: dict,
    parameters: dict,
    wf_db_name: str = "wf_db",
    seed_name: str = "seed",
    sq_magnitude_focused_name: str = "sq_magnitude_focused",
    sq_magnitude_other_name: str = "sq_magnitude_other",
):
    """
    Samples the focused diabatic wavefunction of each trajectory.

    The draw is written back to ``state[wf_db_name]``; see
    ``functions.sample_wf_db_focused``.

    The squared magnitudes are set by the Algorithm, through a Task that writes them
    to the State object before this one.

    Optional Keyword Arguments
    --------------------------
    wf_db_name:
        Name of the diabatic wavefunction in the State object.
    seed_name:
        Name of the per-trajectory random seeds in the State object.
    sq_magnitude_focused_name:
        Name of the squared magnitude of the focused component in the State object.
    sq_magnitude_other_name:
        Name of the squared magnitude of the other components in the State object.

    Reads
    -----
    state[wf_db_name]: ndarray of shape (B, N), dtype=complex128
        Supplied initial diabatic wavefunction.
    state[seed_name]: ndarray of shape (B,), dtype=int
        Per-trajectory random seeds.
    state[sq_magnitude_focused_name]: float
        Squared magnitude of the focused component.
    state[sq_magnitude_other_name]: float
        Squared magnitude of the other components.

    Writes
    ------
    state[wf_db_name]: ndarray of shape (B, N), dtype=complex128
        Sampled focused diabatic wavefunction.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    state[wf_db_name] = functions.sample_wf_db_focused(
        state[wf_db_name],
        state[seed_name],
        state[sq_magnitude_focused_name],
        state[sq_magnitude_other_name],
    )
    return state, parameters


def initialize_wf_db_uniform(
    sim: Simulation,
    state: dict,
    parameters: dict,
    wf_db_name: str = "wf_db",
    seed_name: str = "seed",
):
    """
    Samples the normalized diabatic wavefunction of each trajectory uniformly, i.e.,
    from the uniform distribution on the unit sphere in the space of complex-valued
    coefficients.

    Optional Keyword Arguments
    --------------------------
    wf_db_name:
        Name under which to store the diabatic wavefunction in the State object.
    seed_name:
        Name of the per-trajectory random seeds in the State object.

    Constants and Settings
    ----------------------
    sim.settings.batch_size: int
        Number of trajectories in the batch.
    sim.model.constants.num_quantum_states: int
        Number of quantum states N.

    Reads
    -----
    state[seed_name]: ndarray of shape (B,), dtype=int
        Per-trajectory random seeds.

    Writes
    ------
    state[wf_db_name]: ndarray of shape (B, N), dtype=complex128
        Sampled diabatic wavefunction.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    batch_size = sim.settings.batch_size
    num_states = sim.model.constants.num_quantum_states
    seed = state[seed_name]
    wf_db = np.empty((batch_size, num_states), dtype=complex)
    for traj_ind in range(batch_size):
        rng = np.random.default_rng(int(seed[traj_ind]))
        wf_db[traj_ind] = rng.normal(size=num_states) + 1j * rng.normal(size=num_states)
    state[wf_db_name] = wf_db / np.linalg.norm(wf_db, axis=-1, keepdims=True)
    return state, parameters


def initialize_dm_db_force_naf(
    sim: Simulation,
    state: dict,
    parameters: dict,
    wf_db_name: str = "wf_db",
    wf_db_0_name: str = "wf_db_0",
    dm_db_force_name: str = "dm_db_force",
):
    """
    Initializes the density matrix that determines the forces in NaF with
    covariant–covariant correlation functions (NaF-cc),

    .. math::
        \\rho_{\\zeta\\zeta'} = \\frac{N+2}{2} c_{\\zeta} c_{\\zeta'}^{*}
            - \\Gamma_{\\zeta\\zeta'},

    with :math:`c` the sampled wavefunction and :math:`\\Gamma` the commutator matrix.
    Initially, :math:`\\Gamma` is diagonal in a basis that contains the initial
    wavefunction (see ``functions.calc_wf_aligned_basis``), and such that the
    diagonal elements of :math:`\\rho` in that basis are 1 for the initial wavefunction
    and 0 otherwise. Since both terms evolve with the same propagator, only
    :math:`\\rho` is stored, in the diabatic basis of the Model.

    Optional Keyword Arguments
    --------------------------
    wf_db_name:
        Name of the sampled diabatic wavefunction in the State object.
    wf_db_0_name:
        Name of the initial diabatic wavefunction in the State object.
    dm_db_force_name:
        Name under which to store the density matrix that determines the forces in
        the State object.

    Constants and Settings
    ----------------------
    sim.settings.batch_size: int
        Number of trajectories in the batch.
    sim.model.constants.num_quantum_states: int
        Number of quantum states N.

    Reads
    -----
    state[wf_db_name]: ndarray of shape (B, N), dtype=complex128
        Sampled diabatic wavefunction.
    state[wf_db_0_name]: ndarray of shape (B, N), dtype=complex128
        Initial diabatic wavefunction.

    Writes
    ------
    state[dm_db_force_name]: ndarray of shape (B, N, N), dtype=complex128
        Density matrix that determines the forces, in the diabatic basis.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    batch_size = sim.settings.batch_size
    num_states = sim.model.constants.num_quantum_states
    idx = np.arange(num_states)
    dm_db_force = np.empty((batch_size, num_states, num_states), dtype=complex)
    for traj_ind in range(batch_size):
        basis, initial_state_ind = functions.calc_wf_aligned_basis(
            state[wf_db_0_name][traj_ind]
        )
        wf_aligned = functions.transform_vec(state[wf_db_name][traj_ind], basis)
        dm_aligned = 0.5 * (num_states + 2) * np.outer(wf_aligned, np.conj(wf_aligned))
        dm_aligned[idx, idx] = 0.0
        dm_aligned[initial_state_ind, initial_state_ind] = 1.0
        dm_db_force[traj_ind] = functions.transform_mat(
            dm_aligned, basis, adb_to_db=True
        )
    state[dm_db_force_name] = dm_db_force
    return state, parameters


def initialize_dm_db_coefficients_naf(
    sim: Simulation,
    state: dict,
    parameters: dict,
    wf_db_name: str = "wf_db",
    wf_db_0_name: str = "wf_db_0",
    traj_weight_name: str = "traj_weight",
    dm_db_scale_name: str = "dm_db_scale",
    dm_db_shift_name: str = "dm_db_shift",
):
    """
    Initializes the trajectory weight, and the scale and shift of the NaF-cc
    density-matrix estimator,

    .. math::
        \\rho_{\\zeta\\zeta'} = w \\left[ \\frac{2(N+1)}{N+2} c_{\\zeta} c_{\\zeta'}^{*}
            - \\frac{\\delta_{\\zeta\\zeta'}}{N+2} \\right], \\qquad
        w = \\frac{N}{2} \\left[ (N+2) |\\langle \\psi | c(0) \\rangle|^2 - 1 \\right],

    with :math:`c` the diabatic wavefunction, :math:`c(0)` its sampled initial value,
    and :math:`\\psi` the normalized initial wavefunction. The density matrix itself is
    formed by ``update_dm_db_wf_affine``. The weight of a trajectory can be negative,
    and its average over the sampled wavefunctions is 1.

    Optional Keyword Arguments
    --------------------------
    wf_db_name:
        Name of the sampled diabatic wavefunction in the State object.
    wf_db_0_name:
        Name of the initial diabatic wavefunction in the State object.
    traj_weight_name:
        Name under which to store the trajectory weight in the State object.
    dm_db_scale_name:
        Name under which to store the scale of the outer product in the State object.
    dm_db_shift_name:
        Name under which to store the shift along the identity in the State object.

    Constants and Settings
    ----------------------
    sim.model.constants.num_quantum_states: int
        Number of quantum states N.

    Reads
    -----
    state[wf_db_name]: ndarray of shape (B, N), dtype=complex128
        Sampled diabatic wavefunction.
    state[wf_db_0_name]: ndarray of shape (B, N), dtype=complex128
        Initial diabatic wavefunction.

    Writes
    ------
    state[traj_weight_name]: ndarray of shape (B,), dtype=float64
        Trajectory weight.
    state[dm_db_scale_name]: ndarray of shape (B, 1, 1), dtype=float64
        Scale of the outer product, including the trajectory weight.
    state[dm_db_shift_name]: ndarray of shape (B, 1, 1), dtype=float64
        Shift along the identity, including the trajectory weight.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    * The scale and shift have shape (B, 1, 1) so that they broadcast over the density
      matrix in ``update_dm_db_wf_affine``.
    """
    num_states = sim.model.constants.num_quantum_states
    wf_db_0 = state[wf_db_0_name]
    overlap = np.sum(np.conj(wf_db_0) * state[wf_db_name], axis=-1)
    population = np.abs(overlap) ** 2 / np.sum(np.abs(wf_db_0) ** 2, axis=-1)
    traj_weight = 0.5 * num_states * ((num_states + 2) * population - 1.0)
    state[traj_weight_name] = traj_weight
    state[dm_db_scale_name] = (
        traj_weight[:, None, None] * 2.0 * (num_states + 1) / (num_states + 2)
    )
    state[dm_db_shift_name] = -traj_weight[:, None, None] / (num_states + 2)
    return state, parameters


def initialize_act_surf_from_ind(
    sim: Simulation,
    state: dict,
    parameters: dict,
    act_surf_ind_name: str = "act_surf_ind",
    act_surf_name: str = "act_surf",
):
    """
    Initializes the active surface from the active-surface index.

    Unlike in ``initialize_active_surface``, the index is not sampled, but read from the
    State object.

    Optional Keyword Arguments
    --------------------------
    act_surf_ind_name:
        Name of the active-surface index in the State object.
    act_surf_name:
        Name under which to store the active surface in the State object.

    Constants and Settings
    ----------------------
    sim.settings.batch_size: int
        Number of trajectories in the batch.
    sim.model.constants.num_quantum_states: int
        Number of quantum states N.

    Reads
    -----
    state[act_surf_ind_name]: ndarray of shape (B,), dtype=int
        Active-surface index.

    Writes
    ------
    state[act_surf_name]: ndarray of shape (B, N), dtype=int
        Active surface in the adiabatic basis: 1 if active, 0 if not.

    Notes
    -----
    * B = sim.settings.batch_size
    * N = sim.model.constants.num_quantum_states
    """
    batch_size = sim.settings.batch_size
    act_surf = np.zeros((batch_size, sim.model.constants.num_quantum_states), dtype=int)
    act_surf[np.arange(batch_size), state[act_surf_ind_name]] = 1
    state[act_surf_name] = act_surf
    return state, parameters


def initialize_z_probe(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    dh_qc_dzc_name: str = "dh_qc_dzc",
    z_probe_name: str = "z_probe",
):
    """
    Initializes the probe coordinates for the Hessian of the classical Hamiltonian.

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of classical coordinates in the State object.
    dh_qc_dzc_name:
        Name of the gradient of the quantum–classical interaction Hamiltonian in the
        State object.
    z_probe_name:
        Name under which to store the probe coordinates in the State object.

    Constants and Settings
    ----------------------
    sim.model.constants.h_c_hessian_finite_difference_delta: float, default: numerical_constants.H_C_HESSIAN_FINITE_DIFFERENCE_DELTA
        Displacement of the probe coordinates from zero.
    sim.model.update_dh_qc_dzc: Bool, default: True
        If False, the gradient is taken from a single trajectory.

    Ingredients
    -----------
    physical_z_conj_matrix: optional
        Physical z-conjugation matrix. If present, no probe coordinates are needed.

    Reads
    -----
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinates.
    state[dh_qc_dzc_name]: tuple
        Gradient of the quantum–classical interaction Hamiltonian in sparse format.

    Writes
    ------
    state[z_probe_name]: ndarray of shape (P, C), dtype=complex128
        Probe coordinates, displaced from zero along the positive and negative,
        real and imaginary directions of each classical coordinate.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    * P = 4C, or 0 if the Hessian of the classical Hamiltonian is not needed
    * The Hessian follows from the gradient of the classical Hamiltonian evaluated
      at the probe coordinates. It is only needed by
      ``initialize_physical_z_conj_matrix`` if the gradient of the quantum–classical
      interaction Hamiltonian does not determine the physical z-conjugation matrix,
      which is defined there. If it is not needed, an empty array is written.
    """
    num_classical_coordinates = sim.model.constants.num_classical_coordinates
    state[z_probe_name] = np.zeros((0, num_classical_coordinates), dtype=complex)
    _, has_physical_z_conj_matrix = sim.model.get("physical_z_conj_matrix")
    if has_physical_z_conj_matrix:
        return state, parameters
    # A gradient that is independent of z is fully represented by one trajectory.
    num_trajs_used = len(state[z_name]) if sim.model.update_dh_qc_dzc else 1
    determined_directions, _ = functions.calc_determined_directions_physical_z_conj(
        *functions.calc_dh_qc_dzc_matrices_physical_z_conj(
            state[dh_qc_dzc_name], num_trajs_used
        )
    )
    if determined_directions.shape[1] == num_classical_coordinates:
        return state, parameters
    delta_z = sim.model.constants.get(
        "h_c_hessian_finite_difference_delta",
        numerical_constants.H_C_HESSIAN_FINITE_DIFFERENCE_DELTA,
    )
    identity = np.eye(num_classical_coordinates, dtype=complex)
    state[z_probe_name] = delta_z * np.concatenate(
        (identity, -identity, 1j * identity, -1j * identity)
    )
    return state, parameters


def initialize_physical_z_conj_matrix(
    sim: Simulation,
    state: dict,
    parameters: dict,
    z_name: str = "z",
    dh_qc_dzc_name: str = "dh_qc_dzc",
    classical_force_probe_name: str = "classical_force_probe",
    physical_z_conj_matrix_name: str = "physical_z_conj_matrix",
):
    """
    Initializes the physical z-conjugation matrix.

    The physical z-conjugation matrix :math:`S` is the symmetric unitary matrix for
    which :math:`z \\rightarrow S z^{*}` reverses all physical momenta while leaving
    all physical positions unchanged. It is determined from

    .. math::

        \\frac{\\partial \\hat{H}_{\\mathrm{q-c}}}{\\partial z_{\\xi}^{*}} = \\sum_{\\xi'} S_{\\xi\\xi'} \\left(\\frac{\\partial \\hat{H}_{\\mathrm{q-c}}}{\\partial z_{\\xi'}^{*}}\\right)^{\\dagger}

    Optional Keyword Arguments
    --------------------------
    z_name:
        Name of classical coordinates in the State object.
    dh_qc_dzc_name:
        Name of the gradient of the quantum–classical interaction Hamiltonian in the
        State object.
    classical_force_probe_name:
        Name of the gradient of the classical Hamiltonian at the probe coordinates
        in the State object.
    physical_z_conj_matrix_name:
        Name under which to store the physical z-conjugation matrix in the State object.

    Constants and Settings
    ----------------------
    sim.model.constants.h_c_hessian_finite_difference_delta: float, default: numerical_constants.H_C_HESSIAN_FINITE_DIFFERENCE_DELTA
        Displacement of the probe coordinates from zero.
    sim.model.update_dh_qc_dzc: Bool, default: True
        If False, the gradient is taken from a single trajectory.
    sim.settings.debug: Bool, default: False
        If True, information on how the matrix was determined is logged.

    Ingredients
    -----------
    physical_z_conj_matrix: optional
        Physical z-conjugation matrix. Overrides the numerical determination.
    h_c:
        Classical Hamiltonian.
    h_qc:
        Quantum–classical interaction Hamiltonian.

    Reads
    -----
    state[z_name]: ndarray of shape (B, C), dtype=complex128
        Complex-valued classical coordinates.
    state[dh_qc_dzc_name]: tuple
        Gradient of the quantum–classical interaction Hamiltonian in sparse format.
    state[classical_force_probe_name]: ndarray of shape (P, C), dtype=complex128
        Gradient of the classical Hamiltonian at the probe coordinates. Optional.

    Writes
    ------
    state[physical_z_conj_matrix_name]: ndarray of shape (C, C), dtype=complex128
        Physical z-conjugation matrix.

    Notes
    -----
    * B = sim.settings.batch_size
    * C = sim.model.constants.num_classical_coordinates
    * P = 4C, or 0 if the Hessian of the classical Hamiltonian is not needed
    * When :math:`z = U z'`, with physical positions and momenta proportional to the
      real and imaginary parts of :math:`z'`, then :math:`S = U U^{T}`. The physical
      position and momentum components of :math:`z` are :math:`(z + S z^{*})/2` and
      :math:`(z - S z^{*})/2`.
    * The relation above holds when the quantum–classical interaction Hamiltonian
      does not depend on physical momenta. Directions of the classical coordinates
      that it leaves undetermined are resolved by the Hessian of the classical
      Hamiltonian, if the gradient of the classical Hamiltonian at the probe
      coordinates is present in the State object.
    * If no valid matrix is found, a warning is logged and the identity is used.
    """
    z = state[z_name]
    num_classical_coordinates = sim.model.constants.num_classical_coordinates
    identity = np.eye(num_classical_coordinates, dtype=complex)
    physical_z_conj_matrix_func, has_physical_z_conj_matrix = sim.model.get(
        "physical_z_conj_matrix"
    )
    if has_physical_z_conj_matrix:
        # Use the matrix provided by the Model, checking only its general properties.
        physical_z_conj_matrix = np.asarray(
            physical_z_conj_matrix_func(sim.model, parameters), dtype=complex
        )
        error = functions.calc_symmetric_unitary_error(physical_z_conj_matrix)
        if error > numerical_constants.PHYSICAL_Z_CONJ_ERROR_THRESHOLD:
            logger.warning(
                "The physical_z_conj_matrix provided by the Model is not "
                "symmetric and unitary.\nDeviation: %s",
                error,
            )
        state[physical_z_conj_matrix_name] = physical_z_conj_matrix
        return state, parameters
    # A gradient that is independent of z is fully represented by one trajectory.
    num_trajs_used = len(z) if sim.model.update_dh_qc_dzc else 1
    dh_qc_dzc_matrix, dh_qc_dzc_dagger_matrix = (
        functions.calc_dh_qc_dzc_matrices_physical_z_conj(
            state[dh_qc_dzc_name], num_trajs_used
        )
    )
    determined_directions, image = functions.calc_determined_directions_physical_z_conj(
        dh_qc_dzc_matrix, dh_qc_dzc_dagger_matrix
    )
    h_c_hessian = None
    if len(state.get(classical_force_probe_name, ())) > 0:
        delta_z = sim.model.constants.get(
            "h_c_hessian_finite_difference_delta",
            numerical_constants.H_C_HESSIAN_FINITE_DIFFERENCE_DELTA,
        )
        h_c_hessian = functions.calc_h_c_hessian(
            state[classical_force_probe_name], delta_z
        )
    physical_z_conj_matrix, num_arbitrary = functions.calc_physical_z_conj_matrix(
        determined_directions, image, h_c_hessian
    )
    error = functions.calc_physical_z_conj_matrix_error(
        sim,
        parameters,
        z,
        physical_z_conj_matrix,
        dh_qc_dzc_matrix,
        dh_qc_dzc_dagger_matrix,
    )
    if sim.settings.debug:
        logger.info(
            "Physical z-conjugation matrix: %s of %s directions determined by h_qc, "
            "%s fixed arbitrarily. Error: %s",
            determined_directions.shape[1],
            num_classical_coordinates,
            num_arbitrary,
            error,
        )
    if error > numerical_constants.PHYSICAL_Z_CONJ_ERROR_THRESHOLD:
        logger.warning(
            "The physical z-conjugation matrix could not be determined; assuming that "
            "the real and imaginary parts of z are proportional to physical "
            "positions and momenta.\n"
            "Otherwise, provide a physical_z_conj_matrix Ingredient.\n"
            "Error: %s",
            error,
        )
        state[physical_z_conj_matrix_name] = identity
        return state, parameters
    # Remove numerical noise by projecting onto the nearest symmetric unitary matrix.
    # S is complex symmetric rather than Hermitian, hence the unconjugated transposes.
    left, _, right_dagger = np.linalg.svd(
        0.5 * (physical_z_conj_matrix + physical_z_conj_matrix.T)
    )
    physical_z_conj_matrix = left @ right_dagger
    state[physical_z_conj_matrix_name] = 0.5 * (
        physical_z_conj_matrix + physical_z_conj_matrix.T
    )
    return state, parameters
