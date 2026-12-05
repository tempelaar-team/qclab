"""
This module contains the LandauZenerSurfaceHopping algorithm class.
"""

# Portions of this Algorithm, including Tasks it uses from qclab.tasks, are derived
# from Zinq (https://github.com/tjira/zinq, commit d29ac63), Copyright (c) 2025-2026
# Tomáš Jíra, used under the MIT License; see
# src/qclab/algorithms/licenses/Zinq_LICENSE.

from functools import partial
from qclab.algorithm import Algorithm
from qclab import tasks


class LandauZenerSurfaceHopping(Algorithm):
    """
    Landau–Zener surface hopping algorithm class.

    Electronic coefficients are propagated as in FSSH and give the coherences of
    ``dm_db``; hops use only the Landau–Zener probabilities.

    The multi-state target selection rule is set by the ``target_selection`` keyword
    argument of ``update_hop_prob_lzsh`` in the update Recipe (default
    ``"maximum_curvature"``).

    Reference publications:

    * Belyaev et al. J. Chem. Phys. 2014, 140 (22), 224108.
      https://doi.org/10.1063/1.4882073.
    * Jíra et al. J. Chem. Theory Comput. 2025, 21 (19), 9784–9798.
      https://doi.org/10.1021/acs.jctc.5c01176.
    """

    def __init__(self, settings=None):
        if settings is None:
            settings = {}
        self.default_settings = {
            "fssh_deterministic": False,
        }
        super().__init__(self.default_settings, settings)

    initialization_recipe = [
        tasks.initialize_variable_objects,
        tasks.initialize_norm_factor,
        tasks.initialize_branch_seeds,
        tasks.initialize_z,
        # Begin physical z-conjugation matrix.
        tasks.update_dh_qc_dzc,
        tasks.initialize_z_probe,
        partial(
            tasks.update_classical_force,
            z_name="z_probe",
            classical_force_name="classical_force_probe",
        ),
        tasks.initialize_physical_z_conj_matrix,
        # End physical z-conjugation matrix.
        tasks.update_h_q_tot,
        partial(
            tasks.diagonalize_matrix,
            matrix_name="h_q_tot",
            eigvals_name="eigvals",
            eigvecs_name="eigvecs",
        ),
        partial(
            tasks.update_vector_basis,
            input_vec_name="wf_db",
            basis_name="eigvecs",
            output_vec_name="wf_adb",
            adb_to_db=False,
        ),
        tasks.initialize_random_values_fssh,
        tasks.initialize_active_surface,
        tasks.initialize_dm_adb_0_fssh,
        tasks.update_act_surf_wf,
    ]

    update_recipe = [
        partial(
            tasks.copy_in_state,
            copy_name="eigvals_previous_2",
            orig_name="eigvals_previous",
        ),
        partial(tasks.copy_in_state, copy_name="eigvals_previous", orig_name="eigvals"),
        # Begin RK4 integration steps.
        tasks.update_classical_force,
        partial(
            tasks.update_quantum_classical_force,
            wf_db_name="act_surf_wf",
            wf_changed=True,
        ),
        tasks.update_z_rk4_k123,
        partial(tasks.update_classical_force, z_name="z_1"),
        partial(
            tasks.update_quantum_classical_force,
            wf_db_name="act_surf_wf",
            z_name="z_1",
            wf_changed=False,
        ),
        partial(tasks.update_z_rk4_k123, z_name="z", z_k_name="z_2", k_name="z_rk4_k2"),
        partial(tasks.update_classical_force, z_name="z_2"),
        partial(
            tasks.update_quantum_classical_force,
            wf_db_name="act_surf_wf",
            z_name="z_2",
            wf_changed=False,
        ),
        partial(
            tasks.update_z_rk4_k123,
            z_name="z",
            z_k_name="z_3",
            k_name="z_rk4_k3",
            dt_factor=1.0,
        ),
        partial(tasks.update_classical_force, z_name="z_3"),
        partial(
            tasks.update_quantum_classical_force,
            wf_db_name="act_surf_wf",
            z_name="z_3",
            wf_changed=False,
        ),
        tasks.update_z_rk4_k4,
        # End RK4 integration steps.
        tasks.update_wf_db_propagator,
        tasks.update_h_q_tot,
        partial(
            tasks.diagonalize_matrix,
            matrix_name="h_q_tot",
            eigvals_name="eigvals",
            eigvecs_name="eigvecs",
        ),
        partial(
            tasks.update_vector_basis,
            input_vec_name="wf_db",
            basis_name="eigvecs",
            output_vec_name="wf_adb",
            adb_to_db=False,
        ),
        partial(tasks.update_hop_prob_lzsh, target_selection="maximum_curvature"),
        tasks.update_hop_inds_fssh,
        tasks.update_resc_dir_z_pairs_isotropic,
        partial(
            tasks.update_hop_vals_fssh,
            derivative_coupling_dzc_name="resc_dir_z_pairs",
        ),
        tasks.update_z_hop,
        tasks.update_act_surf_hop,
        tasks.update_act_surf_wf,
    ]

    collect_recipe = [
        tasks.update_t,
        tasks.update_dm_db_fssh,
        tasks.update_quantum_energy_act_surf,
        tasks.update_classical_energy_fssh,
        tasks.collect_t,
        tasks.collect_dm_db,
        tasks.collect_quantum_energy,
        tasks.collect_classical_energy,
    ]
