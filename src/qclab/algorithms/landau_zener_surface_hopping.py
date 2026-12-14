"""
This module contains the LandauZenerSurfaceHopping and
LandauZenerSurfaceHoppingAbInitio algorithm classes.
"""

# Portions of these Algorithms, including Tasks they use from qclab.tasks, are
# derived from Zinq (https://github.com/tjira/zinq, commit d29ac63), Copyright (c)
# 2025-2026 Tomáš Jíra, used under the MIT License; see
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


class LandauZenerSurfaceHoppingAbInitio(Algorithm):
    """
    Landau–Zener surface hopping algorithm class implemented in the adiabatic basis
    for compatibility with *ab initio* calculations.
    """

    def __init__(self, settings=None):
        if settings is None:
            settings = {}
        self.default_settings = {
            "fssh_deterministic": False,
            "update_wf_adb_eig_num_substeps": 10,
            "use_wf_overlaps_for_adb_connection": True,
        }
        super().__init__(self.default_settings, settings)

    initialization_recipe = [
        tasks.initialize_variable_objects,
        partial(tasks.copy_to_parameters, state_name="seed", parameters_name="seed"),
        tasks.initialize_norm_factor,
        tasks.initialize_branch_seeds,
        tasks.initialize_z,
        partial(
            tasks.update_ab_initio_property,
            property_dict={
                "energy": {"z": "z", "excited_amplitudes": True},
                "gradient": {"z": "z", "state_inds_gradient": None},
                "derivative_coupling": {
                    "z": "z",
                    "state_inds_derivative_coupling": None,
                },
            },
        ),
        tasks.update_h_q_tot,
        tasks.update_classical_force,
        tasks.update_derivative_coupling_dzc,
        partial(tasks.update_quantum_classical_force, wf_db_name="wf_adb"),
        partial(tasks.update_adb_connection, update_derivative_coupling=False),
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
        tasks.initialize_random_values_fssh,
        tasks.initialize_active_surface,
        tasks.initialize_dm_adb_0_fssh,
        partial(
            tasks.diagonalize_matrix,
            matrix_name="h_q_tot",
            eigvals_name="eigvals",
            eigvecs_name="eigvecs",
        ),
        tasks.update_act_surf_wf,
        # The first update time step needs the force on the active surface.
        partial(tasks.update_quantum_classical_force, wf_db_name="act_surf_wf"),
        tasks.update_quantum_energy_act_surf,
        tasks.update_classical_energy_fssh,
    ]

    update_recipe = [
        partial(
            tasks.copy_in_state,
            copy_name="aip_excited_amplitudes_previous",
            orig_name="aip_excited_amplitudes",
        ),
        partial(
            tasks.copy_in_state,
            copy_name="adb_connection_previous",
            orig_name="adb_connection",
        ),
        partial(tasks.copy_in_state, copy_name="h_q_tot_previous", orig_name="h_q_tot"),
        partial(
            tasks.copy_in_state,
            copy_name="quantum_classical_force_previous",
            orig_name="quantum_classical_force",
        ),
        partial(
            tasks.copy_in_state,
            copy_name="classical_force_previous",
            orig_name="classical_force",
        ),
        partial(tasks.copy_in_state, copy_name="z_previous", orig_name="z"),
        partial(
            tasks.copy_in_state,
            copy_name="eigvals_previous_2",
            orig_name="eigvals_previous",
        ),
        partial(tasks.copy_in_state, copy_name="eigvals_previous", orig_name="eigvals"),
        tasks.update_q_velocity_verlet,
        partial(
            tasks.update_ab_initio_property,
            property_dict={
                "energy": {"z": "z", "excited_amplitudes": True},
                "wf_overlaps": {
                    "z": "z",
                    "z_previous": "z_previous",
                    "amplitudes_previous": "aip_excited_amplitudes_previous",
                    "amplitudes_current": "aip_excited_amplitudes",
                },
            },
        ),
        tasks.update_wf_overlaps_gauge,
        partial(tasks.update_adb_connection, update_derivative_coupling=True),
        tasks.update_h_q_tot,
        partial(
            tasks.diagonalize_matrix,
            matrix_name="h_q_tot",
            eigvals_name="eigvals",
            eigvecs_name="eigvecs",
        ),
        partial(tasks.update_wf_adb_hop_prob, update_hopping_probabilities=False),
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
        partial(
            tasks.update_ab_initio_property,
            property_dict={
                "gradient": {"z": "z", "state_inds_gradient": "act_surf_ind"},
            },
        ),
        partial(tasks.update_quantum_classical_force, wf_db_name="act_surf_wf"),
        tasks.update_p_velocity_verlet,
        tasks.update_classical_force,
    ]

    collect_recipe = [
        tasks.update_t,
        tasks.update_dm_db_fssh,
        tasks.update_quantum_energy_act_surf,
        tasks.update_classical_energy_fssh,
        tasks.collect_t,
        partial(tasks.collect_dm_db, dm_db_name="dm_adb", dm_db_output_name="dm_adb"),
        tasks.collect_quantum_energy,
        tasks.collect_classical_energy,
    ]
