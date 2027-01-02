"""
This module contains the NonadiabaticField algorithm class.
"""

# This Algorithm, including Tasks and functions it uses from qclab.tasks and
# qclab.functions, was developed and validated with reference to hNaF
# (https://github.com/jianliugroup/hNaF, commit 0cbd1b1), Copyright 2025 Jian Liu
# Research Group, Peking University, used under the Apache License, Version 2.0; see
# src/qclab/algorithms/licenses/hNaF_LICENSE and hNaF_NOTICE.

from functools import partial
from qclab.algorithm import Algorithm
from qclab import tasks


class NonadiabaticField(Algorithm):
    """
    Nonadiabatic field (NaF) algorithm class, with covariant–covariant correlation
    functions (NaF-cc).

    For more than two states, the forces for an initial superposition depend on the
    basis the Model is written in (see ``functions.calc_wf_aligned_basis``).

    Reference publications:

    * Wu, He & Liu. J. Phys. Chem. Lett. 2024, 15 (2), 644–658.
      https://doi.org/10.1021/acs.jpclett.3c03385.
    * Wu, Li, He, Cheng, Ren & Liu. J. Chem. Theory Comput. 2025, 21 (8), 3775–3813.
      https://doi.org/10.1021/acs.jctc.5c00181.
    """

    def __init__(self, settings=None):
        if settings is None:
            settings = {}
        self.default_settings = {}
        super().__init__(self.default_settings, settings)

    initialization_recipe = [
        tasks.initialize_variable_objects,
        tasks.initialize_norm_factor,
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
        partial(tasks.copy_in_state, copy_name="wf_db_0", orig_name="wf_db"),
        tasks.initialize_wf_db_uniform,
        tasks.initialize_dm_db_force_naf,
        tasks.initialize_dm_db_coefficients_naf,
        tasks.update_h_q_tot,
        partial(
            tasks.diagonalize_matrix,
            matrix_name="h_q_tot",
            eigvals_name="eigvals",
            eigvecs_name="eigvecs",
        ),
        partial(
            tasks.update_max_population_ind,
            dm_db_name="dm_db_force",
            max_population_ind_name="act_surf_ind",
        ),
        tasks.initialize_act_surf_from_ind,
        tasks.update_act_surf_wf,
    ]

    update_recipe = [
        # The classical coordinates see the active surface and the coherences at the
        # start of the update time step throughout it.
        partial(tasks.update_dm_db_coherences_adb, dm_db_name="dm_db_force"),
        # Begin RK4 integration steps.
        tasks.update_classical_force,
        partial(
            tasks.update_quantum_classical_force,
            wf_db_name="act_surf_wf",
            wf_changed=True,
        ),
        tasks.add_nonadiabatic_force_naf,
        tasks.update_z_rk4_k123,
        partial(tasks.update_classical_force, z_name="z_1"),
        partial(
            tasks.update_quantum_classical_force,
            z_name="z_1",
            wf_db_name="act_surf_wf",
            wf_changed=False,
        ),
        partial(tasks.add_nonadiabatic_force_naf, z_name="z_1"),
        partial(tasks.update_z_rk4_k123, z_name="z", z_k_name="z_2", k_name="z_rk4_k2"),
        partial(tasks.update_classical_force, z_name="z_2"),
        partial(
            tasks.update_quantum_classical_force,
            z_name="z_2",
            wf_db_name="act_surf_wf",
            wf_changed=False,
        ),
        partial(tasks.add_nonadiabatic_force_naf, z_name="z_2"),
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
            z_name="z_3",
            wf_db_name="act_surf_wf",
            wf_changed=False,
        ),
        partial(tasks.add_nonadiabatic_force_naf, z_name="z_3"),
        tasks.update_z_rk4_k4,
        # End RK4 integration steps.
        tasks.update_wf_db_propagator,
        partial(tasks.update_dm_db_propagator, dm_db_name="dm_db_force"),
        tasks.update_h_q_tot,
        partial(
            tasks.diagonalize_matrix,
            matrix_name="h_q_tot",
            eigvals_name="eigvals",
            eigvecs_name="eigvecs",
        ),
        partial(
            tasks.update_max_population_ind,
            dm_db_name="dm_db_force",
        ),
        # Hop to the adiabatic state with the largest population. Frustrated hops leave
        # the active surface and the classical coordinates unchanged.
        tasks.update_hop_inds_max_population,
        tasks.update_resc_dir_z_isotropic,
        tasks.update_hop_vals,
        tasks.update_z_hop,
        tasks.update_act_surf_hop,
        tasks.update_act_surf_wf,
    ]

    collect_recipe = [
        tasks.update_t,
        tasks.update_dm_db_wf_affine,
        partial(tasks.update_quantum_energy_wf, wf_db_name="act_surf_wf"),
        tasks.update_classical_energy,
        partial(tasks.update_quantity_traj_weight, quantity_name="quantum_energy"),
        partial(tasks.update_quantity_traj_weight, quantity_name="classical_energy"),
        tasks.collect_t,
        tasks.collect_dm_db,
        tasks.collect_classical_energy,
        tasks.collect_quantum_energy,
    ]
