"""
This module contains the SpinMappingLinearizedSemiclassical and
SpinMappingLinearizedSemiclassicalAbInitio algorithm classes.
"""

# Portions of these Algorithms, including Tasks and functions they use from
# qclab.tasks and qclab.functions, were developed and validated with reference to
# SQD (https://github.com/mandalgrouptamu/SQD, commit f9e5743), used with permission
# from Arkajit Mandal.

from functools import partial
from qclab.algorithm import Algorithm
from qclab import tasks


class SpinMappingLinearizedSemiclassical(Algorithm):
    """
    Spin-mapping linearized semiclassical (spin-LSC) algorithm class.

    Each trajectory starts focused on the initial ``wf_db`` (see
    ``functions.sample_wf_db_focused``). For more than two states, focused sampling
    on a superposition depends on the basis the Model is written in, so a Model in
    another basis (for example the Holstein lattice in reciprocal space rather than
    real space) generally gives different results.

    Reference publications:

    * Runeson & Richardson. J. Chem. Phys. 2019, 151 (4), 044119.
      https://doi.org/10.1063/1.5100506.
    * Runeson & Richardson. J. Chem. Phys. 2020, 152 (8), 084110.
      https://doi.org/10.1063/1.5143412.
    * Mannouch & Richardson. J. Chem. Phys. 2020, 153 (19), 194110.
      https://doi.org/10.1063/5.0031173.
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
        tasks.initialize_sq_magnitudes_focused_spin_lsc,
        tasks.initialize_dm_db_coefficients_spin_lsc,
        tasks.initialize_wf_db_focused,
        tasks.update_h_q_tot,
    ]

    update_recipe = [
        # The classical coordinates see the wavefunction at the start of the update
        # time step throughout it (as in ``MeanField``).
        tasks.update_wf_db_force_spin_lsc,
        # Begin RK4 integration steps.
        partial(tasks.update_classical_force, z_name="z"),
        partial(
            tasks.update_quantum_classical_force,
            z_name="z",
            wf_db_name="wf_db_force_spin_lsc",
            wf_changed=True,
        ),
        tasks.add_zero_point_force_spin_lsc,
        tasks.update_z_rk4_k123,
        partial(tasks.update_classical_force, z_name="z_1"),
        partial(
            tasks.update_quantum_classical_force,
            z_name="z_1",
            wf_db_name="wf_db_force_spin_lsc",
            wf_changed=False,
        ),
        tasks.add_zero_point_force_spin_lsc,
        partial(tasks.update_z_rk4_k123, z_name="z", z_k_name="z_2", k_name="z_rk4_k2"),
        partial(tasks.update_classical_force, z_name="z_2"),
        partial(
            tasks.update_quantum_classical_force,
            z_name="z_2",
            wf_db_name="wf_db_force_spin_lsc",
            wf_changed=False,
        ),
        tasks.add_zero_point_force_spin_lsc,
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
            wf_db_name="wf_db_force_spin_lsc",
            wf_changed=False,
        ),
        tasks.add_zero_point_force_spin_lsc,
        tasks.update_z_rk4_k4,
        # End RK4 integration steps.
        tasks.update_wf_db_rk4,
        tasks.update_h_q_tot,
    ]

    collect_recipe = [
        tasks.update_t,
        tasks.update_dm_db_wf_affine,
        # With the W-representation dm_db, this is the spin-LSC quantum energy.
        tasks.update_quantum_energy_dm,
        tasks.update_classical_energy,
        tasks.collect_t,
        tasks.collect_dm_db,
        tasks.collect_classical_energy,
        tasks.collect_quantum_energy,
    ]


class SpinMappingLinearizedSemiclassicalAbInitio(Algorithm):
    """
    Spin-mapping linearized semiclassical (spin-LSC) algorithm class implemented in
    the adiabatic basis for compatibility with *ab initio* calculations.
    """

    def __init__(self, settings=None):
        if settings is None:
            settings = {}
        self.default_settings = {
            "update_wf_adb_eig_num_substeps": 10,
            "use_wf_overlaps_for_adb_connection": False,
        }
        super().__init__(self.default_settings, settings)

    initialization_recipe = [
        tasks.initialize_variable_objects,
        partial(tasks.copy_to_parameters, state_name="seed", parameters_name="seed"),
        tasks.initialize_norm_factor,
        tasks.initialize_z,
        tasks.initialize_sq_magnitudes_focused_spin_lsc,
        tasks.initialize_dm_db_coefficients_spin_lsc,
        partial(tasks.initialize_wf_db_focused, wf_db_name="wf_adb"),
        partial(
            tasks.update_ab_initio_property,
            property_dict={
                "energy": {"z": "z", "excited_amplitudes": True},
                # All gradients are needed for the zero-point energy correction.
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
        partial(
            tasks.update_wf_db_force_spin_lsc,
            wf_db_name="wf_adb",
            wf_db_force_name="wf_adb_force_spin_lsc",
        ),
        partial(
            tasks.update_quantum_classical_force,
            wf_db_name="wf_adb_force_spin_lsc",
        ),
        tasks.add_zero_point_force_spin_lsc,
        tasks.update_adb_connection,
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
        partial(
            tasks.copy_in_state,
            copy_name="z_previous",
            orig_name="z",
        ),
        tasks.update_q_velocity_verlet,
        partial(
            tasks.update_ab_initio_property,
            property_dict={
                "energy": {"z": "z", "excited_amplitudes": True},
                # All gradients are needed for the zero-point energy correction.
                "gradient": {"z": "z", "state_inds_gradient": None},
                "derivative_coupling": {
                    "z": "z",
                    "state_inds_derivative_coupling": None,
                },
                "wf_overlaps": {
                    "z": "z",
                    "z_previous": "z_previous",
                    "amplitudes_previous": "aip_excited_amplitudes_previous",
                    "amplitudes_current": "aip_excited_amplitudes",
                },
            },
        ),
        tasks.update_wf_overlaps_gauge,
        tasks.update_derivative_coupling_dzc,
        tasks.update_derivative_coupling_dzc_gauge,
        partial(tasks.update_adb_connection, update_derivative_coupling=False),
        tasks.update_h_q_tot,
        partial(
            tasks.update_wf_db_force_spin_lsc,
            wf_db_name="wf_adb",
            wf_db_force_name="wf_adb_force_spin_lsc",
        ),
        partial(
            tasks.update_quantum_classical_force,
            wf_db_name="wf_adb_force_spin_lsc",
        ),
        tasks.add_zero_point_force_spin_lsc,
        partial(
            tasks.update_wf_adb_hop_prob,
            update_hopping_probabilities=False,
        ),
        tasks.update_p_velocity_verlet,
        tasks.update_classical_force,
    ]

    collect_recipe = [
        tasks.update_t,
        partial(tasks.update_dm_db_wf_affine, wf_db_name="wf_adb"),
        # With the W-representation density matrix, this is the spin-LSC quantum
        # energy.
        tasks.update_quantum_energy_dm,
        tasks.update_classical_energy,
        tasks.collect_t,
        partial(tasks.collect_dm_db, dm_db_name="dm_db", dm_db_output_name="dm_adb"),
        tasks.collect_classical_energy,
        tasks.collect_quantum_energy,
    ]
