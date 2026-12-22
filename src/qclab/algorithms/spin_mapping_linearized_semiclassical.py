"""
This module contains the SpinMappingLinearizedSemiclassical algorithm class.
"""

# This implementation, including Tasks and functions it uses from qclab.tasks and
# qclab.functions, was developed and validated with reference to SQD
# (https://github.com/mandalgrouptamu/SQD, commit f9e5743), used with permission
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
