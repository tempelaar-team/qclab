.. _algorithm:

==========================
Algorithms
==========================

Algorithms in QC Lab define the sequence of operations that evolve the system defined by the Model object (see :ref:`Models <model>`) in time.
They are composed of three Recipes which define the initialization Tasks, update Tasks, and collect Tasks that together define the desired algorithm.
Each Recipe is a list of Tasks (see :ref:`Tasks <task>`) which are executed in the order specified by the Recipe list.
Algorithm objects define the transient quantities of an algorithm in the State object, which is a Python dictionary.


Algorithms in QC Lab are tailored to Model objects defined in adiabatic or diabatic bases (see :ref:`Models <model>`) in order to optimize their
performance. Such tailoring breaks the compatibility between an algorithm implemented assuming a diabatic basis and those Model objects implemented without
such a basis (and vice versa). As an example, the *ab initio* Algorithms (see the examples below) can only be used with Model objects defined
in an adiabatic basis. *Ab initio* Models can only be used with *ab initio* Algorithms, and vice versa. In most cases, model problems are defined in a diabatic basis and so we tailor the present adiabatic algorithms towards *ab initio* simulations
which are the most common use case for an adiabatic basis.


.. _algorithm_objects:

Algorithm Objects
-----------------------

Algorithm objects in QC Lab are instances of the ``qclab.Algorithm`` class. Each Algorithm object is composed of three Recipes: an initialization Recipe ``algorithm.initialization_recipe``, an update Recipe ``algorithm.update_recipe``, and a collect Recipe ``algorithm.collect_recipe``. Like a Model object, an Algorithm object has a Constants object ``algorithm.settings`` which contains the settings specific to the Algorithm object. Unlike the Model object, Algorithm objects do not have internal constants and so there is no initialization method as there is for Model objects (see :ref:`Models <model>`). Instead, the settings of the Algorithm object are set directly by the user during or after instantiation of the Algorithm object.

The empty Algorithm class is:


.. code-block:: python


    class Algorithm:
        """
        Algorithm class for defining and executing algorithm Recipes.
        """

        def __init__(self, default_settings=None, settings=None):
            if settings is None:
                settings = {}
            if default_settings is None:
                default_settings = {}
            # Merge default settings with user-provided settings.
            settings = {**default_settings, **settings}
            # Construct a Constants object to hold settings.
            self.settings = Constants()
            # Put settings from the dictionary into the Constants object.
            for key, val in settings.items():
                setattr(self.settings, key, val)
            # Copy the recipes and output variables to ensure they are not shared
            # across instances.
            self.initialization_recipe = copy.deepcopy(self.initialization_recipe)
            self.update_recipe = copy.deepcopy(self.update_recipe)
            self.collect_recipe = copy.deepcopy(self.collect_recipe)

        initialization_recipe = []
        update_recipe = []
        collect_recipe = []

        def execute_recipe(self, sim, state, parameters, recipe):
            """
            Execute each Task in the given Recipe, in order.

            .. rubric:: Args

            sim: Simulation
                The Simulation object.
            state: dict
                The State object.
            parameters: dict
                The Parameters object.
            recipe: list
                The Recipe, a list of Tasks.

            .. rubric:: Returns

            state: dict
                The State object after executing the Recipe.
            parameters: dict
                The Parameters object after executing the Recipe.
            """
            for func in recipe:
                state, parameters = func(sim, state, parameters)
            return state, parameters


After instantiating an Algorithm object, users can populate its Recipes by assigning Tasks to each Recipe. For example, the mean-field algorithm can be defined from an empty Algorithm object as:

.. code-block:: python

    from qclab import Algorithm
    import qclab.tasks as tasks
    from functools import partial

    # Create an empty Algorithm object.
    algorithm = Algorithm()
    # Populate the initialization recipe.
    algorithm.initialization_recipe = [
            tasks.initialize_variable_objects,
            tasks.initialize_norm_factor,
            tasks.initialize_z,
            tasks.update_h_q_tot,
    ]
    # Populate the update recipe.
    algorithm.update_recipe = [
        # Begin RK4 integration steps.
        # RK4 steps excluded for brevity.
        # End RK4 integration steps.
        tasks.update_wf_db_rk4,
        tasks.update_h_q
    ]
    # Populate the collect recipe.
    algorithm.collect_recipe = [
        tasks.update_t,
        tasks.update_dm_db_mf,
        tasks.update_quantum_energy,
        tasks.update_classical_energy,
        tasks.collect_t,
        tasks.collect_dm_db,
        tasks.collect_classical_energy,
        tasks.collect_quantum_energy,
    ]


Each Recipe is executed by the method ``algorithm.execute_recipe``. The initialization Recipe is executed once at the beginning of the simulation, the update Recipe is executed at each update time step of the simulation, and the collect Recipe is executed at each collect time step to gather and process results.


Mean-Field Example
-------------------------------

As an example of a complete algorithm we include the source code for the mean-field algorithm below. This algorithm is defined in the module ``qclab.algorithms.mean_field`` (class ``MeanField``) and uses Tasks from the ``qclab.tasks`` module to populate its Recipes.

.. list-table:: Mean-field collected observables
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Description
   * - ``quantum_energy``
     - The quantum energy of the system.
   * - ``classical_energy``
     - The classical energy of the system.
   * - ``dm_db``
     - The diabatic density matrix of the quantum subsystem.
   * - ``t``
     - The time points of the simulation.

.. dropdown:: View full source
   :icon: code

   .. literalinclude:: ../../src/qclab/algorithms/mean_field.py
      :language: python
      :linenos:
      :pyobject: MeanField

.. _fssh_source:

Surface Hopping Example
-------------------------------

As an additional example of a complete algorithm we include the source code for the fewest-switches surface hopping (FSSH) algorithm below. This algorithm is defined in the module ``qclab.algorithms.fewest_switches_surface_hopping`` (class ``FewestSwitchesSurfaceHopping``) and uses Tasks from the ``qclab.tasks`` module to populate its Recipes.

.. list-table:: FSSH collected observables
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Description
   * - ``quantum_energy``
     - The quantum energy of the system.
   * - ``classical_energy``
     - The classical energy of the system.
   * - ``dm_db``
     - The diabatic density matrix of the quantum subsystem.
   * - ``t``
     - The time points of the simulation.


.. dropdown:: View full source
   :icon: code

   .. literalinclude:: ../../src/qclab/algorithms/fewest_switches_surface_hopping.py
      :language: python
      :linenos:
      :pyobject: FewestSwitchesSurfaceHopping

.. _cfssh_source:

Coherent Fewest-Switches Surface Hopping Example
------------------------------------------------

The coherent fewest-switches surface hopping (C-FSSH) algorithm of Tempelaar and Reichman (J. Chem. Phys. **148**, 102309, 2018) is defined in the module ``qclab.algorithms.fewest_switches_surface_hopping`` (class ``CoherentFewestSwitchesSurfaceHopping``) and uses Tasks from the ``qclab.tasks`` module to populate its Recipes.
Each trajectory has one branch per adiabatic state, which starts in that state and is propagated as in FSSH. All branches of a trajectory share the initial classical coordinates and the random numbers for the hops.
The adiabatic populations follow from the active surfaces of the branches. The adiabatic coherences follow from pairs of branches that are both on their initial active surface: each pair contributes a phase factor, from the difference between the accumulated phases of its two branches, multiplied by the overlap of their classical wavepackets.
The overlap is the parameter-free form of Bondarenko and Tempelaar (J. Chem. Phys. **158**, 054117, 2023), evaluated from the differences between the physical positions and momenta of the two branches (see :ref:`physical_z_conj`).

The settings ``num_trajs`` and ``batch_size`` count branches, so both must be multiples of the number of quantum states, and the number of sampled initial classical coordinates is ``num_trajs`` divided by that number.
The classical wavepackets represent zero-point fluctuations, so the classical coordinates should be sampled from a Boltzmann rather than a Wigner distribution.
The overlap is a product over the classical coordinates of the Model, so the same system defined in linear combinations of these coordinates generally yields a different density matrix.

.. list-table:: C-FSSH settings
   :header-rows: 1
   :widths: 30 70

   * - Setting
     - Description
   * - ``fssh_deterministic``
     - Whether each trajectory has one branch per adiabatic state. Must be ``True`` (default).
   * - ``gauge_fixing``
     - Gauge-fixing mode for the eigenvectors of the branches (default ``"sign_overlap"``). The eigenvectors of the branch pairs always use ``"phase_overlap"``.
   * - ``use_gauge_field_force``
     - Whether to add the gauge-field force (default ``False``).

.. list-table:: C-FSSH collected observables
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Description
   * - ``quantum_energy``
     - The quantum energy of the system.
   * - ``classical_energy``
     - The classical energy of the system.
   * - ``dm_db``
     - The diabatic density matrix of the quantum subsystem.
   * - ``t``
     - The time points of the simulation.

.. dropdown:: View full source
   :icon: code

   .. literalinclude:: ../../src/qclab/algorithms/fewest_switches_surface_hopping.py
      :language: python
      :linenos:
      :pyobject: CoherentFewestSwitchesSurfaceHopping

.. _msmash_source:

Multi-State Mapping Approach to Surface Hopping Example
-------------------------------------------------------

The multi-state mapping approach to surface hopping (MSMASH) of Runeson and Manolopoulos (J. Chem. Phys. **159**, 094115, 2023) is defined in the module ``qclab.algorithms.multi_state_mapping_approach_to_surface_hopping`` (class ``MultiStateMappingApproachToSurfaceHopping``).
The diabatic wavefunction is sampled from the focused spin-mapping ensemble, the classical coordinates are propagated on the adiabatic surface with the largest population, and hops occur deterministically when that surface changes.
Each trajectory is focused on the supplied initial diabatic wavefunction, which is normalized first and may be a superposition (see ``functions.sample_wf_db_focused``).
Besides the supplied wavefunction, the basis in which the sample is focused consists of the vectors closest to the diabatic basis of the Model, so for more than two states and an initial superposition, the same system defined in a different diabatic basis generally yields different dynamics.
Each crossing is located by bisection and resolved by an energy-conserving rescaling of the physical momentum, or by a reversal of the physical momentum if the hop is frustrated.
Up to 10 crossings are resolved per update time step, and each crossing time is located with 10 bisection iterations, matching the multimash reference implementation.

.. list-table:: MSMASH settings
   :header-rows: 1
   :widths: 30 70

   * - Setting
     - Description
   * - ``gauge_fixing``
     - Eigenvector gauge-fixing mode (default ``"sign_overlap"``).
   * - ``use_gauge_field_force``
     - Whether to add the gauge-field force (default ``False``).
   * - ``reverse_frustrated_hops``
     - Whether to reverse the physical momentum along a weighted sum of derivative couplings (Eq. (E2) of Runeson and Manolopoulos (2023)) on a frustrated hop (default ``True``). The reversal conserves the classical energy (see :ref:`physical_z_conj` for its assumptions).

.. list-table:: MSMASH collected observables
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Description
   * - ``quantum_energy``
     - The quantum energy of the system, the energy of the active adiabatic surface.
   * - ``classical_energy``
     - The classical energy of the system.
   * - ``dm_db``
     - The diabatic density matrix from the MASH population and coherence estimators.
   * - ``t``
     - The time points of the simulation.

Portions of this implementation are derived from `multimash <https://github.com/jruneson/multimash>`_, Copyright (c) 2023 Johan Runeson, used under the MIT License; the license text is distributed with QC Lab as ``src/qclab/algorithms/licenses/multimash_LICENSE``.

.. dropdown:: View full source
   :icon: code

   .. literalinclude:: ../../src/qclab/algorithms/multi_state_mapping_approach_to_surface_hopping.py
      :language: python
      :linenos:
      :pyobject: MultiStateMappingApproachToSurfaceHopping

.. _lzsh_source:

Landau–Zener Surface Hopping Example
------------------------------------

We also include the source code for the Landau–Zener surface hopping (LZSH) algorithm below. This algorithm is defined in the module ``qclab.algorithms.landau_zener_surface_hopping`` (class ``LandauZenerSurfaceHopping``) and uses Tasks from the ``qclab.tasks`` module to populate its Recipes.

.. list-table:: LZSH collected observables
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Description
   * - ``quantum_energy``
     - The quantum energy of the system.
   * - ``classical_energy``
     - The classical energy of the system.
   * - ``dm_db``
     - The diabatic density matrix of the quantum subsystem.
   * - ``t``
     - The time points of the simulation.


.. dropdown:: View full source
   :icon: code

   .. literalinclude:: ../../src/qclab/algorithms/landau_zener_surface_hopping.py
      :language: python
      :linenos:
      :pyobject: LandauZenerSurfaceHopping

.. _spin_lsc_source:

Spin-Mapping Linearized Semiclassical Example
---------------------------------------------

The spin-mapping linearized semiclassical (spin-LSC) algorithm of Runeson and Richardson (J. Chem. Phys. **152**, 084110, 2020) is defined in the module ``qclab.algorithms.spin_mapping_linearized_semiclassical`` (class ``SpinMappingLinearizedSemiclassical``) and uses Tasks from the ``qclab.tasks`` module to populate its Recipes.
The diabatic wavefunction is sampled from focused initial conditions in the W representation, and the classical coordinates are propagated with the corresponding force, which includes a zero-point energy correction.
Each trajectory is focused on the supplied initial diabatic wavefunction, which is normalized first and may be a superposition (see ``functions.sample_wf_db_focused``).
Besides the supplied wavefunction, the basis in which the sample is focused consists of the vectors closest to the diabatic basis of the Model, so for more than two states and an initial superposition, the same system defined in a different diabatic basis generally yields different dynamics.

.. list-table:: Spin-LSC collected observables
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Description
   * - ``quantum_energy``
     - The quantum energy of the system, from the W-representation density matrix.
   * - ``classical_energy``
     - The classical energy of the system.
   * - ``dm_db``
     - The diabatic density matrix from the W-representation population and coherence estimators.
   * - ``t``
     - The time points of the simulation.

This implementation was developed and validated with reference to `SQD <https://github.com/mandalgrouptamu/SQD>`_, used with permission from Arkajit Mandal.

.. dropdown:: View full source
   :icon: code

   .. literalinclude:: ../../src/qclab/algorithms/spin_mapping_linearized_semiclassical.py
      :language: python
      :linenos:
      :pyobject: SpinMappingLinearizedSemiclassical

.. _naf_source:

Nonadiabatic Field Example
--------------------------

The nonadiabatic field (NaF) algorithm of Liu and co-workers (J. Phys. Chem. Lett. **15**, 644, 2024; J. Chem. Theory Comput. **21**, 3775, 2025), with covariant–covariant correlation functions (NaF-cc), is defined in the module ``qclab.algorithms.nonadiabatic_field`` (class ``NonadiabaticField``) and uses Tasks from the ``qclab.tasks`` module to populate its Recipes.
The diabatic wavefunction of each trajectory is sampled uniformly, independently of the supplied initial wavefunction.
The supplied and sampled wavefunctions together set the weight of the trajectory and the initial value of the density matrix that determines the forces.
This density matrix also determines the hops, and differs from the collected density matrix ``dm_db``.
The classical coordinates are propagated with the force on the active surface and an effective nonadiabatic force, which arises from the coherences between adiabatic states and from which the component along the physical momentum is removed.
A trajectory hops to the adiabatic state with the largest population in the density matrix that determines the forces as soon as that is not the active surface, with an energy-conserving rescaling of the physical momentum along itself.
If the kinetic energy does not suffice, the hop is frustrated and the trajectory continues on its active surface, without a reversal of the physical momentum.

The weight of a trajectory can be negative and averages to 1 over the sampled wavefunctions.
The collected energies and density matrix include it, so the trace of the density matrix equals 1 only on average, and populations can be negative, in particular for a small number of trajectories.
The initial wavefunction is normalized first and may be a superposition, in which case the density matrix that determines the forces is initialized in the basis described in ``functions.calc_wf_aligned_basis``.
For more than two states and an initial superposition, the same system defined in a different diabatic basis therefore generally yields different dynamics.
The classical Hamiltonian is assumed to be the sum of a kinetic energy that depends on the physical momenta only and a potential energy that depends on the physical positions only, and the quantum–classical interaction Hamiltonian to depend on the physical positions only.
See :ref:`physical_z_conj` for how the physical momenta are determined from the Model.

.. list-table:: NaF collected observables
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Description
   * - ``quantum_energy``
     - The quantum energy of the system, the energy of the active adiabatic surface multiplied by the trajectory weight.
   * - ``classical_energy``
     - The classical energy of the system multiplied by the trajectory weight.
   * - ``dm_db``
     - The diabatic density matrix from the covariant–covariant correlation functions, including the trajectory weight.
   * - ``t``
     - The time points of the simulation.

This implementation was developed and validated with reference to `hNaF <https://github.com/jianliugroup/hNaF>`_, Copyright 2025 Jian Liu Research Group, Peking University, used under the Apache License, Version 2.0; the license text and notice are distributed with QC Lab as ``src/qclab/algorithms/licenses/hNaF_LICENSE`` and ``src/qclab/algorithms/licenses/hNaF_NOTICE``.

.. dropdown:: View full source
   :icon: code

   .. literalinclude:: ../../src/qclab/algorithms/nonadiabatic_field.py
      :language: python
      :linenos:
      :pyobject: NonadiabaticField

.. _ab_initio_mf_source:

Ab Initio Mean-Field Example
----------------------------
As an example of an Algorithm customized to Model objects defined in an adiabatic basis for compatibility with *ab initio* calculations, here we include the source code for the *ab initio*
mean-field (Ehrenfest) algorithm implemented in the module ``qclab.algorithms.mean_field`` (class ``MeanFieldAbInitio``).

.. list-table:: *Ab initio* mean-field collected observables
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Description
   * - ``quantum_energy``
     - The quantum energy of the system.
   * - ``classical_energy``
     - The classical energy of the system.
   * - ``dm_adb``
     - The adiabatic density matrix of the quantum subsystem.
   * - ``t``
     - The time points of the simulation.


.. dropdown:: View full source
   :icon: code

   .. literalinclude:: ../../src/qclab/algorithms/mean_field.py
      :language: python
      :linenos:
      :pyobject: MeanFieldAbInitio

.. _ab_initio_fssh_source:

Ab Initio Surface Hopping Example
---------------------------------
We also include the source code for the *ab initio* fewest-switches surface hopping algorithm implemented in the module ``qclab.algorithms.fewest_switches_surface_hopping``
(class ``FewestSwitchesSurfaceHoppingAbInitio``).

.. list-table:: *Ab initio* FSSH collected observables
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Description
   * - ``quantum_energy``
     - The quantum energy of the system.
   * - ``classical_energy``
     - The classical energy of the system.
   * - ``dm_adb``
     - The adiabatic density matrix of the quantum subsystem.
   * - ``t``
     - The time points of the simulation.


.. dropdown:: View full source
   :icon: code

   .. literalinclude:: ../../src/qclab/algorithms/fewest_switches_surface_hopping.py
      :language: python
      :linenos:
      :pyobject: FewestSwitchesSurfaceHoppingAbInitio

.. _ab_initio_lzsh_source:

Ab Initio Landau–Zener Surface Hopping Example
----------------------------------------------
We also include the source code for the *ab initio* Landau–Zener surface hopping algorithm implemented in the module ``qclab.algorithms.landau_zener_surface_hopping``
(class ``LandauZenerSurfaceHoppingAbInitio``). Hops use only the Landau–Zener probabilities, which follow from the adiabatic energies, so derivative couplings are
calculated only before the dynamics start, to initialize the adiabatic connection; during the dynamics, the adiabatic connection follows from wavefunction overlaps (the default).
The adiabatic wavefunction ``wf_adb`` is propagated as in *ab initio* fewest-switches surface hopping and gives the coherences of ``dm_adb``. The multi-state target selection rule is set by the ``target_selection`` keyword argument of ``update_hop_prob_lzsh`` in the update Recipe
(default ``"maximum_curvature"``).

.. list-table:: *Ab initio* LZSH collected observables
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Description
   * - ``quantum_energy``
     - The quantum energy of the system.
   * - ``classical_energy``
     - The classical energy of the system.
   * - ``dm_adb``
     - The adiabatic density matrix of the quantum subsystem.
   * - ``t``
     - The time points of the simulation.


.. dropdown:: View full source
   :icon: code

   .. literalinclude:: ../../src/qclab/algorithms/landau_zener_surface_hopping.py
      :language: python
      :linenos:
      :pyobject: LandauZenerSurfaceHoppingAbInitio

.. _ab_initio_spin_lsc_source:

Ab Initio Spin-Mapping Linearized Semiclassical Example
-------------------------------------------------------
We also include the source code for the *ab initio* spin-mapping linearized semiclassical (spin-LSC) algorithm implemented in the module ``qclab.algorithms.spin_mapping_linearized_semiclassical``
(class ``SpinMappingLinearizedSemiclassicalAbInitio``). It combines the *ab initio* mean-field algorithm with the focused sampling, force and estimators of spin-LSC (see :ref:`spin_lsc_source`).
Each trajectory is focused on the supplied initial adiabatic wavefunction ``wf_adb``, which is normalized first and may be a superposition (see ``functions.sample_wf_db_focused``), so the sample is focused in the adiabatic basis, which Mannouch and Richardson suggest is advantageous for systems close to the Born–Oppenheimer limit (J. Chem. Phys. **153**, 194110, 2020).
The zero-point energy correction to the force requires the gradients of all adiabatic states, which are therefore calculated at every update time step.
A focused sample is a superposition of adiabatic states whose relative signs are set by the eigenvectors returned by the electronic-structure calculation before the dynamics start, so individual trajectories depend on that choice of signs; for an initial adiabatic state, converged trajectory averages do not.

.. list-table:: *Ab initio* spin-LSC collected observables
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Description
   * - ``quantum_energy``
     - The quantum energy of the system, from the W-representation density matrix.
   * - ``classical_energy``
     - The classical energy of the system.
   * - ``dm_adb``
     - The adiabatic density matrix from the W-representation population and coherence estimators.
   * - ``t``
     - The time points of the simulation.


.. dropdown:: View full source
   :icon: code

   .. literalinclude:: ../../src/qclab/algorithms/spin_mapping_linearized_semiclassical.py
      :language: python
      :linenos:
      :pyobject: SpinMappingLinearizedSemiclassicalAbInitio
