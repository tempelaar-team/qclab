"""
This module tests the AbInitio Model.
"""

import numpy as np
import pytest
from qclab import Simulation, functions

# Imported from its own module, since qclab.models provides AbInitio only with ASE.
from qclab.models.ab_initio import AbInitio
from qclab.tasks import update_tasks


def _make_water_model():
    """
    Build an AbInitio Model of water, with approximate atom positions and masses.
    """
    model = AbInitio(
        {
            "atom_names": ["O", "H", "H"],
            "atom_positions": np.array(
                [[0.0, 0.0, 0.2], [0.0, 1.4, -0.9], [0.0, -1.4, -0.9]]
            ),
            "atom_masses": np.array([29157.0, 1837.0, 1837.0]),
            "num_quantum_states": 2,
        }
    )
    model.initialize_constants()
    return model


def test_ab_initio_mass_order():
    """
    The masses follow the order of the classical coordinates: x, y and z of the first
    atom, then of the second atom, etc.
    """
    model = _make_water_model()
    np.testing.assert_array_equal(
        model.constants.classical_coordinate_mass,
        [29157.0] * 3 + [1837.0] * 6,
    )


def test_ab_initio_free_motion():
    """
    Without quantum-classical forces, each atom moves with its momentum divided by its
    own mass, and the classical energy is the sum of the kinetic energies of the atoms.
    """
    model = _make_water_model()
    dt = 0.5
    sim = Simulation({"batch_size": 1, "num_trajs": 1, "dt_update": dt})
    sim.model = model
    atom_masses = model.constants.atom_masses
    atom_positions = model.constants.atom_positions
    m = model.constants.classical_coordinate_mass[np.newaxis]
    h = model.constants.classical_coordinate_weight[np.newaxis]
    atom_momenta = np.arange(1.0, 10.0).reshape(3, 3)
    z = functions.qp_to_z(
        atom_positions.reshape(1, -1), atom_momenta.reshape(1, -1), m, h
    )
    classical_force = model.get("dh_c_dzc")[0](model, {}, z=z)
    state = {
        "z": z,
        "classical_force": classical_force,
        "quantum_classical_force": np.zeros_like(z),
    }
    state, _ = update_tasks.update_q_velocity_verlet(sim, state, {})
    displacement = functions.z_to_q(state["z"], m, h).reshape(3, 3) - atom_positions
    np.testing.assert_allclose(
        displacement, atom_momenta / atom_masses[:, np.newaxis] * dt, rtol=1e-8
    )
    energy = model.get("h_c")[0](model, {}, z=z)
    np.testing.assert_allclose(
        energy, np.sum(atom_momenta**2 / (2 * atom_masses[:, np.newaxis]))
    )


def _make_diatomic_model():
    """
    Build an AbInitio Model of an HF-like diatomic molecule at zero temperature, with
    the bond along z and the stretch as its only normal mode.
    """
    atom_masses = np.array([1837.0, 34632.0])
    # Mass-weighted displacements that leave the center of mass at rest.
    stretch = np.zeros((6, 1))
    stretch[2, 0] = 1 / np.sqrt(atom_masses[0])
    stretch[5, 0] = -1 / np.sqrt(atom_masses[1])
    model = AbInitio(
        {
            "atom_names": ["H", "F"],
            "atom_positions": np.array([[0.0, 0.0, 1.7], [0.0, 0.0, 0.0]]),
            "atom_masses": atom_masses,
            "num_quantum_states": 2,
            "normal_mode": stretch / np.linalg.norm(stretch),
            "harmonic_frequency": np.array([0.019]),
            "kBT": 0.0,
        }
    )
    model.initialize_constants()
    return model


def test_ab_initio_wigner_sampling():
    """
    The initial coordinates of a diatomic molecule follow the Wigner distribution of
    the ground state of its stretch: the known spreads of the bond length and of the
    relative momentum, with the center of mass at rest.
    """
    model = _make_diatomic_model()
    z = model.get("init_classical")[0](model, {}, seed=np.arange(20000))
    m = model.constants.classical_coordinate_mass[np.newaxis]
    h = model.constants.classical_coordinate_weight[np.newaxis]
    q = functions.z_to_q(z, m, h)
    p = functions.z_to_p(z, m, h)
    mass_hydrogen, mass_fluorine = model.constants.atom_masses
    reduced_mass = mass_hydrogen * mass_fluorine / (mass_hydrogen + mass_fluorine)
    frequency = model.constants.harmonic_frequency[0]
    bond_length = q[:, 2] - q[:, 5]
    np.testing.assert_allclose(np.mean(bond_length), 1.7, rtol=0.02)
    np.testing.assert_allclose(
        np.std(bond_length), np.sqrt(0.5 / (reduced_mass * frequency)), rtol=0.02
    )
    np.testing.assert_allclose(
        np.std(p[:, 2]), np.sqrt(0.5 * reduced_mass * frequency), rtol=0.02
    )
    np.testing.assert_allclose(p[:, 2] + p[:, 5], 0, atol=1e-10)
    # Position of the center of mass times the total mass.
    np.testing.assert_allclose(
        mass_hydrogen * q[:, 2] + mass_fluorine * q[:, 5], mass_hydrogen * 1.7
    )
    energy = model.get("h_c")[0](model, {}, z=z)
    np.testing.assert_allclose(np.mean(energy), 0.25 * frequency, rtol=0.03)


def test_ab_initio_normal_mode_check():
    """
    Normal modes that are missing, not orthonormal or not given as columns raise a
    ValueError.
    """
    model = _make_diatomic_model()
    normal_mode = model.constants.normal_mode
    for wrong_mode in (2 * normal_mode, normal_mode.T, None):
        model.constants.normal_mode = wrong_mode
        with pytest.raises(ValueError, match="mass-weighted"):
            model.get("init_classical")[0](model, {}, seed=np.arange(2))
