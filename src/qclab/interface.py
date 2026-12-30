"""Shared behavior for ab-initio interfaces."""

import numpy as np
import warnings

class Interface:
    """Common entry point and overlap helpers for QC Lab interfaces.

    Backend-specific input generation and ab-initio calculations stay
    in the subclasses. Each subclass sets ``root_count_key`` to its native
    excited-state count setting.
    """

    root_count_key = None

    COMMON_DEFAULTS = {
        "method_es": "tddft",
        "basis": "6-31g",
        "functional": "pbe",
    }

    COMMON_SETTING_NAMES = frozenset({
        "method_es",
        "basis",
        "functional",
        "nroots",
    })

    @staticmethod
    def _prepare_kwargs(kwargs, allowed_names, defaults):
        normalized = {str(key).lower(): value for key, value in kwargs.items()}

        unknown = set(normalized) - set(allowed_names)
        if unknown:
            names = ", ".join(sorted(unknown))
            #raise TypeError(f"Unknown calculator setting(s): {names}")
            warnings.warn(f"Unknown calculator setting(s): {names}", UserWarning)
        return {**defaults, **normalized}


    def compute(self, atom_positions, properties):
        """Compute requested properties for the supplied geometry.

        Concrete interfaces must update their calculation geometry from
        ``atom_positions`` on every call and populate ``self.results``.
        """
        raise NotImplementedError(
            "Each ab-initio interface must implement compute()."
        )

    def _validate_method_es(self):
        method = self.kwargs.get("method_es")

        if not isinstance(method, str):
            raise ValueError(
                "method_es must be 'cis' or 'tddft'."
            )

        method = method.lower()
        if method not in {"cis", "tddft"}:
            raise ValueError(
                f"Unsupported method_es '{method}'. "
                "Allowed values are 'cis' and 'tddft'."
            )

        self.kwargs["method_es"] = method
        return method

    
    def _get_state_inds_gradient(self, state_inds_gradient):
        """
        Return a list of state indices for gradient calculations.

        If no indices are provided, defaults to all states (ground + excited).
        """
        if state_inds_gradient is None:
            num_states = int(self.kwargs.get(self.root_count_key)) + 1
            return [i for i in range(num_states)]
        elif isinstance(state_inds_gradient, (int, np.integer)):
            return [state_inds_gradient]
        else:
            return state_inds_gradient

    def _get_matrix_overlaps_s(self, num_electrons, mo_overlaps):
        """
        Compute blocks of the MO overlap matrix S. Return the blocks s_oo, s_ov, s_vo, s_vv.
        """
        s_oo = mo_overlaps[0:num_electrons, 0:num_electrons]
        s_ov = mo_overlaps[0:num_electrons, num_electrons:]
        s_vo = mo_overlaps[num_electrons:, 0:num_electrons]
        s_vv = mo_overlaps[num_electrons:, num_electrons:]
        return s_oo, s_ov, s_vo, s_vv

    def _compute_overlaps_gs_es(self, excited_amplitudes, s_oo, s_ov):
        """
        Compute single-spin GS(1)-ES(2) overlaps, including det(s_oo).
        The unchanged opposite-spin determinant is supplied by the caller.
        """
        a_matrix = s_oo
        sign, log_determinant = np.linalg.slogdet(a_matrix)
        determinant_a_matrix = sign * np.exp(log_determinant)
        w_matrix = np.linalg.solve(a_matrix, s_ov)
        x = np.asarray(excited_amplitudes)
        overlaps_gs_es = determinant_a_matrix * np.einsum("eia,ia->e", x, w_matrix)
        return overlaps_gs_es

    def _compute_overlaps_es_gs(self, excited_amplitudes, s_oo, s_vo):
        """
        Compute single-spin ES(1)-GS(2) overlaps, including det(s_oo).
        The unchanged opposite-spin determinant is supplied by the caller.
        """
        a_matrix = s_oo
        sign, log_determinant = np.linalg.slogdet(a_matrix)
        determinant_a_matrix = sign * np.exp(log_determinant)
        w_matrix = np.linalg.solve(a_matrix.T, s_vo.T).T
        x = np.asarray(excited_amplitudes).conj()
        overlaps_es_gs = determinant_a_matrix * np.einsum("eia,ai->e", x, w_matrix)
        return overlaps_es_gs

    def _compute_overlaps_es_es(
        self, geometry_1_amplitudes, geometry_2_amplitudes, s_oo, s_ov, s_vo, s_vv
    ):
        """
        Compute overlap between excited states at geometry 1 and excited states at geometry 2.
        """
        a_matrix = s_oo
        num_occupied_orbitals = a_matrix.shape[0]
        x1 = np.asarray(geometry_1_amplitudes)
        x2 = np.asarray(geometry_2_amplitudes)
        sign, log_determinant = np.linalg.slogdet(a_matrix)
        determinant_a_matrix = sign * np.exp(log_determinant)
        inverse_a_matrix = np.linalg.solve(a_matrix, np.eye(num_occupied_orbitals))
        g_matrix = inverse_a_matrix @ s_ov
        overlap = np.zeros(
            (x1.shape[0], x2.shape[0]),
            dtype=np.result_type(x1, x2, s_oo, s_ov, s_vo, s_vv, np.float64),
        )
        for j in range(num_occupied_orbitals):
            aj = a_matrix[j, :]
            column_j = inverse_a_matrix[:, j]
            delta = s_vo - aj[None, :]
            delta_dot_column_j = delta @ column_j
            delta_dot_g = delta @ g_matrix
            for i in range(num_occupied_orbitals):
                q = inverse_a_matrix[i, j]
                gi = g_matrix[i, :]
                aji = a_matrix[j, i]
                delta_i = delta[:, i]
                alpha = s_vv - s_vo[:, i][:, None] - s_ov[j, :][None, :] + aji
                b21 = (delta_dot_g - delta_i[:, None]) + alpha * (gi[None, :] - 1.0)
                b22 = 1.0 + delta_dot_column_j[:, None] + alpha * q
                determinant_m = determinant_a_matrix * (gi[None, :] * b22 - q * b21)
                conjx = np.conj(x1[:, j, :])
                x2i = x2[:, i, :]
                overlap += np.einsum(
                    "eb,fa,ba->ef", conjx, x2i, determinant_m, optimize=True
                )
        return overlap
