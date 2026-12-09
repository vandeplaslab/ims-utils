"""Ion mobility conversions (K0, 1/K0 and collision cross section)."""

from __future__ import annotations

import warnings

import numpy as np
from scipy import constants

T_ZERO = 273.15
N2_MW = 28


def k_zero_to_ccs(
    k_zero: float | np.ndarray,
    charge: int | np.ndarray,
    mz: float | np.ndarray,
    temperature: float,
    gas_mw: float = N2_MW,
) -> float | np.ndarray:
    """Convert k0 to collision cross section.

    Parameters
    ----------
    k_zero : float
        K zero value(s) to use during conversion.
    charge : int
        Charge of the molecule that was used to calculate the CCS.
    mz : float
        m/z value that was used to calculate the CCS.
    temperature : float
        Temperature of the gas tube. This should be provided in Kelvin and if not, we will check if its less than 100
        and if so, we convert to Kelvin.
    gas_mw : float
        Molecular weight of the gas molecule. By default, we use nitrogen.

    Returns
    -------
    CCS : np.ndarray
        Computed collision cross section value(s).
    """
    if temperature < 100:
        temperature = 273.15 + temperature
    mz = mz * constants.u
    gas_mw = gas_mw * constants.u
    mu = mz * gas_mw / (mz + gas_mw)
    n_zero = constants.atm / (constants.k * T_ZERO)
    return (
        (3.0 / 16.0)
        * (1 / n_zero)
        * np.sqrt(2 * np.pi / (mu * constants.k * temperature))
        * ((abs(charge) * constants.e) / (k_zero * 1e-4))
    ) * 1e20  # convert to A^2


def one_over_k_zero_to_ccs(
    one_over_k_zero: int | float | np.ndarray, charge: int, mz: float, temperature: float, gas_mw: float = N2_MW
) -> float | np.ndarray:
    """Convert 1/k0 to collision cross section.

    Parameters
    ----------
    one_over_k_zero : float
        One over K zero value(s) to use during conversion.
    charge : int
        Charge of the molecule that was used to calculate the CCS.
    mz : float
        m/z value that was used to calculate the CCS.
    temperature : float
        Temperature of the gas tube. This should be provided in Kelvin and if not, we will check if its less than 100
        and if so, we convert to Kelvin.
    gas_mw : float
        Molecular weight of the gas molecule. By default, we use nitrogen.

    Returns
    -------
    CCS : np.ndarray
        Computed collision cross section value(s).
    """
    if temperature < 100:
        temperature = 273.15 + temperature
    return k_zero_to_ccs(1 / one_over_k_zero, charge, mz, temperature, gas_mw)


def get_optimal_temperature(ccs: float, k_zero: float, charge: int, mz: float) -> float:
    """Reverse engineer the temperature used by Bruker.

    Parameters
    ----------
    ccs : float
        Correct CCS value calculated using Bruker's internal method.
    k_zero : float
        K zero value that was used to convert to CCS.
    charge : int
        Charge of the molecule that was used to calculate the CCS.
    mz : float
        m/z value that was used to calculate the CCS.

    This function should not be necessary, however, when I try to compute the CCS value using the temperature available
    in the sqlite file, the CCS is always off by several Angstrom which is not acceptable.
    I've tried few different things and it never quite works out, so instead, we can reverse-calculate the temperature
    to give us the correct CCS value (correct in the sense that it matches that of Bruker).
    I've tested this on several datasets and multiple ions to make sure it was reliable and it appears to be.

    This approach is only valid for 1/-1 charge.
    """
    from scipy.optimize import minimize_scalar

    def _func(x: float):
        new_ccs = k_zero_to_ccs(k_zero, charge, mz, x)
        return abs(ccs - new_ccs)

    result = minimize_scalar(_func, bounds=(273.15 + 15, 273.15 + 40), method="bounded")
    if not result.success:
        warnings.warn("Minimization function did not converge.", stacklevel=2)
    return result.x - 273.15
