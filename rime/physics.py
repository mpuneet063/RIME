"""Ice-accretion physics for a cylinder (Makkonen 2000; ISO 12494).

Mass flux onto a cylinder of diameter D, per unit length:
    dM/dt = a1 * a2 * a3 * w * V * D
With a2 = a3 = 1 (dry rime growth) and M = rho_i * pi/4 * (D^2 - D0^2), the radial
ice thickness grows at
    d(thk)/dt = E * w * V / (pi * rho_i)
which is independent of D. Here w is the liquid water content and E the collision
efficiency. The Icetek MCMS reports an *effective* LWC, which we treat as E * w.

All per-minute increments below are returned in millimetres of ice for one minute,
before a fitted scale factor is applied.
"""
import numpy as np

RHO_ICE_MAX = 917.0  # kg/m3, pure ice


def macklin_density(v, t_c, mvd_um=20.0):
    """Rime density in kg/m3 from Macklin (1962): rho = 110 * R**0.76,
    R = -(MVD/2) * V / Ts, MVD in micrometres, Ts (deg C) taken as air temperature.
    Clipped to [100, 917] kg/m3 (Macklin is only fitted for 1 < R < ~17)."""
    v = np.asarray(v, dtype=float)
    ts = np.minimum(np.asarray(t_c, dtype=float), -0.1)
    r = (mvd_um / 2.0) * np.maximum(v, 0.0) / (-ts)
    return np.clip(110.0 * np.power(r, 0.76), 100.0, RHO_ICE_MAX)


def frozen(t_c, t_max=0.0):
    """1 where accretion is possible (air temperature at or below t_max), else 0."""
    return (np.asarray(t_c, dtype=float) <= t_max).astype(float)


def increment_const(lwc_gm3, v, t_c):
    """Per-minute thickness increment (mm) with unit scale: w * V * 60 s * 1000 mm/m,
    in kg/m2. Multiply by k = E/(pi*rho_i) [m3/kg] to get mm. Fitting k gives an
    implied rime density rho = 1/(pi*k) when E is already folded into w."""
    w = np.asarray(lwc_gm3, dtype=float) * 1e-3  # kg/m3
    return frozen(t_c) * w * np.maximum(np.asarray(v, dtype=float), 0.0) * 60.0 * 1e3


def increment_macklin(lwc_gm3, v, t_c, mvd_um=20.0):
    """Per-minute thickness increment (mm) using Macklin density: with a fitted scale
    s, s = 1 means the measured effective LWC and Macklin density fully explain growth."""
    rho = macklin_density(v, t_c, mvd_um)
    return increment_const(lwc_gm3, v, t_c) / (np.pi * rho)


def lwc_proxy(rh, t_c, rh0):
    """Crude in-cloud LWC proxy (g/m3) for sites without an icing sensor:
    rises linearly from 0 at RH = rh0 to 1 at RH = 100 %, only below 0 deg C.
    The scale is absorbed by the fitted physics coefficient."""
    rh = np.asarray(rh, dtype=float)
    return frozen(t_c) * np.clip((rh - rh0) / (100.0 - rh0), 0.0, 1.0)
