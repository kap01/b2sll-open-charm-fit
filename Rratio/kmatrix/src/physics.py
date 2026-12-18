import sys
PROJECT_ROOT = "/users/sd22284/b2sll_open_charm/repo/Rratio/kmatrix/src/"
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import gc
from chew_mandelstams import EPSILON, s_threshold, sqrt_func
from loading import load_cm_vals, build_cm_filename

hcsq_conversion = 3.894e5  # GeV^2 * nb, convert from natural units to nb for the cross sections

## ------------------------------------------------------------------ kinematics
def Kallen_triangle_function(x, y, z):
    return x**2 + y**2 + z**2 - 2*x*y - 2*y*z - 2*z*x


def breakup_q2(s, m1, m2=None):
    """Square of the breakup momentum q(s) for a channel with two legs of
    mass m1, m2 (equal-mass channel if m2 is omitted)."""
    if m2 is None:
        m2 = m1
    return Kallen_triangle_function(s, m1**2, m2**2) / (4*s)


def breakup_q(q2):
    """Principal-branch analytic continuation of q(s) = sqrt(q^2(s))."""
    return sqrt_func(q2)

def phsp_function(sqrt_s, q):
    rho = np.real(q / (8.0 * np.pi * sqrt_s))
    return rho        


## ---------------------------------------------------------- vertex factors
def Blatt_Weisskopf_sq(z, l):
    """Square of Blatt-Weisskopf form factor, base function, takes input as
     non-squared i.e. you would input (q/q0)^2"""

    z = np.asarray(z) ## ensure array

    if l == 0:
        return np.ones_like(z)
    elif l == 1:
        return 1.0 / (1.0 + z**2)
    elif l == 2:
        return 1. / (9. + 3.* z**2 + z**4)
    elif l == 3:
        return 1. / (225. + 45.* z**2 + 6.* z**4 + z**6)
    elif l == 4:
        return 1. / (11025. + 1575.* z**2 + 135.* z**4 + 10*z**6 + z**8)
    else:
        raise ValueError(f"orbital angular momentum L={l} not implemented (only L < 5)")

def vertex_factor_sq(q, q2, l, z0):
    """Square of the vertex factor for a single channel, square of eqn (2)
    and left unrooted as used as squared function later."""
    z = q * z0
    Fsq = Blatt_Weisskopf_sq(z, l)
    if l == 0: ## save time not raising to the power 0
        return Fsq
    else:
        return (z0**2 * q2)**l * Fsq

## keep with above as both useful in later development
def vertex_factor(vfs):
    return sqrt_func(vfs) 

def Chew_Mandelstamm(s, channel_setup, channel_idx):
    ref_s, ref_cm = load_cm_vals(channel_setup, channel_idx)
    if np.nanmax(s.real) > np.nanmax(ref_s):
        raise ValueError(f"\033[1;95;47m[PHYSICS ERROR]\033[0m Data point {np.nanmax(s)} is out of range for Chew Mandelstam lookup table for {channel_setup.names[channel_idx]} with max {np.nanmax(ref_s)}")
    if np.nanmin(s.real) < np.nanmin(ref_s):
        raise ValueError(f"\033[1;95;47m[PHYSICS ERROR]\033[0m Data point {np.nanmin(s)} is out of range for Chew Mandelstam lookup table for {channel_setup.names[channel_idx]} with min {np.nanmin(ref_s)}")
    # closest_idx = (np.abs(s.real[..., None]-ref_s)).argmin(axis=-1)
    ##  note np.interp needs an ascending axis and will not take complex values
    order = np.argsort(ref_s)
    cm_vals = (np.interp(s.real, ref_s[order], ref_cm[order].real)
               + 1j * np.interp(s.real, ref_s[order], ref_cm[order].imag))
    # cm_vals = ref_cm[closest_idx]
    del ref_s, ref_cm
    gc.collect()
    return cm_vals

## ------------------------------------------------------------- save kinematics
class Kinematics:
    """Container class for all quantitiesthat does NOT depend on fit parameters, will
    be true for a given set of s points. Build once per grid with precompute_kinematics()."""
    __slots__ = ("sqrt_s", "s", "q2", "q", "Sigma", "n", "rho")
 
    def __init__(self, sqrt_s, s, q2, q, Sigma, n, rho):
        self.sqrt_s = sqrt_s
        self.s = s
        self.q2 = q2          # (N_s, N_ch) complex
        self.q = q             # (N_s, N_ch) complex
        self.Sigma = Sigma    # (N_s, N_ch) complex
        self.n = n             # (N_s, N_ch) complex
        self.rho = rho         # (N_s, N_ch) real
 
 
def precompute_kinematics(sqrt_s, setup):
    """Compute q2_k(s), q_k(s), Sigma_k(s), n_k(s), rho_k(s) for every
    channel, once, for a fixed s-grid. Call this once (e.g. in
    AsymChi2.__init__, or once per plotting grid in reporting.py) and
    reuse the result -- never call it inside a per-MIGRAD-iteration cost
    function."""
    print(f"\033[1;95m[PHYSICS INFO]\033[0m Start calculating the kinematics for {len(sqrt_s)} s-value(s)...")

    ## pull these out of setup to make syntax easier
    sqrt_s = np.atleast_1d(sqrt_s).astype(complex)
    s      = sqrt_s.astype(complex) ** 2
    N_s    = s.shape[0]
    N_ch   = setup.N_ch
    z0     = complex(setup.z0)
    q0     = 1/z0
    print(f"               (will be loading CM functions from ref files of the form: \n               "+ build_cm_filename(setup, -1)+")")
 
    ## setup arrays to store the set of values for each sqrt_s point and
    ## per each channel with own mass and o.a.m.
    q2_arr  = np.zeros((N_s, N_ch), dtype=complex)
    q_arr   = np.zeros((N_s, N_ch), dtype=complex)
    n       = np.zeros((N_s, N_ch, N_ch), dtype=complex)
    Sigma   = np.zeros((N_s, N_ch, N_ch), dtype=complex)
    rho     = np.zeros((N_s, N_ch), dtype=complex)
 
    for k in range(N_ch):
        m1, m2, l       = setup.masses[k].astype(complex), setup.masses2[k].astype(complex), setup.oam[k]
        q2              = breakup_q2(s, m1, m2)## calculated separately to use in functions more easily
        q               = breakup_q(q2) 
        q2_arr[:, k]    = q2
        q_arr[:, k]     = q
        rho[:, k]       = phsp_function(sqrt_s, q)
        n[:, k, k]      = vertex_factor(vertex_factor_sq(q, q2, l, z0)) ## diagonal matrix
        Sigma[:, k, k]  = Chew_Mandelstamm(sqrt_s, setup, k)  ## diagonal matrix
        del m1, m2, l, q2, q ## variables to be used again next iteration
 
    print("               ... finished calculation")
    return Kinematics(sqrt_s, s, q2_arr, q_arr, Sigma, n, rho)




## ------------------------------------------------------------- K-matrix / amplitude
def build_K(s, bare_masses, g, c):
    """bare_masses: (n_res,); g: (n_res, N_ch). Returns K: (N_s, N_ch, N_ch).
    Unchanged: real, symmetric pole expansion, Eq. (9) (background term
    omitted, matching the existing config)."""
    s = np.atleast_1d(s).real
    n_res = bare_masses.shape[0]
    N_ch = g.shape[1]
    K = np.zeros((s.shape[0], N_ch, N_ch), dtype=float)
    for a in range(n_res):
        denom = bare_masses[a]**2 - s
        denom = np.where(np.abs(denom) < EPSILON, EPSILON, denom)
        ga = g[a]
        K += (ga[None, :, None] * ga[None, None, :]) / denom[:, None, None]
    K += c[None, :, :]
    return K


def M_matrix(bare_masses, g, c, setup, kinematics):
    """Full K-matrix scattering amplitude, Eq. (1):
        M(s) = n(s) [1 - K(s) Sigma(s)]^-1 K(s) n(s)
    kinematics  : instance of class storing
        s           : the (array) of s values 
        Sigma       : the self energy function with shape (N_s, N_ch, N_ch)
        n           : vertex matrix with diagonal elements, shape (N_ch, N_ch)
    and we have free parameters as input:
    bare_masses : numpy array of the resonance masses (the free parameters)
    g           : numpy array of the coupling strengths (the free parameters)
    """

    N_s = kinematics.s.shape[0]
    N_ch = setup.N_ch
    K = build_K(kinematics.s, bare_masses, g, c).astype(complex)
    I = np.broadcast_to(np.eye(N_ch, dtype=complex), (N_s, N_ch, N_ch))
    bracket = np.matmul(np.linalg.inv(I - np.matmul(K, kinematics.Sigma)), K)
    
    return np.matmul(kinematics.n, np.matmul(bracket, kinematics.n))



## ------------------------------------------------------------------ R model
## version with the model only for fitting
def R_model(bare_masses, g, c, baseline, kinematics, setup):
    """Generic R-ratio model, any number of channels / resonances."""
    M = M_matrix(bare_masses, g, c, setup, kinematics)

    R_res = np.zeros_like(kinematics.sqrt_s)
    p0 = setup.production_idx
    for j in setup.channel_idxs:
        R_res += (2*setup.oam[j]+1) * kinematics.rho[:, j] * np.abs(M[:, p0, j]) ** 2

    scaling = 3* 137**2 / (16*np.pi)
    R_res = R_res*scaling + baseline

    return R_res

## version including the separated parts:
def R_model_separated(bare_masses, g, c, baseline, kinematics, setup):
    """Return the R_model as well as the separated resonance + non resonant
    contributions for plotting, plus the continuum"""
    M_total  = M_matrix(bare_masses, g, c,                        setup, kinematics)
    M_res    = M_matrix(bare_masses, g, np.zeros_like(c),         setup, kinematics)
    M_bkg    = M_matrix(np.ones_like(bare_masses), np.zeros_like(g), c, setup, kinematics) ## note ones to avoid bad pole behaviour

    p0 = setup.production_idx
    scaling = 3 * 137**2 / (16 * np.pi)

    def _to_R(M):
        R = np.zeros_like(kinematics.sqrt_s)
        for j in setup.channel_idxs:
            R += (2*setup.oam[j]+1) * kinematics.rho[:, j] * np.abs(M[:, p0, j])**2
        return R * scaling + baseline

    return _to_R(M_total), _to_R(M_res), _to_R(M_bkg)


## ------------------------------------------------------------------ sigma model
def sigma_model(channel_idx, bare_masses, g, c, kinematics, setup):
    """Return the born cross section model for a given set channel with indices
    listed in, general to any channels. Normalisation + notation should
    be consistent with the R_model. Includes converstion to nb units.
    """
    p0 = setup.production_idx
    M = M_matrix(bare_masses, g, c, setup, kinematics)
    sigma_res = 0.
    for i_c in channel_idx:
        sigma_res += ( 1/(16*np.pi*kinematics.s)
                        * (2*setup.oam[i_c]+1)/4
                        * (kinematics.rho[:, i_c] / kinematics.rho[:, p0])
                        * np.abs(M[:, p0, i_c]) ** 2
                     )
    return sigma_res*hcsq_conversion

def sigma_model_separated(channel_idx, bare_masses, g, c, kinematics, setup):
    """Return the born cross section model for a given set channel with indices
    listed in channel_idx, general to any channels. Normalisation + notation should
    be consistent with the R_model. Includes converstion to nb units.
    """
    p0 = setup.production_idx
    M_total  = M_matrix(bare_masses, g, c,                        setup, kinematics)
    M_res    = M_matrix(bare_masses, g, np.zeros_like(c),         setup, kinematics)
    M_bkg    = M_matrix(np.ones_like(bare_masses), np.zeros_like(g), c, setup, kinematics) ## note ones to avoid bad pole behaviour

    def _to_sigma(M):
        sigma_res = 0.
        for i_c in channel_idx:
            sigma_res += ( 1/(16*np.pi*kinematics.s)
                            * (2*setup.oam[i_c]+1)/4
                            * (kinematics.rho[:, i_c] / kinematics.rho[:, p0])
                            * np.abs(M[:, p0, i_c]) ** 2
                         ) * hcsq_conversion
        return sigma_res
    return _to_sigma(M_total), _to_sigma(M_res), _to_sigma(M_bkg)