import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import ScalarFormatter


# ─── Matplotlib settings ──────────────────────────────────────────────────────
mpl.rcParams['font.family']    = 'serif'
mpl.rcParams['font.serif']     = ['Times New Roman']
mpl.rcParams['font.size']      = 10
mpl.rcParams['axes.unicode_minus'] = False
mpl.rcParams['axes.linewidth'] = 1.5

mpl.rcParams['mathtext.fontset'] = 'custom'
mpl.rcParams['mathtext.rm']      = 'Times New Roman'
mpl.rcParams['mathtext.it']      = 'Times New Roman:italic'
mpl.rcParams['mathtext.bf']      = 'Times New Roman:bold'

# ---------- MBSDM Model ----------
def mbsdm_er_ei(C, VWC, f_hz):
    """
    Soil relative permittivity using the MBSDM model.
    Frequencies < clamp_ghz GHz are clamped.
    """
    f_eff = np.asarray(f_hz, dtype=float)
    C100 = C * 100.0
    e0 = 8.854e-12
    einf = 4.9
    e0f = 100.0
    tauf = 8.5e-12
    e0b = 79.8 - 85.4e-2 * C100 + 32.7e-4 * C100**2
    taub = 1.062e-11 + 3.45e-14 * C100
    sigmab = 0.3112 + 0.467e-2 * C100
    sigmaf = 0.3631 + 1.217e-2 * C100
    w_eff = 2 * np.pi * f_eff
    denom_b = 1 + (w_eff * taub) ** 2
    denom_f = 1 + (w_eff * tauf) ** 2
    ebr = einf + (e0b - einf) / denom_b
    ebi = ((e0b - einf) / denom_b) * (w_eff * taub) + sigmab / (w_eff * e0)
    efr = einf + (e0f - einf) / denom_f
    efi = ((e0f - einf) / denom_f) * (w_eff * tauf) + sigmaf / (w_eff * e0)
    nd = 1.634 - 0.539e-2 * C100 + 0.2748e-4 * C100**2
    kd = 0.03952 - 0.04038e-2 * C100
    mag_b = np.sqrt(ebr**2 + ebi**2)
    nb = (np.sqrt(mag_b + ebr)) ** (1 / np.sqrt(2))
    kb = (np.sqrt(mag_b - ebr)) ** (1 / np.sqrt(2))
    mag_f = np.sqrt(efr**2 + efi**2)
    nf = (np.sqrt(mag_f + efr)) ** (1 / np.sqrt(2))
    kf = (np.sqrt(mag_f - efr)) ** (1 / np.sqrt(2))
    Vm = 0.02863 + 0.30673e-2 * C100
    VWC = float(VWC)
    if VWC < Vm:
        n = nd + (nb - 1) * VWC
        k = kd + kb * VWC
    else:
        n = nd + (nb - 1) * Vm + (nf - 1) * (VWC - Vm)
        k = kd + kb * Vm + kf * (VWC - Vm)
    er = n**2 - k**2
    ei = 2 * n * k
    return er, ei

# ---------- Longmire-Smith Model (Corrected) ----------
def longmire_smith_er_ei(VWC, f_hz):
    """Soil relative permittivity using the corrected Longmire-Smith (1975) model."""
    eps_0 = 8.854e-12  # F/m
    eps_inf = 5.00
    P = VWC * 100  # Convert to %
    scale = (P / 10) ** 1.28
    a_n = np.array([3.40e6, 2.74e5, 2.58e4, 3.38e3, 5.26e2, 1.33e2, 2.72e0, 1.25e1, 4.80e0,
                    2.17e0, 9.80e-1, 3.92e-1, 1.73e-1])
    f_hz = np.asarray(f_hz, dtype=float)
    w = 2 * np.pi * f_hz

    # Relaxation frequencies
    f_n = np.array([10**(n-1) * scale for n in range(1, 14)])

    # Real part
    ratio = f_hz[:, np.newaxis] / f_n
    er = eps_inf + np.sum(a_n / (1 + ratio**2), axis=1)

    # Conductivity
    sigma_dc = 8.0e-3 * (P / 10) ** 1.5
    sum_loss = np.sum(a_n * (ratio / (1 + ratio**2)), axis=1)
    sigma_ac = w * eps_0 * sum_loss
    sigma = sigma_dc + sigma_ac

    # Imaginary part
    ei = np.divide(sigma, w * eps_0, out=np.zeros_like(f_hz), where=w != 0)

    return er, ei

# ---------- SMDM Model ----------
def smdm_er_ei(S, C, VWC, rhob, f_hz):
    """Soil relative permittivity using the SMDM model."""
    rhos = 2.66  # g/cm3
    alpha = 0.65
    e0 = 8.854e-12  # F/m
    ewinf = 4.9
    taw = 0.58e-10
    ew0 = 80.1  # static water permittivity
    w = 2 * np.pi * np.asarray(f_hz, dtype=float)
    ze_eff = 0.0467 + 0.2204 * rhob - 0.4111 * S + 0.6614 * C
    efwr = ewinf + (ew0 - ewinf) / (1 + (w * taw)**2)
    efwi = (w * taw * (ew0 - ewinf)) / (1 + (w * taw)**2) \
           + ze_eff * (rhos - rhob) / (w * e0 * rhos * VWC)
    es = (1.01 + 0.44 * rhos)**2 - 0.062
    betar = 1.2748 - 0.519 * S - 0.152 * C
    betai = 1.33797 - 0.603 * S - 0.166 * C
    er = 1.15 * ((1 + rhob / rhos * (es**alpha) +
                  (VWC**betar) * (efwr**alpha) - VWC)**(1 / alpha)) - 0.68
    ei = ((VWC**betai) * (efwi**alpha))**(1 / alpha)
    return er, ei

# ---------- Impedance ----------
def soil_impedance(S, C, VWC, rhob, f_hz):
    er, ei = smdm_er_ei(S, C, VWC, rhob, f_hz)
    eps_rel_complex = er - 1j * ei
    C_soil = C1_0 * eps_rel_complex
    w_local = 2 * np.pi * np.asarray(f_hz, dtype=float)
    Z = 1.0 / (1j * w_local * C_soil)
    return Z, er, ei

# ---------- Transmission Line Calculation ----------
def calc_transfer(ZL, f, l=0.80, Z0=50.0, Z1=50.0, VF=0.66):
    c = 2.9979e8
    vprop = VF * c
    beta = 2 * np.pi * f / vprop
    Zin = Z0 * (ZL + 1j * Z0 * np.tan(beta * l)) / (Z0 + 1j * ZL * np.tan(beta * l))
    H_load = Zin / (Z1 + Zin)
    magnitude = np.abs(H_load)
    angle = np.angle(H_load, deg=True)
    return Zin, magnitude, angle

def calc_Zload(Zin, f, l=0.80, Z0=50.0, Z1=50.0, VF=0.66):
    c = 2.9979e8
    vprop = VF * c
    beta = 2 * np.pi * f / vprop
    ZL = (Zin * Z0 - 1j * Z0**2 * np.tan(beta * l)) / (Z0 - 1j * Zin * np.tan(beta * l))
    return ZL

# ---------- Parameters ----------
Clay = 0.34
Sand = 0.14
rhob = 1.2  # bulk density
VWC_values = [0.03, 0.15, 0.21, 0.27]
files = ["W03.TXT", "W15.TXT", "W21.TXT", "W27.TXT"]

# ---------- Geometry ----------
h1 = 0.044
w2 = 0.026
width_geom = 0.042
A1 = 0.5 * h1 * width_geom
A2 = w2 * width_geom
d = 0.004
ep0 = 8.854e-12
epr2 = 2.5
C2 = 5 * epr2 * ep0 * A2 / d
C1_0 = 5 * ep0 * A1 / d

# ---------- Frequency Axis ----------
f = np.zeros(1110, dtype=float)
for idx in range(1110):
    i = idx + 1
    if i <= 110:
        f[idx] = i * 100.0 if i <= 10 else 10**(0.03 * (i - 10) + 3)
    else:
        f[idx] = 10**(0.003 * (i - 110) + 6)

# ---------- Compute and Store Data for Each VWC ----------
mask = f > 1e7
f_filtered = f[mask]
results = []

for VWC, file in zip(VWC_values, files):
    # Compute permittivities
    Z, er_smdm, ei_smdm = soil_impedance(Sand, Clay, VWC, rhob, f)
    er_ls, ei_ls = longmire_smith_er_ei(VWC, f)
    er_mbsdm, ei_mbsdm = mbsdm_er_ei(Clay, VWC, f)

    # Load and process measurement data
    data = np.loadtxt(file)
    mag_v = data[:, 2] / 4095 * 3.3
    phs_v = data[:, 3] / 4095 * 3.3
    mag = 10**((mag_v / 1.8 - 1.8) / 0.06 / 20)
    phs = (phs_v / 1.8 - 0.9) / (-0.01) + 90
    phs = [p if p >= 0 else 0 for p in phs]
    Zin_s, mag_s, phs_s = calc_transfer(Z, f)
    phs_aligned = np.sign(phs_s) * np.abs(phs)
    H = mag * (np.cos(np.deg2rad(phs_aligned)) + 1j * np.sin(np.deg2rad(phs_aligned)))
    Zin = 50 * H / (1 - H)
    Zload = calc_Zload(Zin, f)
    eps = 1 / (1j * 2 * np.pi * f * Zload) / C1_0

    # Filter data
    result = {
        'VWC': VWC,
        'er_smdm': er_smdm[mask],
        'ei_smdm': ei_smdm[mask],
        'er_mbsdm': er_mbsdm[mask],
        'ei_mbsdm': ei_mbsdm[mask],
        'er_ls': er_ls[mask],
        'ei_ls': ei_ls[mask],
        'eps_real': np.real(eps[mask]),
        'eps_imag': -np.imag(eps[mask])
    }
    results.append(result)

# Convert cm to inches (1 inch = 2.54 cm)
fig_width = 16 / 2.54
fig_height = 14 / 2.54

# Create 2-row, 1-column subplots with shared x-axis
fig, axes = plt.subplots(2, 1, figsize=(fig_width, fig_height), sharex=True)

# ---------- Real Permittivity ----------
for result in results:
    VWC = result['VWC']
    label = f'{VWC*rhob:.3f}'
    axes[0].semilogx(f_filtered/1e6, result['eps_real'], label=label)

axes[0].set_ylabel("Real permittivity")
axes[0].grid(True)
axes[0].legend(frameon=True, edgecolor='black', fancybox=False, title=r"VWC ($\mathrm{cm^3/cm^3}$)")
axes[0].set_ylim(0, 75)
axes[0].grid(which='minor', linestyle=':')


# ---------- Imaginary Permittivity ----------
for result in results:
    VWC = result['VWC']
    label = f'{VWC*rhob:.3f}'
    axes[1].semilogx(f_filtered/1e6, result['eps_imag'], label=label)

axes[1].set_xlabel("Frequency (MHz)")
axes[1].set_ylabel("Imaginary permittivity")
axes[1].grid(True)
axes[1].legend(frameon=True, edgecolor='black', fancybox=False, title=r"VWC ($\mathrm{cm^3/cm^3}$)")
axes[1].set_xlim(10, 1000)
axes[1].set_ylim(0, 75)
axes[1].grid(which='minor', linestyle=':')
axes[1].xaxis.set_major_formatter(ScalarFormatter())


# Adjust layout for readability
plt.tight_layout()
#plt.savefig("permittivity.svg", format="svg", bbox_inches="tight")
plt.show()
