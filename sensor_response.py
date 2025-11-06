import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams['font.family']    = 'serif'
mpl.rcParams['font.serif']     = ['Times New Roman']
mpl.rcParams['font.size']      = 10
mpl.rcParams['axes.unicode_minus'] = False
mpl.rcParams['axes.linewidth'] = 1

mpl.rcParams['mathtext.fontset'] = 'custom'
mpl.rcParams['mathtext.rm']      = 'Times New Roman'
mpl.rcParams['mathtext.it']      = 'Times New Roman:italic'
mpl.rcParams['mathtext.bf']      = 'Times New Roman:bold'

# ------- frequency vector (same as original) ----------------------------
f = np.zeros(1110)
for idx in range(0, 1110):
    i = idx + 1
    if i <= 110:
        if i <= 10:
            f[idx] = i * 100
        else:
            f[idx] = 10 ** (0.03 * (i - 10) + 3)
    else:
        f[idx] = 10 ** (0.003 * (i - 110) + 6)

# ------- measured data --------------------------------------------------
data2 = np.loadtxt("r51c100p.TXT")  # Change file path
data = np.loadtxt("r11c1000p.TXT")  # Change file path


# ------- user parameters -----------------------------------------------
Z1 = 50                # Ohms  source series resistor
Z0 = 50.0              # Ohms  coax characteristic impedance
d = 0.16               # m  physical length of coax

VF = 0.66
c = 2.9979e8           # m/s
vprop = VF * c         # m/s propagation speed

Rload = 11             # Ohms
Cload = 1000e-12       # F

w = 2 * np.pi * f

Zc = 1.0 / (1j * 2 * np.pi * f * Cload)
ZL = 1.0 / (1.0 / Rload + 1.0 / Zc)

# Phase constant
beta = 2 * np.pi * f / vprop  # rad/m

# Transmission-line input impedance (lossless)
Zin = Z0 * (ZL + 1j * Z0 * np.tan(beta * d)) / (Z0 + 1j * ZL * np.tan(beta * d))

# Transfer function
H_load = Zin / (Z1 + Zin)

# ------- additional load: 50 Ohms // 100 pF -------------------------------
Rload2 = 50             # Ohms
Cload2 = 100e-12        # F

Zc2 = 1.0 / (1j * 2 * np.pi * f * Cload2)
ZL2 = 1.0 / (1.0 / Rload2 + 1.0 / Zc2)

Zin2 = Z0 * (ZL2 + 1j * Z0 * np.tan(beta * d)) / (Z0 + 1j * ZL2 * np.tan(beta * d))
H_load2 = Zin2 / (Z1 + Zin2)

# Theoretical voltage and phase for second load
theoretical_voltage2 = (20 * np.log10(np.abs(H_load2)) * 0.06 + 1.8) * 1.8
ang2 = np.angle(H_load2, deg=True)
vphs2 = (-0.01 * (np.abs(ang2) - 90) + 0.9) * 1.8

# ------- plotting (modified) -------------------------------------------
f_plot = f[9:]
theoretical_voltage = (20 * np.log10(np.abs(H_load)) * 0.06 + 1.8) * 1.8
measured_voltage = data[:, 2] / 4095 * 3.3
measured_voltage2 = data2[:, 2] / 4095 * 3.3
ang = np.angle(H_load, deg=True)
vphs = (-0.01 * (np.abs(ang) - 90) + 0.9) * 1.8
measured_phase = data[:, 3] / 4095 * 3.3
measured_phase2 = data2[:, 3] / 4095 * 3.3

cm_to_inch = 1 / 2.54
fig, axes = plt.subplots(1, 2, figsize=(16.1 * cm_to_inch, 7.5 * cm_to_inch), constrained_layout=True)
#fig.subplots_adjust(bottom=0.25)  # increase bottom margin


# Left: magnitude
axes[0].semilogx(f_plot, theoretical_voltage[9:], linestyle='--', label='Theoretical (11Ω//1nF)')
axes[0].semilogx(f_plot, theoretical_voltage2[9:], label='Theoretical (50Ω//100pF)')
axes[0].semilogx(f_plot, measured_voltage[9:], linestyle='--', label='Measured (11Ω//1nF)')
axes[0].semilogx(f_plot, measured_voltage2[9:], label='Measured (50Ω//100pF)')
axes[0].set_xlim(1e3, 1e9)
axes[0].set_ylim(0, 3.5)
axes[0].minorticks_on()
axes[0].grid(which='major', axis='both', linestyle='-', linewidth=1)
axes[0].grid(which='minor', axis='both', linestyle=':', linewidth=0.8)
axes[0].set_xlabel('Frequency (Hz)')
axes[0].set_ylabel('Magnitude response (V)')
#axes[0].legend(loc='lower left', frameon=True, edgecolor='black', fancybox=False)

# Right: phase
axes[1].semilogx(f_plot, vphs[9:], linestyle='--', label='Theoretical (11Ω//1nF)')
axes[1].semilogx(f_plot, vphs2[9:], label='Theoretical (50Ω//100pF)')
axes[1].semilogx(f_plot, measured_phase[9:], linestyle='--', label='Measured (11Ω//1nF)')
axes[1].semilogx(f_plot, measured_phase2[9:], label='Measured (50Ω//100pF)')
axes[1].set_xlabel('Frequency (Hz)')
axes[1].set_ylabel('Phase response (V)')
axes[1].set_xlim(1e3, 1e9)
axes[1].set_ylim(1.0, 3.5)
axes[1].minorticks_on()
axes[1].grid(which='major', axis='both', linestyle='-', linewidth=1)
axes[1].grid(which='minor', axis='both', linestyle=':', linewidth=0.8)
axes[1].yaxis.set_label_position("right")
axes[1].yaxis.tick_right()
#axes[1].legend(loc='lower left', frameon=True, edgecolor='black', fancybox=False)


# Combine handles and labels from both subplots
handles0, labels0 = axes[0].get_legend_handles_labels()
handles1, labels1 = axes[1].get_legend_handles_labels()

# Combine them (they're the same here but safe to combine)
handles = handles0
labels = labels0 

# Add shared legend below the plots
fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.18),
           ncol=2, frameon=True, edgecolor='black', fancybox=False)
#plt.savefig("soilmodel.svg", format="svg", bbox_inches="tight")
plt.show()
