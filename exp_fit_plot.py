import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# =========================
# 1. MESSDATEN (HARD CODED)
# =========================

x = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y = np.array([75,32,16,9,9,12,4,11,5,7,9])
y_err = np.array([np.sqrt(vy) for vy in y])

# =========================
# 2. MODELLFUNKTION
# =========================

def exp_func(x, a, b):
    return a * np.exp(b * x)

# =========================
# 3. EXPONENTIAL-FIT
# =========================

# Anfangsschätzung für a und b
initial_guess = (1.0, 1.0)

# Curve Fit (noch UNGEWICHTET)
params, covariance = curve_fit(
    exp_func,
    x,
    y,
    p0=initial_guess
)

a, b = params
a_err, b_err = np.sqrt(np.diag(covariance))

print("Exponential-Fit:")
print(f"a = {a:.4f} ± {a_err:.4f}")
print(f"b = {b:.4f} ± {b_err:.4f}")
print(f"Funktion: y = {a:.4f} * e^({b:.4f} * x)")

# =========================
# 4. PLOT: DATEN + FIT
# =========================

x_fit = np.linspace(min(x), max(x), 300)
y_fit = exp_func(x_fit, a, b)

plt.figure(figsize=(8, 5))
plt.errorbar(x, y, yerr=y_err, fmt='o', capsize=4, label="Messpunkte")
plt.plot(x_fit, y_fit, '-', label="Exponential-Fit")

plt.xlabel("d: Anzahl der Pappeschichten (je ca. 1,65mm)")
plt.ylabel("z(d): Anzahl der Auslöse im Geigerzähler pro 60s minus z0 (ca. 11) (Streuung)")
plt.title("Exponentialfunktion: z(d) = z(0) * e ^ (-μ * d)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# =========================
# 5. LINEARISIERUNG
# =========================
# ln(y) = ln(a) + b*x

ln_y = np.log(y)
ln_y_err = y_err / y  # Fehlerfortpflanzung

# Lineare Regression der linearisierten Daten
b_lin, ln_a_lin = np.polyfit(x, ln_y, 1)
a_lin = np.exp(ln_a_lin)

print("\nLinearisierung:")
print(f"a = {a_lin:.4f}")
print(f"b = {b_lin:.4f}")
print(f"Linearisiert: ln(y) = {ln_a_lin:.4f} + {b_lin:.4f} * x")

# =========================
# 6. PLOT: LINEARISIERUNG
# =========================

x_lin = np.linspace(min(x), max(x), 300)
ln_y_fit = ln_a_lin + b_lin * x_lin

plt.figure(figsize=(8, 5))
plt.errorbar(x, ln_y, yerr=ln_y_err, fmt='o', capsize=4, label="ln(Messwerte)")
plt.plot(x_lin, ln_y_fit, '-', label="Lineare Regression")

plt.xlabel("d: Anzahl der Pappeschichten (je ca. 1,65mm)")
plt.ylabel("ln(z(d))")
plt.title("Linearisierung z(d): ln(z(d)) = ln(z(0)) + (-μ * d)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
