import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gamma
from scipy.optimize import minimize

# ── Dataset ────────────────────────────────────────────────────────────────────
wind_speeds = np.array([
    # Day 1
    1.2,0.8,0.6,1.0,2.5,3.8,4.6,5.1,6.3,7.4,8.2,9.1,7.8,6.5,5.9,
    6.8,8.4,9.7,10.5,11.2,12.8,13.4,10.6,8.3,
    # Day 2
    7.9,6.5,5.4,6.8,8.7,12.4,14.6,16.2,15.1,13.8,9.6,7.3,5.1,3.2,
    2.0,1.1,1.4,2.2,3.5,6.9,8.3,9.5,7.2,5.8,
    # Day 3
    4.9,3.8,2.6,3.5,5.7,7.8,9.4,10.1,11.6,12.3,11.0,9.2,6.8,4.3,
    3.1,2.4,4.8,6.5,8.9,10.4,12.9,14.8,16.7,18.5,
    # Day 4
    17.9,18.4,19.6,18.7,16.8,14.2,11.5,9.7,8.1,7.4,6.2,5.3,3.9,
    2.7,3.5,4.6,6.9,8.2,9.1,10.6,11.3,9.8,8.4,7.6
])

n      = len(wind_speeds)
mean_v = np.mean(wind_speeds)
std_v  = np.std(wind_speeds)
print(f"N={n}, Mean={mean_v:.4f} m/s, Std={std_v:.4f} m/s")

# ── 1 & 2. Histogram + Relative Frequency ─────────────────────────────────────
bins      = np.arange(0, 22, 2)
counts, _ = np.histogram(wind_speeds, bins=bins)
bin_w     = 2.0
bin_c     = (bins[:-1] + bins[1:]) / 2
rel_freq  = counts / n
pdf_hist  = rel_freq / bin_w

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].bar(bins[:-1], counts, width=bin_w, align='edge',
            color='steelblue', edgecolor='black', alpha=0.85)
axes[0].set_xlabel('Wind Speed (m/s)'); axes[0].set_ylabel('Frequency (hours)')
axes[0].set_title('1. Histogram of Wind Speed')
axes[0].set_xticks(bins); axes[0].grid(axis='y', linestyle='--', alpha=0.5)

axes[1].bar(bins[:-1], rel_freq, width=bin_w, align='edge',
            color='coral', edgecolor='black', alpha=0.85, label='Rel. Freq.')
axes[1].plot(bin_c, rel_freq, 'ko-', lw=1.5, ms=5, label='Curve')
axes[1].set_xlabel('Wind Speed (m/s)'); axes[1].set_ylabel('Relative Frequency')
axes[1].set_title('2. Relative Frequency Distribution')
axes[1].set_xticks(bins); axes[1].legend(); axes[1].grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout(); plt.savefig('fig1_2.png', dpi=150); plt.show()

# ── 3. Rayleigh fit ────────────────────────────────────────────────────────────
# f(v) = (pi*v)/(2*U^2) * exp(-pi*v^2 / (4*U^2))
def rayleigh_pdf(v, U):
    return (np.pi * v) / (2 * U**2) * np.exp(-np.pi * v**2 / (4 * U**2))

v_plot = np.linspace(0.01, 22, 500)

plt.figure(figsize=(8, 5))
plt.bar(bins[:-1], pdf_hist, width=bin_w, align='edge',
        color='lightblue', edgecolor='black', alpha=0.85, label='Measured PDF')
plt.plot(v_plot, rayleigh_pdf(v_plot, mean_v), 'r-', lw=2.5,
         label=f'Rayleigh (U={mean_v:.2f} m/s)')
plt.xlabel('Wind Speed (m/s)'); plt.ylabel('Probability Density (s/m)')
plt.title('3. Rayleigh Distribution Fit')
plt.xticks(bins); plt.legend(); plt.grid(linestyle='--', alpha=0.4)
plt.tight_layout(); plt.savefig('fig3_rayleigh.png', dpi=150); plt.show()

# ── 4. Weibull fit (MLE) ───────────────────────────────────────────────────────
def weibull_pdf(v, k, c):
    return (k / c) * (v / c)**(k - 1) * np.exp(-(v / c)**k)

def neg_log_lik(params):
    k, c = params
    if k <= 0 or c <= 0:
        return 1e10
    return -np.sum(np.log(k/c) + (k-1)*np.log(wind_speeds/c) - (wind_speeds/c)**k)

k0 = (std_v / mean_v)**(-1.086)
c0 = mean_v / gamma(1 + 1/k0)
res = minimize(neg_log_lik, [k0, c0], method='Nelder-Mead',
               options={'xatol': 1e-8, 'fatol': 1e-8, 'maxiter': 10000})
k_w, c_w = res.x
print(f"Weibull: k={k_w:.4f}, c={c_w:.4f} m/s")

plt.figure(figsize=(8, 5))
plt.bar(bins[:-1], pdf_hist, width=bin_w, align='edge',
        color='lightgreen', edgecolor='black', alpha=0.85, label='Measured PDF')
plt.plot(v_plot, weibull_pdf(v_plot, k_w, c_w), 'b-', lw=2.5,
         label=f'Weibull (k={k_w:.3f}, c={c_w:.2f} m/s)')
plt.xlabel('Wind Speed (m/s)'); plt.ylabel('Probability Density (s/m)')
plt.title('4. Weibull Distribution Fit')
plt.xticks(bins); plt.legend(); plt.grid(linestyle='--', alpha=0.4)
plt.tight_layout(); plt.savefig('fig4_weibull.png', dpi=150); plt.show()

# ── 5. Comparison plot ─────────────────────────────────────────────────────────
sse_ray = np.sum((pdf_hist - rayleigh_pdf(bin_c, mean_v))**2)
sse_wei = np.sum((pdf_hist - weibull_pdf(bin_c, k_w, c_w))**2)
print(f"SSE Rayleigh={sse_ray:.6f}, SSE Weibull={sse_wei:.6f}")

plt.figure(figsize=(8, 5))
plt.bar(bins[:-1], pdf_hist, width=bin_w, align='edge',
        color='lightyellow', edgecolor='black', alpha=0.9, label='Measured PDF')
plt.plot(v_plot, rayleigh_pdf(v_plot, mean_v), 'r-', lw=2.5, label='Rayleigh')
plt.plot(v_plot, weibull_pdf(v_plot, k_w, c_w), 'b--', lw=2.5,
         label=f'Weibull (k={k_w:.3f}, c={c_w:.2f})')
plt.xlabel('Wind Speed (m/s)'); plt.ylabel('Probability Density (s/m)')
plt.title('5. Rayleigh vs Weibull Comparison')
plt.xticks(bins); plt.legend(); plt.grid(linestyle='--', alpha=0.4)
plt.tight_layout(); plt.savefig('fig5_comparison.png', dpi=150); plt.show()

# ── 6. Maximum KE wind speed ───────────────────────────────────────────────────
# Rayleigh: d/dv[v^3 * f(v)] = 0  →  v_KE = sqrt(6/pi) * U
v_KE_rayleigh = np.sqrt(6 / np.pi) * mean_v
# Weibull: d/dv[v^3 * f(v)] = 0  →  v_KE = c * ((k+2)/k)^(1/k)
v_KE_weibull  = c_w * ((k_w + 2) / k_w)**(1 / k_w)
print(f"Max-KE speed (Rayleigh): {v_KE_rayleigh:.4f} m/s = sqrt(6/pi) * U")
print(f"Max-KE speed (Weibull):  {v_KE_weibull:.4f} m/s = {v_KE_weibull/mean_v:.4f} * U")

# ── 7. Time series + turbine thresholds ───────────────────────────────────────
hours = np.arange(1, 97)
cut_in, rated, cut_out = 3.0, 12.0, 25.0

plt.figure(figsize=(12, 4))
plt.plot(hours, wind_speeds, 'b-', lw=0.9, alpha=0.8)
plt.axhline(cut_in,  color='green',  ls='--', lw=1.5, label='Cut-in (3 m/s)')
plt.axhline(rated,   color='orange', ls='--', lw=1.5, label='Rated (12 m/s)')
plt.axhline(cut_out, color='red',    ls='--', lw=1.5, label='Cut-out (25 m/s)')
plt.fill_between(hours, wind_speeds, cut_in,
                 where=(wind_speeds < cut_in), color='grey', alpha=0.3, label='Below cut-in')
plt.xlabel('Hour'); plt.ylabel('Wind Speed (m/s)')
plt.title('7. Hourly Wind Speed Time Series (01–04 Feb 2026)')
plt.xticks([1,25,49,73,96], ['01 Feb','02 Feb','03 Feb','04 Feb','05 Feb'])
plt.legend(fontsize=9); plt.grid(ls='--', alpha=0.4)
plt.tight_layout(); plt.savefig('fig6_timeseries.png', dpi=150); plt.show()

below = np.sum(wind_speeds < cut_in)
oper  = np.sum((wind_speeds >= cut_in) & (wind_speeds <= cut_out))
abvR  = np.sum(wind_speeds >= rated)
print(f"Below cut-in: {below} hrs ({100*below/n:.1f}%)")
print(f"Operational:  {oper}  hrs ({100*oper/n:.1f}%)")
print(f"Above rated:  {abvR}  hrs ({100*abvR/n:.1f}%)")

# ── 8. Gross wind energy ───────────────────────────────────────────────────────
rho = 1.225   # kg/m^3, standard atmosphere
D   = 80      # m, rotor diameter — adjust to your assumed turbine
A   = np.pi * (D / 2)**2
dt  = 3600    # seconds per hour

gross_J   = np.sum(0.5 * rho * A * wind_speeds**3 * dt)
gross_kWh = gross_J / 3.6e6
gross_MWh = gross_kWh / 1000
print(f"Gross energy: {gross_J:.4e} J = {gross_kWh:,.1f} kWh = {gross_MWh:.2f} MWh")

# ── 9. Power estimation ────────────────────────────────────────────────────────
Cp = 0.4   # power coefficient — adjust if needed
P_avg_W  = np.mean(0.5 * rho * A * wind_speeds**3) * Cp
P_avg_kW = P_avg_W / 1000
E_annual_MWh = P_avg_kW * 8760 / 1000
print(f"Average power:         {P_avg_kW:.2f} kW")
print(f"Projected annual yield: {E_annual_MWh:.1f} MWh/year")
print(f"Capacity factor (2MW rated): {100*P_avg_kW/2000:.1f}%")