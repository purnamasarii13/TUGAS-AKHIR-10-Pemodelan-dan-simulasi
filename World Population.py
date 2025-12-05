import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["figure.figsize"] = (10, 6)

# ============================================================
# 1. PERSIAPAN DATA & MODEL
# ============================================================

# 1.1 Load Data: dataset TP-10 (World Population Kaggle)
# GANTI nama file di sini kalau berbeda
csv_path = "world_population.csv"
df = pd.read_csv(csv_path)

# Ambil kolom populasi per tahun, misal: "1970 Population", "1980 Population", dst.
# Jika di datasetmu formatnya beda, sesuaikan filter ini.
pop_cols = [c for c in df.columns if "Population" in c and c[0].isdigit()]
pop_cols = sorted(pop_cols, key=lambda c: int(c.split()[0]))

# Waktu (t) dan Nilai (P)
years = np.array([int(c.split()[0]) for c in pop_cols])        # Waktu (tahun)
world_pop = df[pop_cols].sum(axis=0).values.astype(float)      # Populasi dunia (jumlah seluruh negara)

print("Jumlah titik data :", len(years))
print("Tahun awal-akhir  :", years[0], "-", years[-1])
print("Contoh populasi   :", world_pop[:5])

# 1.2 Definisi Fungsi PDB: Model Logistik
# (Analog dengan model_sir di modul, tapi di sini hanya 1 variabel P(t))

def logistic_ode(t, P, r, K):
    """
    Persamaan diferensial logistik:
        dP/dt = r * P * (1 - P / K)

    t : waktu (tahun)
    P : populasi saat ini
    r : laju pertumbuhan intrinsik
    K : kapasitas dukung (carrying capacity)
    """
    return r * P * (1 - P / K)


# ============================================================
# 2. IMPLEMENTASI RK4 SOLVER (MANUAL, TANPA scipy.integrate)
# ============================================================

def rk4_step(f, t, y, h, *params):
    """
    Satu langkah metode Runge–Kutta Orde 4 untuk ODE orde 1:
        y' = f(t, y, *params)
    """
    k1 = f(t,             y,               *params)
    k2 = f(t + 0.5*h,     y + 0.5*h*k1,    *params)
    k3 = f(t + 0.5*h,     y + 0.5*h*k2,    *params)
    k4 = f(t + h,         y + h*k3,        *params)

    y_next = y + (h/6.0) * (k1 + 2*k2 + 2*k3 + k4)
    return y_next


def rk4_solver(f, t0, t_end, y0, h, *params):
    """
    Solver RK4 sederhana:
    f    : fungsi turunan f(t, y, *params)
    t0   : waktu awal
    t_end: waktu akhir
    y0   : nilai awal
    h    : step size
    """
    n_steps = int(np.floor((t_end - t0) / h))
    ts = np.linspace(t0, t0 + n_steps*h, n_steps + 1)
    ys = np.zeros(n_steps + 1)
    ys[0] = y0

    t = t0
    y = y0
    for i in range(n_steps):
        y = rk4_step(f, t, y, h, *params)
        t += h
        ys[i+1] = y

    return ts, ys


# ============================================================
# 3. EKSPERIMEN PARAMETER TUNING
# ============================================================

# 3.1 Fungsi bantu: jalankan simulasi & hitung RMSE
def run_simulation(r, K, h):
    """
    Jalankan simulasi logistik dengan RK4 dan kembalikan:
    - t_sim        : waktu simulasi
    - P_sim        : populasi hasil simulasi
    - P_sim_at_data: nilai simulasi di titik tahun data (via interpolasi)
    - rmse         : Root Mean Square Error terhadap data asli
    """
    t0 = int(years[0])
    t_end = int(years[-1])
    P0 = world_pop[0]  # kondisi awal = populasi tahun pertama

    t_sim, P_sim = rk4_solver(logistic_ode, t0, t_end, P0, h, r, K)

    # Sesuaikan ke titik data
    P_sim_at_data = np.interp(years, t_sim, P_sim)
    rmse = float(np.sqrt(np.mean((P_sim_at_data - world_pop) ** 2)))
    return t_sim, P_sim, P_sim_at_data, rmse


# 3.2 Cara Manual (Trial & Error)
r_manual = 0.02          # tebakan awal laju pertumbuhan (2% per tahun)
K_manual = 15e9          # tebakan awal kapasitas dukung (15 miliar jiwa)
h_manual = 1.0           # 1 tahun per langkah

t_sim_m, P_sim_m, P_sim_data_m, rmse_m = run_simulation(r_manual, K_manual, h_manual)

print("\n=== Trial & Error (Manual) ===")
print(f"r  = {r_manual:.4f} per tahun")
print(f"K  = {K_manual/1e9:.2f} miliar jiwa")
print(f"RMSE (manual) = {rmse_m:,.0f} jiwa")


# 3.3 Cara Otomatis (Grid Search Sederhana)
r_candidates = np.linspace(0.01, 0.04, 10)     # 1% s.d 4% per tahun
K_candidates = np.linspace(10e9, 20e9, 11)     # 10 s.d 20 miliar

best_rmse = np.inf
best_r, best_K = None, None
best_t, best_P_sim, best_P_sim_data = None, None, None

for r in r_candidates:
    for K in K_candidates:
        t_sim, P_sim, P_sim_at_data, rmse = run_simulation(r, K, h_manual)
        if rmse < best_rmse:
            best_rmse = rmse
            best_r, best_K = r, K
            best_t, best_P_sim, best_P_sim_data = t_sim, P_sim, P_sim_at_data

print("\n=== Grid Search (Otomatis) ===")
print(f"RMSE terbaik = {best_rmse:,.0f} jiwa")
print(f"r terbaik    = {best_r:.4f} per tahun")
print(f"K terbaik    = {best_K/1e9:.2f} miliar jiwa")


# ============================================================
# 4. VISUALISASI & ANALISIS
# ============================================================

# 4.1 Grafik Final TA-10: Plot Overlay (Data Asli vs Simulasi RK4)
plt.figure()
# Scatter Plot: Data Asli (titik-titik)
plt.scatter(years, world_pop,
            label="Data Asli (Kaggle)",
            marker="o")

# Line Plot: Hasil Simulasi RK4 (parameter terbaik)
plt.plot(best_t, best_P_sim,
         label=f"Simulasi RK4 (r={best_r:.3f}, K={best_K/1e9:.1f} miliar)",
         linewidth=2)

plt.xlabel("Tahun")
plt.ylabel("Populasi Dunia")
plt.title(f"Overlay Data vs Simulasi RK4\nRMSE = {best_rmse:,.0f} jiwa")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# (Opsional) Grafik tambahan untuk menunjukkan hasil Trial & Error
plt.figure()
plt.scatter(years, world_pop, label="Data Asli (Kaggle)", marker="o")
plt.plot(t_sim_m, P_sim_m,
         label=f"Simulasi RK4 (Trial & Error: r={r_manual:.3f}, K={K_manual/1e9:.1f} miliar)")
plt.xlabel("Tahun")
plt.ylabel("Populasi Dunia")
plt.title("Perbandingan Data Asli vs Simulasi (Parameter Manual)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# 4.2 Interpretasi (siap kamu tulis di laporan)
print("\n=== Interpretasi Singkat ===")
print(f"Ditemukan laju pertumbuhan r terbaik ≈ {best_r:.4f} per tahun "
      f"(≈ {best_r*100:.2f}% per tahun pada fase awal).")
print(f"Nilai kapasitas dukung K terbaik ≈ {best_K/1e9:.2f} miliar jiwa,")
print("yang dapat diartikan sebagai estimasi batas jangka panjang populasi dunia")
print("menurut model logistik sederhana ini.")
