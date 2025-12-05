from flask import Flask, render_template, request
import numpy as np
import pandas as pd

app = Flask(__name__)

# =========================
# LOAD DATA KAGGLE SEKALI DI AWAL
# =========================
DF = pd.read_csv("world_population.csv")

# Ambil kolom populasi per tahun, misal: "1970 Population", "1980 Population", dst.
pop_cols = [c for c in DF.columns if "Population" in c and c[0].isdigit()]
pop_cols = sorted(pop_cols, key=lambda c: int(c.split()[0]))

YEARS = np.array([int(c.split()[0]) for c in pop_cols])
WORLD_POP = DF[pop_cols].sum(axis=0).values.astype(float)


# =========================
# MODEL LOGISTIK & RK4
# =========================
def logistic_ode(P, t, r, K):
    """Persamaan diferensial logistik: dP/dt = r * P * (1 - P/K)"""
    return r * P * (1 - P / K)


def rk4_step(f, t, y, h, *params):
    """Satu langkah metode Runge-Kutta Orde 4."""
    k1 = f(y,            t,            *params)
    k2 = f(y + 0.5*h*k1, t + 0.5*h,    *params)
    k3 = f(y + 0.5*h*k2, t + 0.5*h,    *params)
    k4 = f(y + h*k3,     t + h,        *params)

    y_next = y + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)
    return y_next


def rk4_solver(f, t0, t_end, y0, h, *params):
    """Solver RK4 sederhana untuk ODE orde pertama."""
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


def run_simulation(r, K, h):
    """Jalankan simulasi logistik dengan RK4 dan hitung RMSE terhadap data Kaggle."""
    t0 = int(YEARS[0])
    t_end = int(YEARS[-1])
    P0 = WORLD_POP[0]

    t_sim, P_sim = rk4_solver(logistic_ode, t0, t_end, P0, h, r, K)

    # Interpolasi hasil simulasi ke titik tahun data
    P_sim_at_data = np.interp(YEARS, t_sim, P_sim)

    rmse = float(np.sqrt(np.mean((P_sim_at_data - WORLD_POP) ** 2)))
    return t_sim, P_sim, rmse


# =========================
# ROUTE FLASK
# =========================
@app.route("/", methods=["GET", "POST"])
def index():
    # Default parameter (juga dipakai untuk isi awal form)
    r_default = 0.02        # 2% per tahun
    K_default = 15.0        # dalam miliar
    h_default = 1.0         # 1 tahun

    # Data tahun & populasi selalu dikirim ke template
    years_list = YEARS.tolist()
    world_pop_list = WORLD_POP.tolist()

    # Nilai awal yang muncul di form
    r = r_default
    K_billion = K_default
    h = h_default

    # Variabel untuk hasil simulasi (awal kosong)
    t_sim_list = []
    P_sim_list = []
    rmse = None
    has_result = False  # penanda sudah/belum ada simulasi

    if request.method == "POST":
        # Ambil input user dari form
        try:
            r = float(request.form.get("r", r_default))
        except ValueError:
            r = r_default

        try:
            K_billion = float(request.form.get("K", K_default))
        except ValueError:
            K_billion = K_default

        try:
            h = float(request.form.get("h", h_default))
            if h <= 0:
                h = h_default
        except ValueError:
            h = h_default

        # Konversi K dari miliar ke nilai asli (jumlah orang)
        K = K_billion * 1e9

        # Jalankan simulasi
        t_sim, P_sim, rmse = run_simulation(r, K, h)

        # Ubah ke list untuk dipakai di template (Chart.js)
        t_sim_list = t_sim.tolist()
        P_sim_list = P_sim.tolist()
        has_result = True

    return render_template(
        "index.html",
        r=r,
        K_billion=K_billion,
        h=h,
        years=years_list,
        world_pop=world_pop_list,
        t_sim=t_sim_list,
        P_sim=P_sim_list,
        rmse=rmse,
        has_result=has_result
    )


if __name__ == "__main__":
    app.run(debug=True)
