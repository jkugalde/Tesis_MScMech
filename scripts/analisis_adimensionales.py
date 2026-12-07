"""
Parte 3: números adimensionales, tiempos de residencia, razones de flujo y
tabla LaTeX de parámetros.

Requiere analisis_gas_tobera.py (parte 1) y analisis_tobera_particula.py
(parte 2) en la misma carpeta. No modifica ninguno de los dos: reutiliza
analizar_caso() y post-procesa sus resultados.

Definiciones (las mismas que conviene dejar escritas en el informe)
-------------------------------------------------------------------
Stokes   St = tau_p / (L/U) = rho_p d^2 U / (18 mu_g L)
         U y mu_g: velocidad y viscosidad (a T estática) del gas a la salida
         de la tobera. L = frac_choque * standoff (ver ConfigA).
Biot     Bi = h d / (6 k_p)   (longitud característica V/A = d/6, igual que
         en la parte 2; con L_c = d/2 el valor sería 3 veces mayor).
Knudsen  Kn = lambda / d_p,   lambda = (mu/p) sqrt(pi R T / 2)  (esferas rígidas)
         Se evalúa (a) a lo largo de la trayectoria con el gas local y
         (b) en el punto de estancamiento tras el choque (Rayleigh-Pitot,
         T = T0 de la mezcla).
t_res    Tiempo de residencia: de la partícula desde la inyección hasta x, y
         del gas desde la garganta hasta x.
psi      = m_c / m_g        (portador / proceso)
phi      = m_p / (m_g+m_c)  (polvo / gas total); phi_g = m_p / m_g

Uso: python analisis_adimensionales.py   (entradas en ConfigA, SI)
"""
from dataclasses import dataclass, field
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analisis_gas_tobera import mu_sutherland, resolver, resumen
from analisis_tobera_particula import ConfigP, analizar_caso, resumen_caso


# ----------------------------------------------------------------------------
# ENTRADAS ADICIONALES
# ----------------------------------------------------------------------------
@dataclass
class ConfigA(ConfigP):
    standoff: float = 10e-3                  # m, distancia salida de tobera - sustrato
    frac_choque: float = 1.0                 # L = frac_choque * standoff (1 = conservador)
    x_est: tuple = (20e-3, 30e-3, 40e-3, 50e-3, 60e-3, 70e-3)  # m desde la garganta
    # Citas para la tabla: {"rho_p": r"\cite{...}", ...}; vacío -> "--"
    refs: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------
# FUNCIONES DE PROPIEDADES
# ----------------------------------------------------------------------------
def camino_libre(mu, p, T, R):
    """Camino libre medio, esferas rígidas (Chapman-Enskog 1er orden)."""
    return mu / p * np.sqrt(np.pi * R * T / 2.0)


def estancamiento_tras_choque(M, p, T0, g):
    """Presión y temperatura de estancamiento tras un choque normal frente al
    sustrato. M > 1: Rayleigh-Pitot. M <= 1: isentrópico (sin choque)."""
    if M > 1.0:
        p02 = p * (0.5 * (g + 1) * M**2) ** (g / (g - 1)) \
            * ((g + 1) / (2 * g * M**2 - (g - 1))) ** (1 / (g - 1))
    else:
        p02 = p * (1 + 0.5 * (g - 1) * M**2) ** (g / (g - 1))
    return p02, T0


# ----------------------------------------------------------------------------
# CÁLCULOS
# ----------------------------------------------------------------------------
def razones_flujo(c, r):
    mx, car = r["mix"], r["car"]
    mc = car["mc"]
    mt = mx["mt"]
    mg = mt - mc
    mp = c.mdot_p_gmin / 1000.0 / 60.0
    return dict(mp=mp, mc=mc, mg=mg, mt=mt, psi=mc / mg, phi=mp / mt, phi_g=mp / mg)


def stokes_standoff(c, r):
    """St para cada d_p con el gas a la salida y L = frac_choque * standoff."""
    post = r["post"]
    U, Tg = post["V"][-1], post["T"][-1]
    mu = mu_sutherland(Tg, c)
    L = c.frac_choque * c.standoff
    out = {}
    for d in c.d_p:
        tau_p = c.rho_p * d**2 / (18.0 * mu)
        out[d] = dict(tau_p=tau_p, tau_f=L / U, St=tau_p * U / L)
    return dict(U=U, T=Tg, mu=mu, L=L, por_d=out)


def perfil_adimensional(c, r, d):
    """Re_p, Mach relativo, Bi y Kn a lo largo de la trayectoria de la partícula d."""
    g, Rs = c.gamma, c.R_esp
    cp = g * Rs / (g - 1)
    post, pt = r["post"], r["particulas"][d]
    xs = post["x"]
    x, Vp, Tp = pt["x"], pt["Vp"], pt["Tp"]
    xq = np.clip(x, xs[0], xs[-1])
    rho, Vg, Tg, pg = (np.interp(xq, xs, post[k]) for k in ("rho", "V", "T", "p"))
    mu = np.array([mu_sutherland(T, c) for T in Tg])
    Vrel = np.abs(Vg - Vp)
    Re = rho * Vrel * d / mu
    Mrel = Vrel / np.sqrt(g * Rs * Tg)
    Nu = 2 + 0.6 * np.sqrt(Re) * c.Pr ** (1 / 3)
    h = Nu * (mu * cp / c.Pr) / d
    Bi = h * d / (6 * c.k_p)
    Kn = camino_libre(mu, pg, Tg, Rs) / d
    return dict(x=x, t=pt["t"], Re=Re, Mrel=Mrel, Bi=Bi, Kn=Kn)


def knudsen_choque(c, r):
    """Kn en el punto de estancamiento tras el choque, por d_p."""
    g, Rs = c.gamma, c.R_esp
    post = r["post"]
    M, p = post["M"][-1], post["p"][-1]
    T0m = r["mix"]["T0m"]
    p02, T02 = estancamiento_tras_choque(M, p, T0m, g)
    lam = camino_libre(mu_sutherland(T02, c), p02, T02, Rs)
    return dict(M=M, p02=p02, T02=T02, lam=lam, Kn={d: lam / d for d in c.d_p})


def tiempos_residencia(c, r):
    """t del gas (desde la garganta) y de cada partícula (desde la inyección)
    en las posiciones c.x_est. NaN si la posición está fuera del recorrido."""
    pre, post = r["pre"], r["post"]
    x = np.concatenate([pre["x"], post["x"][1:]])
    V = np.concatenate([pre["V"], post["V"][1:]])
    dt = np.diff(x) / (0.5 * (V[1:] + V[:-1]))
    tg = np.concatenate([[0.0], np.cumsum(dt)])
    tg -= np.interp(0.0, x, tg)                    # t = 0 en la garganta
    xe = np.array(c.x_est)
    tol = 1e-9                                      # m; evita NaN por redondeo en los extremos

    def interp_acotado(xp, tp):
        y = np.interp(xe, xp, tp)
        y[(xe < xp[0] - tol) | (xe > xp[-1] + tol)] = np.nan
        return y

    t_gas = interp_acotado(x, tg)
    t_part = {d: interp_acotado(pt["x"], pt["t"]) for d, pt in r["particulas"].items()}
    return dict(x=xe, t_gas=t_gas, t_part=t_part)


def analisis_completo(c, base, xi=None):
    r = analizar_caso(c, c.x_inj if xi is None else xi, base)
    if r["bloqueada"]:
        return r
    r["razones"] = razones_flujo(c, r)
    r["stokes"] = stokes_standoff(c, r)
    r["kn_choque"] = knudsen_choque(c, r)
    r["tiempos"] = tiempos_residencia(c, r)
    r["perf_adim"] = {d: perfil_adimensional(c, r, d) for d in c.d_p}
    return r


# ----------------------------------------------------------------------------
# SALIDAS
# ----------------------------------------------------------------------------
def resumen_adimensionales(r):
    c = r["cfg"]
    if r["bloqueada"]:
        print("Mezcla bloqueada: no hay adimensionales que reportar.")
        return
    rz, st, kc, tr = r["razones"], r["stokes"], r["kn_choque"], r["tiempos"]
    print("=" * 78)
    print("ADIMENSIONALES Y RAZONES DE FLUJO")
    print(f"m_g = {rz['mg']*1e3:.3f} g/s | m_c = {rz['mc']*1e3:.3f} g/s | "
          f"m_p = {rz['mp']*1e3:.3f} g/s")
    print(f"psi = m_c/m_g = {rz['psi']:.4f} | phi = m_p/(m_g+m_c) = {rz['phi']:.4f} | "
          f"phi_g = m_p/m_g = {rz['phi_g']:.4f}")
    print(f"\nStokes: U = {st['U']:.0f} m/s, T_g = {st['T']-273.15:.0f} °C, "
          f"mu = {st['mu']:.3g} Pa s, L = {st['L']*1e3:.1f} mm "
          f"(standoff {c.standoff*1e3:.1f} mm x {c.frac_choque:g})")
    print(f"Capa de choque (estancamiento): M_salida = {kc['M']:.2f}, "
          f"p02 = {kc['p02']/1e5:.2f} bar abs, T = {kc['T02']-273.15:.0f} °C, "
          f"lambda = {kc['lam']*1e9:.1f} nm")
    print(f"\n{'d_p [µm]':>9} {'tau_p [µs]':>11} {'tau_f [µs]':>11} {'St':>8} "
          f"{'Bi máx':>9} {'Kn mín':>9} {'Kn máx':>9} {'Kn choque':>10}")
    for d in c.d_p:
        pa = r["perf_adim"][d]
        s = st["por_d"][d]
        print(f"{d*1e6:9.1f} {s['tau_p']*1e6:11.1f} {s['tau_f']*1e6:11.1f} {s['St']:8.2f} "
              f"{pa['Bi'].max():9.4f} {pa['Kn'].min():9.2e} {pa['Kn'].max():9.2e} "
              f"{kc['Kn'][d]:10.2e}")
    print(f"\nTiempos de residencia (gas: desde la garganta; partícula: desde la inyección en "
          f"{r['xi']*1e3:.1f} mm) [µs]")
    cab = f"{'x [mm]':>8} {'gas':>9}" + "".join(f"{d*1e6:>8.1f}µm" for d in c.d_p)
    print(cab)
    for k, x in enumerate(tr["x"]):
        fila = f"{x*1e3:8.1f} {tr['t_gas'][k]*1e6:9.1f}" + "".join(
            f"{tr['t_part'][d][k]*1e6:10.1f}" for d in c.d_p)
        print(fila.replace("nan", " --"))
    print("(-- : posición anterior a la inyección o posterior a la salida de la tobera)")
    print("=" * 78)


def exportar_adimensionales_csv(r, archivo="adimensionales.csv"):
    if r["bloqueada"]:
        return
    c, tr = r["cfg"], r["tiempos"]
    head = "x_mm,t_gas_us"
    cols = [tr["x"] * 1e3, tr["t_gas"] * 1e6]
    for d in c.d_p:
        head += f",t_part_{d*1e6:.1f}um_us"
        cols.append(tr["t_part"][d] * 1e6)
    np.savetxt(archivo.replace(".csv", "_residencia.csv"), np.column_stack(cols),
               delimiter=",", comments="", header=head)

    filas = ["d_um,tau_p_us,tau_f_us,St,Bi_max,Kn_min,Kn_max,Kn_choque"]
    for d in c.d_p:
        pa, s = r["perf_adim"][d], r["stokes"]["por_d"][d]
        filas.append(f"{d*1e6:.1f},{s['tau_p']*1e6:.4g},{s['tau_f']*1e6:.4g},{s['St']:.4g},"
                     f"{pa['Bi'].max():.4g},{pa['Kn'].min():.4g},{pa['Kn'].max():.4g},"
                     f"{r['kn_choque']['Kn'][d]:.4g}")
    with open(archivo, "w") as f:
        f.write("\n".join(filas) + "\n")


def graficar_adimensionales(r, archivo="adimensionales.pdf"):
    if r["bloqueada"]:
        return
    c = r["cfg"]
    fig, axs = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for d in c.d_p:
        pa = r["perf_adim"][d]
        lab = f"{d*1e6:.1f} µm"
        axs[0, 0].semilogy(pa["x"] * 1e3, pa["Kn"], lw=1.8, label=lab)
        axs[0, 1].plot(pa["x"] * 1e3, pa["Bi"], lw=1.8, label=lab)
        axs[1, 0].plot(pa["x"] * 1e3, pa["Re"], lw=1.8, label=lab)
        axs[1, 1].plot(pa["x"] * 1e3, pa["t"] * 1e6, lw=1.8, label=lab)
    axs[0, 0].axhline(0.01, color="gray", ls="--", lw=1, label="Kn = 0,01 (continuo)")
    axs[0, 1].axhline(0.1, color="gray", ls="--", lw=1, label="Bi = 0,1")
    for ax, tit in zip(axs.ravel(), ["Knudsen $\\lambda/d_p$ (gas local)", "Biot $hd_p/(6k_p)$",
                                     "Reynolds de partícula", "Tiempo desde la inyección [µs]"]):
        ax.set_title(tit, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.axvline(c.L_div * 1e3, color="gray", ls=":", lw=1)
    for ax in axs[1]:
        ax.set_xlabel("x desde la garganta [mm]")
    fig.suptitle(f"Adimensionales a lo largo de la trayectoria | inyección en "
                 f"{r['xi']*1e3:.1f} mm", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(archivo)
    plt.close(fig)


# ----------------------------------------------------------------------------
# TABLA LATEX DE PARÁMETROS
# ----------------------------------------------------------------------------
def _num(v):
    return f"{v:.6g}"


def tabla_parametros_latex(c, archivo="tabla_parametros.tex"):
    """Escribe una tabla booktabs con los inputs del modelo (valores tomados de
    la configuración, de modo que el informe y el código no se desincronicen)."""
    ref = lambda k: c.refs.get(k, "--")
    SI = lambda v, u: rf"\SI{{{_num(v)}}}{{{u}}}"
    dp = ";".join(_num(d * 1e6) for d in c.d_p)

    bloques = [
        ("Gas (N$_2$)", [
            ("Presión de estancamiento (abs.)", r"$p_0$", SI(c.p0 / 1e5, "bar"), "p0"),
            ("Temperatura de estancamiento", r"$T_0$", SI(c.T0_C, r"\celsius"), "T0"),
            ("Presión ambiente", r"$p_a$", SI(c.p_atm / 1e3, "kPa"), "p_atm"),
            ("Razón de calores específicos", r"$\gamma$", rf"\num{{{_num(c.gamma)}}}", "gamma"),
            ("Constante específica del gas", r"$R$", SI(c.R_esp, r"J.kg^{-1}.K^{-1}"), "R_esp"),
            ("Número de Prandtl", r"$Pr$", rf"\num{{{_num(c.Pr)}}}", "Pr"),
            ("Viscosidad dinámica (ley de Sutherland)", r"$\mu_g(T)$", "--", "mu"),
        ]),
        ("Geometría", [
            ("Diámetro de garganta", r"$D_t$", SI(c.D_t * 1e3, "mm"), "D_t"),
            ("Diámetro de salida del divergente", r"$D_e$", SI(c.D_e * 1e3, "mm"), "D_e"),
            ("Longitud del divergente", r"$L_{div}$", SI(c.L_div * 1e3, "mm"), "L_div"),
            ("Longitud del barril", r"$L_b$", SI(c.L_barril * 1e3, "mm"), "L_barril"),
            ("Rugosidad del barril", r"$\varepsilon$", SI(c.rugosidad * 1e6, r"\micro\metre"), "rugosidad"),
            ("Distancia tobera--sustrato", r"$s$", SI(c.standoff * 1e3, "mm"), "standoff"),
        ]),
        ("Gas portador e inyección", [
            ("Temperatura del portador", r"$T_{0c}$", SI(c.Tc_C, r"\celsius"), "Tc"),
            ("Diámetro del orificio de inyección", r"$D_o$", SI(c.D_o * 1e3, "mm"), "D_o"),
            ("Coeficiente de descarga del orificio", r"$C_{d,o}$", rf"\num{{{_num(c.Cd_o)}}}", "Cd_o"),
            ("Ángulo de inyección respecto del eje", r"$\theta$", SI(c.theta_deg, r"\degree"), "theta"),
            ("Presión máxima del alimentador (manométrica)", r"$p_{0c,\max}$",
             SI(c.p0c_max_man / 1e5, "bar"), "p0c_max"),
        ]),
        ("Polvo (Al, esférico)", [
            ("Diámetros analizados", r"$d_p$", rf"\SIlist{{{dp}}}{{\micro\metre}}", "d_p"),
            ("Densidad", r"$\rho_p$", SI(c.rho_p, r"kg.m^{-3}"), "rho_p"),
            ("Calor específico", r"$c_s$", SI(c.c_s, r"J.kg^{-1}.K^{-1}"), "c_s"),
            ("Conductividad térmica", r"$k_p$", SI(c.k_p, r"W.m^{-1}.K^{-1}"), "k_p"),
            ("Flujo másico de polvo", r"$\dot m_p$", SI(c.mdot_p_gmin, r"g.min^{-1}"), "mdot_p"),
        ]),
    ]
    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{Parámetros de entrada del modelo cuasi-unidimensional.}",
         r"\label{tab:parametros_modelo}", r"\begin{tabular}{llcc}", r"\toprule",
         r"Parámetro & Símbolo & Valor & Ref. \\", r"\midrule"]
    for i, (titulo, filas) in enumerate(bloques):
        if i:
            L.append(r"\midrule")
        L.append(rf"\multicolumn{{4}}{{l}}{{\textit{{{titulo}}}}} \\")
        for nombre, simb, valor, clave in filas:
            L.append(rf"{nombre} & {simb} & {valor} & {ref(clave)} \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(archivo, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    cfg = ConfigA()
    base = resolver(cfg)
    resumen(base)
    caso = analisis_completo(cfg, base)
    resumen_caso(caso)
    resumen_adimensionales(caso)
    graficar_adimensionales(caso)
    exportar_adimensionales_csv(caso)
    tabla_parametros_latex(cfg)
    print("\nArchivos: adimensionales.pdf/.csv, adimensionales_residencia.csv, tabla_parametros.tex")
