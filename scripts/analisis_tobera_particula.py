"""
Parte 2: gas portador, mezcla en el punto de inyección y dinámica de partículas.

Requiere analisis_gas_tobera.py (parte 1) en la misma carpeta.

Modelo
------
1) Gas de proceso: perfil de la parte 1 (divergente isentrópico + barril de Fanno).
2) Inyección en x_i (puede estar en el divergente o en el barril): el portador entra
   por un orificio de diámetro D_o a un ángulo theta respecto del eje. En el plano
   x_i se plantea un volumen de control de área constante con
        masa:      m_t = m_g + m_c
        momentum:  p_m A + m_t V_m = p_g A + m_g V_g + m_c V_c cos(theta)
        energía:   T0m = (m_g T0 + m_c T0c) / m_t,   cp T_m + V_m^2/2 = cp T0m
   Se toma la raíz supersónica. Si no existe (discriminante < 0) o la mezcla
   resulta subsónica, la inyección en ese punto "bloquea" el flujo y se marca.
   Aguas abajo: isentrópico (nuevo p0m, T0m, A*) en el divergente y Fanno en el
   barril, con el flujo másico total.
3) Partícula esférica (acoplamiento unidireccional), integrada en el tiempo
   (evita la singularidad V_p = 0 en la inyección):
        dx/dt = V_p
        dV_p/dt = 3/4 (C_D/d_p)(rho_g/rho_p)(V_g - V_p)|V_g - V_p|
        dT_p/dt = 6 h (T_g - T_p)/(rho_p c_s d_p),   h = Nu k_g/d_p
   C_D: Henderson (compresible) o Schiller-Naumann; Nu: Ranz-Marshall.
4) Portador: orificio con coeficiente de descarga. La presión mínima del
   portador para que el orificio esté estrangulado es p_g(x_i)/razón_crítica.

Supuestos: portador y proceso son N2 (mismos gamma y R), gas ideal,
Pr constante, calor específico del polvo constante, sin efecto de las
partículas sobre el gas (se reportan phi y psi como chequeo).

Uso: python analisis_tobera_particula.py   (entradas en ConfigP, SI)
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analisis_gas_tobera import (Config, R_UNIV, area_ratio, mach_supersonico,
                                 fanno_F, mach_fanno, fanno_phi, mu_sutherland,
                                 f_haaland, resolver, resumen)


# ----------------------------------------------------------------------------
# ENTRADAS
# ----------------------------------------------------------------------------
@dataclass
class ConfigP(Config):
    # --- Gas portador ---
    Tc_C: float = 25.0                 # °C, temperatura de estancamiento del portador
    theta_deg: float = 90            # ° respecto del eje (90 = perpendicular)
    D_o: float = 1.0e-3                # m, diámetro del orificio de inyección
    Cd_o: float = 0.8                  # coef. de descarga del orificio
    modo_portador: str = "caudal"      # "caudal" (mc dado) | "presion" (p0c dada)
    mc_Lmin: float = 10              # L/min normales (0 °C, 1 atm) [modo caudal]
    p0c_man: float = 2.5e5               # Pa manométrica [modo presión]
    p0c_max_man: float = 10e5          # Pa manométrica, máximo del alimentador

    # --- Polvo (Al esférico +45 -70 µm) ---
    d_p: tuple = (45e-6, 57.5e-6, 70e-6)   # m
    rho_p: float = 2700.0              # kg/m3
    c_s: float = 900.0                 # J/(kg K)
    k_p: float = 237.0                 # W/(m K) (solo para el número de Biot)
    mdot_p_gmin: float = 1.0         # g/min (para phi y chequeos)
    Vp0: float | None = None           # m/s; None -> V_c cos(theta)
    Tp0_C: float | None = None         # °C;  None -> Tc
    Pr: float = 0.71
    arrastre: str = "henderson"        # "henderson" | "schiller"

    # --- Inyección ---
    x_inj: float = 12e-3               # m desde la garganta (caso puntual)
    x_inj_barrido: tuple = (1e-3, 60e-3)
    n_barrido: int = 25

    @property
    def Tc(self):
        return self.Tc_C + 273.15

    @property
    def p0c_max(self):
        return self.p0c_max_man + self.p_atm


# ----------------------------------------------------------------------------
# ARRASTRE Y TRANSFERENCIA DE CALOR
# ----------------------------------------------------------------------------
def cd_henderson(Re, M, Tr, g=1.4):
    """Henderson (1976): esfera, flujo compresible. Tr = T_p/T_g."""
    Re = max(Re, 1e-6)

    def sub(Mx):
        S = max(Mx * np.sqrt(g / 2), 1e-9)
        t1 = 24.0 / (Re + S * (4.33 + (3.65 - 1.53 * Tr) / (1 + 0.353 * Tr)
                               * np.exp(-0.247 * Re / S)))
        sr = np.sqrt(Re)
        t2 = np.exp(-0.5 * Mx / sr) * ((4.5 + 0.38 * (0.03 * Re + 0.48 * sr))
                                       / (1 + 0.03 * Re + 0.48 * sr)
                                       + 0.1 * Mx**2 + 0.2 * Mx**8)
        t3 = (1 - np.exp(-Re / max(Mx, 1e-9))) * 0.6 * S   # Henderson (1976): 1 - exp(-Re/M)
        return t1 + t2 + t3

    def sup(Mx):
        S = Mx * np.sqrt(g / 2)
        q = 1.86 * np.sqrt(Mx / Re)
        return 0.9 + 0.34 / Mx**2 + q * (2 + 2 / S**2 + 1.058 / S * np.sqrt(Tr) - 1 / S**4) / (1 + q)

    if M <= 1.0:
        return sub(M)
    if M < 1.75:
        c1, c2 = sub(1.0), sup(1.75)
        return c1 + 4.0 / 3.0 * (M - 1.0) * (c2 - c1)
    return sup(M)


def cd_schiller(Re, M=0.0, Tr=1.0, g=1.4):
    Re = max(Re, 1e-6)
    return 24.0 / Re * (1 + 0.15 * Re**0.687) if Re < 1000 else 0.44


# ----------------------------------------------------------------------------
# GAS DE PROCESO: estado en x_i y tramos de Fanno
# ----------------------------------------------------------------------------
def D_local(c, x):
    return c.D_t + (c.D_e - c.D_t) * min(x, c.L_div) / c.L_div


def estado_gas(c, base, xi):
    """Estado del gas de proceso (sin portador) en x = xi."""
    g, Rs = c.gamma, c.R_esp
    if xi <= c.L_div:
        M = mach_supersonico((D_local(c, xi) / c.D_t) ** 2, g)
        fac = 1 + 0.5 * (g - 1) * M**2
        p = c.p0 * fac ** (-g / (g - 1))
        T = c.T0 / fac
        V = M * np.sqrt(g * Rs * T)
    else:
        M, p, T, V = (np.interp(xi, base["x"], base[k]) for k in ("M", "p", "T", "V"))
    return dict(M=M, p=p, T=T, V=V, rho=p / (Rs * T))


def fanno_tramo(c, M_in, T_in, p_in, L, D, mdot):
    """Fanno (Darcy) desde un estado de entrada supersónico, longitud L."""
    g, Rs = c.gamma, c.R_esp
    Re = 4 * mdot / (np.pi * D * mu_sutherland(T_in, c))
    f = c.f_override if c.f_override else f_haaland(Re, c.rugosidad / D)
    F_in = fanno_F(M_in, g)
    L_star = F_in * D / f
    L_use = min(L, L_star)
    s = np.linspace(0, L_use, c.N_bar)
    M = np.array([mach_fanno(F_in - f * si / D, g, M_in) for si in s])
    M[0] = M_in
    pp, pT, _ = fanno_phi(M, g)
    pp0, pT0, _ = fanno_phi(M_in, g)
    p = p_in * pp / pp0
    T = T_in * pT / pT0
    V = M * np.sqrt(g * Rs * T)
    return dict(s=s, M=M, p=p, T=T, V=V, rho=p / (Rs * T), Re=Re, f=f,
                L_star=L_star, L_use=L_use, truncado=L > L_star)


# ----------------------------------------------------------------------------
# PORTADOR Y MEZCLA
# ----------------------------------------------------------------------------
def portador(c, p_g):
    """Condiciones del portador en el orificio, con presión local p_g."""
    g, R, T0c = c.gamma, c.R_esp, c.Tc
    crit = (2 / (g + 1)) ** (g / (g - 1))
    Ao = np.pi * c.D_o**2 / 4
    K = np.sqrt(g / R) * (2 / (g + 1)) ** ((g + 1) / (2 * (g - 1)))
    rho_N = 101325.0 * c.M_mol / (R_UNIV * 273.15)

    def m_sub(p0):
        r = p_g / p0
        return c.Cd_o * Ao * p0 * np.sqrt(2 * g / ((g - 1) * R * T0c)
                                          * (r ** (2 / g) - r ** ((g + 1) / g)))

    def m_ch(p0):
        return c.Cd_o * Ao * K * p0 / np.sqrt(T0c)

    if c.modo_portador == "caudal":
        mc = c.mc_Lmin / 1000.0 / 60.0 * rho_N
        p0 = mc * np.sqrt(T0c) / (c.Cd_o * Ao * K)           # si estuviera estrangulado
        if p_g / p0 > crit:                                  # no estrangula: resolver
            lo = p_g * (1 + 1e-9)
            p0 = lo if m_sub(lo) >= mc else brentq(lambda p: m_sub(p) - mc, lo, p_g / crit)
    else:
        p0 = c.p0c_man + c.p_atm
        r = p_g / p0
        mc = 0.0 if r >= 1 else (m_ch(p0) if r <= crit else m_sub(p0))

    r = p_g / p0
    estrangulado = r <= crit
    if estrangulado:
        Vc = np.sqrt(2 * g / (g + 1) * R * T0c)
    else:
        cp = g * R / (g - 1)
        Vc = np.sqrt(max(2 * cp * T0c * (1 - min(r, 1.0) ** ((g - 1) / g)), 0.0))
    p0_min = p_g / crit
    return dict(mc=mc, p0=p0, p0_min=p0_min, Vc=Vc, estrangulado=estrangulado,
                factible=(0 < mc) and (p0 <= c.p0c_max),
                Do_max=np.sqrt(4 / np.pi * mc * np.sqrt(T0c) / (c.Cd_o * K * p0_min)) if mc > 0 else np.nan)


def mezcla(c, A, g_est, mdot_g, car):
    """Volumen de control de área constante en el plano de inyección."""
    g, R = c.gamma, c.R_esp
    cp = g * R / (g - 1)
    th = np.radians(c.theta_deg)
    mc = car["mc"]
    mt = mdot_g + mc
    T0m = (mdot_g * c.T0 + mc * c.Tc) / mt
    I = g_est["p"] * A + mdot_g * g_est["V"] + mc * car["Vc"] * np.cos(th)
    a = mt * (g + 1) / (2 * g)
    b = mt * R * T0m
    disc = I**2 - 4 * a * b
    if disc < 0:
        return dict(bloqueada=True, T0m=T0m, mt=mt)
    V = (I + np.sqrt(disc)) / (2 * a)
    T = T0m - V**2 / (2 * cp)
    p = mt * R * T / (V * A)
    M = V / np.sqrt(g * R * T)
    if M <= 1.0 or T <= 0:
        return dict(bloqueada=True, T0m=T0m, mt=mt)
    return dict(bloqueada=False, V=V, T=T, p=p, M=M, rho=p / (R * T), T0m=T0m, mt=mt,
                p0m=p * (1 + 0.5 * (g - 1) * M**2) ** (g / (g - 1)))


def perfil_inyeccion(c, xi, base):
    """Perfil del gas con inyección de portador en x = xi. Devuelve dict."""
    g, Rs = c.gamma, c.R_esp
    x_fin_base = base["x"][-1]
    if not (0 < xi <= x_fin_base):
        raise ValueError(f"x_inj = {xi*1e3:.1f} mm fuera del tramo válido (0, {x_fin_base*1e3:.1f}] mm")
    est = estado_gas(c, base, xi)
    car = portador(c, est["p"])
    A = np.pi * D_local(c, xi) ** 2 / 4
    mx = mezcla(c, A, est, base["m_dot"], car)
    res = dict(xi=xi, est=est, car=car, mix=mx, bloqueada=mx["bloqueada"])

    pre = base["x"] < xi
    x_pre = np.append(base["x"][pre], xi)
    pre_arr = {k: np.append(base[k][pre], est[k]) for k in ("M", "p", "T", "V", "rho")}
    res["pre"] = dict(x=x_pre, **pre_arr)
    if mx["bloqueada"]:
        return res

    Mm, T0m, mt = mx["M"], mx["T0m"], mx["mt"]
    xs_list, M_list = [], []
    if xi < c.L_div:
        n = max(20, int(c.N_div * (c.L_div - xi) / c.L_div))
        xs = np.linspace(xi, c.L_div, n)
        AR_i = area_ratio(Mm, g)
        Mx = np.array([mach_supersonico(AR_i * (D_local(c, x) / D_local(c, xi)) ** 2, g) for x in xs])
        Mx[0] = Mm
        fac = 1 + 0.5 * (g - 1) * Mx**2
        p = mx["p0m"] * fac ** (-g / (g - 1))
        T = T0m / fac
        V = Mx * np.sqrt(g * Rs * T)
        x_post, M_post, p_post, T_post, V_post = xs, Mx, p, T, V
        bar = None
        if c.L_barril > 0:
            bar = fanno_tramo(c, Mx[-1], T[-1], p[-1], c.L_barril, c.D_e, mt)
            x_post = np.concatenate([xs, c.L_div + bar["s"][1:]])
            M_post = np.concatenate([Mx, bar["M"][1:]])
            p_post = np.concatenate([p, bar["p"][1:]])
            T_post = np.concatenate([T, bar["T"][1:]])
            V_post = np.concatenate([V, bar["V"][1:]])
    else:
        L_rem = c.L_barril - (xi - c.L_div)
        bar = fanno_tramo(c, Mm, mx["T"], mx["p"], L_rem, c.D_e, mt)
        x_post = xi + bar["s"]
        M_post, p_post, T_post, V_post = bar["M"], bar["p"], bar["T"], bar["V"]
    res["bar"] = bar
    res["post"] = dict(x=x_post, M=M_post, p=p_post, T=T_post, V=V_post,
                       rho=p_post / (Rs * T_post))
    return res


# ----------------------------------------------------------------------------
# PARTÍCULA
# ----------------------------------------------------------------------------
def integrar_particula(c, post, d, Vp0, Tp0):
    g, Rs = c.gamma, c.R_esp
    cp = g * Rs / (g - 1)
    xs, rho_a, V_a, T_a = post["x"], post["rho"], post["V"], post["T"]
    x_end = xs[-1]
    cd = cd_henderson if c.arrastre == "henderson" else cd_schiller

    def gas(x):
        xq = min(max(x, xs[0]), x_end)
        return (np.interp(xq, xs, rho_a), np.interp(xq, xs, V_a), np.interp(xq, xs, T_a))

    def rhs(t, y):
        x, Vp, Tp = y
        rho, Vg, Tg = gas(x)
        mu = mu_sutherland(Tg, c)
        Vrel = Vg - Vp
        Re = rho * abs(Vrel) * d / mu
        Mrel = abs(Vrel) / np.sqrt(g * Rs * Tg)
        CD = cd(Re, Mrel, Tp / Tg, g)
        dV = 0.75 * CD / d * rho / c.rho_p * Vrel * abs(Vrel)
        kg = mu * cp / c.Pr
        Nu = 2 + 0.6 * np.sqrt(Re) * c.Pr ** (1 / 3)
        h = Nu * kg / d
        dT = 6 * h * (Tg - Tp) / (c.rho_p * c.c_s * d)
        return [Vp, dV, dT]

    def llegada(t, y):
        return y[0] - x_end
    llegada.terminal = True
    llegada.direction = 1

    sol = solve_ivp(rhs, (0, 0.05), [xs[0], Vp0, Tp0], events=llegada, method="RK45",
                    rtol=1e-8, atol=[1e-9, 1e-6, 1e-6], dense_output=True)
    llego = sol.t_events[0].size > 0
    t_end = sol.t_events[0][0] if llego else sol.t[-1]
    t = np.linspace(0, t_end, 400)
    x, Vp, Tp = sol.sol(t)
    # Biot máximo a lo largo de la trayectoria
    Bi = []
    for xi_, Vi, Ti in zip(x, Vp, Tp):
        rho, Vg, Tg = gas(xi_)
        mu = mu_sutherland(Tg, c)
        Re = rho * abs(Vg - Vi) * d / mu
        h = (2 + 0.6 * np.sqrt(Re) * c.Pr ** (1 / 3)) * (mu * cp / c.Pr) / d
        Bi.append(h * d / (6 * c.k_p))
    return dict(x=x, Vp=Vp, Tp=Tp, t=t, llego=llego, t_end=t_end, Bi_max=max(Bi))


def analizar_caso(c, xi, base, con_particulas=True):
    r = perfil_inyeccion(c, xi, base)
    r["cfg"] = c
    r["particulas"] = {}
    if r["bloqueada"] or not con_particulas:
        return r
    Vp0 = c.Vp0 if c.Vp0 is not None else r["car"]["Vc"] * np.cos(np.radians(c.theta_deg))
    Tp0 = (c.Tp0_C + 273.15) if c.Tp0_C is not None else c.Tc
    for d in c.d_p:
        r["particulas"][d] = integrar_particula(c, r["post"], d, Vp0, Tp0)
    r["Vp0"], r["Tp0"] = Vp0, Tp0
    return r


# ----------------------------------------------------------------------------
# SALIDAS
# ----------------------------------------------------------------------------
def resumen_caso(r):
    c, car, mx = r["cfg"], r["car"], r["mix"]
    g = c.gamma
    mg = r["mix"]["mt"] - car["mc"]
    print("-" * 70)
    print(f"INYECCIÓN en x = {r['xi']*1e3:.1f} mm "
          f"({'divergente' if r['xi'] < c.L_div else 'barril'}) | theta = {c.theta_deg:.0f}° | "
          f"D_o = {c.D_o*1e3:.2f} mm | Cd_o = {c.Cd_o}")
    print(f"Gas de proceso en x_i: M = {r['est']['M']:.3f}, p = {r['est']['p']/1e5:.3f} bar, "
          f"V = {r['est']['V']:.0f} m/s")
    print(f"Portador: m_c = {car['mc']*1e3:.3f} g/s (psi = {car['mc']/mg:.3f}), "
          f"p0c necesaria = {car['p0']/1e5:.2f} bar abs ({(car['p0']-c.p_atm)/1e5:.2f} man), "
          f"p0c mínima para estrangular = {car['p0_min']/1e5:.2f} bar abs")
    print(f"  Orificio {'estrangulado' if car['estrangulado'] else 'NO estrangulado'} | "
          f"alimentador {'OK' if car['factible'] else 'NO alcanza (p0c > máx. del alimentador)'} | "
          f"V_c = {car['Vc']:.0f} m/s")
    if car["mc"] > 0:
        print(f"  D_o máximo para estrangular con este caudal: {car['Do_max']*1e3:.2f} mm")
    if car["p0"] < c.p_atm:
        print("  (p0c necesaria < p_atm: el orificio es grande para ese caudal; en la práctica el "
              "caudal lo fija el controlador del alimentador y el orificio no es la restricción)")
    if r["bloqueada"]:
        print("  ! MEZCLA BLOQUEADA: no hay solución supersónica en este punto "
              "(el flujo se estrangula por adición de masa/momentum); el modelo no continúa.")
        return
    print(f"Mezcla: M {r['est']['M']:.3f} -> {mx['M']:.3f} | V {r['est']['V']:.0f} -> {mx['V']:.0f} m/s | "
          f"p {r['est']['p']/1e5:.3f} -> {mx['p']/1e5:.3f} bar | T0m = {mx['T0m']-273.15:.0f} °C")
    post, bar = r["post"], r["bar"]
    if bar:
        print(f"Barril post-mezcla: Re = {bar['Re']:.3g}, f = {bar['f']:.4f}, L* = {bar['L_star']*1e3:.1f} mm"
              + (" ! truncado en L*" if bar["truncado"] else ""))
    print(f"Salida de la tobera (x = {post['x'][-1]*1e3:.1f} mm): M = {post['M'][-1]:.3f}, "
          f"V = {post['V'][-1]:.0f} m/s, p = {post['p'][-1]/1e5:.3f} bar "
          f"(p/p_a = {post['p'][-1]/c.p_atm:.2f}), T = {post['T'][-1]-273.15:.0f} °C")
    mp = c.mdot_p_gmin / 1000 / 60
    cp = c.gamma * c.R_esp / (c.gamma - 1)
    phi = mp / mx["mt"]
    print(f"Carga de polvo: m_p = {mp*1e3:.3f} g/s, phi = {phi:.4f}")
    print(f"\n{'d_p [µm]':>9} {'V_p sal [m/s]':>14} {'V_p/V_g':>8} {'T_p sal [°C]':>13} "
          f"{'t resid [µs]':>13} {'Bi máx':>8} {'Q+Ec / H_gas':>13}")
    for d, p in r["particulas"].items():
        Vg_e = post["V"][-1]
        Q = mp * c.c_s * (p["Tp"][-1] - r["Tp0"]) + mp * 0.5 * p["Vp"][-1] ** 2
        H = mx["mt"] * cp * mx["T0m"]
        aviso = "" if p["llego"] else "  ! no llegó a la salida"
        print(f"{d*1e6:9.1f} {p['Vp'][-1]:14.0f} {p['Vp'][-1]/Vg_e:8.2f} {p['Tp'][-1]-273.15:13.0f} "
              f"{p['t_end']*1e6:13.0f} {p['Bi_max']:8.4f} {Q/H*100:12.2f}%{aviso}")
    print("-" * 70)


def graficar_caso(r, archivo="perfiles_gas_particula.pdf"):
    c = r["cfg"]
    if r["bloqueada"]:
        return
    pre, post = r["pre"], r["post"]
    X = np.concatenate([pre["x"], post["x"]]) * 1e3
    cat = lambda k: np.concatenate([pre[k], post[k]])
    M, p, T, V, rho = (cat(k) for k in ("M", "p", "T", "V", "rho"))
    pdin = 0.5 * rho * V**2
    paneles = [("Presión estática [bar abs]", p / 1e5), ("Temperatura [°C]", T - 273.15),
               ("Velocidad [m/s]", V), ("Presión dinámica del gas [bar]", pdin / 1e5),
               ("Densidad del gas [kg/m³]", rho), ("Número de Mach del gas", M)]

    # Disposición 3 filas x 2 columnas
    fig, axs = plt.subplots(3, 2, figsize=(10, 12), sharex=True)
    for ax, (tit, y) in zip(axs.ravel(), paneles):
        ax.plot(X, y, lw=2, color="k", label="gas")
        ax.axvline(0, color="gray", ls=":", lw=1)
        ax.axvline(c.L_div * 1e3, color="gray", ls="--", lw=1)
        ax.axvline(r["xi"] * 1e3, color="r", ls=":", lw=1.2)
        ax.set_title(tit, fontsize=10)
        ax.grid(alpha=0.3)

    axs[0, 0].axhline(c.p_atm / 1e5, color="r", ls="--", lw=1, label="$p_a$")
    axs[0, 0].legend()

    # Temperatura -> axs[0, 1] ; Velocidad -> axs[1, 0]
    ax_T, ax_V = axs[0, 1], axs[1, 0]
    for d, pt in r["particulas"].items():
        ax_V.plot(pt["x"] * 1e3, pt["Vp"], lw=1.8, label=f"partícula {d*1e6:.1f} µm")
        ax_T.plot(pt["x"] * 1e3, pt["Tp"] - 273.15, lw=1.8, label=f"partícula {d*1e6:.1f} µm")
    ax_V.legend(fontsize=8)
    ax_T.legend(fontsize=8)

    # Etiqueta x solo en la última fila
    for ax in axs[2]:
        ax.set_xlabel("x desde la garganta [mm]")

    fig.suptitle(f"N2 $p_0$={c.p0/1e5:.1f} bar abs, $T_0$={c.T0_C:.0f} °C | inyección en "
                 f"{r['xi']*1e3:.1f} mm (línea roja), θ={c.theta_deg:.0f}°\n"
                 f"$D_o$={c.D_o*1e3:.1f} mm, $\\dot m_c$={r['car']['mc']*1e3:.2f} g/s | "
                 f"línea punteada gris: salida del divergente",
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(archivo)
    plt.close(fig)


def exportar_csv_caso(r, archivo="perfiles_gas_particula.csv"):
    if r["bloqueada"]:
        return
    post = r["post"]
    cols = [post["x"] * 1e3, post["M"], post["p"] / 1e5, post["T"] - 273.15, post["V"],
            0.5 * post["rho"] * post["V"] ** 2 / 1e5, post["rho"]]
    head = "x_mm,Mach,p_bar_abs,T_C,V_m_s,p_dinamica_bar,rho_kg_m3"
    for d, pt in r["particulas"].items():
        cols += [np.interp(post["x"], pt["x"], pt["Vp"]), np.interp(post["x"], pt["x"], pt["Tp"]) - 273.15]
        head += f",Vp_{d*1e6:.1f}um_m_s,Tp_{d*1e6:.1f}um_C"
    np.savetxt(archivo, np.column_stack(cols), delimiter=",", comments="", header=head)


def _sombrear(ax, xs, mask, color, label=None):
    """Sombrea los tramos contiguos donde mask es True."""
    xs = np.asarray(xs)
    i = 0
    paso = (xs[1] - xs[0]) / 2 if len(xs) > 1 else 0.5
    primera = True
    while i < len(xs):
        if mask[i]:
            j = i
            while j + 1 < len(xs) and mask[j + 1]:
                j += 1
            ax.axvspan(xs[i] - paso, xs[j] + paso, color=color, alpha=0.18,
                       label=label if primera else None, lw=0)
            primera = False
            i = j + 1
        else:
            i += 1


def barrido_inyeccion(c, base, archivo="barrido_inyeccion.pdf", csv="barrido_inyeccion.csv"):
    """Barre x_i y entrega V_p, T_p de salida y requisitos del portador."""
    xis = np.linspace(c.x_inj_barrido[0], c.x_inj_barrido[1], c.n_barrido)
    n, nd = len(xis), len(c.d_p)
    Vp, Tp = np.full((n, nd), np.nan), np.full((n, nd), np.nan)
    pg, p0r, p0m, Mg, Mm = (np.full(n, np.nan) for _ in range(5))
    bloq, infact, noestr = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
    Vg_sal, Tg_sal = np.full(n, np.nan), np.full(n, np.nan)
    for k, xi in enumerate(xis):
        r = analizar_caso(c, xi, base)
        pg[k], p0r[k], p0m[k] = r["est"]["p"], r["car"]["p0"], r["car"]["p0_min"]
        Mg[k] = r["est"]["M"]
        infact[k] = not r["car"]["factible"]
        noestr[k] = not r["car"]["estrangulado"]
        bloq[k] = r["bloqueada"]
        if r["bloqueada"]:
            continue
        Mm[k] = r["mix"]["M"]
        Vg_sal[k], Tg_sal[k] = r["post"]["V"][-1], r["post"]["T"][-1]
        for j, d in enumerate(c.d_p):
            Vp[k, j], Tp[k, j] = r["particulas"][d]["Vp"][-1], r["particulas"][d]["Tp"][-1]

    x = xis * 1e3
    fig, axs = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for j, d in enumerate(c.d_p):
        axs[0, 0].plot(x, Vp[:, j], "o-", ms=3, label=f"{d*1e6:.1f} µm")
        axs[0, 1].plot(x, Tp[:, j] - 273.15, "o-", ms=3, label=f"{d*1e6:.1f} µm")
    axs[0, 0].plot(x, Vg_sal, "k--", label="gas (salida)")
    axs[0, 1].plot(x, Tg_sal - 273.15, "k--", label="gas (salida)")
    axs[0, 0].set_title("Velocidad de partícula a la salida [m/s]")
    axs[0, 1].set_title("Temperatura de partícula a la salida [°C]")
    axs[1, 0].semilogy(x, pg / 1e5, "k-", label="$p_g(x_i)$ estática")
    axs[1, 0].semilogy(x, p0m / 1e5, "b-", label="$p_{0c}$ mínima (estrangular)")
    axs[1, 0].semilogy(x, p0r / 1e5, "g--", label="$p_{0c}$ necesaria (caudal dado)")
    axs[1, 0].axhline(c.p0c_max / 1e5, color="r", ls="--", label="máx. alimentador")
    axs[1, 0].set_title("Presión del portador [bar abs]")
    axs[1, 1].plot(x, Mg, "k-", label="M gas antes de mezcla")
    axs[1, 1].plot(x, Mm, "m-", label="M mezcla")
    axs[1, 1].set_title("Mach en el plano de inyección")
    for ax in axs.ravel():
        _sombrear(ax, x, noestr & ~infact & ~bloq, "gold", "orificio sin estrangular")
        _sombrear(ax, x, infact & ~bloq, "orange", "alimentador no alcanza")
        _sombrear(ax, x, bloq, "red", "mezcla bloqueada")
        ax.grid(alpha=0.3)
    for ax in axs[0]:
        ax.legend(fontsize=8)
    axs[1, 0].legend(fontsize=8)
    axs[1, 1].legend(fontsize=8)
    for ax in axs[1]:
        ax.set_xlabel("posición de inyección desde la garganta [mm]")
    fig.suptitle(f"Barrido de inyección | θ={c.theta_deg:.0f}°, $D_o$={c.D_o*1e3:.1f} mm, "
                 f"{'$\\dot m_c$ = %.1f L/min N' % c.mc_Lmin if c.modo_portador == 'caudal' else '$p_{0c}$ = %.1f bar man' % (c.p0c_man/1e5)}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(archivo)
    plt.close(fig)

    head = "x_inj_mm,p_g_bar,p0c_min_bar,p0c_nec_bar,M_gas,M_mezcla,bloqueada,alimentador_ok"
    cols = [x, pg / 1e5, p0m / 1e5, p0r / 1e5, Mg, Mm, bloq.astype(int), (~infact).astype(int)]
    for j, d in enumerate(c.d_p):
        head += f",Vp_{d*1e6:.1f}um_m_s,Tp_{d*1e6:.1f}um_C"
        cols += [Vp[:, j], Tp[:, j] - 273.15]
    np.savetxt(csv, np.column_stack(cols), delimiter=",", comments="", header=head)
    return dict(x=xis, Vp=Vp, Tp=Tp, bloq=bloq, infact=infact)


if __name__ == "__main__":
    cfg = ConfigP()
    base = resolver(cfg)
    resumen(base)                                   # parte 1 (gas puro)
    caso = analizar_caso(cfg, cfg.x_inj, base)      # inyección en x_inj
    resumen_caso(caso)
    graficar_caso(caso)
    exportar_csv_caso(caso)
    barrido_inyeccion(cfg, base)
    print("\nArchivos: perfiles_gas_particula.pdf/.csv, barrido_inyeccion.pdf/.csv")
