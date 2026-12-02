#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cold_spray_tobera.py
====================
Modelo aproximado cuasi-1D (sin CFD) de la tobera de cold spray para CSAM.

Geometria (eje x medido desde la garganta, x<0 convergente):
    convergente conico  : d_in -> d_garganta en L_conv
    divergente conico   : d_garganta -> d_salida en L_div
    barril (cte.)       : d_salida, largo L_barril (inyeccion de polvo al inicio
                          del barril o en la divergente, segun x_inj)

Modelo:
  1) Gas (N2, gas ideal, gamma cte.): flujo isentropico en convergente-divergente,
     garganta bloqueada (M=1). Barril: flujo de Fanno (adiabatico, con friccion,
     factor de Darcy por Haaland), rama supersonica.
  2) Diagnosticos: caudal masico, presion de salida de diseno vs ambiente
     (criterio de Summerfield de separacion), longitud critica de Fanno L*.
  3) Particula esferica (Al, ~45 um): balance de momentum con arrastre de
     Henderson (1976), acoplamiento en un sentido (el polvo no perturba al gas),
     mas balance de energia de la particula (Ranz-Marshall).
  4) Barrido de largo de barril -> largo que maximiza la velocidad de particula.

Limitaciones: sin capa limite en la tobera (la expansion real es menor que la
isentropica), sin carga masica de polvo ni gas portador, sin chorro libre
posterior a la salida, gamma constante.

Uso:
    python cold_spray_tobera.py            # corre los casos de CASES y guarda CSV/PNG
    python cold_spray_tobera.py --show     # ademas muestra los graficos
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, replace

import numpy as np
import matplotlib

# ----------------------------------------------------------------------------
# 1. DATOS DE ENTRADA
# ----------------------------------------------------------------------------


@dataclass
class Config:
    # --- Gas (N2) ---
    gamma: float = 1.4          # [-] (a 300 C el valor real es ~1.38-1.39)
    R: float = 296.8            # [J/kg/K] N2
    T0: float = 573.15          # [K] temperatura de estancamiento (300 C)
    p0_gauge: float = 25e5      # [Pa] presion manometrica de entrada
    p_atm: float = 101325.0     # [Pa]
    T_amb: float = 298.15       # [K]
    Pr: float = 0.71            # [-] Prandtl del N2

    # --- Geometria [m] ---
    d_in: float = 6e-3          # diametro de entrada del convergente
    d_throat: float = 1e-3      # diametro de garganta
    L_conv: float = 5e-3        # largo convergente
    L_div: float = 20e-3        # largo divergente
    d_exit: float = 3e-3        # diametro de salida de la divergente (= barril)
    L_barrel: float = 70e-3     # largo del barril seleccionado
    L_sweep: float = 150e-3     # largo maximo explorado en el barrido de barril
    roughness: float = 3e-6     # rugosidad absoluta [m] (EDM, ~Ra 1-3 um)

    # --- Particula (Al puro esferico) ---
    rho_p: float = 2700.0       # [kg/m3]
    d_p: float = 45e-6          # [m]
    cp_p: float = 900.0         # [J/kg/K]
    Tp0: float = 298.15         # [K] temperatura inicial del polvo
    v_p0: float = 10.0          # [m/s] velocidad de ingreso del polvo
    x_inj: float = 20e-3        # [m] posicion de inyeccion desde la garganta
                                #     (20 mm = justo al final de la divergente)

    # --- Numerico ---
    dx: float = 5e-5            # [m] paso axial
    fanno_margin: float = 0.90  # el barril optimo se busca solo hasta margin*L*
                                # (la capa limite y la carga de polvo bloquean antes que L*)

    @property
    def p0(self) -> float:      # presion absoluta de estancamiento
        return self.p0_gauge + self.p_atm


# ----------------------------------------------------------------------------
# 2. RELACIONES DE GAS
# ----------------------------------------------------------------------------

def sutherland_mu(T):
    """Viscosidad dinamica del N2 [Pa s] (Sutherland: 1.781e-5 a 300.55 K, S=111 K)."""
    return 1.781e-5 * (T / 300.55) ** 1.5 * (300.55 + 111.0) / (T + 111.0)


def area_ratio(M, g):
    """A/A* isentropico."""
    return (1.0 / M) * ((2.0 / (g + 1.0)) * (1.0 + 0.5 * (g - 1.0) * M**2)) ** (
        (g + 1.0) / (2.0 * (g - 1.0)))


def mach_from_area_ratio(AR, g, supersonic):
    """Invierte A/A*(M) por biseccion vectorizada."""
    AR = np.maximum(np.atleast_1d(np.asarray(AR, float)), 1.0)
    lo = np.full_like(AR, 1.0 if supersonic else 1e-4)
    hi = np.full_like(AR, 60.0 if supersonic else 1.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f = area_ratio(mid, g) - AR
        if supersonic:                     # A/A* crece con M
            lo = np.where(f < 0, mid, lo)
            hi = np.where(f >= 0, mid, hi)
        else:                              # A/A* decrece con M
            lo = np.where(f > 0, mid, lo)
            hi = np.where(f <= 0, mid, hi)
    return 0.5 * (lo + hi)


def T_ratio(M, g):
    """T/T0 isentropico (tambien valido en Fanno: T0 constante)."""
    return 1.0 / (1.0 + 0.5 * (g - 1.0) * M**2)


def p_ratio(M, g):
    """p/p0 isentropico."""
    return T_ratio(M, g) ** (g / (g - 1.0))


def fanno_param(M, g):
    """f_D * L*/D (f_D = factor de friccion de Darcy)."""
    return ((1.0 - M**2) / (g * M**2)
            + (g + 1.0) / (2.0 * g) * np.log((g + 1.0) * M**2 / (2.0 + (g - 1.0) * M**2)))


def fanno_p_over_pstar(M, g):
    return (1.0 / M) * np.sqrt((g + 1.0) / (2.0 + (g - 1.0) * M**2))


def mach_fanno_supersonic(M1, target, g):
    """Resuelve fanno_param(M2) = target con 1 <= M2 <= M1 (target en [0, param(M1)])."""
    target = np.asarray(target, float)
    lo = np.ones_like(target)
    hi = np.full_like(target, M1)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        gfun = fanno_param(mid, g) - target
        lo = np.where(gfun < 0, mid, lo)   # param crece con M
        hi = np.where(gfun >= 0, mid, hi)
    return 0.5 * (lo + hi)


def haaland_f(Re, eps_over_D):
    """Factor de Darcy (Haaland)."""
    inv = -1.8 * np.log10((eps_over_D / 3.7) ** 1.11 + 6.9 / Re)
    return 1.0 / inv**2


# ----------------------------------------------------------------------------
# 3. PERFIL DE GAS A LO LARGO DEL EJE
# ----------------------------------------------------------------------------

def gas_profile(cfg: Config, L_barrel: float):
    """Perfil axial de gas. Devuelve dict con arrays y escalares de diagnostico.
    Si L_barrel supera 0.995 L* se trunca (flujo bloqueado por friccion)."""
    g, R = cfg.gamma, cfg.R
    A_t = np.pi / 4 * cfg.d_throat**2
    A_e = np.pi / 4 * cfg.d_exit**2

    # Garganta bloqueada
    mdot = (cfg.p0 * A_t * np.sqrt(g / (R * cfg.T0))
            * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0))))

    # Salida de la divergente (isentropico)
    AR_e = A_e / A_t
    M_e = float(mach_from_area_ratio(AR_e, g, True)[0])
    T_e = cfg.T0 * float(T_ratio(M_e, g))
    p_e = cfg.p0 * float(p_ratio(M_e, g))
    u_e = M_e * np.sqrt(g * R * T_e)

    # Friccion en el barril (Re ~ cte.)
    Re_b = 4.0 * mdot / (np.pi * cfg.d_exit * sutherland_mu(T_e))
    f_D = float(haaland_f(Re_b, cfg.roughness / cfg.d_exit))
    L_star = float(fanno_param(M_e, g)) * cfg.d_exit / f_D
    L_b = min(L_barrel, 0.995 * L_star)

    # Malla
    x = np.arange(-cfg.L_conv, cfg.L_div + L_b + cfg.dx / 2, cfg.dx)
    d = np.empty_like(x)
    M = np.empty_like(x)
    conv = x <= 0
    div = (x > 0) & (x <= cfg.L_div)
    bar = x > cfg.L_div

    d[conv] = cfg.d_throat + (cfg.d_in - cfg.d_throat) * (-x[conv]) / cfg.L_conv
    d[div] = cfg.d_throat + (cfg.d_exit - cfg.d_throat) * x[div] / cfg.L_div
    d[bar] = cfg.d_exit
    AR = (d / cfg.d_throat) ** 2

    M[conv] = mach_from_area_ratio(AR[conv], g, False)
    M[div] = mach_from_area_ratio(AR[div], g, True)
    p = np.empty_like(x)
    T = np.empty_like(x)
    cd = conv | div
    T[cd] = cfg.T0 * T_ratio(M[cd], g)
    p[cd] = cfg.p0 * p_ratio(M[cd], g)

    if bar.any():
        s = x[bar] - cfg.L_div
        target = np.maximum(float(fanno_param(M_e, g)) - f_D * s / cfg.d_exit, 0.0)
        M[bar] = mach_fanno_supersonic(M_e, target, g)
        T[bar] = cfg.T0 * T_ratio(M[bar], g)
        p[bar] = p_e * fanno_p_over_pstar(M[bar], g) / fanno_p_over_pstar(M_e, g)

    rho = p / (R * T)
    u = M * np.sqrt(g * R * T)
    # chequeo de conservacion de masa (rho*u*A debe ser = mdot)
    A = np.pi / 4 * d**2
    assert np.allclose(rho * u * A, mdot, rtol=2e-3), "no se conserva el caudal masico"

    return dict(x=x, d=d, M=M, T=T, p=p, rho=rho, u=u,
                mdot=mdot, M_e=M_e, T_e=T_e, p_e=p_e, u_e=u_e, AR_e=AR_e,
                f_D=f_D, Re_b=Re_b, L_star=L_star, L_b_eff=L_b,
                truncated=L_barrel > 0.995 * L_star)


# ----------------------------------------------------------------------------
# 4. PARTICULA
# ----------------------------------------------------------------------------

def cd_henderson(Re, M, Tp_Tg, g):
    """Coeficiente de arrastre de Henderson (1976). Re y M relativos a la particula."""
    Re = max(Re, 1e-6)
    M = max(M, 1e-3)
    t = Tp_Tg

    def sub(Ms):
        S = Ms * np.sqrt(g / 2.0)
        a = 24.0 / (Re + S * (4.33 + (3.65 - 1.53 * t) / (1.0 + 0.353 * t)
                              * np.exp(-0.247 * Re / S)))
        w = 0.03 * Re + 0.48 * np.sqrt(Re)
        b = np.exp(-0.5 * Ms / np.sqrt(Re)) * (
            (4.5 + 0.38 * w) / (1.0 + w) + 0.1 * Ms**2 + 0.2 * Ms**8)
        c = (1.0 - np.exp(-Ms / Re)) * 0.6 * S
        return a + b + c

    def sup(Ms):
        S = Ms * np.sqrt(g / 2.0)
        k = 1.86 * np.sqrt(Ms / Re)
        return (0.9 + 0.34 / Ms**2
                + k * (2.0 + 2.0 / S**2 + 1.058 / S * np.sqrt(t) - 1.0 / S**4)) / (1.0 + k)

    if M <= 1.0:
        return sub(M)
    if M >= 1.75:
        return sup(M)
    c1, c2 = sub(1.0), sup(1.75)
    return c1 + (4.0 / 3.0) * (M - 1.0) * (c2 - c1)


def integrate_particle(cfg: Config, prof, x_start):
    """RK4 en x. Estado: (v_p, T_p). Devuelve (x, v_p, T_p) desde x_start."""
    g, R = cfg.gamma, cfg.R
    xg = prof["x"]
    cp_g = g * R / (g - 1.0)

    def rhs(x, y):
        v = max(y[0], 1.0)
        Tp = y[1]
        u = np.interp(x, xg, prof["u"])
        T = np.interp(x, xg, prof["T"])
        rho = np.interp(x, xg, prof["rho"])
        mu = sutherland_mu(T)
        a = np.sqrt(g * R * T)
        vrel = u - v
        Re = rho * abs(vrel) * cfg.d_p / mu
        Mrel = abs(vrel) / a
        Cd = cd_henderson(Re, Mrel, Tp / T, g)
        dvdx = 0.75 * Cd * rho * vrel * abs(vrel) / (cfg.rho_p * cfg.d_p) / v
        k_g = mu * cp_g / cfg.Pr
        Nu = 2.0 + 0.6 * np.sqrt(Re) * cfg.Pr ** (1.0 / 3.0)
        h = Nu * k_g / cfg.d_p
        dTdt = 6.0 * h * (T - Tp) / (cfg.rho_p * cfg.cp_p * cfg.d_p)
        return np.array([dvdx, dTdt / v])

    xs = xg[xg >= x_start - 1e-12]
    y = np.array([cfg.v_p0, cfg.Tp0])
    V, TP = [y[0]], [y[1]]
    for i in range(len(xs) - 1):
        h = xs[i + 1] - xs[i]
        k1 = rhs(xs[i], y)
        k2 = rhs(xs[i] + h / 2, y + h / 2 * k1)
        k3 = rhs(xs[i] + h / 2, y + h / 2 * k2)
        k4 = rhs(xs[i] + h, y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        V.append(y[0])
        TP.append(y[1])
    return xs, np.array(V), np.array(TP)


# ----------------------------------------------------------------------------
# 5. CASO COMPLETO
# ----------------------------------------------------------------------------

def run_case(cfg: Config, label: str):
    # Perfil largo (barrido) para el barrido de barril y el perfil de diseno
    prof = gas_profile(cfg, cfg.L_sweep)
    xs, vp, Tp = integrate_particle(cfg, prof, cfg.x_inj)

    L_div = cfg.L_div
    x_exit = L_div + cfg.L_barrel
    choked = cfg.L_barrel > prof["L_star"]
    x_exit_eff = min(x_exit, L_div + prof["L_b_eff"])

    # Barrido de barril: maximo de v_p dentro de [L_div, L_div + margin*L*]
    mask = (xs >= L_div) & (xs <= L_div + cfg.fanno_margin * prof["L_star"])
    if mask.any():
        i_opt = np.argmax(vp[mask])
        L_opt = xs[mask][i_opt] - L_div
        v_opt = vp[mask][i_opt]
        opt_limited = i_opt == mask.sum() - 1     # maximo en el borde -> limitado por Fanno
    else:
        L_opt, v_opt, opt_limited = np.nan, np.nan, False

    v_exit = float(np.interp(x_exit_eff, xs, vp)) if xs[0] <= x_exit_eff else np.nan
    T_exit = float(np.interp(x_exit_eff, xs, Tp)) if xs[0] <= x_exit_eff else np.nan
    M_exit = float(np.interp(x_exit_eff, prof["x"], prof["M"]))
    p_exit = float(np.interp(x_exit_eff, prof["x"], prof["p"]))
    u_exit = float(np.interp(x_exit_eff, prof["x"], prof["u"]))
    T_g_exit = float(np.interp(x_exit_eff, prof["x"], prof["T"]))

    res = dict(label=label, cfg=cfg, prof=prof, xs=xs, vp=vp, Tp=Tp,
               L_opt=L_opt, v_opt=v_opt, opt_limited=opt_limited, v_exit=v_exit, T_exit=T_exit,
               M_exit=M_exit, p_exit=p_exit, u_exit=u_exit, T_g_exit=T_g_exit,
               choked=choked)
    return res


def print_report(r):
    cfg, P = r["cfg"], r["prof"]
    sep = P["p_e"] / cfg.p_atm
    print("=" * 74)
    print(f"CASO: {r['label']}")
    print("=" * 74)
    print(f"  p0 abs = {cfg.p0/1e5:.2f} bar | T0 = {cfg.T0-273.15:.0f} C | "
          f"gamma = {cfg.gamma} | caudal masico = {P['mdot']*1e3:.2f} g/s")
    print(f"  Divergente: A/A* = {P['AR_e']:.2f} -> M_e = {P['M_e']:.2f}, "
          f"T_e = {P['T_e']:.0f} K, p_e = {P['p_e']/1e5:.3f} bar abs, "
          f"u_e = {P['u_e']:.0f} m/s")
    print(f"  p_e/p_atm = {sep:.2f}  ", end="")
    if sep < 0.4:
        print("-> SOBREEXPANDIDA: riesgo de separacion en la divergente (Summerfield < ~0.4)")
    elif sep < 1.0:
        print("-> sobreexpandida (sin separacion segun Summerfield)")
    else:
        print("-> subexpandida / adaptada")
    print(f"  Barril: Re = {P['Re_b']:.2e}, f_D = {P['f_D']:.4f}, "
          f"L* Fanno = {P['L_star']*1e3:.1f} mm "
          f"(L/L* = {cfg.L_barrel/P['L_star']:.2f})")
    if r["choked"]:
        print("  !! El barril elegido supera L*: flujo bloqueado por friccion; "
              "resultados evaluados en 0.995 L*")
    print(f"  Salida del barril (L = {cfg.L_barrel*1e3:.0f} mm): "
          f"M = {r['M_exit']:.2f}, p = {r['p_exit']/1e5:.3f} bar abs "
          f"(p/p_atm = {r['p_exit']/cfg.p_atm:.2f}), "
          f"T = {r['T_g_exit']:.0f} K, u_gas = {r['u_exit']:.0f} m/s")
    print(f"  Particula Al {cfg.d_p*1e6:.0f} um inyectada en x = {cfg.x_inj*1e3:.0f} mm "
          f"desde garganta:")
    print(f"      v_p salida barril = {r['v_exit']:.0f} m/s "
          f"({r['v_exit']/r['u_exit']*100:.0f}% de u_gas), T_p = {r['T_exit']-273.15:.0f} C")
    print(f"      barril optimo (<= {cfg.fanno_margin:.2f} L*) = {r['L_opt']*1e3:.0f} mm "
          f"-> v_p = {r['v_opt']:.0f} m/s", end="")
    print("  [limitado por Fanno: v_p sigue subiendo, el techo lo pone L*]"
          if r["opt_limited"] else "  [maximo interior real]")


def export_csv(r, outdir):
    P = r["prof"]
    vp = np.full_like(P["x"], np.nan)
    Tp = np.full_like(P["x"], np.nan)
    idx = P["x"] >= r["xs"][0] - 1e-12
    n = idx.sum()
    vp[idx] = r["vp"][:n]
    Tp[idx] = r["Tp"][:n]
    data = np.column_stack([P["x"] * 1e3, P["d"] * 1e3, P["M"], P["p"] / 1e5,
                            P["T"], P["u"], P["rho"], vp, Tp])
    name = os.path.join(outdir, f"perfil_{r['label'].replace(' ', '_').replace('/', '-')}.csv")
    np.savetxt(name, data, delimiter=",", comments="",
               header="x_mm,d_mm,Mach,p_bar_abs,T_gas_K,u_gas_m_s,rho_kg_m3,v_particula_m_s,T_particula_K")
    return name


def make_plots(results, outdir, show):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for r in results:
        P = r["prof"]
        cfg = r["cfg"]
        ax[0].plot(P["x"] * 1e3, P["p"] / 1e5, label=r["label"])
        ax[1].plot(P["x"] * 1e3, P["u"], "--", lw=1.2, label=f"gas {r['label']}")
        ax[1].plot(r["xs"] * 1e3, r["vp"], lw=2, label=f"part. {r['label']}")
        ax[2].plot((r["xs"] - cfg.L_div) * 1e3, r["vp"], label=r["label"])
    cfg0 = results[0]["cfg"]
    ax[0].axhline(cfg0.p_atm / 1e5, color="k", ls=":", lw=1, label="p atm")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("x desde garganta [mm]")
    ax[0].set_ylabel("p estatica [bar abs]")
    ax[0].set_title("Presion a lo largo de la tobera")
    ax[1].set_xlabel("x desde garganta [mm]")
    ax[1].set_ylabel("velocidad [m/s]")
    ax[1].set_title("Gas vs particula")
    ax[2].axvline(cfg0.L_barrel * 1e3, color="k", ls=":", lw=1, label="barril elegido")
    ax[2].set_xlim(left=0)
    ax[2].set_xlabel("largo de barril [mm]")
    ax[2].set_ylabel("v_p [m/s]")
    ax[2].set_title("Velocidad de particula vs largo de barril")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.tight_layout()
    path = os.path.join(outdir, "tobera_resultados.png")
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------
# 6. CASOS A COMPARAR  (editar aqui)
# ----------------------------------------------------------------------------

BASE = Config()

CASES = [
    ("Dsal 2.5 mm", replace(BASE, d_exit=2.5e-3)),
    ("Dsal 3.0 mm", replace(BASE, d_exit=3.0e-3)),
    # Ejemplo: inyeccion dentro de la divergente a 10 mm de la garganta
    # ("Dsal 3.0 mm, inyec 10 mm", replace(BASE, d_exit=3.0e-3, x_inj=10e-3)),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--show", action="store_true", help="mostrar graficos en pantalla")
    ap.add_argument("--out", default=".", help="carpeta de salida (CSV y PNG)")
    args = ap.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    os.makedirs(args.out, exist_ok=True)

    results = []
    for label, cfg in CASES:
        r = run_case(cfg, label)
        print_report(r)
        print("  CSV:", export_csv(r, args.out))
        results.append(r)
    print("\nGrafico:", make_plots(results, args.out, args.show))


if __name__ == "__main__":
    main()
