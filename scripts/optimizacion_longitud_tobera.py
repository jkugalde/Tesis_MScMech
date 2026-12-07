"""
Parte 4: longitud óptima de la tobera (largo del barril).

Requiere analisis_gas_tobera.py, analisis_tobera_particula.py y
analisis_adimensionales.py en la misma carpeta. No modifica ninguno.

Idea
----
El acoplamiento gas-partícula es unidireccional y el perfil de Fanno del barril
depende solo de x. Por eso la trayectoria de la partícula hasta x es la misma
sin importar dónde termine la tobera: se corre el modelo UNA vez con el barril
más largo considerado (max(x_salida) - L_div) y el "estado de salida" se evalúa
en cada x_salida interpolando perfiles. Se repite para cada posición de
inyección de x_inj_lista.

En cada x_salida se reporta: M_e, p_e/p_a, V_g, T_g, y por tamaño de partícula
V_p, T_p, V_p/V_g, St (standoff, U = V_g de salida), Kn en el punto de
estancamiento tras el choque, Bi máx y tiempo de residencia total.

Validez de una longitud (estado):
  ok          cumple todo
  pre-inyec   x_salida <= x_inj
  > L*        supera la longitud de Fanno de la mezcla (el modelo no continúa)
  M<Mmin      M_e < M_min  (cerca de M = 1 el modelo deja de ser confiable)
  pe/pa<min   p_e/p_a < pe_pa_min (sobreexpansión fuerte; Fanno ignora la
              contrapresión, ver notas)

Criterio de óptimo (por tamaño de partícula y conjunto):
  - x de máxima V_p entre las longitudes válidas;
  - x MÁS CORTO que alcanza (1 - tol_opt) de ese máximo (la ganancia se aplana
    y un barril más corto tiene menos fricción y es más barato de mecanizar);
  - óptimo conjunto: maximiza el mínimo entre tamaños de V_p (o de V_p/v_cr si
    se entrega v_cr), es decir, protege a la partícula más lenta.

Uso: python optimizacion_longitud_tobera.py   (entradas en ConfigO, SI)
"""
from dataclasses import dataclass, field, replace
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analisis_gas_tobera import mu_sutherland, resolver, resumen
from analisis_tobera_particula import analizar_caso
from analisis_adimensionales import (ConfigA, camino_libre, estancamiento_tras_choque,
                                     perfil_adimensional)


# ----------------------------------------------------------------------------
# ENTRADAS
# ----------------------------------------------------------------------------
@dataclass
class ConfigO(ConfigA):
    x_salida: tuple = (20e-3, 30e-3, 40e-3, 50e-3, 60e-3, 70e-3)   # m desde la garganta
    x_inj_lista: tuple = (5e-3, 8e-3, 10e-3, 20e-3, 30e-3)         # m desde la garganta
    M_min: float = 1.2             # Mach de salida mínimo para aceptar la longitud
    pe_pa_min: float = 0.4         # p_e/p_a mínimo (regla empírica de sobreexpansión; ajustable)
    tol_opt: float = 0.01          # fracción del máximo para el "óptimo más corto"
    v_cr: tuple | None = None      # m/s por tamaño, mismo orden que d_p (opcional)


ESTADOS = ("ok", "pre-inyec", "> L*", "M<Mmin", "pe/pa<min")


# ----------------------------------------------------------------------------
# NÚCLEO
# ----------------------------------------------------------------------------
def evaluar_salidas(c, c_largo, base_largo, xi):
    """Estado de salida y métricas en cada x_salida para una inyección en xi."""
    g, Rs = c.gamma, c.R_esp
    xs_list = np.array(sorted(c.x_salida))
    n, nd = len(xs_list), len(c.d_p)
    r = analizar_caso(c_largo, xi, base_largo)
    nan = lambda *s: np.full(s, np.nan)
    out = dict(xi=xi, x=xs_list, bloqueada=r["bloqueada"], estado=np.array(["--"] * n, dtype=object),
               ok=np.zeros(n, bool), M=nan(n), pe_pa=nan(n), Vg=nan(n), Tg=nan(n),
               Vp=nan(n, nd), Tp=nan(n, nd), St=nan(n, nd), Kn=nan(n, nd),
               Bi=nan(n, nd), t=nan(n, nd))
    if r["bloqueada"]:
        out["estado"][:] = "bloqueada"
        return out
    post, T0m = r["post"], r["mix"]["T0m"]
    x_end, tol = post["x"][-1], 1e-9
    L_st = c.frac_choque * c.standoff
    perf = {d: perfil_adimensional(c_largo, r, d) for d in c.d_p}
    for k, xs in enumerate(xs_list):
        if xs <= xi + tol:
            out["estado"][k] = "pre-inyec"
            continue
        if xs > x_end + tol:
            out["estado"][k] = "> L*"
            continue
        M, p, T, V = (np.interp(xs, post["x"], post[q]) for q in ("M", "p", "T", "V"))
        out["M"][k], out["pe_pa"][k], out["Vg"][k], out["Tg"][k] = M, p / c.p_atm, V, T
        if M < c.M_min:
            out["estado"][k] = "M<Mmin"
        elif p / c.p_atm < c.pe_pa_min:
            out["estado"][k] = "pe/pa<min"
        else:
            out["estado"][k], out["ok"][k] = "ok", True
        mu = mu_sutherland(T, c)
        p02, T02 = estancamiento_tras_choque(M, p, T0m, g)
        lam = camino_libre(mu_sutherland(T02, c), p02, T02, Rs)
        for j, d in enumerate(c.d_p):
            pt = r["particulas"][d]
            if xs > pt["x"][-1] + tol:
                continue
            out["Vp"][k, j] = np.interp(xs, pt["x"], pt["Vp"])
            out["Tp"][k, j] = np.interp(xs, pt["x"], pt["Tp"])
            out["t"][k, j] = np.interp(xs, pt["x"], pt["t"])
            out["St"][k, j] = c.rho_p * d**2 * V / (18.0 * mu * L_st)
            out["Kn"][k, j] = lam / d
            msk = perf[d]["x"] <= xs
            out["Bi"][k, j] = perf[d]["Bi"][msk].max() if msk.any() else np.nan
    return out


def barrido_longitud(c):
    """Corre el barrido sobre x_inj_lista. Devuelve dict {xi: resultados}."""
    L_max = max(c.x_salida) - c.L_div
    c_largo = replace(c, L_barril=max(L_max, 0.0))
    base_largo = resolver(c_largo)
    res = {}
    for xi in c.x_inj_lista:
        try:
            res[xi] = evaluar_salidas(c, c_largo, base_largo, xi)
        except ValueError as e:
            print(f"  (inyección en {xi*1e3:.1f} mm omitida: {e})")
    return res


def optimos(c, r):
    """Óptimos por tamaño y conjunto para un resultado de evaluar_salidas."""
    ok, x, Vp = r["ok"], r["x"], r["Vp"]
    valido = ok[:, None] & np.isfinite(Vp)
    por_d = {}
    for j, d in enumerate(c.d_p):
        v = np.where(valido[:, j], Vp[:, j], -np.inf)
        if not np.isfinite(v).any():
            por_d[d] = None
            continue
        i_max = int(np.argmax(v))
        cand = np.where(v >= (1 - c.tol_opt) * v[i_max])[0]
        por_d[d] = dict(x_max=x[i_max], Vp_max=v[i_max], x_corto=x[cand[0]], Vp_corto=v[cand[0]])
    score = Vp / np.array(c.v_cr) if c.v_cr is not None else Vp
    s = np.where(valido.all(axis=1), np.nanmin(np.where(np.isfinite(score), score, np.inf), axis=1), -np.inf)
    conj = None
    if np.isfinite(s).any():
        i = int(np.argmax(s))
        conj = dict(x=x[i], score=s[i], Vp=Vp[i])
    return por_d, conj


# ----------------------------------------------------------------------------
# SALIDAS
# ----------------------------------------------------------------------------
def resumen_optimo(c, res):
    print("=" * 100)
    print("LONGITUD ÓPTIMA DE TOBERA (x_salida medido desde la garganta)")
    print(f"Validez: M_e >= {c.M_min:g}, p_e/p_a >= {c.pe_pa_min:g}, x_salida <= L* de la mezcla | "
          f"St con L = {c.frac_choque*c.standoff*1e3:.1f} mm")
    nd = len(c.d_p)
    for xi, r in res.items():
        print("-" * 100)
        print(f"Inyección en x = {xi*1e3:.1f} mm ({'divergente' if xi < c.L_div else 'barril'})"
              + ("  ! MEZCLA BLOQUEADA" if r["bloqueada"] else ""))
        if r["bloqueada"]:
            continue
        cab = f"{'x_sal':>6} {'estado':>10} {'M_e':>6} {'pe/pa':>6} {'V_g':>6} | " \
              + " ".join(f"{'Vp '+format(d*1e6,'.0f'):>7}" for d in c.d_p) + " | " \
              + " ".join(f"{'St '+format(d*1e6,'.0f'):>8}" for d in c.d_p) + " | " \
              + " ".join(f"{'Kn '+format(d*1e6,'.0f'):>8}" for d in c.d_p)
        print(cab)
        for k, x in enumerate(r["x"]):
            f = lambda v, fm: f"{v:{fm}}".replace("nan", "--")
            fila = f"{x*1e3:6.0f} {r['estado'][k]:>10} {f(r['M'][k], '6.2f')} {f(r['pe_pa'][k], '6.2f')} " \
                   f"{f(r['Vg'][k], '6.0f')} | " \
                   + " ".join(f"{f(r['Vp'][k, j], '7.0f')}" for j in range(nd)) + " | " \
                   + " ".join(f"{f(r['St'][k, j], '8.0f')}" for j in range(nd)) + " | " \
                   + " ".join(f"{f(r['Kn'][k, j], '8.1e')}" for j in range(nd))
            print(fila)
        por_d, conj = optimos(c, r)
        for d, o in por_d.items():
            if o is None:
                print(f"  d_p = {d*1e6:.1f} µm: ninguna longitud válida")
            else:
                print(f"  d_p = {d*1e6:.1f} µm: V_p máx = {o['Vp_max']:.0f} m/s en {o['x_max']*1e3:.0f} mm | "
                      f"más corto con >= {100*(1-c.tol_opt):.0f} % del máx: {o['x_corto']*1e3:.0f} mm "
                      f"({o['Vp_corto']:.0f} m/s)")
        if any(o and np.isclose(o["x_max"], r["x"].max()) for o in por_d.values()):
            print("  ! V_p máx en el borde del rango: el óptimo real puede estar más allá; "
                  "extiende x_salida (y revisa los límites de validez)")
        if conj:
            crit = "min(V_p/v_cr)" if c.v_cr is not None else "min(V_p)"
            print(f"  Óptimo conjunto ({crit}): {conj['x']*1e3:.0f} mm "
                  f"(V_p = {', '.join(f'{v:.0f}' for v in conj['Vp'])} m/s)")
    print("=" * 100)
    print("Mejor inyección (por V_p del tamaño más grande en su longitud óptima conjunta):")
    mejor = None
    for xi, r in res.items():
        if r["bloqueada"]:
            continue
        _, conj = optimos(c, r)
        if conj and (mejor is None or conj["score"] > mejor[1]["score"]):
            mejor = (xi, conj)
    if mejor:
        print(f"  x_inj = {mejor[0]*1e3:.1f} mm, x_salida = {mejor[1]['x']*1e3:.0f} mm")
    else:
        print("  ninguna combinación válida")


def exportar_csv(c, res, archivo="optimizacion_longitud.csv"):
    head = "x_inj_mm,x_salida_mm,estado,M_e,pe_pa,Vg_m_s,Tg_C"
    for d in c.d_p:
        u = f"{d*1e6:.1f}um"
        head += f",Vp_{u},Tp_{u}_C,St_{u},Kn_choque_{u},Bi_max_{u},t_res_{u}_us"
    filas = [head]
    for xi, r in res.items():
        for k, x in enumerate(r["x"]):
            f = [f"{xi*1e3:.1f}", f"{x*1e3:.1f}", r["estado"][k], f"{r['M'][k]:.4g}",
                 f"{r['pe_pa'][k]:.4g}", f"{r['Vg'][k]:.4g}", f"{r['Tg'][k]-273.15:.4g}"]
            for j in range(len(c.d_p)):
                f += [f"{r['Vp'][k, j]:.4g}", f"{r['Tp'][k, j]-273.15:.4g}", f"{r['St'][k, j]:.4g}",
                      f"{r['Kn'][k, j]:.4g}", f"{r['Bi'][k, j]:.4g}", f"{r['t'][k, j]*1e6:.4g}"]
            filas.append(",".join(f))
    with open(archivo, "w") as fh:
        fh.write("\n".join(filas).replace("nan", "") + "\n")


def graficar(c, res, archivo="optimizacion_longitud.pdf"):
    validos = {xi: r for xi, r in res.items() if not r["bloqueada"]}
    if not validos:
        return
    xi_ref = c.x_inj if c.x_inj in validos else next(iter(validos))
    r = validos[xi_ref]
    x = r["x"] * 1e3
    por_d, conj = optimos(c, r)
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))

    ax = axs[0, 0]
    for j, d in enumerate(c.d_p):
        l, = ax.plot(x, r["Vp"][:, j], "o-", ms=4, label=f"{d*1e6:.1f} µm")
        mal = ~r["ok"] & np.isfinite(r["Vp"][:, j])
        ax.plot(x[mal], r["Vp"][mal, j], "x", color=l.get_color(), ms=9, mew=2)
        if por_d[d]:
            ax.plot(por_d[d]["x_corto"] * 1e3, por_d[d]["Vp_corto"], "*", color=l.get_color(), ms=15)
        if c.v_cr is not None:
            ax.axhline(c.v_cr[j], color=l.get_color(), ls=":", lw=1)
    ax.plot(x, r["Vg"], "k--", label="gas")
    ax.set_title(f"Velocidad en la salida (inyección en {xi_ref*1e3:.0f} mm)\n"
                 "x = longitud no válida, ★ = más corto con ≥ "
                 f"{100*(1-c.tol_opt):.0f} % del máximo", fontsize=10)
    ax.set_ylabel("[m/s]")

    ax = axs[0, 1]
    for j, d in enumerate(c.d_p):
        ax.semilogy(x, r["St"][:, j], "o-", ms=4, label=f"{d*1e6:.1f} µm")
    ax.axhline(1, color="gray", ls="--", lw=1, label="St = 1")
    ax.set_title("Stokes con U = V_g de salida", fontsize=10)

    ax = axs[1, 0]
    jm = len(c.d_p) // 2
    for xi, rr in validos.items():
        ax.plot(rr["x"] * 1e3, rr["Vp"][:, jm], "o-", ms=4, label=f"x_inj = {xi*1e3:.0f} mm")
    ax.set_title(f"V_p de salida ({c.d_p[jm]*1e6:.1f} µm) según posición de inyección", fontsize=10)
    ax.set_ylabel("[m/s]")

    ax = axs[1, 1]
    ax.plot(x, r["M"], "o-", ms=4, color="C0", label="M_e")
    ax.axhline(c.M_min, color="C0", ls="--", lw=1)
    ax.set_ylabel("M_e", color="C0")
    ax2 = ax.twinx()
    ax2.plot(x, r["pe_pa"], "s-", ms=4, color="C3", label="p_e/p_a")
    ax2.axhline(c.pe_pa_min, color="C3", ls="--", lw=1)
    ax2.axhline(1.0, color="gray", ls=":", lw=1)
    ax2.set_ylabel("p_e/p_a", color="C3")
    ax.set_title("Criterios de validez (líneas punteadas = límites)", fontsize=10)

    for a in axs.ravel():
        a.set_xlabel("x de salida desde la garganta [mm]")
        a.grid(alpha=0.3)
    for a in (axs[0, 0], axs[0, 1], axs[1, 0]):
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(archivo)
    plt.close(fig)


if __name__ == "__main__":
    cfg = ConfigO()
    resumen(resolver(cfg))
    res = barrido_longitud(cfg)
    resumen_optimo(cfg, res)
    graficar(cfg, res)
    exportar_csv(cfg, res)
    print("\nArchivos: optimizacion_longitud.pdf/.csv")
