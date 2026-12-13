"""
Análisis cuasi-1D del gas (N2) en una tobera de cold spray.

Modelo (T0 constante en toda la tobera):
  1) Garganta: M = 1 (estrangulamiento), flujo másico por la relación de choking.
  2) Divergente cónico: flujo isentrópico, M(x) desde la relación área-Mach
     (raíz supersónica), luego p, T, rho, V y presión dinámica.
  3) Barril (sección constante): flujo de Fanno (Darcy-Weisbach, sin el factor 4),
     con f de Haaland (rugosidad e input). Si L_barril > L*, se trunca en L*.

Supuestos: gas ideal calóricamente perfecto (gamma constante), sin partículas
ni gas portador, sin fricción en el divergente, f constante en el barril
(evaluado a las condiciones de entrada del barril).

Uso:  python analisis_gas_tobera.py
Todas las entradas están en la clase Config (unidades SI).
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import CoolProp.CoolProp as CP   # opcional: Span et al. (2000) para N2
except ImportError:
    CP = None

R_UNIV = 8.314462618  # J/(mol K)


# ----------------------------------------------------------------------------
# ENTRADAS
# ----------------------------------------------------------------------------
@dataclass
class Config:
    # --- Gas propulsor (N2) ---
    
    gamma: float = 1.4
    M_mol: float = 28.0134e-3          # kg/mol
    mu_ref: float = 1.663e-5           # Pa s  (Sutherland, N2)
    T_ref_mu: float = 273.0            # K
    S_mu: float = 107.0                # K
    """
    gamma: float = 1.667
    M_mol: float = 4.0026e-3           # kg/mol
    mu_ref: float = 1.87e-5            # Pa s  (Sutherland, He)
    T_ref_mu: float = 273.0            # K
    S_mu: float = 79.4                 # K
    """
    # --- Condiciones de operación ---
    p0_man: float = 30e5               # Pa, presión de estancamiento MANOMÉTRICA
    T0_C: float = 340.0                # °C, temperatura de estancamiento
    altitud: float = 570.0             # m (Santiago); p_atm por atmósfera estándar
    p_atm_override: float | None = None  # Pa; si se define, reemplaza a la ISA

    # --- Geometría ---
    D_t: float = 1.0e-3                # m, diámetro de garganta
    D_e: float = 3.0e-3                # m, diámetro de salida del divergente (= barril)
    L_div: float = 20e-3               # m, largo del divergente cónico
    L_barril: float = 70e-3            # m, largo del barril (0 = sin barril)
    Cd: float = 1.0                    # coef. de descarga de la garganta (solo afecta al flujo másico)

    # --- Fricción en el barril ---
    rugosidad: float = 3e-6            # m, rugosidad absoluta (EDM ~ 1-5 µm)
    f_override: float | None = None    # factor de Darcy fijo (si se quiere forzar)
    rugosidades_barrido: tuple = (0.0, 1e-6, 3e-6, 10e-6, 30e-6)

    # --- Chequeo de compresibilidad Z (Span et al. 2000, vía CoolProp) ---
    chequear_Z: bool = True
    x_check: float = 70e-3             # m desde la garganta (3er punto de chequeo)

    # --- Discretización ---
    N_div: int = 200
    N_bar: int = 300

    @property
    def T0(self):
        return self.T0_C + 273.15

    @property
    def R_esp(self):
        return R_UNIV / self.M_mol

    @property
    def p_atm(self):
        if self.p_atm_override is not None:
            return self.p_atm_override
        return 101325.0 * (1 - 2.25577e-5 * self.altitud) ** 5.25588

    @property
    def p0(self):
        return self.p0_man + self.p_atm


# ----------------------------------------------------------------------------
# RELACIONES DE GAS
# ----------------------------------------------------------------------------
def area_ratio(M, g):
    """A/A* isentrópica."""
    return (1.0 / M) * ((2.0 / (g + 1)) * (1 + 0.5 * (g - 1) * M**2)) ** ((g + 1) / (2 * (g - 1)))


def mach_supersonico(AR, g):
    """Raíz supersónica de A/A* = AR."""
    if AR <= 1.0 + 1e-12:
        return 1.0
    return brentq(lambda M: area_ratio(M, g) - AR, 1.0 + 1e-12, 60.0, xtol=1e-14)


def fanno_F(M, g):
    """f L*/D (Darcy-Weisbach) para flujo de Fanno."""
    return (1 - M**2) / (g * M**2) + (g + 1) / (2 * g) * np.log(
        (g + 1) * M**2 / (2 + (g - 1) * M**2))


def mach_fanno(F_obj, g, M_ini):
    """Mach supersónico con f L*/D = F_obj (F_obj <= F(M_ini))."""
    if F_obj <= 1e-12:
        return 1.0
    return brentq(lambda M: fanno_F(M, g) - F_obj, 1.0 + 1e-12, M_ini + 1e-9, xtol=1e-14)


def fanno_phi(M, g):
    """Razones respecto al estado sónico de referencia: p/p*, T/T*, rho/rho*."""
    d = 2 + (g - 1) * M**2
    return (1 / M) * np.sqrt((g + 1) / d), (g + 1) / d, (1 / M) * np.sqrt(d / (g + 1))


def mu_sutherland(T, c):
    return c.mu_ref * (T / c.T_ref_mu) ** 1.5 * (c.T_ref_mu + c.S_mu) / (T + c.S_mu)


def f_haaland(Re, eps_D):
    if Re < 2300:
        return 64.0 / Re
    return (-1.8 * np.log10((eps_D / 3.7) ** 1.11 + 6.9 / Re)) ** -2


def flujo_masico(c):
    g = c.gamma
    A_t = np.pi * c.D_t**2 / 4
    return (c.Cd * A_t * c.p0 * np.sqrt(g / (c.R_esp * c.T0))
            * ((g + 1) / 2) ** (-(g + 1) / (2 * (g - 1))))


# ----------------------------------------------------------------------------
# MODELO
# ----------------------------------------------------------------------------
def resolver(c: Config):
    g, Rs, T0, p0 = c.gamma, c.R_esp, c.T0, c.p0
    res = {"cfg": c}

    # Estrangulamiento
    p_crit = (2 / (g + 1)) ** (g / (g - 1))
    res["choked"] = (c.p_atm / p0) < p_crit
    res["m_dot"] = mdot = flujo_masico(c)

    # --- Divergente (isentrópico) ---
    xd = np.linspace(0, c.L_div, c.N_div)
    D = c.D_t + (c.D_e - c.D_t) * xd / c.L_div
    AR = (D / c.D_t) ** 2
    Md = np.array([mach_supersonico(a, g) for a in AR])
    fac = 1 + 0.5 * (g - 1) * Md**2
    pd_ = p0 * fac ** (-g / (g - 1))
    Td = T0 / fac
    Vd = Md * np.sqrt(g * Rs * Td)
    rhod = pd_ / (Rs * Td)
    x, M, p, T, V, rho = xd, Md, pd_, Td, Vd, rhod

    # --- Barril (Fanno) ---
    res["barril"] = None
    if c.L_barril > 0:
        Me, pe, Te = Md[-1], pd_[-1], Td[-1]
        Re = 4 * mdot / (np.pi * c.D_e * mu_sutherland(Te, c))
        f = c.f_override if c.f_override else f_haaland(Re, c.rugosidad / c.D_e)
        F_e = fanno_F(Me, g)
        L_star = F_e * c.D_e / f
        L_b = min(c.L_barril, L_star)
        s = np.linspace(0, L_b, c.N_bar)
        Mb = np.array([mach_fanno(F_e - f * si / c.D_e, g, Me) for si in s])
        Mb[0] = Me
        php, phT, phr = fanno_phi(Mb, g)
        php0, phT0, phr0 = fanno_phi(Me, g)
        pb = pe * php / php0
        Tb = Te * phT / phT0
        rhob = pb / (Rs * Tb)
        Vb = Mb * np.sqrt(g * Rs * Tb)
        x = np.concatenate([xd, c.L_div + s[1:]])
        M = np.concatenate([Md, Mb[1:]])
        p = np.concatenate([pd_, pb[1:]])
        T = np.concatenate([Td, Tb[1:]])
        V = np.concatenate([Vd, Vb[1:]])
        rho = np.concatenate([rhod, rhob[1:]])
        res["barril"] = dict(Re=Re, f=f, L_star=L_star, truncado=c.L_barril > L_star,
                             L_usado=L_b, s=s, M=Mb, V=Vb, p=pb, T=Tb)

    res.update(x=x, M=M, p=p, T=T, V=V, rho=rho, pdin=0.5 * rho * V**2,
               p0_loc=p * (1 + 0.5 * (g - 1) * M**2) ** (g / (g - 1)),
               div_fin=dict(M=Md[-1], p=pd_[-1], T=Td[-1], V=Vd[-1]),
               p_min_div=pd_.min())
    return res


# ----------------------------------------------------------------------------
# SALIDAS
# ----------------------------------------------------------------------------
def resumen(r):
    c = r["cfg"]
    rho_N = 101325 * c.M_mol / (R_UNIV * 273.15)
    d, b = r["div_fin"], r["barril"]
    print("=" * 70)
    print(f"p0 = {c.p0/1e5:.2f} bar abs (man {c.p0_man/1e5:.1f}) | T0 = {c.T0_C:.0f} °C | "
          f"p_atm = {c.p_atm/1e5:.3f} bar")
    print(f"Estrangulado: {'sí' if r['choked'] else 'NO (p_atm/p0 sobre la razón crítica)'}")
    print(f"Flujo másico: {r['m_dot']*1e3:.3f} g/s  "
          f"({r['m_dot']/rho_N*1e3*60:.1f} L/min normales, Cd = {c.Cd})")
    print(f"AR = {(c.D_e/c.D_t)**2:.2f} | Salida divergente: M = {d['M']:.3f}, "
          f"V = {d['V']:.0f} m/s, p = {d['p']/1e5:.3f} bar, T = {d['T']-273.15:.0f} °C")
    pr = d["p"] / c.p_atm
    estado = "sobreexpandido" if pr < 0.98 else ("subexpandido" if pr > 1.02 else "adaptado")
    print(f"p_e(div)/p_a = {pr:.2f} -> {estado}")
    if pr < 0.4:
        print("  ! p/p_a < 0.4 (Summerfield): riesgo de separación en el divergente")
    if b:
        print(f"Barril: Re = {b['Re']:.3g}, f = {b['f']:.4f}, L* = {b['L_star']*1e3:.1f} mm, "
              f"L_barril = {c.L_barril*1e3:.0f} mm")
        if b["truncado"]:
            print(f"  ! L_barril > L*: perfil truncado en L* ({b['L_usado']*1e3:.1f} mm); "
                  "el flujo supersónico no se sostiene (choque interno)")
        print(f"Fin del barril: M = {b['M'][-1]:.3f}, V = {b['V'][-1]:.0f} m/s, "
              f"p = {b['p'][-1]/1e5:.3f} bar (p/p_a = {b['p'][-1]/c.p_atm:.2f}), "
              f"T = {b['T'][-1]-273.15:.0f} °C")
    print("=" * 70)


def chequeo_Z(r):
    """Factor de compresibilidad real del N2 (Span et al. 2000) en garganta,
    fin del divergente y x = x_check, usando p (estática, absoluta) y T
    (estática) del modelo en cada punto:  Z = p / (rho_SW R T).
    Compara además rho de gas ideal (el del modelo) contra rho de Span-Wagner."""
    c = r["cfg"]
    if CP is None:
        print("Chequeo de Z omitido: CoolProp no instalado (pip install CoolProp).")
        return
    x_max = r["x"][-1]
    puntos = [("Garganta", 0.0), ("Fin divergente", c.L_div),
              (f"x = {c.x_check*1e3:.0f} mm", c.x_check)]
    print("Chequeo de compresibilidad (Span-Wagner, N2; p estática absoluta):")
    print(f"{'Punto':<16}{'x [mm]':>8}{'M':>7}{'p [bar]':>9}{'T [°C]':>9}"
          f"{'rho_id':>9}{'rho_SW':>9}{'Z':>8}{'err rho_id':>12}")
    for nombre, xp in puntos:
        aviso = ""
        if xp > x_max:
            aviso = f"  ! x pedido ({xp*1e3:.0f} mm) > perfil ({x_max*1e3:.1f} mm): se usa el final"
            xp = x_max
        p = float(np.interp(xp, r["x"], r["p"]))
        T = float(np.interp(xp, r["x"], r["T"]))
        M = float(np.interp(xp, r["x"], r["M"]))
        rho_id = p / (c.R_esp * T)
        try:
            rho_sw = CP.PropsSI("D", "T", T, "P", p, "Nitrogen")
        except Exception as e:
            print(f"{nombre:<16}{xp*1e3:8.1f}  CoolProp falló: {e}")
            continue
        Z = p / (rho_sw * c.R_esp * T)
        print(f"{nombre:<16}{xp*1e3:8.1f}{M:7.2f}{p/1e5:9.3f}{T-273.15:9.1f}"
              f"{rho_id:9.3f}{rho_sw:9.3f}{Z:8.4f}{(rho_id/rho_sw-1)*100:11.2f}%{aviso}")
    print("  (Z = 1 en el modelo ideal; err rho_id = rho_ideal/rho_SW - 1)")


def graficar(r, archivo="perfiles_gas.pdf"):
    c = r["cfg"]
    x = r["x"] * 1e3
    paneles = [
        ("Presión estática [bar abs]", r["p"] / 1e5),
        ("Temperatura [°C]", r["T"] - 273.15),
        ("Velocidad del gas [m/s]", r["V"]),
        ("Presión dinámica [bar]", r["pdin"] / 1e5),
        ("Densidad [kg/m³]", r["rho"]),
        ("Número de Mach", r["M"]),
    ]

    # Disposición 3 filas x 2 columnas
    fig, axs = plt.subplots(3, 2, figsize=(10, 12), sharex=True)
    for ax, (tit, y) in zip(axs.ravel(), paneles):
        ax.plot(x, y, lw=2)
        ax.axvline(0, color="gray", ls=":", lw=1)
        ax.axvline(c.L_div * 1e3, color="gray", ls="--", lw=1)
        if r["barril"]:
            ax.axvline((c.L_div + r["barril"]["L_usado"]) * 1e3, color="gray", ls=":", lw=1)
        ax.set_title(tit, fontsize=10)
        ax.grid(alpha=0.3)

    axs[0, 0].axhline(c.p_atm / 1e5, color="r", ls="--", lw=1, label="$p_a$")
    axs[0, 0].legend()

    # Etiqueta x solo en la última fila
    for ax in axs[2]:
        ax.set_xlabel("x desde la garganta [mm]")

    fig.suptitle(f"N2, $p_0$={c.p0/1e5:.1f} bar abs, $T_0$={c.T0_C:.0f} °C\n"
                 f"$D_t$={c.D_t*1e3:.1f} mm, $D_e$={c.D_e*1e3:.1f} mm, "
                 f"$L_{{div}}$={c.L_div*1e3:.0f} mm, $L_b$={c.L_barril*1e3:.0f} mm "
                 "(línea punteada: salida del divergente)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(archivo)
    plt.close(fig)


def exportar_csv(r, archivo="perfiles_gas.csv"):
    datos = np.column_stack([r["x"] * 1e3, r["M"], r["p"] / 1e5, r["T"] - 273.15,
                             r["V"], r["pdin"] / 1e5, r["rho"], r["p0_loc"] / 1e5])
    np.savetxt(archivo, datos, delimiter=",", comments="",
               header="x_mm,Mach,p_bar_abs,T_C,V_m_s,p_dinamica_bar,rho_kg_m3,p0_local_bar")


def barrido_rugosidad(c: Config, archivo="barrido_rugosidad.pdf"):
    if c.L_barril <= 0:
        return
    print(f"{'eps [µm]':>9} {'f':>8} {'L* [mm]':>9} {'M_fin':>7} {'V_fin [m/s]':>12} {'p_fin [bar]':>12}")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for eps in c.rugosidades_barrido:
        r = resolver(replace(c, rugosidad=eps))
        b = r["barril"]
        print(f"{eps*1e6:9.1f} {b['f']:8.4f} {b['L_star']*1e3:9.1f} {b['M'][-1]:7.3f} "
              f"{b['V'][-1]:12.0f} {b['p'][-1]/1e5:12.3f}")
        axs[0].plot(b["s"] * 1e3, b["M"], label=f"ε = {eps*1e6:.0f} µm")
        axs[1].plot(b["s"] * 1e3, b["V"], label=f"ε = {eps*1e6:.0f} µm")
    axs[0].set_ylabel("Mach"); axs[1].set_ylabel("Velocidad del gas [m/s]")
    for ax in axs:
        ax.set_xlabel("x desde la entrada del barril [mm]"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(archivo)
    plt.close(fig)


if __name__ == "__main__":
    cfg = Config()
    r = resolver(cfg)
    resumen(r)
    if cfg.chequear_Z:
        chequeo_Z(r)
    graficar(r)
    exportar_csv(r)
    print("\nSensibilidad a la rugosidad (barril):")
    barrido_rugosidad(cfg)
    print("\nArchivos: perfiles_gas.pdf, perfiles_gas.csv, barrido_rugosidad.pdf")