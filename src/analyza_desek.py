# -*- coding: utf-8 -*-
"""
Funkce pro analýzu dat ze silových desek Bertec
===============================================
- načtení CSV z Bertec Digital Acquire
- detekce fází skoku s protipohybem (CMJ) a výpočet výšky skoku
- parametry posturální stability z COP (sway index)
- index stranové asymetrie

Desky: pravá noha = deska 1, levá noha = deska 3, vzorkování 1000 Hz.
"""

import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

FS = 1000          # vzorkovací frekvence [Hz]
G = 9.81           # tíhové zrychlení [m/s^2]
PRAVA = 1          # číslo desky pod pravou nohou
LEVA = 3           # číslo desky pod levou nohou


# ----------------------------------------------------------------------------
# Načtení dat
# ----------------------------------------------------------------------------
def rozloz_nazev(soubor):
    """Z názvu souboru (např. P01_skok_snozmo1_0010_....csv) zjistí proband, test, stranu a pokus."""
    m = re.search(r"(P\d+)_(skok|stoj)_(snozmo|L|P)(\d*)(znova)?_", os.path.basename(soubor))
    if m is None:
        return None
    return {
        "proband": m.group(1),
        "test": m.group(2),
        "strana": m.group(3),
        "pokus": int(m.group(4)) if m.group(4) else 1,
        "znova": m.group(5) is not None,
    }


def nacti_data(soubor):
    """Načte CSV. Sloupce jsou ve tvaru '1:Fz', '3:COPx' atd. (číslo desky : veličina)."""
    return pd.read_csv(soubor)


def kontrola_zaznamu(data, strana):
    """Vrátí text s varováními (prázdný = záznam je v pořádku)."""
    varovani = []
    # při zapnuté synchronizaci EventCounter roste o 1 v každém vzorku
    if not np.all(np.diff(data["1:EventCounter"]) == 1):
        varovani.append("vypnutá synchronizace")
    # deska, na které nikdo nestojí, musí ukazovat ~0 N (jinak byla špatně vynulovaná)
    if strana == "L" and abs(data["1:Fz"].median()) > 20:
        varovani.append(f"deska 1 není vynulovaná ({data['1:Fz'].median():.0f} N)")
    if strana == "P" and abs(data["3:Fz"].median()) > 20:
        varovani.append(f"deska 3 není vynulovaná ({data['3:Fz'].median():.0f} N)")
    return "; ".join(varovani)


# ----------------------------------------------------------------------------
# Skok s protipohybem (CMJ)
# ----------------------------------------------------------------------------
def najdi_let(F, prah=20):
    """Najde první fázi letu: síla pod prahem [N] alespoň 100 ms. Vrátí (odraz, dopad) jako indexy."""
    pod_prahem = F < prah
    i = 0
    while i < len(F):
        if pod_prahem[i]:
            j = i
            while j + 1 < len(F) and pod_prahem[j + 1]:
                j += 1
            if j - i >= 0.1 * FS:           # let musí trvat aspoň 100 ms
                return i, j + 1
            i = j + 1
        else:
            i += 1
    return None, None


def najdi_klid(F, konec):
    """Najde nejklidnější 1s úsek před indexem `konec` (nejmenší SD).
    Vrátí (začátek úseku, průměrná síla = tělesná hmotnost v N, SD)."""
    nejlepsi_sd = None
    for s in range(0, konec - FS, 50):      # posun okna po 50 ms
        okno = F[s:s + FS]
        if okno.mean() < 200:               # na desce nikdo nestojí
            continue
        if nejlepsi_sd is None or okno.std() < nejlepsi_sd:
            nejlepsi_sd = okno.std()
            zacatek = s
            hmotnost = okno.mean()
    if nejlepsi_sd is None:
        return None, None, None
    return zacatek, hmotnost, nejlepsi_sd


def analyza_cmj(F):
    """Detekce fází CMJ a výpočet výšky skoku (McMahon et al. 2018, Owen et al. 2014).

    F = vertikální síla [N] (u skoku snožmo součet obou desek).
    Vrátí slovník s výsledky a indexy fází, nebo text chyby, pokud skok nejde vyhodnotit.
    """
    # 1) odraz a dopad = začátek a konec letu
    odraz, dopad = najdi_let(F)
    if odraz is None:
        return "ve záznamu není let"

    # 2) vážení = nejklidnější 1 s před skokem -> tělesná hmotnost BW
    klid, BW, sd = najdi_klid(F, odraz)
    if klid is None:
        return "chybí 1 s klidného stoje"
    if sd / BW * 100 > 2:                   # kolísání > 2 % hmotnosti -> hráč nestál klidně
        return f"hráč nestál klidně (kolísání {sd / BW * 100:.1f} % hmotnosti)"
    sd = max(sd, 1)
    m = BW / G                              # hmotnost v kg

    # 3) začátek pohybu: síla klesne pod BW - 5*SD
    #    hledáme zpětně od dna odlehčení (= minimum síly před vrcholem síly),
    #    aby malé zakymácení během stoje nebylo bráno jako začátek skoku
    od = max(odraz - int(1.5 * FS), klid + FS)
    vrchol = od + np.argmax(F[od:odraz])
    dno = od + np.argmin(F[od:vrchol])
    prah = BW - 5 * sd
    if F[dno] >= prah:
        return "nenalezen začátek protipohybu"
    zacatek = dno
    while zacatek > klid + FS and F[zacatek - 1] < prah:
        zacatek -= 1
    start = max(zacatek - 30, klid)         # integrace začíná 30 ms před začátkem pohybu

    # 4) rychlost těžiště: zrychlení a = (F - BW) / m, rychlost = integrál zrychlení
    a = (F[start:odraz + 1] - BW) / m
    v = np.concatenate([[0], np.cumsum((a[1:] + a[:-1]) / 2) / FS])   # lichoběžníková metoda

    # 5) fáze podle rychlosti: odlehčení -> (min. rychlost) -> brzdění -> (v = 0) -> odraz
    min_v = start + np.argmin(v)
    po_minimu = np.where(v[min_v - start:] >= 0)[0]
    if len(po_minimu) == 0:
        return "rychlost nedosáhla nuly"
    nula_v = min_v + po_minimu[0]

    # 6) výška skoku
    v_odraz = v[-1]
    vyska_impulz = v_odraz ** 2 / (2 * G) * 100            # z rychlosti při odrazu [cm]
    doba_letu = (dopad - odraz) / FS
    vyska_let = G * doba_letu ** 2 / 8 * 100               # z doby letu [cm]

    return {
        "BW": BW, "hmotnost_kg": m,
        "klid": klid, "zacatek": zacatek, "min_v": min_v, "nula_v": nula_v,
        "odraz": odraz, "dopad": dopad,
        "vyska_impulz_cm": vyska_impulz, "vyska_let_cm": vyska_let,
        "doba_letu_s": doba_letu,
        "klid_pred_s": (zacatek - klid) / FS,
    }


def ukazatele_nohou(cmj, F_prava, F_leva):
    """Pro skok snožmo: impulz a max. síla každé nohy v odrazové fázi."""
    a, b = cmj["nula_v"], cmj["odraz"]
    return {
        "impulz_P": np.trapezoid(F_prava[a:b], dx=1 / FS),   # [N.s]
        "impulz_L": np.trapezoid(F_leva[a:b], dx=1 / FS),
        "max_sila_P": F_prava[a:b].max(),                    # [N]
        "max_sila_L": F_leva[a:b].max(),
    }


# ----------------------------------------------------------------------------
# Posturální stabilita
# ----------------------------------------------------------------------------
def filtr(signal, mezni=10):
    """Butterworth dolní propust 4. řádu, filtfilt = bez časového posunu."""
    b, a = butter(4, mezni / (FS / 2))
    return filtfilt(b, a, signal)


def parametry_cop(copx, copy):
    """Parametry stability z COP (Prieto et al. 1996). Vstup v metrech, výstup v mm."""
    x = filtr(copx) * 1000
    y = filtr(copy) * 1000
    x = x - x.mean()                        # vycentrování kolem průměrné polohy
    y = y - y.mean()
    vzdalenost = np.sqrt(x ** 2 + y ** 2)
    draha = np.sum(np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2))
    return {
        "sway_index_mm": np.sqrt(np.mean(vzdalenost ** 2)),  # RMS vzdálenost od středu
        "rychlost_mm_s": draha / (len(x) / FS),
    }


# ----------------------------------------------------------------------------
# Asymetrie
# ----------------------------------------------------------------------------
def asymetrie(prava, leva, dominantni, mensi_je_lepsi=False, bilateralni=False):
    """Index asymetrie podle Bishop et al. (2018, SCJ) [%].
    Unilaterální test (skok / stoj na jedné noze): (D - ND) / max(D, ND) * 100
    Bilaterální test (skok snožmo na dvou deskách, BAI-1): (D - ND) / (D + ND) * 100
    Kladná hodnota = lepší je dominantní noha. U sway indexu je menší lepší -> otočí se znaménko."""
    D, ND = (leva, prava) if dominantni == "L" else (prava, leva)
    if bilateralni:
        a = (D - ND) / (D + ND) * 100
    else:
        a = (D - ND) / max(D, ND) * 100
    return -a if mensi_je_lepsi else a


# ----------------------------------------------------------------------------
# Grafy
# ----------------------------------------------------------------------------
def graf_cmj(F, cmj, nazev, cesta, F_prava=None, F_leva=None):
    """Silová křivka CMJ s barevně vyznačenými fázemi."""
    t = np.arange(len(F)) / FS
    fig, ax = plt.subplots(figsize=(9, 4.2))
    faze = [("vážení", cmj["klid"], cmj["klid"] + FS, "0.85"),
            ("odlehčení", cmj["zacatek"], cmj["min_v"], "#fde0a6"),
            ("brzdění", cmj["min_v"], cmj["nula_v"], "#f4a582"),
            ("odraz", cmj["nula_v"], cmj["odraz"], "#92c5de"),
            ("let", cmj["odraz"], cmj["dopad"], "#e6e6fa")]
    for jmeno, a, b, barva in faze:
        ax.axvspan(a / FS, b / FS, color=barva, label=jmeno)
    if F_prava is not None:
        ax.plot(t, F_prava, color="tab:blue", lw=0.8, label="pravá (deska 1)")
        ax.plot(t, F_leva, color="tab:red", lw=0.8, label="levá (deska 3)")
    ax.plot(t, F, color="k", lw=1.1, label="Fz celkem")
    ax.axhline(cmj["BW"], color="gray", ls="--", lw=0.7)
    ax.set_xlim(max(cmj["klid"] / FS - 0.3, 0), min(cmj["dopad"] / FS + 1, t[-1]))
    ax.set_xlabel("čas [s]"); ax.set_ylabel("vertikální síla Fz [N]")
    ax.set_title(f"{nazev} – výška {cmj['vyska_impulz_cm']:.1f} cm (impulz), "
                 f"{cmj['vyska_let_cm']:.1f} cm (let)")
    ax.legend(fontsize=7, ncol=4, loc="upper left"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(cesta, dpi=150); plt.close(fig)


def graf_cop(copx, copy, nazev, cesta):
    """Trajektorie COP ve stoji (vycentrovaná, v mm)."""
    x = (copx - copx.mean()) * 1000
    y = (copy - copy.mean()) * 1000
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot(x, y, lw=0.4, color="tab:blue")
    ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_xlabel("COP x [mm]"); ax.set_ylabel("COP y [mm]"); ax.set_title(nazev)
    fig.tight_layout(); fig.savefig(cesta, dpi=150); plt.close(fig)