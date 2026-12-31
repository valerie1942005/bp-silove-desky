# -*- coding: utf-8 -*-
"""
Hlavní skript – vyhodnocení skoků a stojů ze silových desek
===========================================================
Použití:
    python main.py [<složka_s_daty>] [<výstupní_složka>]
    (výchozí: ./data a ./vysledky vedle tohoto skriptu)

Názvy souborů: P01_skok_snozmo1_..., P01_skok_L2_..., P01_stoj_P3_..., P02_stoj_P1znova_...

Výstupy:
    pokusy.csv     – výsledky každého pokusu
    probandi.csv   – průměry za hráče a asymetrie A1–A3
    grafy/         – kontrolní graf každého pokusu
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

import analyza_desek as ad

# ----------------------------------------------------------------------------
# Odrazová (dominantní) noha každého hráče – ze záznamového archu
# ----------------------------------------------------------------------------
DOMINANCE = {
    "P01": "L",
    "P02": "L",
    "P03": "L",
}

# ----------------------------------------------------------------------------
# Ručně vyřazené pokusy (chyby zjištěné při měření) – do výsledků se nepočítají
# ----------------------------------------------------------------------------
EXCLUDE = {
    "P02_stoj_P1": "chybné vynulování desky 1 (přeměřeno jako P1znova)",
    "P02_stoj_P2": "chybné vynulování desky 1 (přeměřeno jako P2znova)",
    "P02_stoj_P3": "chybné vynulování desky 1 (přeměřeno jako P3znova)",
    "P03_skok_P3": "skok mimo desku (přeměřeno jako P3znova)",
}


def zpracuj_pokus(soubor, info, slozka_grafu):
    """Vyhodnotí jeden soubor (jeden pokus) a vrátí řádek do tabulky."""
    nazev = f"{info['proband']}_{info['test']}_{info['strana']}{info['pokus']}" + \
            ("znova" if info["znova"] else "")
    data = ad.nacti_data(soubor)
    F_prava = data[f"{ad.PRAVA}:Fz"].to_numpy()
    F_leva = data[f"{ad.LEVA}:Fz"].to_numpy()

    radek = {"zaznam": nazev, **info, "varovani": ad.kontrola_zaznamu(data, info["strana"])}
    if nazev in EXCLUDE:
        radek.update(platny=False, poznamka=EXCLUDE[nazev])
        return radek

    if info["test"] == "skok":
        # snožmo = součet obou desek, na jedné noze = jen deska pod danou nohou
        if info["strana"] == "snozmo":
            F = F_prava + F_leva
        elif info["strana"] == "P":
            F = F_prava
        else:
            F = F_leva
        cmj = ad.analyza_cmj(F)
        if isinstance(cmj, str):            # funkce vrátila text chyby
            radek.update(platny=False, poznamka="chyba detekce: " + cmj)
            return radek
        radek.update(platny=True, poznamka="",
                     hmotnost_kg=cmj["hmotnost_kg"],
                     vyska_impulz_cm=cmj["vyska_impulz_cm"],
                     vyska_let_cm=cmj["vyska_let_cm"],
                     klid_pred_s=cmj["klid_pred_s"])
        cesta = os.path.join(slozka_grafu, nazev + ".png")
        if info["strana"] == "snozmo":
            radek.update(ad.ukazatele_nohou(cmj, F_prava, F_leva))
            ad.graf_cmj(F, cmj, nazev, cesta, F_prava, F_leva)
        else:
            ad.graf_cmj(F, cmj, nazev, cesta)

    else:  # stoj
        radek.update(platny=True, poznamka="")
        if info["strana"] == "snozmo":
            radek["vaha_P_%"] = F_prava.mean() / (F_prava.mean() + F_leva.mean()) * 100
        else:
            deska = ad.PRAVA if info["strana"] == "P" else ad.LEVA
            copx = data[f"{deska}:COPx"].to_numpy()
            copy = data[f"{deska}:COPy"].to_numpy()
            radek.update(ad.parametry_cop(copx, copy))
            ad.graf_cop(copx, copy, nazev, os.path.join(slozka_grafu, nazev + ".png"))
    return radek


def shrn_hrace(pokusy):
    """Průměry platných pokusů za každého hráče a indexy asymetrie A1–A3."""
    ok = pokusy[pokusy["platny"]]
    radky = []
    for hrac, p in ok.groupby("proband"):
        dom = DOMINANCE[hrac]
        skok2 = p[(p["test"] == "skok") & (p["strana"] == "snozmo")]
        skokP = p[(p["test"] == "skok") & (p["strana"] == "P")]
        skokL = p[(p["test"] == "skok") & (p["strana"] == "L")]
        stojP = p[(p["test"] == "stoj") & (p["strana"] == "P")]
        stojL = p[(p["test"] == "stoj") & (p["strana"] == "L")]
        stoj2 = p[(p["test"] == "stoj") & (p["strana"] == "snozmo")]

        r = {"proband": hrac, "dominantni": dom,
             "hmotnost_kg": skok2["hmotnost_kg"].mean(),
             "CMJ_snozmo_cm": skok2["vyska_impulz_cm"].mean(),
             "CMJ_P_cm": skokP["vyska_impulz_cm"].mean(),
             "CMJ_L_cm": skokL["vyska_impulz_cm"].mean(),
             "SI_P_mm": stojP["sway_index_mm"].mean(),
             "SI_L_mm": stojL["sway_index_mm"].mean(),
             "vCOP_P_mm_s": stojP["rychlost_mm_s"].mean(),
             "vCOP_L_mm_s": stojL["rychlost_mm_s"].mean(),
             "vaha_P_%": stoj2["vaha_P_%"].mean()}

        # A1 = asymetrie impulzu při skoku snožmo (BAI-1, spočítá se pro každý pokus a zprůměruje)
        r["A1_impulz_%"] = np.mean([ad.asymetrie(P, L, dom, bilateralni=True)
                                    for P, L in zip(skok2["impulz_P"], skok2["impulz_L"])])
        r["A1_max_sila_%"] = np.mean([ad.asymetrie(P, L, dom, bilateralni=True)
                                      for P, L in zip(skok2["max_sila_P"], skok2["max_sila_L"])])
        # A2 = asymetrie výšky skoku na jedné noze, A3 = asymetrie sway indexu
        r["A2_vyska_%"] = ad.asymetrie(r["CMJ_P_cm"], r["CMJ_L_cm"], dom)
        r["A3_sway_%"] = ad.asymetrie(r["SI_P_mm"], r["SI_L_mm"], dom, mensi_je_lepsi=True)
        radky.append(r)
    return pd.DataFrame(radky).set_index("proband")


def main():
    # výchozí složky vedle tohoto skriptu (funguje bez ohledu na to, odkud PyCharm spouští)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(script_dir, "data")
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(script_dir, "vysledky")
    slozka_grafu = os.path.join(out_dir, "grafy")
    os.makedirs(slozka_grafu, exist_ok=True)

    soubory = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    radky = []
    for f in soubory:
        info = ad.rozloz_nazev(f)
        if info is None:                    # soubor neodpovídá konvenci názvů -> přeskočit
            continue
        r = zpracuj_pokus(f, info, slozka_grafu)
        radky.append(r)
        print(f"{r['zaznam']:20s} {'OK' if r['platny'] else 'VYŘAZENO':9s} {r['poznamka']} {r['varovani']}")
    if not radky:
        sys.exit(f"Ve složce {data_dir} nejsou žádné soubory probandů")

    pokusy = pd.DataFrame(radky)
    hraci = shrn_hrace(pokusy)

    pokusy.round(3).to_csv(os.path.join(out_dir, "pokusy.csv"), index=False, encoding="utf-8-sig")
    hraci.round(2).to_csv(os.path.join(out_dir, "probandi.csv"), encoding="utf-8-sig")

    print("\n=== Výsledky hráčů ===")
    print(hraci.round(1).T.to_string())
    print(f"\nVýsledky uloženy do: {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()