# -*- coding: utf-8 -*-
"""
=============================================================================
 PERANCANGAN PROGRAM PENENTU UKURAN NOMINAL MAKSIMUM AGREGAT KASAR
 PADA BALOK BETON BERTULANG
-----------------------------------------------------------------------------
 Mata Kuliah : Algoritma Pemrograman
 Program Studi Teknik Sipil, Fakultas Teknik, Universitas Brawijaya

 Penyusun    : Marchelino Ebenhaezer Halawa (255060101111022)
               Ricardo Julian Sibuea        (255060100111012)

 Acuan       : SNI 2847:2019 Pasal 26.4.2.1 dan Pasal 25.2.1
               SNI 8321:2016 (ukuran ayakan agregat kasar)
               Persamaan Fuller (gradasi kepadatan maksimum)

 Cara menjalankan:
     pip install streamlit matplotlib pandas numpy
     streamlit run app.py

 Susunan file:
     BAGIAN 1  Konstanta dan fungsi bantu
     BAGIAN 2  Logika perhitungan (mengikuti langkah 1-41 pada Bab V)
     BAGIAN 3  Grafik (matplotlib)
     BAGIAN 4  Tampilan Streamlit
=============================================================================
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Polygon, Rectangle


# =============================================================================
# BAGIAN 1 - KONSTANTA DAN FUNGSI BANTU
# =============================================================================

# Langkah 12: ukuran nominal maksimum agregat kasar (SNI 8321:2016), besar -> kecil
UKURAN_AGREGAT = [37.5, 25.0, 19.0, 12.5, 9.5]
PADANAN_IMPERIAL = {37.5: "1½ in", 25.0: "1 in", 19.0: "¾ in", 12.5: "½ in", 9.5: "⅜ in"}

# Langkah 24: deretan saringan untuk gradasi Fuller, besar -> kecil
SARINGAN_GRADASI = [37.5, 25.0, 19.0, 12.5, 9.5, 4.75, 2.36, 1.18, 0.6, 0.3, 0.15]

EKSPONEN_FULLER = 0.45      # n pada persamaan Fuller (Bab 2.6)
SMIN_ABSOLUT = 25.0         # SNI 2847:2019 Pasal 25.2.1 butir (a): 25 mm
TOL = 1e-9                  # toleransi pembulatan bilangan desimal komputer

# Data studi kasus Bab IV (dipakai sebagai nilai awal masukan)
CONTOH = {"b": 250.0, "t": 120.0, "c": 40.0, "ds": 10.0, "db": 16.0, "n": 4}

# Palet gambar: abu beton, biru cetak-biru, karat tulangan, oranye agregat
C_BETON = "#d9d7d2"
C_SENGKANG = "#1d4e89"
C_TULANGAN = "#8a3b24"
C_AGREGAT = "#f0a030"
C_AGREGAT_TEPI = "#7a4a00"
C_GARIS = "#2b2b2b"
C_OK = "#2e7d32"
C_GAGAL = "#c62828"
C_PUDAR = "#b9c7d6"


def fmt(x: float, nd: int = 2) -> str:
    """Format angka gaya Indonesia (koma desimal): 28,67"""
    return f"{x:.{nd}f}".replace(".", ",")


def fmt_g(x: float) -> str:
    """Format ringkas tanpa nol berlebih: 19 ; 12,5 ; 4,75"""
    return f"{x:g}".replace(".", ",")


def tex(x: float, nd: int = 2) -> str:
    """Angka untuk LaTeX dengan koma desimal: 28{,}67"""
    return fmt(x, nd).replace(",", "{,}")


def tex_g(x: float) -> str:
    return fmt_g(x).replace(",", "{,}")


# =============================================================================
# BAGIAN 2 - LOGIKA PERHITUNGAN (Bab V: Algoritma)
# =============================================================================
@dataclass
class Hasil:
    """Menampung seluruh keluaran satu kali analisis."""
    # masukan
    b: float
    t: float
    c: float
    ds: float
    db: float
    n: float
    n_fuller: float = EKSPONEN_FULLER
    # status: OK | INPUT_TIDAK_SAH | TULANGAN_TERLALU_RAPAT |
    #         AGREGAT_TERLALU_KECIL | S_TIDAK_MEMENUHI
    status: str = "BELUM_DIHITUNG"
    pesan: str = ""
    detail: str = ""
    # langkah 6
    s: Optional[float] = None
    # langkah 10-11
    D1: Optional[float] = None
    D2: Optional[float] = None
    D3: Optional[float] = None
    d_hitung: Optional[float] = None
    penentu: Optional[str] = None
    # langkah 12-19
    d_agg: Optional[float] = None
    # langkah 20-23
    smin_a: float = SMIN_ABSOLUT
    smin_b: Optional[float] = None
    smin_c: Optional[float] = None
    smin: Optional[float] = None
    memenuhi: Optional[bool] = None
    # langkah 24-39
    d_aktif: List[float] = field(default_factory=list)
    P: List[float] = field(default_factory=list)
    T: List[float] = field(default_factory=list)
    T_pan: Optional[float] = None
    T_total: Optional[float] = None


def validasi_input(b, c, t, ds, db, n) -> Tuple[bool, str]:
    """Langkah 3-5: b, c, t, ds, db, n > 0 dan n >= 2 (bilangan bulat)."""
    wajib_positif = [
        ("b (lebar balok)", b),
        ("t (tebal pelat)", t),
        ("c (selimut beton)", c),
        ("ds (diameter sengkang)", ds),
        ("db (diameter tulangan utama)", db),
    ]
    for nama, nilai in wajib_positif:
        if not (isinstance(nilai, (int, float)) and math.isfinite(nilai) and nilai > 0):
            return False, f"{nama} harus berupa bilangan positif (> 0)."
    if not (isinstance(n, (int, float)) and math.isfinite(n) and n == int(n) and n >= 2):
        return False, "n (jumlah tulangan utama per lapis) harus bilangan bulat dan ≥ 2."
    return True, ""


def hitung_jarak_bersih(b, c, ds, db, n) -> float:
    """Langkah 6: s = (b - 2c - 2ds - n*db) / (n - 1)."""
    return (b - 2 * c - 2 * ds - n * db) / (n - 1)


def hitung_batas_agregat(b, s, t):
    """Langkah 10-11: tiga batas SNI 2847:2019 Pasal 26.4.2.1.

    D1 = b/5 (butir i), D2 = 3/4 s (butir iii), D3 = t/3 (butir ii).
    """
    D1 = 0.2 * b
    D2 = 0.75 * s
    D3 = t / 3
    d_hitung = min(D1, D2, D3)
    penentu = ["D1", "D2", "D3"][[D1, D2, D3].index(d_hitung)]
    return D1, D2, D3, d_hitung, penentu


def pilih_ayakan(d_hitung: float) -> Optional[float]:
    """Langkah 12-19: pembulatan KE BAWAH ke ukuran ayakan standar.

    Menelusuri S = [37,5; 25; 19; 12,5; 9,5] dari yang terbesar dan berhenti
    pada ukuran pertama yang tidak melampaui d_hitung. Mengembalikan None bila
    d_hitung < 9,5 mm (langkah 17).
    """
    i = 0
    while i < len(UKURAN_AGREGAT):              # langkah 16: i <= 5
        if UKURAN_AGREGAT[i] <= d_hitung + TOL:  # langkah 13
            return UKURAN_AGREGAT[i]             # langkah 19
        i += 1                                   # langkah 15
    return None


def verifikasi_jarak(s: float, db: float, d_agg: float):
    """Langkah 20-23: SNI 2847:2019 Pasal 25.2.1.

    s_min = maks(25 mm ; db ; 4/3 d_agg), lalu periksa s >= s_min.
    """
    smin_a = SMIN_ABSOLUT
    smin_b = db
    smin_c = 4.0 / 3.0 * d_agg
    smin = max(smin_a, smin_b, smin_c)
    memenuhi = s + TOL >= smin
    return smin_a, smin_b, smin_c, smin, memenuhi


def hitung_gradasi_fuller(d_agg: float, n_fuller: float):
    """Langkah 24-31: Pj = 100 * (dj / Dagg)^n untuk setiap saringan dj <= Dagg."""
    d_aktif: List[float] = []
    P: List[float] = []
    j = 0
    while j < len(SARINGAN_GRADASI):            # langkah 29: j <= 11
        dj = SARINGAN_GRADASI[j]
        if dj <= d_agg + TOL:                    # langkah 25
            d_aktif.append(dj)                   # langkah 26
            # Pj disimpan dengan 2 desimal, sama seperti perhitungan manual Bab IV,
            # agar selisih Tk pada tabel konsisten dengan angka Pj yang tampil.
            P.append(round(100.0 * (dj / d_agg) ** n_fuller, 2))
        j += 1                                   # langkah 28
    return d_aktif, P


def hitung_tertahan(P: List[float]):
    """Langkah 32-39: persen tertahan tiap saringan dan pan.

    T1 = 0 ; Tk = P(k-1) - Pk (k = 2..m) ; Tpan = Pm ; Ttotal = sum(T) + Tpan
    """
    m = len(P)
    T = [0.0] * m                                # T1 = 0
    k = 1                                        # indeks 0-based, setara k = 2
    while k < m:                                 # langkah 35: k <= m
        T[k] = P[k - 1] - P[k]                   # langkah 33
        k += 1                                   # langkah 34
    T_pan = P[m - 1]                             # langkah 38
    T_total = sum(T) + T_pan                     # langkah 39
    return T, T_pan, T_total


def analisis(b, t, c, ds, db, n, n_fuller: float = EKSPONEN_FULLER) -> Hasil:
    """Menjalankan seluruh algoritma Bab V dan mengembalikan objek Hasil."""
    h = Hasil(b=b, t=t, c=c, ds=ds, db=db, n=n, n_fuller=n_fuller)

    # --- Langkah 3-5: validasi masukan
    sah, alasan = validasi_input(b, c, t, ds, db, n)
    if not sah:
        h.status = "INPUT_TIDAK_SAH"
        h.pesan = "Error : Input tidak sah"
        h.detail = alasan
        return h
    n = int(n)
    h.n = n

    # --- Langkah 6-9: jarak bersih antar tulangan utama
    h.s = hitung_jarak_bersih(b, c, ds, db, n)
    if h.s <= 0:
        h.status = "TULANGAN_TERLALU_RAPAT"
        h.pesan = "Peringatan : Tulang terlalu rapat"
        h.detail = (
            f"Lebar bersih inti penampang (b − 2c − 2ds) = {fmt(b - 2 * c - 2 * ds)} mm, "
            f"sedangkan {n} batang Ø{fmt_g(db)} mm membutuhkan {fmt(n * db)} mm, "
            f"sehingga s = {fmt(h.s)} mm (≤ 0). Perbesar b, kurangi n, atau perkecil db."
        )
        return h

    # --- Langkah 10-11: batas ukuran agregat (Pasal 26.4.2.1)
    h.D1, h.D2, h.D3, h.d_hitung, h.penentu = hitung_batas_agregat(b, h.s, t)

    # --- Langkah 12-19: pembulatan ke bawah ke ayakan standar
    h.d_agg = pilih_ayakan(h.d_hitung)
    if h.d_agg is None:
        sebab = {
            "D1": "lebar balok b (b/5)",
            "D2": "jarak bersih tulangan s (¾·s)",
            "D3": "tebal pelat t (t/3)",
        }[h.penentu]
        h.status = "AGREGAT_TERLALU_KECIL"
        h.pesan = "Peringatan : Daggmax < 9,5 mm"
        h.detail = (
            f"Dagg,hitung = {fmt(h.d_hitung)} mm lebih kecil dari ayakan terkecil yang "
            f"ditinjau program (9,5 mm). Faktor penentu: {sebab}. "
            f"Perbesar dimensi tersebut atau longgarkan susunan tulangan."
        )
        return h

    # --- Langkah 20-23: verifikasi balik (Pasal 25.2.1)
    h.smin_a, h.smin_b, h.smin_c, h.smin, h.memenuhi = verifikasi_jarak(h.s, db, h.d_agg)
    if not h.memenuhi:
        if h.s + TOL < h.smin_a:
            sebab = f"s = {fmt(h.s)} mm lebih kecil dari 25 mm (Pasal 25.2.1 butir a)"
        elif h.s + TOL < h.smin_b:
            sebab = f"s = {fmt(h.s)} mm lebih kecil dari db = {fmt_g(db)} mm (butir b)"
        else:
            sebab = f"s = {fmt(h.s)} mm lebih kecil dari 4/3·Dagg = {fmt(h.smin_c)} mm (butir c)"
        h.status = "S_TIDAK_MEMENUHI"
        h.pesan = "Error : s tidak memenuhi persyaratan minimum"
        h.detail = (
            f"Syarat s ≥ s_min = {fmt(h.smin)} mm tidak terpenuhi: {sebab}. "
            f"Perbesar b atau kurangi n / db agar jarak bersih bertambah."
        )
        return h

    # --- Langkah 24-31: persentase lolos kumulatif (Fuller)
    h.d_aktif, h.P = hitung_gradasi_fuller(h.d_agg, n_fuller)

    # --- Langkah 32-39: persentase tertahan dan pan
    h.T, h.T_pan, h.T_total = hitung_tertahan(h.P)

    h.status = "OK"
    h.pesan = "Rekomendasi valid"
    return h


def tabel_output_gradasi(h: Hasil) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Tabel B pada Bab IV langkah 8. Mengembalikan (tabel tampilan, tabel angka)."""
    tampil, angka = [], []
    for dj in SARINGAN_GRADASI:
        if dj in h.d_aktif:
            idx = h.d_aktif.index(dj)
            tampil.append([fmt_g(dj), f"{fmt(h.P[idx])}%", f"{fmt(h.T[idx])}%"])
            angka.append([fmt_g(dj), round(h.P[idx], 2), round(h.T[idx], 2)])
        else:
            tampil.append([fmt_g(dj), "-", "-"])
            angka.append([fmt_g(dj), np.nan, np.nan])
    tampil.append(["Pan", "-", f"{fmt(h.T_pan)}%"])
    angka.append(["Pan", np.nan, round(h.T_pan, 2)])
    tampil.append(["Total", "-", f"{fmt(h.T_total)}%"])
    angka.append(["Total", np.nan, round(h.T_total, 2)])
    kolom = ["Ukuran saringan (mm)", "Persentase lolos kumulatif (Pj)", "Persentase tertahan (Tk)"]
    return pd.DataFrame(tampil, columns=kolom), pd.DataFrame(angka, columns=kolom)


# =============================================================================
# BAGIAN 3 - GRAFIK
# =============================================================================
def _dimensi(ax, p1, p2, teks, geser=(0.0, 0.0), rot=0, va="center", fs=9):
    """Garis dimensi dua arah dengan label."""
    ax.annotate(
        "", xy=p2, xytext=p1,
        arrowprops=dict(arrowstyle="<->", color=C_GARIS, lw=1.1, shrinkA=0, shrinkB=0),
    )
    xm = (p1[0] + p2[0]) / 2 + geser[0]
    ym = (p1[1] + p2[1]) / 2 + geser[1]
    ax.text(
        xm, ym, teks, ha="center", va=va, fontsize=fs, rotation=rot, color=C_GARIS,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9),
    )


def plt_line(gaya, warna, lebar, label):
    """Entri legenda berupa garis."""
    return Line2D([0], [0], ls=gaya, color=warna, lw=lebar, label=label)


def gambar_penampang(h: Hasil) -> Figure:
    """Potongan melintang balok (T) lengkap dengan sengkang, tulangan utama,
    dimensi, dan ilustrasi butir agregat terpilih pada celah antar tulangan.
    Semua ukuran memakai skala yang sama (mm), kecuali tinggi balok dan lebar
    sayap pelat yang hanya ilustrasi."""
    b, t, c, ds, db, n, s = h.b, h.t, h.c, h.ds, h.db, int(h.n), h.s
    H = max(1.4 * b, t + 3 * (c + ds + db))     # tinggi ilustrasi
    f = 0.35 * b                                 # sayap pelat ilustrasi

    fig = Figure(figsize=(7.4, 7.2), dpi=110)
    ax = fig.add_subplot(111)

    # beton: badan balok + pelat menyatu
    ax.add_patch(Polygon(
        [(-f, H), (b + f, H), (b + f, H - t), (b, H - t), (b, 0), (0, 0), (0, H - t), (-f, H - t)],
        closed=True, fc=C_BETON, ec=C_GARIS, lw=1.6,
    ))
    # sengkang (cincin dengan tebal ds, selimut c dari sisi beton)
    ax.add_patch(Rectangle((c, c), b - 2 * c, H - 2 * c, fc=C_SENGKANG, ec="none"))
    ax.add_patch(Rectangle((c + ds, c + ds), b - 2 * c - 2 * ds, H - 2 * c - 2 * ds,
                           fc=C_BETON, ec="none"))

    # tulangan utama satu lapis, tersusun simetris
    y_bar = c + ds + db / 2
    xs = [c + ds + db / 2 + i * (s + db) for i in range(n)]
    for x in xs:
        ax.add_patch(Circle((x, y_bar), db / 2, fc=C_TULANGAN, ec="#3d1a10", lw=1))

    # butir agregat terpilih diletakkan pada celah antar tulangan (skala sebenarnya)
    if h.d_agg is not None:
        r = h.d_agg / 2
        for i in range(n - 1):
            xm = xs[i] + db / 2 + s / 2
            ax.add_patch(Circle((xm, c + ds + r), r, fc=C_AGREGAT, ec=C_AGREGAT_TEPI, lw=1))

    # ----- garis dimensi
    # b
    yb = -0.09 * b
    for x in (0, b):
        ax.plot([x, x], [0, yb - 0.02 * b], color="#777", lw=0.7)
    _dimensi(ax, (0, yb), (b, yb), f"b = {fmt_g(b)} mm")
    # t (tebal pelat)
    xt = b + f + 0.09 * b
    for y in (H, H - t):
        ax.plot([b + f, xt + 0.02 * b], [y, y], color="#777", lw=0.7)
    _dimensi(ax, (xt, H - t), (xt, H), f"t = {fmt_g(t)} mm", rot=90)
    # c (selimut beton)
    yc = H * 0.5
    _dimensi(ax, (0, yc), (c, yc), "", fs=8)
    ax.text(-0.025 * b, yc, f"c = {fmt_g(c)}", ha="right", va="center", fontsize=8.5, color=C_GARIS)
    # s (jarak bersih antar tulangan) pada celah pertama
    y_dim = c + ds + max(db, h.d_agg or 0) + 0.075 * b
    x1 = xs[0] + db / 2
    x2 = xs[1] - db / 2
    for x in (x1, x2):
        ax.plot([x, x], [y_bar, y_dim + 0.015 * b], color="#777", lw=0.7)
    _dimensi(ax, (x1, y_dim), (x2, y_dim), f"s = {fmt(s)} mm",
             geser=(0, 0.045 * b), va="bottom")

    ax.set_xlim(-f - 0.16 * b, b + f + 0.2 * b)
    ax.set_ylim(-0.36 * b, H + 0.05 * b)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Potongan melintang balok: {n}Ø{fmt_g(db)}, sengkang Ø{fmt_g(ds)}, c = {fmt_g(c)} mm",
                 fontsize=11, fontweight="bold", loc="left")

    handles = [
        Patch(fc=C_BETON, ec=C_GARIS, label="Beton"),
        Patch(fc=C_SENGKANG, label=f"Sengkang Ø{fmt_g(ds)} mm"),
        Patch(fc=C_TULANGAN, label=f"Tulangan utama {n}Ø{fmt_g(db)} mm"),
    ]
    if h.d_agg is not None:
        handles.append(Patch(fc=C_AGREGAT, ec=C_AGREGAT_TEPI, label=f"Butir agregat {fmt_g(h.d_agg)} mm"))
    ax.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9.5)
    fig.tight_layout()
    return fig


def grafik_batas_agregat(h: Hasil) -> Figure:
    """Perbandingan D1, D2, D3 dan pembulatan ke bawah menuju ayakan standar."""
    fig = Figure(figsize=(6.6, 5.0), dpi=110)
    ax = fig.add_subplot(111)

    nilai = [h.D1, h.D2, h.D3]
    label = ["D₁ = b/5\nbutir (i)", "D₂ = ¾·s\nbutir (iii)", "D₃ = t/3\nbutir (ii)"]
    warna = [C_PUDAR] * 3
    warna[["D1", "D2", "D3"].index(h.penentu)] = C_SENGKANG
    puncak = max(UKURAN_AGREGAT[0], h.d_hitung) * 1.4

    ax.bar(range(3), nilai, color=warna, edgecolor=C_GARIS, width=0.55, zorder=3)
    for xi, v in enumerate(nilai):
        ax.text(xi, min(v, puncak * 0.97) + 0.012 * puncak, f"{fmt(v)} mm",
                ha="center", va="bottom", fontsize=9, fontweight="bold" if h.penentu == f"D{xi + 1}" else "normal")

    for sv in UKURAN_AGREGAT:
        dipilih = h.d_agg is not None and abs(sv - h.d_agg) < TOL
        ax.hlines(sv, -0.55, 2.42, ls="-" if dipilih else "--", lw=2.0 if dipilih else 0.9,
                  color=C_OK if dipilih else "#8a8a8a", zorder=2)
        ax.text(2.48, sv, f"{fmt_g(sv)} mm", va="center", fontsize=8.5,
                color=C_OK if dipilih else "#666", fontweight="bold" if dipilih else "normal")

    ax.set_xticks(range(3))
    ax.set_xticklabels(label, fontsize=9.5)
    ax.set_xlim(-0.55, 3.05)
    ax.set_ylim(0, puncak)
    ax.set_ylabel("Ukuran agregat maksimum (mm)")
    ax.set_title("Batas ukuran agregat dan pembulatan ke bawah", fontsize=11, fontweight="bold", loc="left")
    ax.grid(axis="y", alpha=0.25, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    handles = [
        Patch(fc=C_SENGKANG, ec=C_GARIS, label="Batas penentu (terkecil)"),
        Patch(fc=C_PUDAR, ec=C_GARIS, label="Batas lainnya"),
        plt_line("--", "#8a8a8a", 0.9, "Ayakan standar SNI 8321:2016"),
    ]
    if h.d_agg is not None:
        handles.append(plt_line("-", C_OK, 2.0, f"Terpilih: {fmt_g(h.d_agg)} mm"))
    fig.tight_layout(rect=[0, 0.1, 1, 1])
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8.5)
    return fig


def grafik_verifikasi(h: Hasil) -> Figure:
    """Verifikasi balik Pasal 25.2.1: s aktual dibandingkan s_min."""
    fig = Figure(figsize=(6.6, 5.0), dpi=110)
    ax = fig.add_subplot(111)

    nama = [
        "(a) 25 mm",
        f"(b) db = {fmt_g(h.db)} mm",
        f"(c) 4/3·Dagg = 4/3 × {fmt_g(h.d_agg)}",
        "s_min = maks (a, b, c)",
        "s aktual",
    ]
    nilai = [h.smin_a, h.smin_b, h.smin_c, h.smin, h.s]
    warna = [C_PUDAR, C_PUDAR, C_PUDAR, C_SENGKANG, C_OK if h.memenuhi else C_GAGAL]
    y = list(range(len(nama)))[::-1]

    ax.barh(y, nilai, color=warna, edgecolor=C_GARIS, height=0.58, zorder=3)
    ax.axvline(h.smin, ls="--", color=C_SENGKANG, lw=1.1, zorder=2)
    for yi, v, wr in zip(y, nilai, warna):
        gelap = wr != C_PUDAR
        ax.text(v - 0.015 * max(nilai), yi, f"{fmt(v)} mm", va="center", ha="right", fontsize=9,
                color="white" if gelap else C_GARIS, fontweight="bold" if gelap else "normal", zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels(nama, fontsize=9)
    ax.set_xlim(0, max(nilai) * 1.08)
    ax.set_xlabel("Jarak bersih (mm)")
    ax.set_title("Verifikasi balik jarak bersih (Pasal 25.2.1)", fontsize=11, fontweight="bold", loc="left")
    ax.grid(axis="x", alpha=0.25, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    return fig


def grafik_kurva_gradasi(h: Hasil) -> Figure:
    """Kurva gradasi ideal: persen lolos kumulatif terhadap ukuran saringan (skala log)."""
    fig = Figure(figsize=(7.2, 4.9), dpi=110)
    ax = fig.add_subplot(111)

    d = np.array(h.d_aktif)
    P = np.array(h.P)
    dd = np.logspace(np.log10(d.min()), np.log10(h.d_agg), 200)
    ax.plot(dd, 100 * (dd / h.d_agg) ** h.n_fuller, ls="-", color="#9db7d5", lw=5, alpha=0.55,
            label="Kurva Fuller kontinu", zorder=2)
    ax.plot(d, P, "o-", color=C_SENGKANG, lw=2, ms=6, label="Saringan standar", zorder=3)
    for x, yv in zip(d, P):
        ax.annotate(f"{fmt(yv)}%", (x, yv), textcoords="offset points", xytext=(5, 7), fontsize=8)

    ax.set_xscale("log")
    ax.set_xticks(d)
    ax.set_xticklabels([fmt_g(v) for v in d], fontsize=8.5)
    ax.minorticks_off()
    ax.invert_xaxis()                      # saringan terbesar di kiri
    ax.set_ylim(0, 108)
    ax.set_xlabel("Ukuran saringan (mm), skala logaritmik")
    ax.set_ylabel("Persentase lolos kumulatif (%)")
    ax.set_title(f"Gradasi ideal Fuller (n = {fmt(h.n_fuller)}), Dagg = {fmt_g(h.d_agg)} mm",
                 fontsize=11, fontweight="bold", loc="left")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    return fig


def grafik_tertahan(h: Hasil) -> Figure:
    """Persentase agregat tertahan pada tiap saringan dan pan."""
    fig = Figure(figsize=(7.2, 4.9), dpi=110)
    ax = fig.add_subplot(111)

    label = [fmt_g(v) for v in h.d_aktif] + ["Pan"]
    nilai = list(h.T) + [h.T_pan]
    warna = [C_SENGKANG] * len(h.T) + ["#7d8791"]
    ax.bar(range(len(nilai)), nilai, color=warna, edgecolor=C_GARIS, width=0.62, zorder=3)
    for xi, v in enumerate(nilai):
        ax.text(xi, v + 0.012 * max(nilai), f"{fmt(v)}%", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(range(len(nilai)))
    ax.set_xticklabels(label, fontsize=9)
    ax.set_ylim(0, max(nilai) * 1.18)
    ax.set_xlabel("Ukuran saringan (mm)")
    ax.set_ylabel("Persentase tertahan (%)")
    ax.set_title(f"Agregat tertahan per saringan (total = {fmt(h.T_total)}%)",
                 fontsize=11, fontweight="bold", loc="left")
    ax.grid(axis="y", alpha=0.25, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    return fig


# =============================================================================
# BAGIAN 4 - TAMPILAN STREAMLIT
# =============================================================================
CSS = """
<style>
.block-container { padding-top: 2.2rem; max-width: 1250px; }
[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,.28);
    border-radius: 10px;
    padding: .7rem .95rem;
}
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
</style>
"""


def tampil_tabel(df: pd.DataFrame):
    """st.dataframe selebar kontainer, kompatibel dengan versi Streamlit lama maupun baru."""
    try:
        st.dataframe(df, hide_index=True, width="stretch")
    except Exception:
        st.dataframe(df, hide_index=True, use_container_width=True)


def muat_contoh():
    """Callback tombol: isi ulang masukan dengan studi kasus Bab IV."""
    for k, v in CONTOH.items():
        st.session_state[f"in_{k}"] = v
    st.session_state["in_nf"] = EKSPONEN_FULLER


def sidebar_masukan():
    for k, v in CONTOH.items():
        st.session_state.setdefault(f"in_{k}", v)
    st.session_state.setdefault("in_nf", EKSPONEN_FULLER)

    with st.sidebar:
        st.header("Data masukan")
        st.caption("Semua satuan dalam milimeter (mm). Hasil dihitung otomatis setiap nilai berubah.")
        st.button("Muat contoh studi kasus Bab IV", on_click=muat_contoh)

        st.subheader("Geometri penampang")
        b = st.number_input("b: lebar balok (mm)", min_value=0.0, max_value=3000.0, step=5.0,
                            format="%.1f", key="in_b",
                            help="Dimensi cetakan terkecil.")
        t = st.number_input("t: tebal pelat lantai (mm)", min_value=0.0, max_value=1000.0, step=5.0,
                            format="%.1f", key="in_t")
        c = st.number_input("c: selimut beton (mm)", min_value=0.0, max_value=200.0, step=5.0,
                            format="%.1f", key="in_c")

        st.subheader("Tulangan")
        ds = st.number_input("ds: diameter sengkang (mm)", min_value=0.0, max_value=50.0, step=1.0,
                             format="%.1f", key="in_ds")
        db = st.number_input("db: diameter tulangan utama (mm)", min_value=0.0, max_value=60.0, step=1.0,
                             format="%.1f", key="in_db")
        n = st.number_input("n: jumlah tulangan utama satu lapis", min_value=0, max_value=30, step=1,
                            key="in_n", help="Minimal 2 batang.")

        with st.expander("Pengaturan lanjutan"):
            n_fuller = st.number_input("Eksponen gradasi, n", min_value=0.10, max_value=1.00, step=0.01,
                                       format="%.2f", key="in_nf",
                                       help="Bawaan 0,45 sesuai Bab 2.6. Fuller-Thompson klasik memakai 0,50.")

        st.divider()
        st.caption("Marchelino Ebenhaezer Halawa (255060101111022)  \n"
                   "Ricardo Julian Sibuea (255060100111012)  \n"
                   "Algoritma Pemrograman, Teknik Sipil, Universitas Brawijaya")
    return b, t, c, ds, db, n, n_fuller


# ---------------------------------------------------------------- tab 1
def tab_ringkasan(h: Hasil):
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Jarak bersih tulangan, s", f"{fmt(h.s)} mm")
    k2.metric("Dagg hitung", f"{fmt(h.d_hitung)} mm")
    k3.metric("Dagg terpilih (ayakan SNI)", f"{fmt_g(h.d_agg)} mm" if h.d_agg is not None else "-")
    if h.memenuhi is None:
        k4.metric("Verifikasi s ≥ s_min", "-")
    else:
        k4.metric("Verifikasi s ≥ s_min", "Memenuhi" if h.memenuhi else "Tidak memenuhi")

    st.markdown("##### Tiga batas menurut SNI 2847:2019 Pasal 26.4.2.1")
    nama_penentu = {"D1": "Lebar cetakan", "D2": "Jarak bersih tulangan", "D3": "Tebal pelat"}[h.penentu]
    df = pd.DataFrame({
        "Kode": ["D1", "D2", "D3"],
        "Butir": ["(i)", "(iii)", "(ii)"],
        "Ketentuan": ["Seperlima lebar cetakan terkecil (b/5)",
                      "Tiga perempat jarak bersih tulangan (¾·s)",
                      "Sepertiga tebal pelat (t/3)"],
        "Nilai (mm)": [fmt(h.D1), fmt(h.D2), fmt(h.D3)],
        "Keterangan": ["Penentu" if h.penentu == k else "" for k in ("D1", "D2", "D3")],
    })
    tampil_tabel(df)
    st.caption(f"Batas terkecil berasal dari {nama_penentu.lower()}, sehingga Dagg,hitung = {fmt(h.d_hitung)} mm. "
               "Nilai ini dibulatkan ke bawah ke ayakan standar terbesar yang tidak melampauinya.")

    g1, g2 = st.columns(2)
    with g1:
        st.pyplot(grafik_batas_agregat(h))
    with g2:
        if h.d_agg is not None:
            st.pyplot(grafik_verifikasi(h))
        else:
            st.info("Grafik verifikasi muncul setelah ukuran agregat berhasil ditentukan.")

    with st.expander("8. Penyajian Output (Rekapitulasi & Gradasi)", expanded=True):
        st.markdown("##### A. Rekapitulasi Data Masukan dan Hasil Analisis Geometri")
        st.markdown(
            f"- **Dimensi dan penulangan:** b = {fmt_g(h.b)} mm; t = {fmt_g(h.t)} mm; c = {fmt_g(h.c)} mm; "
            f"ds = {fmt_g(h.ds)} mm; db = {fmt_g(h.db)} mm; n = {h.n} batang\n"
            f"- **Jarak bersih tulangan (s):** {fmt(h.s)} mm\n"
            f"- **Batas geometris:** D1 = {fmt(h.D1)} mm; D2 = {fmt(h.D2)} mm; D3 = {fmt(h.D3)} mm; "
            f"Dagg,hitung = {fmt(h.d_hitung)} mm\n"
            + (
                f"- **Ukuran agregat maksimum terpilih (Dagg):** {fmt_g(h.d_agg)} mm ({PADANAN_IMPERIAL[h.d_agg]})"
                if h.d_agg is not None
                else "- **Ukuran agregat maksimum terpilih (Dagg):** tidak tersedia"
            )
        )

        st.markdown("##### B. Tabel Distribusi Gradasi Gabungan")
        if h.status == "OK":
            df_tampil, _ = tabel_output_gradasi(h)
            tampil_tabel(df_tampil)
        else:
            st.info("Tabel gradasi gabungan tampil setelah ukuran agregat terpilih dan lolos verifikasi jarak bersih.")

# ---------------------------------------------------------------- tab 2
def tab_penampang(h: Hasil):
    kiri, kanan = st.columns([3, 2])
    with kiri:
        st.pyplot(gambar_penampang(h))
    with kanan:
        st.markdown("##### Cara membaca gambar")
        st.markdown(
            "- Lebar inti penampang dibatasi sisi dalam sengkang, yaitu **b − 2c − 2ds**.\n"
            "- Jarak bersih **s** diukur dari tepi tulangan ke tepi tulangan di sebelahnya.\n"
            "- Lingkaran oranye adalah butir agregat terpilih yang diletakkan di celah antar tulangan "
            "dengan skala sebenarnya. Selama Dagg ≤ ¾·s, butir tersebut tidak membentuk jembatan butiran (arching).\n"
            "- Tebal pelat **t** menentukan batas D3 = t/3."
        )
        st.caption("Dimensi b, t, c, ds, db, s, dan butir agregat digambar dengan skala yang sama. "
                   "Tinggi balok dan lebar sayap pelat hanya ilustrasi karena tidak ditinjau. "
                   "Tulangan atas tidak digambar sesuai batasan masalah (tulangan utama satu lapis).")
        if h.d_agg is not None:
            st.metric("Rasio Dagg terhadap s", f"{fmt(h.d_agg / h.s * 100, 1)}%",
                      help="Syarat Pasal 26.4.2.1 butir (iii): rasio ini tidak boleh melebihi 75%.")


# ---------------------------------------------------------------- tab 3
def tab_langkah(h: Hasil):
    st.caption("Urutan mengikuti contoh penyelesaian Bab IV dan algoritma Bab V. "
               "Angka ditampilkan dengan 2 desimal, sedangkan perhitungan memakai nilai tanpa pembulatan.")

    # --- 1
    st.markdown("#### 1. Data masukan dan validasi")
    tampil_tabel(pd.DataFrame({
        "Parameter": ["Lebar balok (dimensi cetakan terkecil)", "Tebal pelat lantai", "Selimut beton",
                      "Diameter sengkang", "Diameter tulangan utama", "Jumlah tulangan utama satu lapis"],
        "Simbol": ["b", "t", "c", "ds", "db", "n"],
        "Nilai": [f"{fmt_g(h.b)} mm", f"{fmt_g(h.t)} mm", f"{fmt_g(h.c)} mm",
                  f"{fmt_g(h.ds)} mm", f"{fmt_g(h.db)} mm", f"{h.n} batang"],
    }))
    st.markdown(f"Semua nilai bilangan positif (> 0) dan n = {h.n} ≥ 2, sehingga data diterima.")

    # --- 2
    st.markdown("#### 2. Jarak bersih antar tulangan utama (s)")
    pembilang = h.b - 2 * h.c - 2 * h.ds - h.n * h.db
    st.latex(
        r"s=\frac{b-2c-2d_s-n\,d_b}{n-1}=\frac{"
        + f"{tex_g(h.b)}-2\\times {tex_g(h.c)}-2\\times {tex_g(h.ds)}-{h.n}\\times {tex_g(h.db)}"
        + r"}{" + f"{h.n}-1" + r"}=\frac{" + tex(pembilang) + r"}{" + f"{h.n - 1}" + r"}="
        + tex(h.s) + r"\ \text{mm}"
    )
    st.markdown("Karena s > 0, terdapat ruang celah dan proses dilanjutkan.")

    # --- 3
    st.markdown("#### 3. Batas ukuran maksimum agregat (SNI 2847:2019 Pasal 26.4.2.1)")
    st.latex(r"D_1=0{,}20\,b=0{,}20\times " + tex_g(h.b) + "=" + tex(h.D1) + r"\ \text{mm}")
    st.latex(r"D_2=0{,}75\,s=0{,}75\times " + tex(h.s) + "=" + tex(h.D2) + r"\ \text{mm}")
    st.latex(r"D_3=\frac{t}{3}=\frac{" + tex_g(h.t) + r"}{3}=" + tex(h.D3) + r"\ \text{mm}")
    st.latex(r"D_{\text{agg,hitung}}=\min(" + tex(h.D1) + r";\ " + tex(h.D2) + r";\ " + tex(h.D3) + r")="
             + tex(h.d_hitung) + r"\ \text{mm}")

    # --- 4
    st.markdown("#### 4. Penyesuaian ke saringan standar SNI 8321:2016 (pembulatan ke bawah)")
    baris = []
    for i, sv in enumerate(UKURAN_AGREGAT, start=1):
        ya = sv <= h.d_hitung + TOL
        baris.append({
            "i": i,
            "Si (mm)": fmt_g(sv),
            "Pemeriksaan": f"Apakah {fmt_g(sv)} ≤ {fmt(h.d_hitung)}?",
            "Jawaban": "Ya" if ya else "Tidak",
            "Tindakan": "Pencarian berhenti" if ya else ("Lanjut ke i berikutnya" if i < len(UKURAN_AGREGAT)
                                                         else "Tidak ada ayakan yang memenuhi"),
        })
        if ya:
            break
    tampil_tabel(pd.DataFrame(baris))
    if h.d_agg is None:
        st.warning("Tidak ada ayakan standar yang memenuhi, sehingga langkah 5 sampai 7 tidak dilanjutkan.")
        return
    st.markdown(f"Ukuran nominal maksimum rekomendasi: **Dagg = {fmt_g(h.d_agg)} mm**.")

    # --- 5
    st.markdown("#### 5. Verifikasi balik jarak bersih (SNI 2847:2019 Pasal 25.2.1)")
    st.latex(r"s_{\min}=\max\left(25;\ d_b;\ \tfrac{4}{3}D_{\text{agg}}\right)=\max("
             + "25;\\ " + tex_g(h.db) + r";\ " + tex(h.smin_c) + ")=" + tex(h.smin) + r"\ \text{mm}")
    perbandingan = (r"s=" + tex(h.s) + (r"\ \ge\ " if h.memenuhi else r"\ <\ ") + r"s_{\min}=" + tex(h.smin))
    st.latex(perbandingan)
    if h.memenuhi:
        st.success("s ≥ s_min, sehingga rekomendasi ukuran agregat memenuhi pemeriksaan.")
    else:
        st.error("s < s_min, sehingga rekomendasi tidak memenuhi pemeriksaan.")
        return

    # --- 6
    st.markdown("#### 6. Proporsi gradasi ideal berdasarkan persamaan Fuller")
    st.latex(r"P_j=100\left(\frac{d_j}{D_{\text{agg}}}\right)^{" + tex(h.n_fuller) + "}")
    baris, idx = [], 0
    for j, dj in enumerate(SARINGAN_GRADASI, start=1):
        aktif = dj <= h.d_agg + TOL
        if aktif:
            idx += 1
        baris.append({
            "j": j,
            "Saringan dj (mm)": fmt_g(dj),
            f"Cek dj ≤ {fmt_g(h.d_agg)}": "Ya" if aktif else "Tidak",
            "Hasil": f"P{idx} = {fmt(h.P[idx - 1])}%" if aktif else f"Dilewati (dj > {fmt_g(h.d_agg)})",
        })
    tampil_tabel(pd.DataFrame(baris))

    # --- 7
    st.markdown("#### 7. Persentase agregat tertahan pada tiap saringan dan pan")
    st.latex(r"T_1=0,\qquad T_k=P_{k-1}-P_k\ (k=2,\dots,m),\qquad T_{\text{pan}}=P_m,\qquad m=" + f"{len(h.P)}")
    baris = []
    for k in range(1, len(h.P) + 1):
        if k == 1:
            baris.append({"k": k, "Saringan (mm)": fmt_g(h.d_aktif[0]), "Perhitungan": "Ditetapkan T1 = 0",
                          "Tk": f"{fmt(h.T[0])}%"})
        else:
            baris.append({"k": k, "Saringan (mm)": fmt_g(h.d_aktif[k - 1]),
                          "Perhitungan": f"P{k - 1} − P{k} = {fmt(h.P[k - 2])}% − {fmt(h.P[k - 1])}%",
                          "Tk": f"{fmt(h.T[k - 1])}%"})
    baris.append({"k": "Pan", "Saringan (mm)": "Pan", "Perhitungan": f"Tpan = P{len(h.P)}",
                  "Tk": f"{fmt(h.T_pan)}%"})
    tampil_tabel(pd.DataFrame(baris))
    st.markdown(f"Total tertahan = Σ Tk + Tpan = **{fmt(h.T_total)}%**.")


# ---------------------------------------------------------------- tab 4
def tab_gradasi(h: Hasil):
    if h.status != "OK":
        st.info("Gradasi dihitung setelah ukuran agregat ditentukan dan lolos verifikasi jarak bersih.")
        return

    st.markdown("##### Tabel distribusi gradasi gabungan")
    df_tampil, df_angka = tabel_output_gradasi(h)
    tampil_tabel(df_tampil)
    csv = df_angka.to_csv(index=False, sep=";", decimal=",", na_rep="-").encode("utf-8-sig")
    st.download_button("Unduh tabel gradasi (CSV)", data=csv,
                       file_name=f"gradasi_fuller_D{f'{h.d_agg:g}'.replace('.', '_')}mm.csv",
                       mime="text/csv")

    g1, g2 = st.columns(2)
    with g1:
        st.pyplot(grafik_kurva_gradasi(h))
    with g2:
        st.pyplot(grafik_tertahan(h))
    st.caption("Saringan yang lebih besar dari Dagg tidak dilibatkan. Seluruh butiran lolos saringan Dagg, "
               "sehingga P = 100% dan T = 0% pada saringan tersebut. Sisa butiran yang lolos saringan 0,15 mm "
               "ditampung di pan.")


# ---------------------------------------------------------------- tab 5
def tab_teori():
    st.markdown("##### SNI 2847:2019 Pasal 26.4.2.1: batas ukuran nominal maksimum agregat kasar")
    st.latex(r"D_{\text{agg,maks}}=\min\left(\frac{b}{5};\ \frac{3}{4}s;\ \frac{t}{3}\right)")
    st.markdown("Hasilnya dibulatkan **ke bawah** ke ayakan standar. Pembulatan ke atas akan melanggar pasal tersebut.")
    tampil_tabel(pd.DataFrame({
        "Ukuran nominal (mm)": ["37,5", "25,0", "19,0", "12,5", "9,5"],
        "Padanan imperial": ["1½ in", "1 in", "¾ in", "½ in", "⅜ in"],
    }))

    st.markdown("##### Jarak bersih antar tulangan utama satu lapis")
    st.latex(r"s=\frac{b-2c-2d_s-n\,d_b}{n-1}")

    st.markdown("##### SNI 2847:2019 Pasal 25.2.1: jarak bersih minimum")
    st.latex(r"s_{\min}=\max\left(25;\ d_b;\ \frac{4}{3}D_{\text{agg}}\right)")
    st.markdown("Syarat s ≥ (4/3)·Dagg ekuivalen dengan Dagg ≤ (3/4)·s pada Pasal 26.4.2.1, sehingga "
                "keduanya dipakai sebagai validasi silang. Karena pembulatan ke bawah, pemeriksaan ini "
                "terutama menangkap kasus ketika batas 25 mm atau db yang menentukan.")

    st.markdown("##### Gradasi kepadatan maksimum (Fuller)")
    st.latex(r"P_i=\left(\frac{d_i}{D_{\text{maks}}}\right)^{n}\times 100\%,\qquad n=0{,}45")

    st.markdown("##### Batasan program")
    st.markdown(
        "1. Penentuan agregat hanya berdasarkan geometri penampang, tanpa mutu agregat (kadar lumpur, keausan, dan sebagainya).\n"
        "2. Balok persegi dengan tulangan utama satu lapis.\n"
        "3. Diameter tulangan utama seragam, tersusun simetris, tanpa tulangan bundel.\n"
        "4. Acuan SNI 2847:2019 dan SNI 8321:2016, satuan milimeter.\n"
        "5. Ukuran agregat dibatasi lima ukuran: 37,5; 25; 19; 12,5; dan 9,5 mm.\n"
        "6. Keluaran berhenti pada proporsi gradasi ideal (%), tanpa proporsi air, semen, dan volume struktur."
    )


# ---------------------------------------------------------------- utama
def main():
    st.set_page_config(page_title="Agregat Kasar Balok Beton Bertulang", page_icon="🏗️", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    st.title("Ukuran nominal maksimum agregat kasar pada balok beton bertulang")
    st.markdown(
        "Program ini mencari agregat kasar terbesar yang masih dapat mengalir melewati celah antar tulangan "
        "(SNI 2847:2019 Pasal 26.4.2.1), memverifikasinya terhadap Pasal 25.2.1, lalu menyusun gradasi "
        "idealnya dengan persamaan Fuller. Isi data penampang pada panel kiri."
        "Berlaku umum untuk berbagai mutu beton karena analisis didasarkan pada geometri penampang dan susunan "
        "tulangan utama satu lapis (bukan mengikat pada nilai kuat tekan beton f'c tertentu), dengan ukuran "
        "ayakan mengacu pada SNI 8321:2016."
    )
    with st.expander("Panduan penggunaan program", expanded=False):
        st.markdown(
            "1. **Masukkan data penampang dan tulangan** (b, t, c, ds, db, n) pada panel **Data masukan** di sebelah kiri "
            "(semua dalam satuan mm; klik **Muat contoh studi kasus Bab IV** untuk mengembalikan nilai awal).\n"
            "2. **Atur eksponen Fuller (opsional)** pada bagian **Pengaturan lanjutan** di panel kiri (bawaan **0,45**).\n"
            "3. **Periksa hasil otomatis** pada kotak status rekomendasi di atas tab serta lima tab analisis: "
            "**Ringkasan**, **Penampang balok**, **Langkah perhitungan**, **Gradasi Fuller**, dan **Dasar teori**."
        )

    b, t, c, ds, db, n, n_fuller = sidebar_masukan()
    h = analisis(b, t, c, ds, db, n, n_fuller)

    if h.status == "OK":
        st.success(f"**Rekomendasi:** gunakan agregat kasar dengan ukuran nominal maksimum "
                   f"**{fmt_g(h.d_agg)} mm** ({PADANAN_IMPERIAL[h.d_agg]}).")
    else:
        st.error(f"**{h.pesan}**\n\n{h.detail}")
        if h.status in ("INPUT_TIDAK_SAH", "TULANGAN_TERLALU_RAPAT"):
            st.info("Ubah data masukan pada panel kiri, lalu hasil akan dihitung ulang.")
            st.stop()

    t1, t2, t3, t4, t5 = st.tabs(["Ringkasan", "Penampang balok", "Langkah perhitungan",
                                  "Gradasi Fuller", "Dasar teori"])
    with t1:
        tab_ringkasan(h)
    with t2:
        tab_penampang(h)
    with t3:
        tab_langkah(h)
    with t4:
        tab_gradasi(h)
    with t5:
        tab_teori()


main()
