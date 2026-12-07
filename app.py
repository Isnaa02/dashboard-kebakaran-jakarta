"""
Dashboard Streamlit - Pemetaan Tingkat Rawan Kebakaran Kelurahan di DKI Jakarta
Metode: K-Means Clustering (kerangka CRISP-DM)

Struktur halaman:
  Judul  ->  6 tab (satu tab per tahap)  ->  sidebar "Pengaturan Data" (filter kelurahan)

Data yang dibaca (folder data/):
  - FP-DM-DATASET-KEBAKARAN.csv   : dataset mentah (hasil konversi dari portal)
  - data_kelurahan_bersih.csv     : hasil Data Preparation (1 baris = 1 kelurahan)
  - data_kelurahan_scaled.csv     : hasil standarisasi z-score
  - hasil_clustering.csv          : hasil K-Means dari Colab (opsional; kalau tidak ada,
                                    clustering dihitung ulang dengan parameter yang sama)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score

# ============================================================
# PENGATURAN UMUM  (ubah teks di bagian ini sesuai kelompokmu)
# ============================================================
JUDUL = "🔥 Pemetaan Tingkat Rawan Kebakaran Kelurahan di DKI Jakarta"
SUBJUDUL = (
    "Kelompok X — Data Mining [KELAS] · Metode **K-Means Clustering** pada data "
    "kejadian kebakaran 2015–2023 (Satu Data Jakarta)"
)

BASE = Path(__file__).parent
WAJIB = ["FP-DM-DATASET-KEBAKARAN.csv", "data_kelurahan_bersih.csv", "data_kelurahan_scaled.csv"]


def cari_berkas(nama):
    """Cari file di folder data/, folder utama, atau subfolder mana pun (huruf besar/kecil diabaikan)."""
    for p in (BASE / "data" / nama, BASE / nama):
        if p.exists():
            return p
    for p in BASE.rglob("*"):
        if p.is_file() and p.name.lower() == nama.lower():
            return p
    return None


def baca_csv(nama, **kw):
    return pd.read_csv(cari_berkas(nama), **kw)

FITUR = ["LISTRIK", "GAS", "MEMBAKAR SAMPAH", "ROKOK", "LAINNYA", "TOTAL"]
PENYEBAB = FITUR[:5]
URUTAN = ["Rendah", "Sedang", "Tinggi"]
WARNA = {"Rendah": "#2ca02c", "Sedang": "#ff7f0e", "Tinggi": "#d62728"}
PETA_PENYEBAB = {"KOMPOR": "GAS", "LAIN": "LAINNYA", "LAMPU": "LAINNYA", "LILIN": "LAINNYA"}
K_TERPILIH = 3
SEMUA = "Semua Kelurahan"

REKOMENDASI = {
    "Tinggi": [
        "Prioritas utama pencegahan kebakaran.",
        "Pemeriksaan instalasi listrik secara rutin.",
        "Penertiban dan edukasi larangan membakar sampah.",
        "Edukasi bahaya puntung rokok.",
        "Penambahan sarana proteksi kebakaran (hidran dan APAR).",
    ],
    "Sedang": [
        "Fokus pada pencegahan korsleting listrik dan kebocoran gas.",
        "Sosialisasi berkala dan pemeriksaan instalasi rumah.",
    ],
    "Rendah": [
        "Edukasi umum dan pemantauan berkala agar tingkat kerawanan tetap rendah.",
    ],
}

st.set_page_config(page_title="Dashboard Rawan Kebakaran Jakarta", page_icon="🔥", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 2.5rem;}
    button[data-baseweb="tab"] p {font-size: 1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# FUNGSI BANTU
# ============================================================
def angka(n):
    """Format angka ribuan gaya Indonesia: 5758 -> 5.758"""
    return f"{int(n):,}".replace(",", ".")


def tampil(fig, tinggi=None):
    if tinggi:
        fig.update_layout(height=tinggi)
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")


def tabel(df, **kw):
    st.dataframe(df, width="stretch", **kw)


# ============================================================
# MEMUAT DATA (di-cache supaya tidak dibaca ulang tiap klik)
# ============================================================
@st.cache_data
def muat_mentah():
    return baca_csv("FP-DM-DATASET-KEBAKARAN.csv")


@st.cache_data
def muat_bersih():
    return baca_csv("data_kelurahan_bersih.csv", index_col=0)


@st.cache_data
def muat_scaled():
    return baca_csv("data_kelurahan_scaled.csv", index_col=0)


@st.cache_data
def muat_hasil():
    """Data bersih + kolom CLUSTER dan TINGKAT_RAWAN."""
    bersih, scaled = muat_bersih(), muat_scaled()
    berkas = cari_berkas("hasil_clustering.csv")
    if berkas is not None:
        h = pd.read_csv(berkas, index_col=0)
        if set(h.index) == set(bersih.index) and {"CLUSTER", "TINGKAT_RAWAN"} <= set(h.columns):
            return h.loc[bersih.index]
    # cadangan: hitung ulang dengan parameter yang sama seperti di Colab
    km = KMeans(n_clusters=K_TERPILIH, n_init=10, random_state=42).fit(scaled[FITUR])
    h = bersih.copy()
    h["CLUSTER"] = km.labels_
    urut = h.groupby("CLUSTER")["TOTAL"].mean().sort_values()
    h["TINGKAT_RAWAN"] = h["CLUSTER"].map(dict(zip(urut.index, URUTAN)))
    return h


@st.cache_data
def hitung_k():
    """SSE dan Silhouette untuk K = 2..10 (Elbow Method & Silhouette Score)."""
    X = muat_scaled()[FITUR]
    baris = []
    for k in range(2, 11):
        m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        baris.append({"K": k, "SSE": round(m.inertia_, 1), "Silhouette": round(silhouette_score(X, m.labels_), 3)})
    d = pd.DataFrame(baris)
    d["Penurunan SSE"] = (-d["SSE"].diff()).round(1)
    return d


@st.cache_data
def hitung_pca():
    X = muat_scaled()[FITUR]
    p = PCA(n_components=2, random_state=42)
    koord = pd.DataFrame(p.fit_transform(X), columns=["PC1", "PC2"], index=X.index)
    return koord, float(p.explained_variance_ratio_.sum())


@st.cache_data
def muat_eda():
    """Data untuk EDA: duplikat dibuang; versi kedua memakai kategori penyebab yang digabung."""
    raw = muat_mentah()
    eda = raw.drop_duplicates()
    hm = eda.dropna(subset=["penyebab_kebakaran"]).copy()
    hm["penyebab"] = hm["penyebab_kebakaran"].replace(PETA_PENYEBAB)
    return eda, hm


@st.cache_data
def proses_bersih():
    """Mengulang langkah pembersihan dari Colab untuk menampilkan jumlah baris tiap langkah."""
    raw = muat_mentah()
    n0 = len(raw)
    d1 = raw.drop_duplicates()
    n_dup = n0 - len(d1)
    d2 = d1.dropna(subset=["penyebab_kebakaran"])
    n_kosong = len(d1) - len(d2)
    d3 = d2.copy()
    d3["penyebab_kebakaran"] = d3["penyebab_kebakaran"].replace(PETA_PENYEBAB)
    return {"awal": n0, "dup": n_dup, "kosong": n_kosong, "bersih": len(d3), "df": d3}


hilang = [n for n in WAJIB if cari_berkas(n) is None]
if hilang:
    st.error("File data berikut tidak ditemukan di repository: " + ", ".join(f"`{n}`" for n in hilang))
    ada = sorted(str(p.relative_to(BASE)) for p in BASE.rglob("*.csv"))
    st.write("File CSV yang terbaca di repository saat ini:", ada if ada else "(tidak ada sama sekali)")
    st.info("Upload ulang folder `data` beserta isinya ke GitHub (nama file harus sama persis), lalu reboot app.")
    st.stop()

raw = muat_mentah()
bersih = muat_bersih()
scaled = muat_scaled()
hasil = muat_hasil()
df_eda, df_hm = muat_eda()

# ============================================================
# SIDEBAR : PENGATURAN DATA
# ============================================================
with st.sidebar:
    st.markdown("## ⚙️ Pengaturan Data")
    st.caption(
        "Sumber data: **Satu Data Jakarta** – Jumlah Peristiwa Kebakaran menurut Kelurahan (2015–2023)"
    )
    pilihan = st.selectbox(
        "Filter kelurahan (tampilan saja)",
        [SEMUA] + sorted(hasil.index.tolist()),
        help="Ketik nama kelurahan untuk mencari.",
    )
    st.caption(
        "Model K-Means dilatih sekali pada seluruh kelurahan. Filter kelurahan hanya menyorot "
        "tampilan, sehingga label klaster tetap sama dengan laporan."
    )
    if pilihan != SEMUA:
        r = hasil.loc[pilihan]
        warna_teks = {"Rendah": "green", "Sedang": "orange", "Tinggi": "red"}[r["TINGKAT_RAWAN"]]
        with st.container(border=True):
            st.markdown(f"**{pilihan.title()}**")
            st.caption(r["WILAYAH"].title())
            st.markdown(f"Tingkat rawan: :{warna_teks}[**{r['TINGKAT_RAWAN']}**]")
            c1, c2 = st.columns(2)
            c1.metric("Total kejadian", angka(r["TOTAL"]))
            c2.metric("Peringkat", f"{int(hasil['TOTAL'].rank(ascending=False, method='min')[pilihan])}/{len(hasil)}")

SEL = None if pilihan == SEMUA else pilihan

# ============================================================
# JUDUL
# ============================================================
st.title(JUDUL)
st.markdown(SUBJUDUL)

tabs = st.tabs(
    [
        "1️⃣ Data Understanding",
        "2️⃣ EDA",
        "3️⃣ Data Preparation",
        "4️⃣ Modeling K-Means",
        "5️⃣ Evaluation",
        "6️⃣ Interpretasi & Rekomendasi",
    ]
)

# ============================================================
# TAB 1 : DATA UNDERSTANDING
# ============================================================
with tabs[0]:
    st.header("Gambaran Dataset Mentah")
    c = st.columns(6)
    c[0].metric("Jumlah baris", angka(len(raw)))
    c[1].metric("Jumlah kolom", raw.shape[1])
    c[2].metric(f"Tahun ({raw['periode_data'].min()}–{raw['periode_data'].max()})", raw["periode_data"].nunique())
    c[3].metric("Wilayah", raw["wilayah"].nunique())
    c[4].metric("Kecamatan", raw["kecamatan"].nunique())
    c[5].metric("Kelurahan", raw["kelurahan"].nunique())

    if SEL:
        st.subheader(f"Data mentah kelurahan {SEL.title()}")
        tabel(raw[raw["kelurahan"] == SEL].sort_values(["periode_data", "penyebab_kebakaran"]), hide_index=True)
    else:
        st.subheader("Contoh data (10 baris pertama)")
        tabel(raw.head(10), hide_index=True)

    st.subheader("Struktur dan atribut data")
    ket = {
        "periode_data": "Tahun kejadian",
        "wilayah": "Kota administrasi",
        "kecamatan": "Nama kecamatan",
        "kelurahan": "Nama kelurahan",
        "penyebab_kebakaran": "Penyebab kebakaran",
        "jumlah": "Jumlah kejadian kebakaran",
    }
    atribut = pd.DataFrame(
        {
            "Atribut": raw.columns,
            "Keterangan": [ket[k] for k in raw.columns],
            "Tipe data": raw.dtypes.astype(str).values,
            "Data tidak kosong": raw.notna().sum().values,
            "Nilai unik": raw.nunique().values,
        }
    )
    tabel(atribut, hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Jumlah baris data per tahun**")
        per_th = raw["periode_data"].value_counts().sort_index().rename("Jumlah baris").rename_axis("Tahun")
        tabel(per_th.reset_index(), hide_index=True)
    with col2:
        st.markdown("**Statistik deskriptif kolom jumlah**")
        tabel(raw["jumlah"].describe().round(2).rename("jumlah").to_frame())

    st.subheader("Pemeriksaan kualitas data")
    q1, q2, q3, q4 = st.tabs(["Data kosong", "Data duplikat", "Kategori penyebab", "Wilayah administrasi"])
    with q1:
        st.markdown("**Jumlah data kosong per kolom**")
        tabel(raw.isna().sum().rename("Data kosong").to_frame())
        st.markdown("**Baris yang memiliki data kosong**")
        tabel(raw[raw.isna().any(axis=1)], hide_index=False)
    with q2:
        n_dup = int(raw.duplicated().sum())
        st.metric("Jumlah baris duplikat", angka(n_dup))
        st.markdown("**Sebaran baris duplikat per tahun**")
        tabel(raw[raw.duplicated()]["periode_data"].value_counts().sort_index().rename("Baris duplikat").to_frame())
    with q3:
        st.markdown("**Frekuensi tiap kategori penyebab**")
        tabel(raw["penyebab_kebakaran"].value_counts(dropna=False).rename("Frekuensi").to_frame())
        st.markdown("**Tabel silang tahun × penyebab** (cek konsistensi nama kategori)")
        tabel(pd.crosstab(raw["periode_data"], raw["penyebab_kebakaran"]))
        st.caption("2015–2016 memakai KOMPOR dan LAIN, sedangkan 2017–2023 memakai GAS dan LAINNYA.")
    with q4:
        multi = raw.groupby("kelurahan")["kecamatan"].nunique()
        st.markdown("**Kelurahan yang tercatat di lebih dari satu kecamatan**")
        tabel(multi[multi > 1].rename("Jumlah kecamatan").to_frame())
        st.markdown("**Jumlah tahun pencatatan setiap kelurahan**")
        tpk = raw.groupby("kelurahan")["periode_data"].nunique().value_counts().sort_index()
        tabel(tpk.rename("Jumlah kelurahan").rename_axis("Jumlah tahun tercatat").to_frame())

    st.subheader("Ringkasan temuan Data Understanding")
    st.info(
        f"""
**Struktur data:** {angka(len(raw))} baris dan 6 kolom (2015–2023), mencakup 6 wilayah, 46 kecamatan, dan 273 kelurahan.
Data berbentuk *long format*, sehingga perlu diubah menjadi 1 baris per kelurahan sebelum clustering.

**Masalah kualitas data (ditangani di Data Preparation):**
1. Terdapat 130 baris duplikat, hampir seluruhnya pada tahun 2019.
2. Terdapat 1 nilai kosong pada kolom penyebab kebakaran (tahun 2015).
3. Kategori penyebab tidak konsisten antartahun (KOMPOR/LAIN pada 2015–2016, GAS/LAINNYA pada 2017–2023).
4. Kelurahan di Kepulauan Seribu tercatat di lebih dari satu kecamatan.
5. Tidak semua kelurahan muncul di setiap tahun, sehingga kombinasi yang tidak tercatat dianggap 0 kejadian.
"""
    )

# ============================================================
# TAB 2 : EDA
# ============================================================
with tabs[1]:
    st.header("Exploratory Data Analysis")
    st.caption("Baris duplikat dikeluarkan sementara agar angka tidak terhitung dua kali. Pembersihan resmi dilakukan di tahap Data Preparation.")

    if SEL:
        st.subheader(f"Profil kebakaran kelurahan {SEL.title()}")
        d = df_hm[df_hm["kelurahan"] == SEL]
        if d.empty:
            st.warning("Tidak ada data kejadian untuk kelurahan ini.")
        else:
            fig = px.bar(
                d.groupby(["periode_data", "penyebab"], as_index=False)["jumlah"].sum(),
                x="periode_data", y="jumlah", color="penyebab",
                labels={"periode_data": "Tahun", "jumlah": "Jumlah kejadian", "penyebab": "Penyebab"},
                title=f"Jumlah kebakaran per tahun dan penyebab – {SEL.title()}",
            )
            fig.update_xaxes(type="category")
            tampil(fig, 360)
        st.divider()
        st.subheader("Gambaran seluruh DKI Jakarta")

    # a. tren per tahun
    per_tahun = df_eda.groupby("periode_data")["jumlah"].sum()
    col1, col2 = st.columns(2)
    with col1:
        fig = px.line(x=per_tahun.index, y=per_tahun.values, markers=True,
                      labels={"x": "Tahun", "y": "Jumlah kejadian"},
                      title="Jumlah kebakaran per tahun (2015–2023)")
        fig.update_xaxes(dtick=1)
        tampil(fig, 360)
        st.caption(f"Tertinggi pada {per_tahun.idxmax()} ({angka(per_tahun.max())} kejadian), "
                   f"terendah pada {per_tahun.idxmin()} ({angka(per_tahun.min())} kejadian).")
    # b. per penyebab
    with col2:
        per_penyebab = df_eda.groupby("penyebab_kebakaran")["jumlah"].sum().sort_values()
        persen = (per_penyebab / per_penyebab.sum() * 100).round(1)
        fig = px.bar(x=per_penyebab.values, y=per_penyebab.index, orientation="h",
                     text=[f"{p}%" for p in persen.values],
                     labels={"x": "Jumlah kejadian", "y": ""},
                     title="Jumlah kebakaran per penyebab (2015–2023)")
        tampil(fig, 360)
        st.caption(f"Listrik adalah penyebab dominan (±{persen['LISTRIK']:.0f}% dari seluruh kejadian).")

    col3, col4 = st.columns(2)
    # c. per wilayah
    with col3:
        per_wil = df_eda.groupby("wilayah")["jumlah"].sum().sort_values()
        fig = px.bar(x=per_wil.values, y=per_wil.index, orientation="h",
                     labels={"x": "Jumlah kejadian", "y": ""},
                     title="Jumlah kebakaran per wilayah (2015–2023)")
        tampil(fig, 360)
    # d. top 10 kelurahan
    with col4:
        top10 = df_eda.groupby("kelurahan")["jumlah"].sum().nlargest(10).sort_values()
        fig = px.bar(x=top10.values, y=top10.index, orientation="h",
                     labels={"x": "Jumlah kejadian", "y": ""},
                     title="10 kelurahan dengan kebakaran terbanyak")
        if SEL in top10.index:
            fig.update_traces(marker_color=["#d62728" if k == SEL else "#636efa" for k in top10.index])
        tampil(fig, 360)

    # e. heatmap tahun x penyebab
    st.subheader("Heatmap tahun × penyebab")
    ct = df_eda.pivot_table(index="periode_data", columns="penyebab_kebakaran", values="jumlah", aggfunc="sum", fill_value=0)
    ct.index = ct.index.astype(str)
    fig = px.imshow(ct, text_auto=True, color_continuous_scale="OrRd", aspect="auto",
                    labels=dict(x="Penyebab", y="Tahun", color="Kejadian"))
    tampil(fig, 420)
    st.caption("Nama kategori berubah antartahun: KOMPOR dan LAIN (2015–2016) menjadi GAS dan LAINNYA (2017–2023); MEMBAKAR SAMPAH baru tercatat sejak 2017.")

    # f. distribusi nilai jumlah
    st.subheader("Sebaran nilai kolom jumlah")
    fig = px.histogram(df_eda, x="jumlah", nbins=21, labels={"jumlah": "Jumlah kejadian per baris data"})
    fig.update_layout(yaxis_title="Frekuensi", bargap=0.05)
    tampil(fig, 340)
    st.caption(f"Nilai per baris umumnya kecil (median {df_eda['jumlah'].median():.0f}), dengan beberapa nilai besar hingga {df_eda['jumlah'].max()}.")

    # g. heatmap kelurahan x penyebab, h. wilayah x penyebab
    urutan_kol = PENYEBAB
    kel_p = df_hm.pivot_table(index="kelurahan", columns="penyebab", values="jumlah", aggfunc="sum", fill_value=0)[urutan_kol]
    top20 = kel_p.loc[kel_p.sum(axis=1).nlargest(20).index]
    wil_p = df_hm.pivot_table(index="wilayah", columns="penyebab", values="jumlah", aggfunc="sum", fill_value=0)[urutan_kol]

    st.subheader("Heatmap jenis kebakaran × lokasi")
    h1, h2 = st.columns([3, 2])
    with h1:
        fig = px.imshow(top20, text_auto=True, color_continuous_scale="OrRd", aspect="auto",
                        labels=dict(x="Penyebab", y="Kelurahan", color="Kejadian"),
                        title="20 kelurahan dengan kebakaran terbanyak")
        tampil(fig, 640)
    with h2:
        fig = px.imshow(wil_p, text_auto=True, color_continuous_scale="OrRd", aspect="auto",
                        labels=dict(x="Penyebab", y="Wilayah", color="Kejadian"),
                        title="Per wilayah")
        tampil(fig, 400)
    st.caption("Kategori penyebab digabung sementara (KOMPOR → GAS; LAIN, LAMPU, LILIN → LAINNYA). "
               "Listrik menjadi penyebab dominan di hampir semua kelurahan, sedangkan Cakung Barat dan Pulo Gebang juga tinggi pada kebakaran akibat membakar sampah.")

# ============================================================
# TAB 3 : DATA PREPARATION
# ============================================================
with tabs[2]:
    st.header("Data Preparation")
    pb = proses_bersih()

    st.subheader("1. Pembersihan data")
    c = st.columns(4)
    c[0].metric("Baris awal", angka(pb["awal"]))
    c[1].metric("Duplikat dihapus", angka(pb["dup"]), delta=f"-{pb['dup']}", delta_color="off")
    c[2].metric("Data kosong dihapus", angka(pb["kosong"]), delta=f"-{pb['kosong']}", delta_color="off")
    c[3].metric("Baris bersih", angka(pb["bersih"]))

    st.subheader("2. Penyeragaman kategori penyebab")
    col1, col2 = st.columns([2, 3])
    with col1:
        tabel(
            pd.DataFrame(
                {
                    "Kategori asal": ["KOMPOR", "LAIN", "LAMPU", "LILIN"],
                    "Diubah menjadi": ["GAS", "LAINNYA", "LAINNYA", "LAINNYA"],
                    "Alasan": [
                        "Nama lama (2015–2016) untuk kategori yang sama",
                        "Nama lama (2015–2016) untuk kategori yang sama",
                        "Hanya muncul di 2016 dan sangat jarang",
                        "Kejadiannya sangat jarang",
                    ],
                }
            ),
            hide_index=True,
        )
    with col2:
        st.markdown("**Kategori penyebab per tahun setelah diseragamkan**")
        tabel(pd.crosstab(pb["df"]["periode_data"], pb["df"]["penyebab_kebakaran"]))
    st.caption("MEMBAKAR SAMPAH tidak tercatat pada 2015–2016 (keterbatasan data dari sumbernya).")

    st.subheader("3. Pivot: satu baris per kelurahan")
    st.markdown(
        "Jumlah kebakaran 2015–2023 dijumlahkan per kelurahan dan per penyebab. Kombinasi yang tidak tercatat diisi 0, "
        "lalu ditambahkan kolom **TOTAL**. Kelurahan Kepulauan Seribu yang tercatat di dua kecamatan otomatis dihitung "
        "sebagai satu objek karena pivot memakai nama kelurahan."
    )
    c = st.columns(3)
    c[0].metric("Jumlah kelurahan (baris)", bersih.shape[0])
    c[1].metric("Fitur untuk clustering", len(FITUR))
    c[2].metric("Data kosong setelah pivot", int(bersih.isna().sum().sum()))
    if SEL:
        st.markdown(f"**Baris kelurahan {SEL.title()}**")
        tabel(bersih.loc[[SEL]])
    else:
        tabel(bersih.head(10))
    with st.expander("Lihat statistik deskriptif seluruh kelurahan"):
        tabel(bersih[FITUR].describe().round(1))

    st.subheader("4. Pengecekan outlier")
    long_b = bersih[FITUR].melt(var_name="Fitur", value_name="Jumlah kejadian")
    fig = px.box(long_b, x="Fitur", y="Jumlah kejadian", points="outliers",
                 title="Sebaran jumlah kebakaran per kelurahan untuk setiap fitur")
    tampil(fig, 420)
    st.caption("Outlier tidak dihapus karena merupakan kelurahan dengan kebakaran sangat tinggi, yaitu kelurahan yang justru paling penting dipetakan sebagai daerah rawan.")

    st.subheader("5. Standarisasi (z-score)")
    st.markdown(
        "Skala setiap fitur berbeda jauh (rata-rata LISTRIK ±33 kejadian, ROKOK ±2). Karena K-Means menghitung jarak, "
        "fitur berangka besar akan mendominasi. Maka dipakai `StandardScaler` agar setiap fitur memiliki rata-rata 0 dan standar deviasi 1."
    )
    pilih = st.selectbox("Pilih atribut", FITUR, key="atribut_dp")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(bersih, x=pilih, nbins=30, title=f"{pilih} (asli)")
        tampil(fig, 320)
    with c2:
        fig = px.histogram(scaled, x=pilih, nbins=30, title=f"{pilih} (z-score)")
        tampil(fig, 320)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Statistik sebelum standarisasi**")
        tabel(bersih[FITUR].describe().round(2))
    with c2:
        st.markdown("**Statistik sesudah standarisasi**")
        tabel(scaled[FITUR].describe().round(2))
    if SEL:
        st.markdown(f"**Nilai {SEL.title()}: asli vs z-score**")
        tabel(pd.DataFrame({"Asli": bersih.loc[SEL, FITUR], "Z-score": scaled.loc[SEL, FITUR].round(3)}).T)

    st.subheader("6. Data hasil preparation")
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Unduh data_kelurahan_bersih.csv", bersih.to_csv().encode("utf-8"),
                       file_name="data_kelurahan_bersih.csv", mime="text/csv")
    d2.download_button("⬇️ Unduh data_kelurahan_scaled.csv", scaled.to_csv().encode("utf-8"),
                       file_name="data_kelurahan_scaled.csv", mime="text/csv")

# ============================================================
# TAB 4 : MODELING
# ============================================================
with tabs[3]:
    st.header("Modeling K-Means Clustering")
    st.markdown(
        f"Data masukan: **{scaled.shape[0]} kelurahan × {len(FITUR)} fitur** hasil standarisasi "
        f"({', '.join(FITUR)}). Karena *clustering* tidak memiliki label, hanya fitur X yang digunakan. "
        "Parameter: `random_state=42` agar hasil selalu sama dan `n_init=10` (K-Means dicoba 10 kali dengan titik awal berbeda)."
    )

    hk = hitung_k()
    st.subheader("1. Mencoba K = 2 sampai 10")
    tampil_k = hk.copy()
    tampil_k["SSE"] = tampil_k["SSE"].map(lambda v: f"{v:.1f}")
    tampil_k["Silhouette"] = tampil_k["Silhouette"].map(lambda v: f"{v:.3f}")
    tampil_k["Penurunan SSE"] = tampil_k["Penurunan SSE"].map(lambda v: "–" if pd.isna(v) else f"{v:.1f}")
    tampil_k["Dipilih"] = np.where(tampil_k["K"] == K_TERPILIH, "✅", "")
    tabel(tampil_k, hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.line(hk, x="K", y="SSE", markers=True, title="Elbow Method – SSE untuk setiap K")
        fig.add_vline(x=K_TERPILIH, line_dash="dash", line_color="#d62728", annotation_text=f"K = {K_TERPILIH}")
        fig.update_xaxes(dtick=1)
        tampil(fig, 360)
    with col2:
        fig = px.line(hk, x="K", y="Silhouette", markers=True, title="Silhouette Score untuk setiap K")
        fig.add_vline(x=K_TERPILIH, line_dash="dash", line_color="#d62728", annotation_text=f"K = {K_TERPILIH}")
        fig.update_xaxes(dtick=1)
        tampil(fig, 360)

    st.subheader("2. Menentukan jumlah cluster (K)")
    st.info(
        f"""
**Elbow Method:** penurunan SSE terbesar terjadi dari K=2 ke K=3 (±{hk.loc[hk.K==3, 'Penurunan SSE'].iloc[0]:.0f}), lalu K=3 ke K=4 (±{hk.loc[hk.K==4, 'Penurunan SSE'].iloc[0]:.0f}).
Setelah K=4 penurunannya melandai, sehingga siku terlihat di sekitar K=3.

**Silhouette Score:** tertinggi pada K=2 ({hk.loc[hk.K==2, 'Silhouette'].iloc[0]:.2f}), tetapi K=2 hanya membagi kelurahan menjadi rawan dan tidak rawan sehingga tingkat menengah tidak terlihat.
Di antara K ≥ 3, nilai tertinggi ada pada K=3 ({hk.loc[hk.K==3, 'Silhouette'].iloc[0]:.2f}).

**Keputusan: K = 3**, karena berada di sekitar siku Elbow, memiliki Silhouette tertinggi di antara K ≥ 3, dan sesuai tujuan penelitian yaitu tiga tingkat rawan (rendah, sedang, tinggi).
"""
    )

    st.subheader("3. Model final (K = 3) dan centroid")
    cent = hasil.groupby("CLUSTER")[FITUR].mean().round(1)
    cent["JUMLAH_KELURAHAN"] = hasil["CLUSTER"].value_counts().sort_index()
    cent.insert(0, "TINGKAT_RAWAN", hasil.groupby("CLUSTER")["TINGKAT_RAWAN"].first())
    st.caption("Centroid ditampilkan dalam skala asli (jumlah kejadian 2015–2023). Nomor cluster hanya penanda; arti rendah/sedang/tinggi ditentukan dari rata-rata TOTAL.")
    tabel(cent)

    if SEL:
        st.subheader(f"Posisi {SEL.title()} terhadap centroid")
        cent_z = scaled[FITUR].groupby(hasil["CLUSTER"]).mean()
        jarak = pd.Series(np.linalg.norm(cent_z.values - scaled.loc[SEL, FITUR].values.astype(float), axis=1),
                          index=cent_z.index, name="Jarak ke centroid (z-score)").round(3)
        jr = jarak.to_frame()
        jr["TINGKAT_RAWAN"] = hasil.groupby("CLUSTER")["TINGKAT_RAWAN"].first()
        tabel(jr)
        st.caption(f"{SEL.title()} masuk cluster {int(hasil.loc[SEL, 'CLUSTER'])} ({hasil.loc[SEL, 'TINGKAT_RAWAN']}) karena jaraknya paling kecil ke centroid tersebut.")

# ============================================================
# TAB 5 : EVALUATION
# ============================================================
with tabs[4]:
    st.header("Evaluation")
    X = scaled[FITUR]
    sil = silhouette_score(X, hasil["CLUSTER"])
    dbi = davies_bouldin_score(X, hasil["CLUSTER"])

    st.subheader("1. Evaluasi kuantitatif")
    c = st.columns(3)
    c[0].metric("Jumlah cluster (K)", K_TERPILIH)
    c[1].metric("Silhouette Score", f"{sil:.3f}", help="Rentang −1 sampai 1. Semakin mendekati 1 semakin baik.")
    c[2].metric("Davies-Bouldin Index", f"{dbi:.3f}", help="Semakin kecil semakin baik.")
    st.info(
        f"Silhouette Score bernilai positif (±{sil:.2f}), artinya kelurahan secara umum lebih dekat ke cluster-nya sendiri. "
        "Nilainya tidak terlalu tinggi karena tingkat kerawanan bersifat bertingkat (tidak ada batas tegas antara rawan sedang dan tinggi), "
        f"sehingga sebagian kelurahan berada di dekat perbatasan. DBI ±{dbi:.2f} menunjukkan cluster cukup terpisah."
    )

    st.subheader("2. Label tingkat rawan dan profil cluster")
    st.caption("Cluster diurutkan berdasarkan rata-rata TOTAL kebakaran: terkecil = Rendah, tengah = Sedang, terbesar = Tinggi.")
    profil = hasil.groupby("TINGKAT_RAWAN")[FITUR].mean().round(1).reindex(URUTAN)
    profil["TOTAL_MIN"] = hasil.groupby("TINGKAT_RAWAN")["TOTAL"].min()
    profil["TOTAL_MAX"] = hasil.groupby("TINGKAT_RAWAN")["TOTAL"].max()
    profil["JUMLAH_KELURAHAN"] = hasil["TINGKAT_RAWAN"].value_counts()
    tabel(profil)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.imshow(profil[PENYEBAB], text_auto=".1f", color_continuous_scale="OrRd", aspect="auto",
                        labels=dict(x="Penyebab", y="Tingkat rawan", color="Rata-rata"),
                        title="Rata-rata kejadian per kelurahan")
        tampil(fig, 330)
    with col2:
        jml = hasil.groupby("TINGKAT_RAWAN")[PENYEBAB].sum().reindex(URUTAN)
        prop = (jml.div(jml.sum(axis=1), axis=0) * 100).round(1)
        fig = px.bar(prop.reset_index().melt(id_vars="TINGKAT_RAWAN", var_name="Penyebab", value_name="Persen"),
                     x="TINGKAT_RAWAN", y="Persen", color="Penyebab", barmode="stack",
                     category_orders={"TINGKAT_RAWAN": URUTAN},
                     labels={"TINGKAT_RAWAN": "Tingkat rawan", "Persen": "Persentase (%)"},
                     title="Proporsi penyebab kebakaran (%)")
        tampil(fig, 330)

    st.subheader("3. Visualisasi hasil clustering")
    plot = hasil.reset_index()
    pca_df, var = hitung_pca()
    pca_plot = pca_df.join(hasil["TINGKAT_RAWAN"]).reset_index()

    def sorot(fig, df, x, y):
        """Tandai kelurahan terpilih dengan bintang hitam."""
        if SEL and SEL in df["kelurahan"].values:
            p = df[df["kelurahan"] == SEL].iloc[0]
            fig.add_trace(go.Scatter(x=[p[x]], y=[p[y]], mode="markers+text", text=[SEL.title()], textposition="top center",
                                     marker=dict(symbol="star", size=18, color="black", line=dict(width=1, color="white")),
                                     name="Kelurahan terpilih", showlegend=True))

    col1, col2 = st.columns(2)
    with col1:
        fig = px.scatter(plot, x="TOTAL", y="LISTRIK", color="TINGKAT_RAWAN", hover_name="kelurahan",
                         color_discrete_map=WARNA, category_orders={"TINGKAT_RAWAN": URUTAN},
                         labels={"TOTAL": "Total kebakaran 2015–2023", "LISTRIK": "Kebakaran akibat listrik", "TINGKAT_RAWAN": "Tingkat rawan"},
                         title="Total kebakaran vs kebakaran listrik")
        sorot(fig, plot, "TOTAL", "LISTRIK")
        tampil(fig, 440)
    with col2:
        fig = px.scatter(pca_plot, x="PC1", y="PC2", color="TINGKAT_RAWAN", hover_name="kelurahan",
                         color_discrete_map=WARNA, category_orders={"TINGKAT_RAWAN": URUTAN},
                         labels={"TINGKAT_RAWAN": "Tingkat rawan"},
                         title="Visualisasi cluster dengan PCA (2 komponen)")
        sorot(fig, pca_plot, "PC1", "PC2")
        tampil(fig, 440)
    st.caption(f"PCA meringkas {len(FITUR)} fitur menjadi 2 komponen; PC1 + PC2 menjelaskan {var*100:.1f}% variansi data.")

    st.subheader("4. Sebaran cluster per wilayah")
    sil_w = pd.crosstab(hasil["WILAYAH"], hasil["TINGKAT_RAWAN"], margins=True, margins_name="Total")[URUTAN + ["Total"]]
    col1, col2 = st.columns([2, 3])
    with col1:
        tabel(sil_w)
    with col2:
        gw = pd.crosstab(hasil["WILAYAH"], hasil["TINGKAT_RAWAN"])[URUTAN].reset_index().melt(id_vars="WILAYAH", var_name="Tingkat rawan", value_name="Jumlah kelurahan")
        fig = px.bar(gw, x="WILAYAH", y="Jumlah kelurahan", color="Tingkat rawan", barmode="group",
                     color_discrete_map=WARNA, category_orders={"Tingkat rawan": URUTAN},
                     labels={"WILAYAH": "Wilayah"}, title="Jumlah kelurahan per tingkat rawan di tiap wilayah")
        tampil(fig, 330)

    st.subheader("5. Daftar kelurahan per tingkat rawan")
    tingkat = st.radio("Pilih tingkat rawan", URUTAN, index=2, horizontal=True)
    semua = st.toggle("Tampilkan seluruh kelurahan pada tingkat ini", value=(tingkat == "Tinggi"))
    dd = hasil[hasil["TINGKAT_RAWAN"] == tingkat].sort_values("TOTAL", ascending=False)[["WILAYAH"] + FITUR]
    st.caption(f"{len(dd)} kelurahan dengan tingkat rawan {tingkat}" + ("" if semua else " (10 teratas berdasarkan TOTAL)"))
    tabel(dd if semua else dd.head(10))
    st.download_button("⬇️ Unduh hasil_clustering.csv", hasil.to_csv().encode("utf-8"),
                       file_name="hasil_clustering.csv", mime="text/csv")

# ============================================================
# TAB 6 : INTERPRETASI & REKOMENDASI
# ============================================================
with tabs[5]:
    st.header("Interpretasi Hasil dan Rekomendasi")
    total_all = hasil["TOTAL"].sum()
    n_tinggi = int((hasil["TINGKAT_RAWAN"] == "Tinggi").sum())
    share_kel = n_tinggi / len(hasil) * 100
    share_kej = hasil.loc[hasil["TINGKAT_RAWAN"] == "Tinggi", "TOTAL"].sum() / total_all * 100
    jml = hasil.groupby("TINGKAT_RAWAN")[PENYEBAB].sum().reindex(URUTAN)
    prop = (jml.div(jml.sum(axis=1), axis=0) * 100)
    rata = hasil.groupby("TINGKAT_RAWAN")["TOTAL"].mean().reindex(URUTAN)
    jumlah = hasil["TINGKAT_RAWAN"].value_counts().reindex(URUTAN)

    st.subheader("Karakteristik setiap tingkat rawan")
    ringkas = pd.DataFrame(
        {
            "Tingkat rawan": URUTAN,
            "Jumlah kelurahan": [int(jumlah[t]) for t in URUTAN],
            "Rata-rata total kebakaran": [f"±{rata[t]:.0f}" for t in URUTAN],
            "Ciri utama": [
                f"Kebakaran sedikit, didominasi listrik (±{prop.loc['Rendah','LISTRIK']:.0f}%)",
                f"Didominasi listrik (±{prop.loc['Sedang','LISTRIK']:.0f}%), penyebab lain relatif kecil",
                f"Banyak penyebab sekaligus: listrik tetap terbesar (±{prop.loc['Tinggi','LISTRIK']:.0f}%), "
                f"tetapi porsi membakar sampah (±{prop.loc['Tinggi','MEMBAKAR SAMPAH']:.0f}%), rokok, dan lainnya lebih tinggi",
            ],
        }
    )
    tabel(ringkas, hide_index=True)

    st.subheader("Temuan utama")
    kel_pt = hasil.loc[["PULAU TIDUNG", "LEBAK BULUS"]] if {"PULAU TIDUNG", "LEBAK BULUS"} <= set(hasil.index) else None
    pt_wil = hasil[hasil["TINGKAT_RAWAN"] == "Tinggi"]["WILAYAH"].value_counts()
    st.markdown(
        f"""
- Kelurahan rawan **Tinggi** hanya {n_tinggi} kelurahan (±{share_kel:.0f}%), tetapi menyumbang ±{share_kej:.0f}% dari seluruh kejadian kebakaran 2015–2023.
  Contohnya {', '.join(h.title() for h in hasil[hasil['TINGKAT_RAWAN']=='Tinggi'].nlargest(4, 'TOTAL').index)}.
- Listrik menjadi penyebab terbanyak di semua tingkat rawan, sehingga pencegahan korsleting listrik relevan untuk seluruh kelurahan.
- K-Means mengelompokkan berdasarkan **pola seluruh penyebab**, bukan hanya total.
  Contohnya Lebak Bulus (total {int(hasil.loc['LEBAK BULUS','TOTAL'])}, hampir seluruhnya listrik) masuk cluster {hasil.loc['LEBAK BULUS','TINGKAT_RAWAN']},
  sedangkan Pulau Tidung (total {int(hasil.loc['PULAU TIDUNG','TOTAL'])}, didominasi rokok dan membakar sampah) masuk cluster {hasil.loc['PULAU TIDUNG','TINGKAT_RAWAN']}.
- Jakarta Pusat tidak memiliki kelurahan rawan Tinggi, sedangkan kelurahan rawan Tinggi paling banyak berada di {pt_wil.index[0].title()} dan {pt_wil.index[1].title()}.
"""
    )

    st.subheader("Rekomendasi strategi pencegahan")
    cols = st.columns(3)
    ikon = {"Tinggi": "🔴", "Sedang": "🟠", "Rendah": "🟢"}
    for col, t in zip(cols, ["Tinggi", "Sedang", "Rendah"]):
        with col, st.container(border=True):
            st.markdown(f"#### {ikon[t]} Rawan {t}")
            st.caption(f"{int(jumlah[t])} kelurahan")
            for item in REKOMENDASI[t]:
                st.markdown(f"- {item}")

    st.subheader("Cek rekomendasi per kelurahan")
    if SEL:
        r = hasil.loc[SEL]
        dom = r[PENYEBAB].astype(float).idxmax()
        pangsa = r[dom] / r["TOTAL"] * 100
        with st.container(border=True):
            st.markdown(f"### {SEL.title()} — {r['WILAYAH'].title()}")
            c = st.columns(4)
            c[0].metric("Tingkat rawan", r["TINGKAT_RAWAN"])
            c[1].metric("Total kejadian 2015–2023", angka(r["TOTAL"]))
            c[2].metric("Penyebab dominan", dom.title())
            c[3].metric("Porsi penyebab dominan", f"{pangsa:.0f}%")
            fig = px.bar(x=PENYEBAB, y=[r[p] for p in PENYEBAB], labels={"x": "Penyebab", "y": "Jumlah kejadian"},
                         title=f"Rincian penyebab kebakaran – {SEL.title()}")
            tampil(fig, 300)
            st.markdown("**Rekomendasi:**")
            for item in REKOMENDASI[r["TINGKAT_RAWAN"]]:
                st.markdown(f"- {item}")
    else:
        st.info("Pilih satu kelurahan pada filter di sidebar untuk melihat tingkat rawan, penyebab dominan, dan rekomendasinya.")

    st.caption("Hasil ini menggambarkan pola kerawanan berdasarkan data historis 2015–2023, bukan prediksi kejadian di masa depan.")
