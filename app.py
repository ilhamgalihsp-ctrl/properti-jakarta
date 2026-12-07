"""
Rekomendasi Pemilihan Tanah/Properti di Jakarta dengan Association Rules
Versi deployment (Streamlit) dari notebook ProjectAkhir_Dataanalisis_Kelompok5.ipynb
Alur: CRISP-DM -> Deployment. Parameter aturan mengikuti hasil tuning di notebook.
"""
import glob
import os
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from mlxtend.frequent_patterns import association_rules, fpgrowth
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Rekomendasi Properti Jakarta", page_icon="🏠", layout="wide")

# ----------------------------------------------------------------------------
# KONSTANTA (sama dengan notebook)
# ----------------------------------------------------------------------------
LAB = ["Murah", "Sedang", "Mahal"]
WARNA = {"Murah": "#4CAF50", "Sedang": "#FFC107", "Mahal": "#E53935"}
PETA_KOLOM = {"price": "harga", "district": "kawasan", "city": "kota", "bed_rooms": "kt",
              "bath_rooms": "km", "carport": "carport", "land_area": "lt", "building_area": "lb"}
BATAS_BAWAH_M2 = 3_000_000          # Rp/m2, di bawah ini dianggap salah input
TOP_KAWASAN = 12
BEST_SUP, BEST_CONF, BEST_ML = 0.01, 0.4, 4   # hasil tuning CV di notebook (bagian 5.3)

BIN_LT, LBL_LT = [0, 60, 100, 200, 400, np.inf], ["<=60m2", "61-100m2", "101-200m2", "201-400m2", ">400m2"]
BIN_LB, LBL_LB = [-1, 60, 120, 250, np.inf], ["<=60m2", "61-120m2", "121-250m2", ">250m2"]
BIN_K, LBL_K = [-1, 0, 2, 4, np.inf], ["0", "1-2", "3-4", "5+"]
BIN_CP, LBL_CP = [-1, 0, 1, np.inf], ["Tanpa", "1", "2+"]

ORDE_ITEM = ["Kota", "Kawasan", "Jenis", "LuasTanah", "LuasBangunan", "KamarTidur", "KamarMandi", "Carport"]


# ----------------------------------------------------------------------------
# FUNGSI BANTU: bahasa awam & format
# ----------------------------------------------------------------------------
def awam_item(it):
    k, v = it.split("=", 1)
    luas = v.replace("<=", "maks. ").replace(">", "di atas ").replace("m2", " m²")
    if k == "Kota":
        return f"berlokasi di {v}"
    if k == "Kawasan":
        return f"berlokasi di kawasan {v}"
    if k == "Jenis":
        return "berupa lahan/kavling" if v == "Lahan" else "berupa rumah"
    if k == "LuasTanah":
        return f"luas tanah {luas}"
    if k == "LuasBangunan":
        return f"luas bangunan {luas}"
    if k in ("KamarTidur", "KamarMandi"):
        nm = "kamar tidur" if k == "KamarTidur" else "kamar mandi"
        return f"tanpa {nm}" if v == "0" else (f"{v[:-1]} {nm} atau lebih" if v.endswith("+") else f"{v} {nm}")
    if k == "Carport":
        return "tanpa carport" if v == "Tanpa" else ("carport 2 mobil atau lebih" if v == "2+" else f"carport {v} mobil")
    return f"{k} {v}"


def awam_set(s):
    urut = sorted(s, key=lambda i: (ORDE_ITEM.index(i.split("=")[0]) if i.split("=")[0] in ORDE_ITEM else 99, i))
    return ", ".join(awam_item(i) for i in urut)


def kalimat_aturan(ant, kelas, conf=None, lift=None):
    teks = f"JIKA rumah {awam_set(ant)}, MAKA harga cenderung {kelas.upper()}"
    if conf is not None:
        teks += f" (keyakinan {conf:.0%}, lift {lift:.2f}×)"
    return teks


def fmt_rp(x):
    if x >= 1e9:
        return f"Rp {x / 1e9:,.2f} miliar".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"Rp {x / 1e6:,.0f} juta".replace(",", ".")


def kat(v, bins, labels):
    return str(pd.cut([v], bins=bins, labels=labels)[0])


# ----------------------------------------------------------------------------
# DATA: muat, bersihkan, diskretisasi (notebook bagian 2-3)
# ----------------------------------------------------------------------------
def cari_file():
    for k in ["jakarta_house.csv", os.path.join("data", "jakarta_house.csv")]:
        if os.path.exists(k):
            return k
    hit = glob.glob("**/jakarta_house*.csv", recursive=True)
    return hit[0] if hit else None


@st.cache_data(show_spinner="Memuat dataset...")
def baca_csv(path):
    return pd.read_csv(path)


def muat_raw():
    path = cari_file()
    if path:
        return baca_csv(path)
    st.warning("File `jakarta_house.csv` tidak ditemukan di folder aplikasi. "
               "Unggah file dari Kaggle (abiyyurasyiq/jakarta-house-price-dataset) di bawah ini.")
    up = st.file_uploader("Unggah jakarta_house.csv", type="csv")
    if up is None:
        st.stop()
    return pd.read_csv(up)


@st.cache_data(show_spinner="Menyiapkan data (cleaning + diskretisasi)...")
def siapkan_data(raw):
    kurang = [c for c in PETA_KOLOM if c not in raw.columns]
    if kurang:
        raise ValueError(f"Kolom tidak ditemukan di CSV: {kurang}")
    df = raw.rename(columns=PETA_KOLOM)[list(PETA_KOLOM.values())].copy()
    n_raw = len(df)
    d = df.drop_duplicates().dropna(subset=["harga", "kt", "km", "carport", "lt", "lb"]).copy()
    d = d[d["kota"].str.contains("Jakarta", case=False, na=False)]
    d = d[(d["harga"] > 0) & (d["lt"] >= 20) & (d["lb"] >= 0)]
    d["harga_m2"] = d["harga"] / d["lt"]
    n_bersih = len(d)
    q1, q3 = d["harga_m2"].quantile([.25, .75])
    iqr = q3 - q1
    d = d[d["harga_m2"].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr) & (d["harga_m2"] >= BATAS_BAWAH_M2)].reset_index(drop=True)

    d["Harga"] = pd.qcut(d["harga_m2"], 3, labels=LAB)
    d["LuasTanah"] = pd.cut(d["lt"], BIN_LT, labels=LBL_LT)
    d["LuasBangunan"] = pd.cut(d["lb"], BIN_LB, labels=LBL_LB)
    d["KamarTidur"] = pd.cut(d["kt"], BIN_K, labels=LBL_K)
    d["KamarMandi"] = pd.cut(d["km"], BIN_K, labels=LBL_K)
    d["Carport"] = pd.cut(d["carport"], BIN_CP, labels=LBL_CP)
    d["Kota"] = d["kota"]
    top = d["kawasan"].value_counts().head(TOP_KAWASAN).index
    d["Kawasan"] = d["kawasan"].where(d["kawasan"].isin(top))

    lahan = (d["kt"] == 0) & (d["km"] == 0)
    item_cols = ["Kota", "Kawasan", "LuasTanah", "LuasBangunan", "KamarTidur", "KamarMandi", "Carport"]
    if 0.01 <= lahan.mean() <= 0.99:
        d["Jenis"] = np.where(lahan, "Lahan", "Rumah")
        item_cols.append("Jenis")

    g = d.groupby("Harga", observed=True)["harga_m2"].agg(["min", "max"])
    meta = dict(n_raw=n_raw, n_bersih=n_bersih, n_final=len(d), top_kawasan=list(top), item_cols=item_cols,
                batas=g, murah_max=float(g.loc["Murah", "max"]), sedang_max=float(g.loc["Sedang", "max"]))
    return d, meta


# ----------------------------------------------------------------------------
# MODEL: association rules (notebook bagian 5.1, 5.4)
# ----------------------------------------------------------------------------
def onehot(x):
    return pd.get_dummies(x, prefix_sep="=").astype(bool)


def split_data(d, item_cols):
    items = d[item_cols + ["Harga"]].astype("object")
    train_i, test_i = train_test_split(items, test_size=0.2, random_state=42, stratify=items["Harga"].astype(str))
    X_train = onehot(train_i)
    X_test = onehot(test_i).reindex(columns=X_train.columns, fill_value=False)
    y_train = np.array(train_i["Harga"].astype(str).tolist(), dtype=object)
    y_test = np.array(test_i["Harga"].astype(str).tolist(), dtype=object)
    fcols = [c for c in X_train.columns if not c.startswith("Harga=")]
    return X_train, X_test, y_train, y_test, fcols


def hitung_aturan(fi, conf, n):
    try:                                  # mlxtend >= 0.24 meminta num_itemsets
        return association_rules(fi, num_itemsets=n, metric="confidence", min_threshold=conf)
    except TypeError:
        return association_rules(fi, metric="confidence", min_threshold=conf)


def filter_harga(r):
    r = r[r["lift"] > 1]
    r = r[r["consequents"].apply(lambda x: len(x) == 1 and next(iter(x)).startswith("Harga="))]
    return r[r["antecedents"].apply(lambda x: not any(i.startswith("Harga=") for i in x))]


def buat_rp(r, maks=1500):
    r = r.copy()
    r["skor"] = r["confidence"] * r["lift"]
    r = r.sort_values("skor", ascending=False).head(maks)
    return [(set(a), next(iter(c)).split("=")[1]) for a, c in zip(r["antecedents"], r["consequents"])]


def prediksi_vec(rp_list, X, default):
    pos = {c: i for i, c in enumerate(X.columns)}
    A = X.values
    pred = np.full(len(X), default, dtype=object)
    belum = np.ones(len(X), bool)
    for ant, kelas in rp_list:
        if any(a not in pos for a in ant):
            continue
        m = A[:, [pos[a] for a in ant]].all(axis=1) & belum
        pred[m] = kelas
        belum &= ~m
        if not belum.any():
            break
    return pred


@st.cache_data(show_spinner="Menambang aturan asosiasi (FP-Growth)...")
def latih(d, item_cols):
    X_train, X_test, y_train, y_test, fcols = split_data(d, item_cols)
    mayoritas = pd.Series(y_train).mode()[0]
    t0 = time.perf_counter()
    fi = fpgrowth(X_train, min_support=BEST_SUP, use_colnames=True, max_len=BEST_ML)
    r = filter_harga(hitung_aturan(fi, BEST_CONF, len(X_train)))
    r = r.sort_values(["lift", "confidence"], ascending=False).copy()
    rp = buat_rp(r)
    t_latih = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_pred = prediksi_vec(rp, X_test, mayoritas)
    t_pred = time.perf_counter() - t0

    r["kelas"] = r["consequents"].apply(lambda c: next(iter(c)).split("=")[1])
    r["skor"] = r["confidence"] * r["lift"]
    r["aturan"] = [kalimat_aturan(a, k) for a, k in zip(r["antecedents"], r["kelas"])]
    r["jumlah_syarat"] = r["antecedents"].apply(len)
    r = r[["antecedents", "kelas", "support", "confidence", "lift", "skor", "aturan", "jumlah_syarat"]].reset_index(drop=True)

    lift_murah = {}                        # kawasan -> lift aturan terkuat menuju Murah
    for a, k, lf in zip(r["antecedents"], r["kelas"], r["lift"]):
        if k != "Murah":
            continue
        for it in a:
            if it.startswith("Kawasan="):
                kaw = it.split("=", 1)[1]
                lift_murah[kaw] = max(lift_murah.get(kaw, 0), lf)

    return dict(rules=r, rp=rp, mayoritas=mayoritas, n_itemset=len(fi), y_test=y_test, y_pred=y_pred,
                t_latih=t_latih, t_pred=t_pred, lift_murah=lift_murah, n_train=len(X_train), n_test=len(X_test))


@st.cache_data(show_spinner="Menghitung evaluasi model pembanding...")
def evaluasi(d, item_cols):
    m = latih(d, item_cols)
    X_train, X_test, y_train, y_test, fcols = split_data(d, item_cols)
    baris = []

    def catat(nama, kel, yp, tl, tp):
        baris.append(dict(Model=nama, Kelompok=kel, Akurasi=accuracy_score(y_test, yp),
                          F1_macro=f1_score(y_test, yp, average="macro"), Waktu_latih_dtk=tl, Waktu_prediksi_dtk=tp))

    catat("Tebak kategori terbanyak (pembanding)", "Baseline", [m["mayoritas"]] * len(y_test), 0.0, 0.0)
    catat("Aturan JIKA-MAKA (sudah disetel)", "Association Rules", m["y_pred"], m["t_latih"], m["t_pred"])
    for nama, model in [("Pohon keputusan (sederhana)", DecisionTreeClassifier(max_depth=5, random_state=42)),
                        ("Hutan acak (pengaturan awal)", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))]:
        t = time.perf_counter(); model.fit(X_train[fcols], y_train); tl = time.perf_counter() - t
        t = time.perf_counter(); yp = model.predict(X_test[fcols]); tp = time.perf_counter() - t
        catat(nama, "Baseline", yp, tl, tp)
    tabel = pd.DataFrame(baris).sort_values("F1_macro", ascending=False).reset_index(drop=True)
    cm = pd.DataFrame(confusion_matrix(y_test, m["y_pred"], labels=LAB),
                      index=["Aktual " + l for l in LAB], columns=["Prediksi " + l for l in LAB])
    lap = pd.DataFrame(classification_report(y_test, m["y_pred"], labels=LAB, output_dict=True, zero_division=0)).T
    return tabel, cm, lap


# ----------------------------------------------------------------------------
# REKOMENDASI KAWASAN (notebook bagian 8.1)
# ----------------------------------------------------------------------------
def rekomendasi(d, lift_murah, anggaran_miliar, luas, toleransi, min_listing, min_cocok, top_n):
    kunci = ["kota", "kawasan"]
    luas_ok = d["lt"].between(luas * (1 - toleransi), luas * (1 + toleransi))
    cocok = luas_ok & (d["harga"] <= anggaran_miliar * 1e9)
    g = d.groupby(kunci).agg(listing=("harga", "size"),
                             median_harga_m2_juta=("harga_m2", lambda s: s.median() / 1e6),
                             pct_kategori_murah=("Harga", lambda s: (s == "Murah").mean() * 100))
    g["listing_luas_sesuai"] = d[luas_ok].groupby(kunci).size()
    g["listing_cocok"] = d[cocok].groupby(kunci).size()
    g[["listing_luas_sesuai", "listing_cocok"]] = g[["listing_luas_sesuai", "listing_cocok"]].fillna(0).astype(int)
    g["pct_cocok_anggaran"] = 100 * g["listing_cocok"] / g["listing_luas_sesuai"].replace(0, np.nan)
    g["lift_aturan_murah"] = [lift_murah.get(k, np.nan) for k in g.index.get_level_values("kawasan")]
    g = g[(g["listing"] >= min_listing) & (g["listing_cocok"] >= min_cocok)]
    return g.sort_values(["pct_cocok_anggaran", "listing_cocok"], ascending=False).head(top_n).round(2).reset_index()


# ----------------------------------------------------------------------------
# TAMPILAN
# ----------------------------------------------------------------------------
def kartu_hasil(kelas, judul):
    st.markdown(
        f"""<div style="background:{WARNA[kelas]}22;border-left:8px solid {WARNA[kelas]};padding:18px 22px;border-radius:8px;">
        <div style="font-size:0.95rem;color:#555;">{judul}</div>
        <div style="font-size:2.2rem;font-weight:700;color:{WARNA[kelas]};">{kelas.upper()}</div></div>""",
        unsafe_allow_html=True)


def halaman_ringkasan(d, meta, m, ev):
    st.title("🏠 Rekomendasi Pemilihan Tanah/Properti di Jakarta")
    st.caption("Association Rules (FP-Growth) · Kerangka kerja CRISP-DM · Dataset: Jakarta House Price (Kaggle, abiyyurasyiq)")
    st.markdown("Aplikasi ini mengubah hasil analisis di notebook menjadi alat yang bisa dipakai calon pembeli: "
                "**memprediksi kategori harga per m²** (Murah / Sedang / Mahal), **menelusuri aturan JIKA-MAKA**, "
                "dan **merekomendasikan kawasan** sesuai anggaran dan kebutuhan luas tanah.")
    c = st.columns(5)
    c[0].metric("Baris data awal", f"{meta['n_raw']:,}")
    c[1].metric("Setelah cleaning", f"{meta['n_bersih']:,}")
    c[2].metric("Setelah buang outlier", f"{meta['n_final']:,}")
    c[3].metric("Aturan menuju harga", f"{len(m['rules']):,}")
    f1_ar = ev.loc[ev["Model"] == "Aturan JIKA-MAKA (sudah disetel)", "F1_macro"].iloc[0]
    c[4].metric("F1-macro aturan (uji)", f"{f1_ar:.3f}")

    st.subheader("Batas kategori harga per m² (dibagi tiga sama banyak / tertil)")
    b = meta["batas"].reindex(LAB)
    tabel = pd.DataFrame({"Kategori": LAB, "Dari (juta Rp/m²)": (b["min"] / 1e6).round(2).values,
                          "Sampai (juta Rp/m²)": (b["max"] / 1e6).round(2).values,
                          "Jumlah listing": d["Harga"].value_counts().reindex(LAB).values})
    st.dataframe(tabel, hide_index=True, width="stretch")

    st.subheader("Cara memakai")
    st.markdown("""
1. **Prediksi Harga** — isi ciri properti, aplikasi menebak kategori harga dan menampilkan aturan yang mendasarinya.
2. **Rekomendasi Kawasan** — isi anggaran dan luas tanah, aplikasi mengurutkan kawasan yang paling banyak punya listing sesuai.
3. **Jelajah Aturan** — telusuri semua aturan JIKA-MAKA beserta support, confidence, dan lift.
4. **Eksplorasi Data** dan **Evaluasi Model** — grafik EDA dan perbandingan ketepatan/waktu model.
""")


def halaman_eda(d):
    st.header("📊 Eksplorasi Data (EDA)")
    t = st.tabs(["Harga per m²", "Per Kota", "Kawasan", "Luas & Fasilitas", "Korelasi"])
    dd = d.assign(harga_m2_juta=d["harga_m2"] / 1e6)

    with t[0]:
        fig = px.histogram(dd, x="harga_m2_juta", nbins=40, marginal="box", color_discrete_sequence=["#2E86AB"],
                           labels={"harga_m2_juta": "Juta Rp/m²"}, title="Distribusi Harga per m² Lahan")
        st.plotly_chart(fig, width="stretch")
    with t[1]:
        med = dd.groupby("Kota")["harga_m2_juta"].median().sort_values()
        st.plotly_chart(px.bar(med, orientation="h", labels={"value": "Median juta Rp/m²", "Kota": ""},
                               title="Median Harga per m² per Kota", color_discrete_sequence=["#F18F01"]).update_layout(showlegend=False),
                        width="stretch")
        st.plotly_chart(px.box(dd, x="Kota", y="harga_m2_juta", color="Kota", title="Sebaran Harga per m² per Kota",
                               labels={"harga_m2_juta": "Juta Rp/m²"}).update_layout(showlegend=False), width="stretch")
        prop = pd.crosstab(d["Kota"], d["Harga"], normalize="index")[LAB] * 100
        st.plotly_chart(px.bar(prop, barmode="stack", color_discrete_map=WARNA, labels={"value": "%", "Kota": ""},
                               title="Proporsi Kategori Harga per Kota (%)"), width="stretch")
    with t[2]:
        g = d.groupby("kawasan")["harga_m2"].agg(["median", "size"])
        g = g[g["size"] >= 20].sort_values("median")
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.bar(g["median"].tail(10) / 1e6, orientation="h", color_discrete_sequence=[WARNA["Mahal"]],
                               title="10 Kawasan Termahal (median juta Rp/m²)", labels={"value": "juta Rp/m²", "kawasan": ""})
                        .update_layout(showlegend=False), width="stretch")
        c2.plotly_chart(px.bar(g["median"].head(10) / 1e6, orientation="h", color_discrete_sequence=[WARNA["Murah"]],
                               title="10 Kawasan Termurah (median juta Rp/m²)", labels={"value": "juta Rp/m²", "kawasan": ""})
                        .update_layout(showlegend=False), width="stretch")
        st.caption(f"Minimal 20 listing per kawasan. Rasio kawasan termahal vs termurah: **{g['median'].iloc[-1] / g['median'].iloc[0]:.1f}×**")
    with t[3]:
        st.plotly_chart(px.histogram(d, x="LuasTanah", color="Harga", barmode="group", color_discrete_map=WARNA,
                                     category_orders={"Harga": LAB, "LuasTanah": LBL_LT}, title="Kategori Harga menurut Luas Tanah"),
                        width="stretch")
        st.plotly_chart(px.histogram(d, x="Carport", color="Harga", barmode="group", color_discrete_map=WARNA,
                                     category_orders={"Harga": LAB, "Carport": LBL_CP}, title="Kategori Harga menurut Carport"),
                        width="stretch")
        p1 = d.pivot_table(index="Kota", columns="LuasTanah", values="harga_m2", aggfunc="median", observed=False) / 1e6
        st.plotly_chart(px.imshow(p1.round(1), text_auto=True, color_continuous_scale="YlOrRd", aspect="auto",
                                  title="Median Harga/m² (juta Rp): Kota × Luas Tanah"), width="stretch")
    with t[4]:
        kor = d[["kt", "km", "carport", "lt", "lb", "harga_m2", "harga"]].corr(method="spearman")[["harga_m2", "harga"]]
        kor = kor.drop(["harga_m2", "harga"])
        kor.index = ["Kamar tidur", "Kamar mandi", "Carport", "Luas tanah", "Luas bangunan"]
        kor.columns = ["Harga per m²", "Harga total"]
        st.plotly_chart(px.imshow(kor.round(2), text_auto=True, color_continuous_scale="RdYlGn", zmin=-1, zmax=1,
                                  title="Korelasi Spearman dengan Harga"), width="stretch")


def halaman_prediksi(d, meta, m):
    st.header("🔮 Prediksi Kategori Harga")
    st.markdown("Isi ciri properti. Aturan JIKA-MAKA dengan skor tertinggi (*confidence × lift*) yang cocok akan menentukan kategori; "
                "bila tidak ada aturan yang cocok, dipakai kategori terbanyak.")
    c1, c2 = st.columns(2)
    kota = c1.selectbox("Kota", sorted(d["kota"].unique()))
    kaw_opsi = sorted(d.loc[d["kota"] == kota, "kawasan"].unique())
    kawasan = c2.selectbox("Kawasan", kaw_opsi,
                           help=f"Hanya {TOP_KAWASAN} kawasan dengan listing terbanyak yang menjadi item aturan; kawasan lain dinilai lewat atribut lain.")
    c3, c4, c5, c6, c7 = st.columns(5)
    lt = c3.number_input("Luas tanah (m²)", 20, 20000, 100, step=10)
    lb = c4.number_input("Luas bangunan (m²)", 0, 20000, 120, step=10)
    kt = c5.number_input("Kamar tidur", 0, 20, 3)
    km = c6.number_input("Kamar mandi", 0, 20, 2)
    cp = c7.number_input("Carport", 0, 10, 1)
    harga_juta = st.number_input("(Opsional) Harga penawaran total, juta Rp — untuk mengecek kewajaran harga", 0, 10_000_000, 0, step=100)

    if not st.button("Prediksi", type="primary"):
        return
    its = {f"Kota={kota}", f"LuasTanah={kat(lt, BIN_LT, LBL_LT)}", f"LuasBangunan={kat(lb, BIN_LB, LBL_LB)}",
           f"KamarTidur={kat(kt, BIN_K, LBL_K)}", f"KamarMandi={kat(km, BIN_K, LBL_K)}", f"Carport={kat(cp, BIN_CP, LBL_CP)}"}
    if kawasan in meta["top_kawasan"]:
        its.add(f"Kawasan={kawasan}")
    if "Jenis" in meta["item_cols"]:
        its.add("Jenis=Lahan" if (kt == 0 and km == 0) else "Jenis=Rumah")

    r = m["rules"]
    cocok = r[r["antecedents"].apply(lambda s: s <= its)].sort_values("skor", ascending=False)
    if cocok.empty:
        kelas, dasar = m["mayoritas"], None
    else:
        kelas, dasar = cocok.iloc[0]["kelas"], cocok.iloc[0]

    a, b = st.columns([1, 2])
    with a:
        kartu_hasil(kelas, "Prediksi kategori harga per m²")
        rentang = meta["batas"].loc[kelas]
        st.caption(f"Rentang kategori ini: Rp {rentang['min'] / 1e6:,.1f} – {rentang['max'] / 1e6:,.1f} juta/m²")
    with b:
        if dasar is None:
            st.info("Tidak ada aturan yang cocok dengan kombinasi ini, sehingga dipakai kategori terbanyak di data latih.")
        else:
            st.success("**Aturan penentu:** " + kalimat_aturan(dasar["antecedents"], kelas, dasar["confidence"], dasar["lift"]))
        if kawasan not in meta["top_kawasan"]:
            st.caption(f"ℹ️ Kawasan **{kawasan}** tidak termasuk {TOP_KAWASAN} kawasan teratas, jadi tidak dipakai sebagai syarat aturan.")

    if harga_juta > 0:
        m2 = harga_juta * 1e6 / lt
        aktual = "Murah" if m2 <= meta["murah_max"] else ("Sedang" if m2 <= meta["sedang_max"] else "Mahal")
        st.markdown(f"**Cek harga penawaran:** Rp {m2 / 1e6:,.1f} juta/m² → kategori **{aktual}** menurut batas data "
                    f"({'sesuai' if aktual == kelas else 'berbeda dari'} prediksi **{kelas}**).")

    st.subheader("Ciri yang terbaca dari input")
    st.write(" · ".join(f"`{i}`" for i in sorted(its)))
    if not cocok.empty:
        st.subheader(f"Seluruh aturan yang cocok ({len(cocok)})")
        sebaran = cocok.groupby("kelas").agg(jumlah=("lift", "size"), lift_maks=("lift", "max")).reindex(LAB).fillna(0)
        st.plotly_chart(px.bar(sebaran.reset_index(), x="kelas", y="jumlah", color="kelas", color_discrete_map=WARNA,
                               title="Jumlah aturan cocok per kategori harga").update_layout(showlegend=False, height=320),
                        width="stretch")
        st.dataframe(cocok[["aturan", "support", "confidence", "lift", "skor"]].head(15).round(3),
                     hide_index=True, width="stretch")
    st.caption("⚠️ Prediksi berbasis korelasi pada harga penawaran, bukan penilaian resmi. Aturan JIKA-MAKA lemah untuk kelas *Sedang* (lihat Evaluasi Model).")


def halaman_rekomendasi(d, m):
    st.header("📍 Rekomendasi Kawasan")
    st.markdown("Kawasan diurutkan dari **persentase listing berluas tanah sesuai yang harganya masih di bawah anggaran**. "
                "Lift aturan menuju *Murah* ditampilkan sebagai pelengkap.")
    c1, c2, c3 = st.columns(3)
    anggaran = c1.number_input("Anggaran maksimal (miliar Rp)", 0.1, 500.0, 3.0, step=0.5)
    luas = c2.number_input("Luas tanah diinginkan (m²)", 20, 5000, 100, step=10)
    tol = c3.slider("Toleransi luas (±%)", 5, 100, 30) / 100
    with st.expander("Pengaturan lanjutan"):
        e1, e2, e3 = st.columns(3)
        min_listing = e1.number_input("Minimal listing per kawasan", 1, 200, 20)
        min_cocok = e2.number_input("Minimal listing cocok", 1, 100, 5)
        top_n = e3.number_input("Tampilkan N kawasan", 3, 30, 10)

    hasil = rekomendasi(d, m["lift_murah"], anggaran, luas, tol, min_listing, min_cocok, int(top_n))
    if hasil.empty:
        st.warning("Tidak ada kawasan yang memenuhi syarat. Naikkan anggaran, perlebar toleransi luas, atau turunkan minimal listing cocok.")
        return
    lab = hasil["kawasan"] + " (" + hasil["kota"].str.replace("Jakarta ", "J. ") + ")"
    fig = go.Figure(go.Bar(x=hasil["pct_cocok_anggaran"][::-1], y=lab[::-1], orientation="h", marker_color="#4CAF50",
                           text=[f"{p:.0f}% ({n} listing)" for p, n in zip(hasil["pct_cocok_anggaran"][::-1], hasil["listing_cocok"][::-1])],
                           textposition="outside"))
    fig.update_layout(title=f"% listing sesuai anggaran (≤ Rp{anggaran:g} miliar), tanah ±{luas} m²",
                      xaxis=dict(range=[0, 120], title="% dari listing dengan luas tanah sesuai"), height=120 + 42 * len(hasil))
    st.plotly_chart(fig, width="stretch")
    tampil = hasil.rename(columns={"kota": "Kota", "kawasan": "Kawasan", "listing": "Listing", "median_harga_m2_juta": "Median juta Rp/m²",
                                   "pct_kategori_murah": "% kategori Murah", "listing_luas_sesuai": "Listing luas sesuai",
                                   "listing_cocok": "Listing cocok", "pct_cocok_anggaran": "% cocok anggaran",
                                   "lift_aturan_murah": "Lift aturan → Murah"})
    st.dataframe(tampil, hide_index=True, width="stretch")
    st.caption("Rekomendasi berbasis data listing (harga penawaran), bukan penilaian legalitas, akses, atau potensi kenaikan nilai tanah.")


def halaman_aturan(m):
    st.header("🔎 Jelajah Aturan Asosiasi")
    r = m["rules"]
    st.caption(f"Parameter hasil tuning notebook: min_support={BEST_SUP}, min_confidence={BEST_CONF}, max_len={BEST_ML} · "
               f"{m['n_itemset']:,} itemset · {len(r):,} aturan (lift > 1)")
    ring = r.groupby("kelas").agg(jumlah_aturan=("lift", "size"), lift_rata2=("lift", "mean"), lift_maks=("lift", "max"),
                                  confidence_rata2=("confidence", "mean"), confidence_maks=("confidence", "max"),
                                  support_rata2=("support", "mean")).reindex(LAB).round(3)
    st.dataframe(ring, width="stretch")

    c1, c2, c3, c4 = st.columns(4)
    kelas = c1.multiselect("Kategori harga", LAB, default=LAB)
    min_lift = c2.slider("Lift minimal", 1.0, float(round(r["lift"].max(), 1)), 1.0, step=0.1)
    min_conf = c3.slider("Confidence minimal", float(BEST_CONF), 1.0, float(BEST_CONF), step=0.05)
    kata = c4.text_input("Cari kata (mis. Pondok Indah)")
    f = r[r["kelas"].isin(kelas) & (r["lift"] >= min_lift) & (r["confidence"] >= min_conf)]
    if kata:
        f = f[f["aturan"].str.contains(kata, case=False, na=False)]
    urut = st.selectbox("Urutkan berdasarkan", ["skor", "lift", "confidence", "support"])
    f = f.sort_values(urut, ascending=False)
    st.write(f"**{len(f):,} aturan** ditampilkan")
    st.dataframe(f[["aturan", "support", "confidence", "lift", "skor"]].round(3), hide_index=True, width="stretch", height=380)
    if len(f):
        st.plotly_chart(px.scatter(f, x="support", y="confidence", color="lift", color_continuous_scale="Viridis",
                                   hover_name="aturan", title="Support vs Confidence (warna = lift)"), width="stretch")


def halaman_evaluasi(ev, cm, lap, m):
    st.header("🧪 Evaluasi Model")
    st.markdown("Data uji 20% (stratified, `random_state=42`) dipakai sekali. Halaman ini menghitung ulang **model utama dan "
                "pembanding cepat**. Model hasil *tuning* (GridSearchCV), Hutan Acak data numerik, dan model *hybrid* "
                "memerlukan waktu pelatihan lama sehingga hasilnya tetap dibaca dari notebook (bagian 6).")
    tampil = ev.copy()
    tampil[["Akurasi", "F1_macro"]] = tampil[["Akurasi", "F1_macro"]].round(4)
    tampil[["Waktu_latih_dtk", "Waktu_prediksi_dtk"]] = tampil[["Waktu_latih_dtk", "Waktu_prediksi_dtk"]].round(3)
    st.dataframe(tampil, hide_index=True, width="stretch")
    warna = {"Baseline": "#9E9E9E", "Association Rules": "#2E86AB"}
    fig = px.bar(ev.sort_values("F1_macro"), x="F1_macro", y="Model", orientation="h", color="Kelompok",
                 color_discrete_map=warna, title="Ketepatan pada Data Uji (F1-macro)", range_x=[0, 1])
    st.plotly_chart(fig, width="stretch")
    c1, c2 = st.columns(2)
    c1.subheader("Confusion matrix — aturan JIKA-MAKA")
    c1.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues", aspect="auto").update_coloraxes(showscale=False),
                    width="stretch")
    c2.subheader("Laporan klasifikasi")
    c2.dataframe(lap.round(3), width="stretch")
    st.info("Keunggulan aturan JIKA-MAKA ada pada **keterbacaan** dan waktu prediksi yang singkat; ketepatannya cenderung di bawah "
            "model ensemble seperti Hutan Acak. Selisih kecil antar model bisa saja kebetulan.")


def halaman_tentang(meta):
    st.header("ℹ️ Tentang Aplikasi")
    st.markdown(f"""
**Metode:** Association Rules (FP-Growth) dengan metrik utama *lift* dan *confidence*; *support* sebagai penyaring.
Kategori harga = tertil harga per m² lahan (Murah / Sedang / Mahal).

**Alur data:** hapus duplikat & nilai hilang → harga per m² → buang outlier (IQR + batas bawah Rp3 juta/m²) →
diskretisasi atribut → tabel transaksi one-hot → FP-Growth (support {BEST_SUP}, confidence {BEST_CONF}, max_len {BEST_ML}).

**Keterbatasan:** dataset tanpa kolom tanggal (bukan analisis tren harga); korelasi bukan kausalitas; diskretisasi menghilangkan
informasi numerik; harga adalah harga penawaran; hanya {TOP_KAWASAN} kawasan teratas yang menjadi item aturan.

**Sumber data:** Jakarta House Price Dataset (Kaggle, abiyyurasyiq). Rujukan jurnal: Lumban Raja dkk. (2026); Mu'tashim dkk. (2021).
""")


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    raw = muat_raw()
    try:
        d, meta = siapkan_data(raw)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    m = latih(d, meta["item_cols"])

    st.sidebar.title("🏠 Properti Jakarta")
    hal = st.sidebar.radio("Menu", ["Ringkasan", "Prediksi Harga", "Rekomendasi Kawasan", "Jelajah Aturan",
                                    "Eksplorasi Data", "Evaluasi Model", "Tentang"])
    st.sidebar.caption("Proyek Akhir Data Analisis · Kelompok 5")

    if hal == "Ringkasan":
        ev, _, _ = evaluasi(d, meta["item_cols"])
        halaman_ringkasan(d, meta, m, ev)
    elif hal == "Prediksi Harga":
        halaman_prediksi(d, meta, m)
    elif hal == "Rekomendasi Kawasan":
        halaman_rekomendasi(d, m)
    elif hal == "Jelajah Aturan":
        halaman_aturan(m)
    elif hal == "Eksplorasi Data":
        halaman_eda(d)
    elif hal == "Evaluasi Model":
        ev, cm, lap = evaluasi(d, meta["item_cols"])
        halaman_evaluasi(ev, cm, lap, m)
    else:
        halaman_tentang(meta)


main()
