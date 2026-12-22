"""Dashboard 'Peta Bahasa Manusia di GitHub' (Anggota 4). Jalankan: streamlit run app.py"""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).parent
MART = BASE / "data" / "data_mart"

st.set_page_config(page_title="Peta Bahasa Manusia di GitHub", layout="wide")

# ---------------- Warna (tema putih) ----------------
BG, CARD, BORDER = "#f4f6fa", "#ffffff", "#e2e8f0"
TEKS, REDUP, GRID = "#0f172a", "#64748b", "#eef2f7"
BIRU, BIRU_M, ORANYE, TEAL, ABU, UNGU = "#2563eb", "#93c5fd", "#f97316", "#14b8a6", "#94a3b8", "#8b5cf6"

st.markdown(
    f"""<style>
    .stApp{{background:{BG};}}
    header[data-testid="stHeader"]{{background:transparent;}}
    .block-container{{padding-top:2.6rem;padding-bottom:0.3rem;padding-left:1.4rem;padding-right:1.4rem;max-width:100%;}}
    div[data-testid="stVerticalBlock"]{{gap:0.5rem;}}
    div[data-testid="stHorizontalBlock"]{{gap:0.6rem;}}
    [class*="st-key-card"]{{background:{CARD};border:1px solid {BORDER};border-radius:10px;
        padding:0.6rem 0.8rem 0.2rem 0.8rem;}}
    .top{{display:flex;align-items:baseline;gap:.8rem;margin:0 0 .35rem 0;}}
    .ttl{{font-size:1.25rem;font-weight:700;color:{TEKS};}}
    .sub{{font-size:.76rem;color:{REDUP};}}
    .ct{{font-size:.84rem;font-weight:650;color:{TEKS};line-height:1.25;height:2.1em;overflow:hidden;}}
    .cs{{font-size:.7rem;color:{REDUP};line-height:1.2;margin:.1rem 0 .15rem 0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}}
    .kpi{{background:{CARD};border:1px solid {BORDER};border-top:3px solid {BIRU};border-radius:10px;
        padding:.45rem .8rem;height:82px;overflow:hidden;}}
    .kpi.id{{border-top-color:{ORANYE};}}
    .kpi-l{{font-size:.68rem;color:{REDUP};font-weight:600;text-transform:uppercase;letter-spacing:.04em;white-space:nowrap;}}
    .kpi-v{{font-size:1.5rem;font-weight:700;color:{TEKS};line-height:1.2;}}
    .kpi-s{{font-size:.72rem;color:{REDUP};white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}}
    section[data-testid="stSidebar"]{{background:#ffffff;border-right:1px solid {BORDER};}}
    /* Streamlit memberi margin bawah -1rem pada blok markdown; tanpa ini kartu dan keterangan saling menimpa */
    div[data-testid="stMarkdownContainer"]:has(.kpi, .ct, .cs, .top){{margin-bottom:0 !important;}}
    </style>""",
    unsafe_allow_html=True,
)

NAMA = {
    "PT": "Portugis", "ZH": "Mandarin", "ES": "Spanyol", "RU": "Rusia", "KO": "Korea", "FR": "Prancis",
    "JA": "Jepang", "ID": "Indonesia", "TR": "Turki", "VI": "Vietnam", "DE": "Jerman", "IT": "Italia",
    "PL": "Polandia", "NL": "Belanda", "AR": "Arab", "UK": "Ukraina", "HI": "Hindi", "TH": "Thai",
    "FA": "Persia", "CS": "Ceko", "SV": "Swedia", "FI": "Finlandia", "HU": "Hungaria", "RO": "Rumania",
    "EL": "Yunani", "DA": "Denmark", "NB": "Norwegia", "BG": "Bulgaria", "HE": "Ibrani", "MS": "Melayu",
    "SK": "Slovakia", "HR": "Kroasia", "SR": "Serbia", "CA": "Katalan", "LT": "Lituania", "LV": "Latvia",
    "ET": "Estonia", "SL": "Slovenia", "BN": "Bengali", "TA": "Tamil", "UR": "Urdu", "SW": "Swahili",
    "TL": "Tagalog", "JV": "Jawa", "SU": "Sunda", "EU": "Basque", "GL": "Galisia", "LA": "Latin",
    "EO": "Esperanto", "AF": "Afrikaans",
}
SUMBER = {"readme": "README", "issue": "Issue", "pull_request": "Pull request"}
TAK_TERDETEKSI = "(tidak terdeteksi)"
UKURAN = {"Laptop (ringkas)": (208, 176), "Monitor besar": (300, 255)}  # tinggi grafik baris 1 dan 2 (px)
MODEL_BAWAAN = {  # cadangan bila data/model_results.json tidak ada (hasil Klasifikasi_Repo.ipynb, data uji 3.247.475 baris)
    "model": {
        "Baseline (mayoritas)": {"accuracy": 0.9385, "precision": 0.0, "recall": 0.0, "f1": 0.0, "auc_pr": 0.0615},
        "Regresi Logistik": {"accuracy": 0.8246, "precision": 0.2197, "recall": 0.7253, "f1": 0.3372, "auc_pr": 0.4912,
                             "waktu_latih_dtk": 1287},
        "Random Forest": {"accuracy": 0.8081, "precision": 0.2071, "recall": 0.7498, "f1": 0.3246, "auc_pr": 0.4641,
                          "waktu_latih_dtk": 4013},
        "XGBoost": {"accuracy": 0.8118, "precision": 0.2106, "recall": 0.7495, "f1": 0.3288, "auc_pr": 0.5332,
                    "waktu_latih_dtk": 309},
    },
    "feature_importance": {
        "Random Forest": {"num_public_forks": 0.4320, "bahasa_ZH": 0.2795, "num_issues": 0.1013,
                          "disk_usage_bytes": 0.0695, "num_pull_requests": 0.0380, "bahasa_ES": 0.0330,
                          "bahasa_PT": 0.0237, "bahasa_RU": 0.0109},
        # gain rata-rata per pemisahan (get_score, importance_type="gain") seperti di notebook
        "XGBoost": {"bahasa_ZH": 0.4830, "num_public_forks": 0.3116, "bahasa_TR": 0.0457, "bahasa_ES": 0.0286,
                    "num_issues": 0.0245, "bahasa_JA": 0.0141, "bahasa_PT": 0.0135, "disk_usage_bytes": 0.0132},
    },
}
ALIAS = {"f1_score": "f1", "f1-score": "f1", "pr_auc": "auc_pr", "pr-auc": "auc_pr", "prauc": "auc_pr",
         "auc-pr": "auc_pr", "aucpr": "auc_pr"}
WAJIB = ["f1", "recall", "auc_pr"]
WARNA_MODEL = {"Baseline (mayoritas)": "#94a3b8", "Regresi Logistik": "#2563eb", "Random Forest": "#14b8a6",
               "XGBoost": "#8b5cf6"}


def nama(c):
    return f"{NAMA.get(c, c)} ({c})"


def pendek(c):
    return NAMA.get(c, c)


def fmt(n):
    return f"{n:,.0f}".replace(",", ".")


def singkat(n):
    if n >= 1e6:
        return f"{n / 1e6:.1f} jt".replace(".", ",")
    if n >= 1e3:
        return f"{n / 1e3:.0f} rb"
    return f"{n:.0f}"


def dec(x, k=3):
    return f"{x:.{k}f}".replace(".", ",")


def kpi(kol, label, nilai, sub, khusus=""):
    kol.markdown(f'<div class="kpi {khusus}"><div class="kpi-l">{label}</div>'
                 f'<div class="kpi-v">{nilai}</div><div class="kpi-s">{sub}</div></div>', unsafe_allow_html=True)


def kepala(judul, sub):
    st.markdown(f'<div class="ct">{judul}</div><div class="cs">{sub}</div>', unsafe_allow_html=True)


def gaya(fig, h, l=0, r=8, t=2, b=0, legend=False):
    fig.update_layout(
        height=h, margin=dict(l=l, r=r, t=t, b=b), template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=11, color=TEKS), showlegend=legend, hoverlabel=dict(font_size=11),
        legend=dict(orientation="h", y=1.12, x=0, title=None, font=dict(size=10)),
    )
    return fig


def tampil(fig, **kw):
    return st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, **kw)


@st.cache_data
def muat(tabel):
    return pd.read_parquet(MART / tabel)


def normalisasi(data):
    """Terima format {"model": {...}, "feature_importance": {...}} atau {nama_model: {...}} langsung."""
    mentah = data["model"] if isinstance(data.get("model"), dict) else {
        k: v for k, v in data.items() if k != "feature_importance" and isinstance(v, dict)}
    hasil, lewat = {}, []
    for nm, vals in mentah.items():
        v = {ALIAS.get(k.strip().lower().replace(" ", "_"), k.strip().lower().replace(" ", "_")): x
             for k, x in vals.items()}
        nm2 = "Baseline (mayoritas)" if nm.strip().lower().startswith("baseline") else nm.strip()
        if all(isinstance(v.get(k), (int, float)) for k in WAJIB):
            hasil[nm2] = {k: float(x) for k, x in v.items() if isinstance(x, (int, float))}
        else:
            lewat.append(nm2)
    if "Baseline (mayoritas)" not in hasil or len(hasil) < 2:
        raise ValueError("butuh baseline dan minimal satu model dengan f1, recall, dan auc_pr")
    urut = {"Baseline (mayoritas)": hasil.pop("Baseline (mayoritas)")}
    urut.update(hasil)
    fi_raw = data.get("feature_importance") or {}
    if fi_raw and all(isinstance(x, (int, float)) for x in fi_raw.values()):
        fi = {"Random Forest" if "Random Forest" in urut else list(urut)[1]: fi_raw}
    else:
        fi = {k: v for k, v in fi_raw.items() if isinstance(v, dict)}
    return {"model": urut, "feature_importance": fi}, lewat


def muat_model():
    for nm in ("model_results.json", "model_result.json"):
        p = BASE / "data" / nm
        if p.exists():
            try:
                hasil, lewat = normalisasi(json.loads(p.read_text(encoding="utf-8")))
                # lengkapi fitur terpenting yang belum ada di berkas dengan data bawaan
                for k, v in MODEL_BAWAAN["feature_importance"].items():
                    hasil["feature_importance"].setdefault(k, v)
                return hasil, lewat, nm, None
            except Exception as e:  # berkas ada tetapi formatnya tidak cocok
                return MODEL_BAWAAN, [], nm, str(e)
    return MODEL_BAWAAN, [], None, None


p1 = muat("p1_repo_non_inggris_bahasa_sumber_tahun")
komp = muat("p2_komposisi_bahasa_pemrograman")
med = muat("p2_median_stars_forks_per_bahasa")
diag = muat("p2_diagnostik_nilai_nol_dan_null")
model, model_lewat, model_berkas, model_galat = muat_model()
best = max((m for m in model["model"] if not m.startswith("Baseline")), key=lambda m: model["model"][m]["f1"])
base_f1 = model["model"]["Baseline (mayoritas)"]["f1"]
best_f1 = model["model"][best]["f1"]

# ---------------- Sidebar ----------------
if "reset_n" not in st.session_state:
    st.session_state.reset_n = 0
st.sidebar.markdown("#### Filter")
urut_kode = list(p1.groupby("lang_code").jumlah_repo.sum().sort_values(ascending=False).index)
pilih_bahasa = st.sidebar.multiselect("Bahasa manusia", urut_kode, format_func=nama, placeholder="Semua bahasa")
th_min, th_max = int(p1.tahun.min()), int(p1.tahun.max())
rentang = st.sidebar.slider("Tahun repository dibuat", th_min, th_max, (th_min, th_max))
pilih_src = st.sidebar.multiselect("Sumber teks", list(SUMBER), default=["readme"], format_func=SUMBER.get)
if st.sidebar.button("Reset klik bahasa", width="stretch"):
    st.session_state.reset_n += 1
st.sidebar.markdown("#### Tampilan")
ukuran = st.sidebar.radio("Ukuran grafik", list(UKURAN), label_visibility="collapsed")
n_top = st.sidebar.select_slider("Jumlah bahasa di grafik Top", [5, 8, 10, 15], value=15)
opsi_fi = list(model["feature_importance"])
pilih_fi = (st.sidebar.selectbox("Fitur terpenting dari model", opsi_fi,
                                 index=opsi_fi.index(best) if best in opsi_fi else 0) if opsi_fi else None)
H1, H2 = UKURAN[ukuran]
if model_galat:
    st.sidebar.error(f"data/{model_berkas} tidak terbaca ({model_galat}). Memakai angka bawaan.")
elif model_lewat:
    st.sidebar.warning("Belum ada angka evaluasi lengkap (f1, recall, auc_pr) untuk: " + ", ".join(model_lewat))
st.sidebar.caption(
    "Filter tahun dan sumber berlaku untuk KPI 1-2, Top bahasa, dan tren. Heatmap, stars/forks, dan model "
    "memakai tabel README (semua tahun)."
)
if not pilih_src:
    st.warning("Pilih minimal satu sumber teks.")
    st.stop()

f_all = p1[p1.source.isin(pilih_src) & p1.tahun.between(*rentang)]
f = f_all[f_all.lang_code.isin(pilih_bahasa)] if pilih_bahasa else f_all
if f.empty:
    st.warning("Tidak ada data untuk kombinasi filter ini.")
    st.stop()

st.markdown('<div class="top"><span class="ttl">Peta Bahasa Manusia di GitHub</span>'
            '<span class="sub">Repository non-Inggris · GitHub Multilingual Repositories Dataset (CC0-1.0)</span></div>',
            unsafe_allow_html=True)

# ---------------- KPI ----------------
tot_all = f_all.groupby("lang_code").jumlah_repo.sum().sort_values(ascending=False)
n_id = int(tot_all.get("ID", 0))
rank_id = int(list(tot_all.index).index("ID") + 1) if "ID" in tot_all.index else None
d_id = diag[diag.lang_code == "ID"].iloc[0]
pct_id = 100 - d_id.persen_stars_nol
pct_all = (diag.jumlah_repo * (100 - diag.persen_stars_nol)).sum() / diag.jumlah_repo.sum()


def median_berbobot(df):
    d = df.sort_values("median_stars")
    return d.median_stars[(d.jumlah_repo.cumsum() >= d.jumlah_repo.sum() / 2).values].iloc[0]


med_id = int(med.loc[med.lang_code == "ID", "median_stars"].iloc[0])
med_semua = int(median_berbobot(med))
total_f = int(f.jumlah_repo.sum())

k1, k2, k3, k4 = st.columns(4)
kpi(k1, "Repo non-Inggris", fmt(total_f), f"{f.lang_code.nunique()} bahasa · sumber {SUMBER[pilih_src[0]]}" if len(pilih_src) == 1
    else f"{f.lang_code.nunique()} bahasa · {len(pilih_src)} sumber (bisa tumpang tindih)")
kpi(k2, "Repo berbahasa Indonesia", fmt(n_id),
    f"Peringkat #{rank_id} dari {len(tot_all)} · {100 * n_id / max(tot_all.sum(), 1):.1f}% dari total"
    if rank_id else "Tidak ada data pada filter ini", "id")
kpi(k3, "Median stars: Indonesia vs semua", f"{med_id} vs {med_semua}",
    f"Repo ber-bintang {dec(pct_id, 1)}% vs {dec(pct_all, 1)}%")
kpi(k4, "F1 model vs baseline", f"{dec(best_f1)} vs {dec(base_f1)}",
    f"{best} terbaik dari {len(model['model']) - 1} model · recall {dec(model['model'][best]['recall'], 2)}")

# ---------------- Baris 1 ----------------
c1, c2, c3 = st.columns([1.15, 1.0, 1.0])

with c1, st.container(key="card_top"):
    tot = f.groupby("lang_code").jumlah_repo.sum().sort_values(ascending=False).head(n_top)
    urut_plot = list(tot.index[::-1])
    pv_src = (f[f.lang_code.isin(tot.index)].pivot_table(index="lang_code", columns="source",
              values="jumlah_repo", aggfunc="sum").fillna(0).reindex(urut_plot))
    label = [nama(c) for c in urut_plot]
    label2kode = dict(zip(label, urut_plot))
    pangsa = 100 * tot.iloc[0] / total_f
    t = f"{pendek(tot.index[0])} terbanyak ({pangsa:.0f}%)"
    t += f", Indonesia peringkat #{rank_id}" if rank_id else ""
    kepala(t, "Jumlah repo dan % dari total · klik batang untuk drill-down")
    nilai = [int(tot[c]) for c in urut_plot]
    hover = ["<br>".join(f"{SUMBER[s]}: {fmt(pv_src.loc[c, s])}" for s in SUMBER if s in pv_src.columns)
             for c in urut_plot]
    fig = go.Figure(go.Bar(
        x=nilai, y=label, orientation="h", text=[f"{singkat(v)} ({100 * v / total_f:.0f}%)" for v in nilai], textposition="outside",
        cliponaxis=False, customdata=hover, hovertemplate="<b>%{y}</b><br>%{x:,} repo<br>%{customdata}<extra></extra>",
        marker_color=[ORANYE if c == "ID" else BIRU for c in urut_plot], unselected=dict(marker=dict(opacity=0.35))))
    fig.update_xaxes(visible=False, range=[0, max(nilai) * 1.35])
    fig.update_yaxes(tickfont=dict(size=10.5), automargin=True, tickmode="linear", dtick=1)
    gaya(fig, H1, r=34)
    fig.update_layout(bargap=0.3, clickmode="event+select")
    evt = tampil(fig, on_select="rerun", selection_mode="points", key=f"top_{st.session_state.reset_n}")
pts = evt.selection.points if evt is not None and evt.selection is not None else []
fokus = None
if pts:
    fokus = label2kode.get(pts[0].get("y"))
    if fokus is None and pts[0].get("point_index") is not None:
        fokus = urut_plot[pts[0]["point_index"]]

with c2, st.container(key="card_heat"):
    if fokus:
        d = komp[komp.lang_code == fokus].copy()
        d["prog"] = d.primary_language_name.fillna(TAK_TERDETEKSI)
        d = d.nlargest(7, "jumlah_repo").sort_values("jumlah_repo")
        ada = d[d.prog != TAK_TERDETEKSI].iloc[::-1]
        kepala(f"{pendek(fokus)}: {ada.prog.iloc[0]} terbanyak ({ada.persentase_dalam_bahasa.iloc[0]:.0f}%)",
               "7 bahasa pemrograman teratas · tombol Reset untuk kembali")
        fig = go.Figure(go.Bar(
            x=d.persentase_dalam_bahasa, y=d.prog, orientation="h", cliponaxis=False,
            text=[f"{v:.1f}%".replace(".", ",") for v in d.persentase_dalam_bahasa], textposition="outside",
            marker_color=[ABU if p == TAK_TERDETEKSI else ORANYE for p in d.prog],
            hovertemplate="<b>%{y}</b><br>%{x:.2f}% repo<extra></extra>"))
        fig.update_xaxes(visible=False, range=[0, d.persentase_dalam_bahasa.max() * 1.25])
        fig.update_yaxes(automargin=True, tickmode="linear", dtick=1)
        gaya(fig, H1, r=34)
        fig.update_layout(bargap=0.3)
        tampil(fig)
    else:
        bhs = (pilih_bahasa or list(med.nlargest(8, "jumlah_repo").lang_code))[:8]
        k = komp[komp.lang_code.isin(bhs)].copy()
        k["prog"] = k.primary_language_name.fillna(TAK_TERDETEKSI)
        k = k[k.prog != TAK_TERDETEKSI]
        progs = list(k.groupby("prog").jumlah_repo.sum().nlargest(6).index)
        pv = (k[k.prog.isin(progs)].pivot_table(index="lang_code", columns="prog",
              values="persentase_dalam_bahasa", aggfunc="sum").fillna(0).reindex(bhs)[progs])
        utama = k.loc[k.groupby("lang_code").persentase_dalam_bahasa.idxmax()].prog
        modus, jml = utama.value_counts().index[0], int(utama.value_counts().iloc[0])
        kepala(f"{modus} dominan di {jml} dari {len(bhs)} bahasa teratas",
               "% repo per baris · tanpa 'tidak terdeteksi' · README")
        fig = go.Figure(go.Heatmap(
            z=pv.values, x=list(pv.columns), y=[pendek(c) for c in pv.index],
            text=[[f"{v:.0f}%" for v in row] for row in pv.values], texttemplate="%{text}",
            textfont=dict(size=11), colorscale=[[0, "#eff6ff"], [1, BIRU]], zmin=0, zmax=25,
            showscale=False, xgap=3, ygap=3, hovertemplate="%{y} × %{x}<br>%{z:.1f}% repo<extra></extra>"))
        fig.update_yaxes(autorange="reversed", tickfont=dict(size=10.5), automargin=True, tickmode="linear", dtick=1)
        fig.update_xaxes(tickfont=dict(size=10.5), side="bottom", automargin=True, tickmode="linear", dtick=1)
        gaya(fig, H1)
        tampil(fig)

with c3, st.container(key="card_tren"):
    tampil_k = [fokus] if fokus else (pilih_bahasa[:3] if pilih_bahasa else list(tot_all.index[:3]))
    if "ID" not in tampil_k:
        tampil_k = tampil_k + ["ID"]
    tr = f_all[f_all.lang_code.isin(tampil_k) & (f_all.tahun < 2026)].groupby(
        ["tahun", "lang_code"], as_index=False).jumlah_repo.sum()
    tid = tr[tr.lang_code == "ID"]
    tot_th = f_all.groupby("tahun").jumlah_repo.sum()
    id_th = tid.set_index("tahun").jumlah_repo
    if {2024, 2025} <= set(id_th.index) and {2024, 2025} <= set(tot_th.index):
        g_id = 100 * (id_th[2025] / id_th[2024] - 1)
        g_all = 100 * (tot_th[2025] / tot_th[2024] - 1)
        sub_t = f"Per tahun · 2024→2025: Indonesia {g_id:+.0f}%, semua bahasa {g_all:+.0f}%"
    else:
        sub_t = "Repo dibuat per tahun · 2026 belum penuh, tidak ditampilkan"
    if tid.empty:
        kepala("Tren jumlah repo per tahun", sub_t)
    else:
        p = tid.loc[tid.jumlah_repo.idxmax()]
        kepala(f"Repo Indonesia memuncak di {int(p.tahun)} ({singkat(p.jumlah_repo)})", sub_t)
    fig = go.Figure()
    palet, n_w = [BIRU, TEAL, UNGU, ABU], 0
    for kode in tampil_k:
        d = tr[tr.lang_code == kode].sort_values("tahun")
        if d.empty:
            continue
        is_id = kode == "ID"
        warna = ORANYE if is_id else palet[n_w % len(palet)]
        n_w += 0 if is_id else 1
        fig.add_trace(go.Scatter(
            x=d.tahun, y=d.jumlah_repo, mode="lines+text", name=pendek(kode),
            line=dict(color=warna, width=3.5 if is_id else 2),
            text=[""] * (len(d) - 1) + [pendek(kode)], textposition="middle right", textfont=dict(color=warna, size=10.5),
            cliponaxis=False, hovertemplate=f"<b>{pendek(kode)}</b> %{{x}}: %{{y:,}} repo<extra></extra>"))
    fig.update_xaxes(dtick=4, showgrid=False, tickangle=0)
    fig.update_yaxes(gridcolor=GRID, tickformat="~s")
    gaya(fig, H1, r=62)
    tampil(fig)

# ---------------- Baris 2 ----------------
b1, b2 = st.columns([1, 1.25])

with b1, st.container(key="card_stars"):
    kode_b = list(pilih_bahasa)[:8] if pilih_bahasa else list(diag.nlargest(7, "jumlah_repo").lang_code)
    if "ID" not in kode_b:
        kode_b.append("ID")
    g = diag[diag.lang_code.isin(kode_b)].sort_values("jumlah_repo", ascending=False).copy()
    nol = med.median_stars.max() == 0 and med.median_forks.max() == 0
    kepala(f"Hanya {dec(pct_id, 1)}% repo Indonesia punya bintang (rata-rata {dec(pct_all, 1)}%)",
           "Median stars dan forks = 0 di semua bahasa, jadi yang dilihat % repo dengan stars/forks ≥ 1"
           if nol else "Median stars dan forks per bahasa")
    bahasa = [pendek(c) for c in g.lang_code]
    ys = 100 - g.persen_stars_nol
    fig = go.Figure()
    fig.add_trace(go.Bar(name="% repo punya stars", x=bahasa, y=ys, text=[f"{v:.0f}%" for v in ys],
                         textposition="outside", textfont=dict(size=10), cliponaxis=False,
                         marker_color=[ORANYE if c == "ID" else BIRU for c in g.lang_code],
                         hovertemplate="%{x}: %{y:.1f}% repo punya stars<extra></extra>"))
    fig.add_trace(go.Bar(name="% repo punya forks", x=bahasa, y=100 - g.persen_forks_nol, marker_color=ABU,
                         hovertemplate="%{x}: %{y:.1f}% repo punya forks<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.06)
    fig.update_xaxes(tickfont=dict(size=10.5), automargin=True, tickmode="linear", dtick=1)
    fig.update_yaxes(visible=False, range=[0, max(ys.max() * 1.25, 10)])
    gaya(fig, H2, legend=False)
    tampil(fig)

with b2, st.container(key="card_model"):
    mm = model["model"]
    daftar = [m for m in mm if not m.startswith("Baseline")]
    acc_b, acc_m = mm["Baseline (mayoritas)"].get("accuracy"), mm[best].get("accuracy")
    f1s = [mm[m]["f1"] for m in daftar]
    if len(daftar) > 1 and max(f1s) - min(f1s) <= 0.02:
        judul_m = (f"{len(daftar)} model setara (F1 {dec(min(f1s), 2)}-{dec(max(f1s), 2)}), "
                   f"jauh di atas baseline {dec(base_f1, 2)}")
    else:
        judul_m = f"{best} terbaik: F1 {dec(best_f1, 2)} vs baseline {dec(base_f1, 2)} ({len(daftar)} model dibandingkan)"
    kepala(judul_m,
           "Kelas 'populer' (stars > 1), data uji" + (
               f" · akurasi hanya pembanding: baseline {dec(acc_b * 100, 1)}% vs model {dec(acc_m * 100, 1)}%"
               if acc_b and acc_m else ""))
    m1, m2 = st.columns([1.3, 1])
    warna_m = {**WARNA_MODEL, "Baseline (mayoritas)": ABU}
    palet_cadangan = [UNGU, ORANYE, BIRU_M]
    metrik = [("f1", "F1"), ("recall", "Recall"), ("auc_pr", "PR-AUC")]
    fig = go.Figure()
    for nm, vals in mm.items():
        fig.add_trace(go.Bar(name=nm.replace(" (mayoritas)", ""), x=[l for _, l in metrik],
                             y=[vals[k_] for k_, _ in metrik], marker_color=warna_m.get(nm, palet_cadangan[len(fig.data) % 3]),
                             text=[dec(vals[k_], 2) for k_, _ in metrik], textposition="outside",
                             textfont=dict(size=10), cliponaxis=False,
                             hovertemplate=f"<b>{nm}</b><br>%{{x}}: %{{y:.3f}}"
                             + (f"<br>Waktu latih: {vals['waktu_latih_dtk'] / 60:.0f} menit" if vals.get("waktu_latih_dtk") else "")
                             + "<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05)
    fig.update_yaxes(visible=False, range=[0, 1.05])
    gaya(fig, H2, t=36 if len(mm) > 3 else 22, legend=True)
    fig.update_layout(legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, font=dict(size=9.5)))
    with m1:
        tampil(fig)
    with m2:
        if pilih_fi:
            fi = pd.Series(model["feature_importance"][pilih_fi]).sort_values().tail(5)
            nama_fitur = [x.replace("num_", "").replace("bahasa_", "bahasa ").replace("_", " ") for x in fi.index]
            fig = go.Figure(go.Bar(x=fi.values, y=nama_fitur, orientation="h", marker_color=warna_m.get(pilih_fi, BIRU),
                                   text=[f"{v:.0%}" for v in fi.values], textposition="outside", cliponaxis=False,
                                   hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
            fig.update_xaxes(visible=False, range=[0, fi.max() * 1.3])
            fig.update_yaxes(automargin=True, tickmode="linear", dtick=1, tickfont=dict(size=10.5))
            gaya(fig, H2, r=30, t=22)
            fig.update_layout(bargap=0.3, title=dict(text=f"Fitur terpenting ({pilih_fi})", font=dict(size=11), x=0, y=0.99))
            tampil(fig)
        else:
            st.info("Belum ada data fitur terpenting.")