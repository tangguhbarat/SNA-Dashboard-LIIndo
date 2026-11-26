import os
import tempfile
# pyrefly: ignore[missing-import]
import streamlit as st
import pandas as pd
# pyrefly: ignore[missing-import]
import streamlit.components.v1 as components_v1
from src.sna_engine import build_sna_network, generate_pyvis_html, export_gephi_gexf, get_network_metrics


@st.cache_data(show_spinner=False, max_entries=12)
def _build_sna_bundle_cached(_df, _cache_key, target_topic, target_plat, sna_max_nodes, sna_mode, current_dir):
    G = build_sna_network(
        _df,
        max_nodes=sna_max_nodes,
        topic_filter=target_topic,
        platform_filter=target_plat,
        mode=sna_mode
    )
    net_metrics = get_network_metrics(G)
    html_graph = generate_pyvis_html(G, height="600px", mode=sna_mode)
    gexf_bytes = None
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            gexf_path = os.path.join(tmp_dir, f"{target_topic}_{target_plat}_{sna_mode}_network.gexf")
            res = export_gephi_gexf(G, gexf_path)
            if res and os.path.exists(gexf_path):
                with open(gexf_path, "rb") as fg:
                    gexf_bytes = fg.read()
    except Exception:
        gexf_bytes = None
    return net_metrics, html_graph, gexf_bytes


def render_tab_sna(df_filtered, selected_topic, selected_platform, sna_max_nodes, current_dir):
    st.subheader("🌐 Social Network Analysis (SNA) Interaktif")
    st.markdown("""
    Visualisasi graf interaktif jejaring komunikasi dan difusi opini publik:
    - **Node (Titik)**: Akun pengunggah atau akun yang dirujuk/di-mention.
    - **Edge (Garis)**: Interaksi pengutipan/penyebutan (*mention*) antara dua akun.
    - **Ukuran Node**: Berbanding lurus dengan nilai *In-Degree Centrality* (semakin besar, semakin sering dirujuk/berpengaruh).
    """)

    col_sna_ctrl1, col_sna_ctrl2, col_sna_ctrl3 = st.columns(3)
    with col_sna_ctrl1:
        sna_dimension = st.selectbox(
            "Pilih Mode Pewarnaan Graf SNA:",
            ["SNA By Sentiment", "SNA By Emotions"],
            help="SNA By Sentiment mewarnai node berdasarkan Positif/Netral/Negatif. SNA By Emotions mewarnai node berdasarkan 7 emosi dasar."
        )
    with col_sna_ctrl2:
        sna_topic_choice = st.selectbox(
            "Fokus Topik SNA:",
            ["Topik Terpilih Saat Ini", "Nahdlatul_Ulama", "Muhammadiyah", "BAZNAS", "Semua Topik"]
        )
    with col_sna_ctrl3:
        sna_platform_choice = st.selectbox(
            "Fokus Platform SNA:",
            ["Platform Terpilih Saat Ini", "Twitter", "Facebook", "Instagram", "YouTube", "TikTok", "Threads", "News", "Semua Platform"]
        )

    target_topic = selected_topic if sna_topic_choice == "Topik Terpilih Saat Ini" else ("Semua" if sna_topic_choice == "Semua Topik" else sna_topic_choice)
    target_plat = selected_platform if sna_platform_choice == "Platform Terpilih Saat Ini" else ("Semua" if sna_platform_choice == "Semua Platform" else sna_platform_choice)
    sna_mode = "emotion" if sna_dimension == "SNA By Emotions" else "sentiment"

    base_sig = df_filtered.attrs.get('cache_sig', len(df_filtered)) if df_filtered is not None else 0
    with st.spinner("Membangun struktur topologi graf SNA..."):
        net_metrics, html_graph, gexf_bytes = _build_sna_bundle_cached(
            df_filtered, base_sig, target_topic, target_plat, sna_max_nodes, sna_mode, str(current_dir)
        )

    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    m_col1.metric("Total Node (Aktor)", f"{net_metrics['nodes']:,}")
    m_col2.metric("Total Edge (Relasi)", f"{net_metrics['edges']:,}")
    m_col3.metric("Kerapatan Jaringan (Density)", f"{net_metrics['density']:.5f}")
    m_col4.metric("Rerata Derajat (Avg Degree)", f"{net_metrics['avg_degree']}")

    if sna_mode == "emotion":
        st.markdown("""
        <div style="background:#FFFFFF; border:1px solid #E2E8F0; padding:8px 14px; border-radius:8px; margin-bottom:12px; font-size:12px; display:flex; gap:14px; flex-wrap:wrap; color:#334155;">
            <span><b style="color:#10B981;">●</b> Joy</span>
            <span><b style="color:#06B6D4;">●</b> Percaya</span>
            <span><b style="color:#F59E0B;">●</b> Antisipasi</span>
            <span><b style="color:#EF4444;">●</b> Marah</span>
            <span><b style="color:#DC2626;">●</b> Takut</span>
            <span><b style="color:#B91C1C;">●</b> Jijik</span>
            <span><b style="color:#991B1B;">●</b> Sedih</span>
            <span><b style="color:#F59E0B;">●</b> Surprise</span>
            <span><b style="color:#D97706;">●</b> Informatif</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="background:#FFFFFF; border:1px solid #E2E8F0; padding:8px 14px; border-radius:8px; margin-bottom:12px; font-size:12px; display:flex; gap:20px; color:#334155;">
            <span><b style="color:#10B981;">●</b> Positif (Mendukung / Apresiasi)</span>
            <span><b style="color:#94A3B8;">●</b> Netral (Informasi / Berita Formal)</span>
            <span><b style="color:#EF4444;">●</b> Negatif (Kritik / Sentimen Skeptis)</span>
        </div>
        """, unsafe_allow_html=True)

    components_v1.html(html_graph, height=620, scrolling=False)

    st.markdown("---")
    st.markdown("#### 🏆 Tabel Aktor Kunci & Metrik Sentralitas Jaringan")
    
    t_c1, t_c2 = st.columns(2)
    with t_c1:
        st.markdown("##### 🎯 Top Pemengaruh / Otoritas (In-Degree Centrality)")
        st.caption("Akun yang paling sering dijadikan rujukan atau dimention oleh warganet.")
        
        in_deg_table = []
        for n, data in net_metrics['top_in_degree']:
            in_deg_table.append({
                "Akun": f"@{str(n).strip().lstrip('@')}",
                "Klasifikasi": data.get(sna_mode, 'Netral'),
                "In-Degree (Dirujuk)": data.get('in_degree', 0),
                "Out-Degree": data.get('out_degree', 0),
            })
        st.dataframe(pd.DataFrame(in_deg_table), use_container_width=True)

    with t_c2:
        st.markdown("##### 🌉 Top Jembatan Opini (Betweenness Centrality)")
        st.caption("Akun yang menjadi penghubung/broker informasi antar-kluster komunitas.")
        
        bw_table = []
        for n, data in net_metrics['top_betweenness']:
            bw_table.append({
                "Akun": f"@{str(n).strip().lstrip('@')}",
                "Klasifikasi": data.get(sna_mode, 'Netral'),
                "Betweenness Score": data.get('betweenness', 0.0),
                "In-Degree": data.get('in_degree', 0),
            })
        st.dataframe(pd.DataFrame(bw_table), use_container_width=True)

    st.markdown("---")
    if gexf_bytes:
        st.download_button(
            label="Unduh File Graf Gephi (.GEXF) untuk Analisis Lanjutan di Gephi",
            data=gexf_bytes,
            file_name=f"{target_topic}_{target_plat}_{sna_mode}_sna.gexf",
            mime="application/xml",
            icon=":material/download:"
        )
    else:
        st.info("File ekspor Gephi (.GEXF) tidak tersedia untuk subset filter ini.")
