"""
app.py — Word Galaxy
Run: streamlit run app.py
"""

import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Word Galaxy", page_icon="🌌", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');
html, body, [data-testid="stApp"] { background:#060818 !important; color:#dce8ff; font-family:'Syne',sans-serif; }
[data-testid="stSidebar"] { background:#080d20 !important; border-right:1px solid #151f40; }
[data-testid="stSidebar"] * { color:#b8ccee !important; }
h1 { font-family:'Syne',sans-serif; font-weight:800; letter-spacing:-0.03em; }
h2,h3 { font-family:'Syne',sans-serif; font-weight:700; }
.stTextInput>div>div>input, .stTextArea>div>div>textarea {
    background:#0c1530 !important; border:1px solid #1e3060 !important;
    border-radius:8px !important; color:#dce8ff !important;
    font-family:'Space Mono',monospace !important; font-size:13px !important; padding:10px 14px !important;
}
.stTextInput>div>div>input:focus, .stTextArea>div>div>textarea:focus {
    border-color:#3b6bdb !important; box-shadow:0 0 0 2px rgba(59,107,219,0.2) !important;
}
.stButton>button {
    background:linear-gradient(135deg,#1a3a8f,#3b0f7a) !important; color:#dce8ff !important;
    border:1px solid #3b5bdb !important; font-family:'Space Mono',monospace !important;
    font-size:12px !important; letter-spacing:0.06em !important; border-radius:8px !important;
    padding:10px 20px !important; transition:all 0.2s !important; width:100%;
}
.stButton>button:hover { background:linear-gradient(135deg,#2255cc,#5b20aa) !important; border-color:#60a5fa !important; }
[data-testid="stTabs"] button { font-family:'Space Mono',monospace !important; font-size:12px !important; letter-spacing:0.05em !important; color:#5a7099 !important; padding:12px 24px !important; }
[data-testid="stTabs"] button[aria-selected="true"] { color:#60a5fa !important; border-bottom:2px solid #60a5fa !important; }
div[data-testid="stMetricValue"] { font-family:'Space Mono',monospace !important; color:#60a5fa !important; font-size:1.5rem !important; font-weight:700 !important; }
div[data-testid="stMetricLabel"] { color:#6a80aa !important; font-size:11px !important; }
.card { background:#0a1228; border:1px solid #182040; border-radius:12px; padding:20px 24px; margin:10px 0; }
.card-accent { border-left:3px solid #3b5bdb; }
.lbl { font-family:'Space Mono',monospace; font-size:10px; letter-spacing:0.18em; text-transform:uppercase; color:#3a5080; margin-bottom:10px; margin-top:20px; }
.chip { display:inline-block; border-radius:20px; padding:4px 13px; margin:3px; font-family:'Space Mono',monospace; font-size:11px; border:1px solid; }
.analogy-box { background:#0c1830; border:1px solid #1e3560; border-radius:10px; padding:20px 24px; font-family:'Space Mono',monospace; margin-top:14px; }
hr { border-color:#141e38 !important; margin:16px 0 !important; }
.modebar { display:none !important; }
::-webkit-scrollbar { width:6px; } ::-webkit-scrollbar-track { background:#060818; } ::-webkit-scrollbar-thumb { background:#1e2d5a; border-radius:3px; }
</style>
""", unsafe_allow_html=True)


# ── Load ──────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="🌌 Loading word galaxy …")
def load_data():
    base = Path(__file__).parent
    df      = pd.read_parquet(base / "embeddings.parquet")
    vectors = np.load(base / "vectors.npy")
    with open(base / "words.pkl", "rb") as f:
        words = pickle.load(f)
    with open(base / "cluster_names.pkl", "rb") as f:
        cluster_names = pickle.load(f)   # {0: "king, kingdom, …", 1: "ocean, river, …", …}
    word_to_idx = {w: i for i, w in enumerate(words)}
    return df, vectors, words, word_to_idx, cluster_names


try:
    df, vectors, words, word_to_idx, cluster_names = load_data()
    data_loaded = True
    N_CLUSTERS = len(cluster_names)
except FileNotFoundError:
    data_loaded = False


# ── Colour palette for dynamic clusters ──────────────────────────────────────
CLUSTER_PALETTE = [
    "#FFD700","#4ade80","#60a5fa","#f472b6","#fb923c",
    "#a78bfa","#38bdf8","#f87171","#34d399","#fbbf24",
    "#e879f9","#22d3ee",
]

def cluster_color(cid: int) -> str:
    return CLUSTER_PALETTE[int(cid) % len(CLUSTER_PALETTE)]

def cluster_label(cid: int) -> str:
    name = cluster_names.get(int(cid), f"Cluster {cid}")
    # Show first 2 words as label
    short = ", ".join(name.split(", ")[:2])
    return f"C{cid}: {short}"


# ── Sphere surface mesh (decorative Earth-like shell) ─────────────────────────
def make_sphere_surface():
    """Transparent sphere shell to give the 'Earth in space' look."""
    u = np.linspace(0, 2 * np.pi, 60)
    v = np.linspace(0, np.pi, 40)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones(len(u)), np.cos(v))
    # Scale slightly larger than 1 so it wraps the word points
    scale = 1.08
    return go.Surface(
        x=x * scale, y=y * scale, z=z * scale,
        opacity=0.04,
        colorscale=[[0, "#1a3a6a"], [0.5, "#0d2a52"], [1, "#071830"]],
        showscale=False,
        hoverinfo="skip",
        lighting=dict(ambient=0.9, diffuse=0.1),
        name="",
        showlegend=False,
    )


# ── Build 3D figure ───────────────────────────────────────────────────────────
def build_figure(df_data, highlight_words=None, highlight_label="Highlight",
                 show_labels=True, bg_opacity=0.55, color_mode="cluster"):
    """
    color_mode:
      'cluster'   — colour every point by its KMeans cluster (dynamic)
      'highlight' — grey background + highlighted subset in colour
    """
    fig = go.Figure()

    # Sphere shell
    fig.add_trace(make_sphere_surface())

    if color_mode == "cluster":
        # One trace per cluster so legend works
        for cid in range(N_CLUSTERS):
            mask = df_data["cluster"] == cid
            sub  = df_data[mask]
            if sub.empty:
                continue
            color = cluster_color(cid)
            label = cluster_label(cid)
            use_text = show_labels and len(sub) <= 60
            fig.add_trace(go.Scatter3d(
                x=sub.x, y=sub.y, z=sub.z,
                mode="markers+text" if use_text else "markers",
                marker=dict(
                    size=np.clip(sub.freq * 5 + 3, 2.5, 8),
                    color=color,
                    opacity=bg_opacity,
                    line=dict(width=0),
                ),
                text=sub.word if use_text else None,
                textfont=dict(size=9, color=color, family="Space Mono"),
                textposition="top center",
                hovertext=[
                    f"<b>{r.word}</b><br>{label}<br>freq rank: {r.freq:.2f}"
                    for _, r in sub.iterrows()
                ],
                hoverinfo="text",
                name=label,
                legendgroup=str(cid),
            ))

    else:  # highlight mode
        highlight_set = set(highlight_words or [])
        bg  = df_data[~df_data["word"].isin(highlight_set)]
        hi  = df_data[df_data["word"].isin(highlight_set)]

        # Background: coloured by cluster but dimmed
        for cid in range(N_CLUSTERS):
            sub = bg[bg["cluster"] == cid]
            if sub.empty:
                continue
            fig.add_trace(go.Scatter3d(
                x=sub.x, y=sub.y, z=sub.z,
                mode="markers",
                marker=dict(size=2, color=cluster_color(cid), opacity=bg_opacity * 0.25, line=dict(width=0)),
                hovertext=sub.word, hoverinfo="text",
                name=cluster_label(cid), legendgroup=str(cid), showlegend=False,
            ))

        # Highlighted words: bright, large, labelled
        if not hi.empty:
            # Colour each highlighted word by its own cluster
            for cid in hi["cluster"].unique():
                sub = hi[hi["cluster"] == cid]
                color = cluster_color(cid)
                fig.add_trace(go.Scatter3d(
                    x=sub.x, y=sub.y, z=sub.z,
                    mode="markers+text",
                    marker=dict(
                        size=np.clip(sub.freq * 6 + 8, 8, 16),
                        color=color,
                        opacity=1.0,
                        line=dict(width=1.5, color="rgba(255,255,255,0.4)"),
                    ),
                    text=sub.word,
                    textfont=dict(size=12, color=color, family="Space Mono"),
                    textposition="top center",
                    hovertext=[
                        f"<b>{r.word}</b><br>{cluster_label(cid)}<br>freq: {r.freq:.2f}"
                        for _, r in sub.iterrows()
                    ],
                    hoverinfo="text",
                    name=f"{highlight_label} ({cluster_label(cid)})",
                ))

    fig.update_layout(
        paper_bgcolor="#02040e",
        scene=dict(
            bgcolor="#02040e",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, showbackground=False, title=""),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, showbackground=False, title=""),
            zaxis=dict(showgrid=False, zeroline=False, showticklabels=False, showbackground=False, title=""),
            camera=dict(eye=dict(x=1.6, y=1.6, z=0.8)),
            aspectmode="cube",
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        height=760,
        legend=dict(
            font=dict(color="#7a90bb", family="Space Mono", size=10),
            bgcolor="rgba(2,4,14,0.88)",
            bordercolor="#182040",
            borderwidth=1,
            x=0.01, y=0.99,
            itemsizing="constant",
        ),
        uirevision="static",
    )
    return fig


def get_similar(word, topn=20):
    if word not in word_to_idx:
        return []
    sims = cosine_similarity([vectors[word_to_idx[word]]], vectors)[0]
    ranked = np.argsort(sims)[::-1][1:topn + 1]
    return [(words[i], float(sims[i])) for i in ranked]


def chips(word_list, color):
    return "".join(
        f'<span class="chip" style="color:{color};border-color:{color}44;background:{color}11;">{w}</span>'
        for w in word_list
    )


# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding:10px 0 28px 0;">
  <h1 style="font-size:2.8rem;margin:0;line-height:1;
     background:linear-gradient(100deg,#60a5fa 0%,#a78bfa 50%,#f472b6 100%);
     -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
    🌌 Word Galaxy
  </h1>
  <p style="color:#3a5080;font-family:'Space Mono',monospace;font-size:11px;
     letter-spacing:0.15em;margin-top:8px;text-transform:uppercase;">
    Semantic Embedding Explorer · Cosmopedia · Word2Vec + KMeans + UMAP
  </p>
</div>
""", unsafe_allow_html=True)

if not data_loaded:
    st.error("Artifacts not found. Run `kaggle_train.ipynb` first and place the 4 output files here.")
    st.code("embeddings.parquet  vectors.npy  words.pkl  cluster_names.pkl", language="text")
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div style="text-align:center;padding:8px 0 20px;font-family:Space Mono,monospace;font-size:10px;letter-spacing:0.15em;color:#3a5080;text-transform:uppercase;">Corpus</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Words", f"{len(df):,}")
    c2.metric("Clusters", N_CLUSTERS)
    c3.metric("Dims", "150→3")

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<div class="lbl">Display</div>', unsafe_allow_html=True)
    show_labels = st.toggle("Word labels", value=False,
                            help="Labels get crowded — best used with 'highlight' modes")
    bg_opacity  = st.slider("Point brightness", 0.1, 1.0, 0.65, 0.05)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<div class="lbl">Clusters on Globe</div>', unsafe_allow_html=True)
    st.caption("Each cluster was discovered automatically by KMeans on the 150-d vectors.")

    # Show all clusters with their auto-generated names
    for cid, name in sorted(cluster_names.items()):
        color = cluster_color(cid)
        st.markdown(
            f'<div style="margin:5px 0;font-family:Space Mono,monospace;font-size:11px;">'
            f'<span style="color:{color};font-weight:700;">C{cid}</span>'
            f'<span style="color:#3a5080;"> · </span>'
            f'<span style="color:#7a90bb;">{name}</span></div>',
            unsafe_allow_html=True
        )

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<div style="font-family:Space Mono,monospace;font-size:10px;color:#2a3a5a;text-align:center;padding:8px 0;line-height:1.8;">Drag to rotate · Scroll to zoom<br>Click legend to isolate clusters</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🌍  Globe", "🔍  Explorer", "⚖️  Compare", "🧮  Analogy", "📚  Guide"
])


# ══════════════════════════════════════════════════════════
# TAB 1 — GLOBE  (full cluster view)
# ══════════════════════════════════════════════════════════
with tab1:
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    globe_col, info_col = st.columns([4, 1], gap="large")

    with globe_col:
        fig = build_figure(df, show_labels=show_labels, bg_opacity=bg_opacity, color_mode="cluster")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption("💡 Every colour = one KMeans cluster discovered from the data · Drag to rotate · Scroll to zoom · Click legend to isolate")

    with info_col:
        st.markdown("<div style='padding-top:16px;'>", unsafe_allow_html=True)
        st.markdown('<div class="lbl">Discovered Clusters</div>', unsafe_allow_html=True)
        for cid, name in sorted(cluster_names.items()):
            color = cluster_color(cid)
            word_chips = chips(name.split(", "), color)
            st.markdown(f"""
            <div class="card card-accent" style="border-left-color:{color};margin-bottom:8px;padding:12px 16px;">
              <div style="font-family:'Space Mono',monospace;font-size:10px;color:{color};font-weight:700;margin-bottom:6px;">
                C{cid}
              </div>
              {word_chips}
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# TAB 2 — EXPLORER  (click/type a word → see its cluster)
# ══════════════════════════════════════════════════════════
with tab2:
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    st.markdown("### 🔍 Word Explorer")
    st.markdown("<p style='color:#4a6090;font-size:14px;margin-bottom:20px;'>Type a word to see which cluster it belongs to, its neighbours, and where it sits on the globe.</p>", unsafe_allow_html=True)

    inp_col, ctrl_col = st.columns([3, 1], gap="large")
    with inp_col:
        target = st.text_input("", placeholder="Type any word: forest, love, king, war …",
                               key="exp_word", label_visibility="collapsed").strip().lower()
    with ctrl_col:
        topn = st.slider("Neighbours", 5, 40, 20, key="topn")

    if target:
        if target not in word_to_idx:
            st.warning(f"**'{target}'** not in vocabulary. Try a more common word.")
        else:
            idx = word_to_idx[target]
            cid = int(df.loc[df["word"] == target, "cluster"].values[0])
            color = cluster_color(cid)
            clabel = cluster_label(cid)

            # Word info card
            st.markdown(f"""
            <div class="card card-accent" style="border-left-color:{color}; margin-bottom:16px;">
              <div style="display:flex; align-items:center; gap:16px;">
                <div style="font-family:'Space Mono',monospace; font-size:1.6rem; color:{color}; font-weight:700;">{target}</div>
                <div>
                  <div style="font-family:'Space Mono',monospace; font-size:10px; color:#3a5080; letter-spacing:0.15em; text-transform:uppercase;">belongs to</div>
                  <div style="font-family:'Space Mono',monospace; font-size:13px; color:{color};">{clabel}</div>
                  <div style="font-family:'Space Mono',monospace; font-size:11px; color:#3a5080; margin-top:4px;">
                    Full cluster: {cluster_names[cid]}
                  </div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            similars  = get_similar(target, topn=topn)
            sim_words = [w for w, _ in similars]

            fig2 = build_figure(df, highlight_words=[target] + sim_words,
                                highlight_label=f"'{target}' + neighbours",
                                show_labels=True, bg_opacity=bg_opacity,
                                color_mode="highlight")
            st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

            left, right = st.columns(2, gap="large")
            with left:
                st.markdown(f"#### Neighbours of **{target}**")
                scores_df = pd.DataFrame(similars, columns=["Word", "Cosine Similarity"])

                # Annotate with cluster
                scores_df["Cluster"] = scores_df["Word"].apply(
                    lambda w: cluster_label(int(df.loc[df["word"]==w,"cluster"].values[0]))
                    if w in word_to_idx else "?"
                )
                st.dataframe(
                    scores_df.style
                        .background_gradient(subset=["Cosine Similarity"], cmap="Blues")
                        .format({"Cosine Similarity": "{:.4f}"}),
                    use_container_width=True, hide_index=True, height=460,
                )

            with right:
                st.markdown("#### Similarity Scores")
                bar_fig = go.Figure(go.Bar(
                    x=[s for _, s in similars],
                    y=[w for w, _ in similars],
                    orientation="h",
                    marker=dict(
                        color=[s for _, s in similars],
                        colorscale="Blues", showscale=False,
                    ),
                    hovertemplate="%{y}: %{x:.4f}<extra></extra>",
                ))
                bar_fig.update_layout(
                    paper_bgcolor="#060818", plot_bgcolor="#060818",
                    font=dict(color="#8899cc", family="Space Mono", size=11),
                    xaxis=dict(showgrid=True, gridcolor="#111830", range=[0,1]),
                    yaxis=dict(autorange="reversed"),
                    margin=dict(l=0,r=10,t=10,b=10), height=460,
                )
                st.plotly_chart(bar_fig, use_container_width=True, config={"displayModeBar": False})


# ══════════════════════════════════════════════════════════
# TAB 3 — COMPARE
# ══════════════════════════════════════════════════════════
with tab3:
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    st.markdown("### ⚖️ Compare Word Groups")
    st.markdown("<p style='color:#4a6090;font-size:14px;margin-bottom:20px;'>Enter up to 4 comma-separated groups. See how they sit on the globe and how close they are to each other.</p>", unsafe_allow_html=True)

    GROUP_COLORS = {"Group A":"#60a5fa","Group B":"#f472b6","Group C":"#4ade80","Group D":"#fb923c"}

    col_a, col_b = st.columns(2, gap="large")
    col_c, col_d = st.columns(2, gap="large")
    for col, key, label, color in [
        (col_a,"ga","GROUP A","#60a5fa"), (col_b,"gb","GROUP B","#f472b6"),
        (col_c,"gc","GROUP C (optional)","#4ade80"), (col_d,"gd","GROUP D (optional)","#fb923c"),
    ]:
        with col:
            st.markdown(f"<span style='color:{color};font-family:Space Mono;font-size:12px;letter-spacing:0.1em;'>● {label}</span>", unsafe_allow_html=True)
            st.text_area("", placeholder="word1, word2, word3 …", height=90, key=key, label_visibility="collapsed")

    def parse(raw): return [w.strip().lower() for w in raw.split(",") if w.strip()]

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    if st.button("🚀  Visualise"):
        groups = {k: v for k,v in {
            "Group A": parse(st.session_state.get("ga","")),
            "Group B": parse(st.session_state.get("gb","")),
            "Group C": parse(st.session_state.get("gc","")),
            "Group D": parse(st.session_state.get("gd","")),
        }.items() if v}

        all_words = [w for v in groups.values() for w in v]
        not_found = [w for w in all_words if w not in word_to_idx]
        if not_found:
            st.warning(f"Not in vocab (ignored): {', '.join(not_found)}")

        valid_words = [w for w in all_words if w in word_to_idx]
        if valid_words:
            fig3 = build_figure(df, highlight_words=valid_words,
                                show_labels=True, bg_opacity=bg_opacity * 0.4,
                                color_mode="highlight")
            st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})

            # Show which cluster each word lands in
            st.markdown("#### Cluster membership")
            rows = []
            for grp, wlist in groups.items():
                for w in wlist:
                    if w in word_to_idx:
                        cid = int(df.loc[df["word"]==w,"cluster"].values[0])
                        rows.append({"Group": grp, "Word": w, "Cluster": cluster_label(cid)})
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            # Similarity matrix A × B
            ga2 = [w for w in groups.get("Group A",[]) if w in word_to_idx]
            gb2 = [w for w in groups.get("Group B",[]) if w in word_to_idx]
            if ga2 and gb2:
                st.markdown("#### Cosine Similarity — Group A × Group B")
                mat = cosine_similarity(
                    np.array([vectors[word_to_idx[w]] for w in ga2]),
                    np.array([vectors[word_to_idx[w]] for w in gb2])
                )
                st.dataframe(
                    pd.DataFrame(mat, index=ga2, columns=gb2)
                        .style.background_gradient(cmap="RdYlGn", vmin=0, vmax=1)
                        .format("{:.3f}"),
                    use_container_width=True
                )


# ══════════════════════════════════════════════════════════
# TAB 4 — ANALOGY
# ══════════════════════════════════════════════════════════
with tab4:
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    st.markdown("### 🧮 Word Analogy Calculator")
    st.markdown("""<p style='color:#4a6090;font-size:14px;margin-bottom:4px;'>
    Vector arithmetic: <b style='color:#a0b8e0'>A − B + C ≈ ?</b></p>
    <p style='color:#3a5070;font-size:13px;margin-bottom:24px;'>
    <i>king − man + woman ≈ queen</i> &nbsp;·&nbsp; <i>paris − france + germany ≈ berlin</i></p>
    """, unsafe_allow_html=True)

    a_col, b_col, c_col, btn_col = st.columns([2,2,2,1], gap="medium")
    for col, key, label, color, placeholder in [
        (a_col,"ana_a","A  (add)","#60a5fa","king"),
        (b_col,"ana_b","B  (subtract)","#f472b6","man"),
        (c_col,"ana_c","C  (add)","#4ade80","woman"),
    ]:
        with col:
            st.markdown(f"<span style='color:{color};font-family:Space Mono;font-size:11px;letter-spacing:0.1em;'>{label}</span>", unsafe_allow_html=True)
            st.text_input("", placeholder=placeholder, key=key, label_visibility="collapsed")
    with btn_col:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        run_analogy = st.button("→  Solve", key="ana_btn")

    st.caption("Quick examples:")
    ex_cols = st.columns(4)
    EXAMPLES = [("king","man","woman"),("paris","france","germany"),("doctor","man","woman"),("winter","cold","hot")]
    ex_triggered = None
    for col, (a,b,c) in zip(ex_cols, EXAMPLES):
        if col.button(f"{a}−{b}+{c}", key=f"ex_{a}"):
            ex_triggered = (a,b,c)

    word_a = st.session_state.get("ana_a","").strip().lower()
    word_b = st.session_state.get("ana_b","").strip().lower()
    word_c = st.session_state.get("ana_c","").strip().lower()

    if ex_triggered:
        word_a, word_b, word_c = ex_triggered
        run_analogy = True

    if run_analogy and word_a:
        missing = [w for w in [word_a, word_b, word_c] if w and w not in word_to_idx]
        if missing:
            st.warning(f"Not in vocabulary: {', '.join(missing)}")
        else:
            positive = [w for w in [word_a, word_c] if w]
            negative = [w for w in [word_b] if w]
            try:
                vec = np.zeros(vectors.shape[1], dtype="float32")
                for w in positive:
                    v = vectors[word_to_idx[w]]; vec += v / (np.linalg.norm(v)+1e-9)
                for w in negative:
                    v = vectors[word_to_idx[w]]; vec -= v / (np.linalg.norm(v)+1e-9)

                sims = cosine_similarity([vec], vectors)[0]
                exclude = set(positive + negative)
                ranked  = [(words[i], float(sims[i])) for i in np.argsort(sims)[::-1]
                           if words[i] not in exclude][:8]
                top_word, top_score = ranked[0]
                top_cid   = int(df.loc[df["word"]==top_word,"cluster"].values[0])
                top_color = cluster_color(top_cid)

                eq = f"{word_a}"
                if word_b: eq += f" − {word_b}"
                if word_c: eq += f" + {word_c}"

                st.markdown(f"""
                <div class="analogy-box">
                  <div style="color:#4a6090;font-size:10px;letter-spacing:0.15em;text-transform:uppercase;margin-bottom:12px;">Result</div>
                  <div style="font-size:1.5rem;color:#dce8ff;line-height:1.6;margin-bottom:10px;">
                    <span style="color:#60a5fa">{word_a}</span>
                    {"<span style='color:#4a6090'> − </span><span style='color:#f472b6'>" + word_b + "</span>" if word_b else ""}
                    {"<span style='color:#4a6090'> + </span><span style='color:#4ade80'>" + word_c + "</span>" if word_c else ""}
                    <span style="color:#4a6090"> ≈ </span>
                    <span style="color:{top_color};font-weight:700;font-size:1.8rem;">{top_word}</span>
                    <span style="color:#3a5080;font-size:0.8rem;margin-left:10px;">({top_score:.3f})</span>
                  </div>
                  <div style="font-family:'Space Mono',monospace;font-size:11px;color:#4a7090;margin-bottom:6px;">
                    Cluster: {cluster_label(top_cid)}
                  </div>
                  <div style="color:#3a5080;font-size:11px;">
                    Also close: {" · ".join(f'<span style="color:#6080aa">{w}</span>' for w,_ in ranked[1:5])}
                  </div>
                </div>
                """, unsafe_allow_html=True)

                # Show on globe
                highlight_ws = list({word_a, word_b, word_c} & set(word_to_idx)) + [top_word] + [w for w,_ in ranked[1:3]]
                fig4 = build_figure(df, highlight_words=highlight_ws,
                                    highlight_label="Analogy",
                                    show_labels=True, bg_opacity=bg_opacity * 0.4,
                                    color_mode="highlight")
                st.plotly_chart(fig4, use_container_width=True, config={"displayModeBar": False})

            except Exception as e:
                st.error(f"Error: {e}")


# ══════════════════════════════════════════════════════════
# TAB 5 — GUIDE
# ══════════════════════════════════════════════════════════
with tab5:
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    st.markdown("### 📚 How to Read the Word Galaxy")
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    g1, g2 = st.columns(2, gap="large")
    with g1:
        st.markdown("""
        <div class="card card-accent" style="border-left-color:#60a5fa;">
          <div style="font-family:'Space Mono',monospace;color:#60a5fa;font-size:12px;font-weight:700;margin-bottom:12px;">🌐 What is a word embedding?</div>
          <p style="color:#8899cc;font-size:13px;line-height:1.9;margin:0;">
            Every word is mapped to 150 numbers by <b style="color:#a0b8e0">Word2Vec</b> trained on stories.
            Words in similar contexts get similar vectors — similar meaning = close position on the globe.
          </p>
        </div>
        <div class="card card-accent" style="border-left-color:#4ade80;margin-top:16px;">
          <div style="font-family:'Space Mono',monospace;color:#4ade80;font-size:12px;font-weight:700;margin-bottom:12px;">🌍 Why a sphere — and how?</div>
          <p style="color:#8899cc;font-size:13px;line-height:1.9;margin:0;">
            <b style="color:#a0b8e0">UMAP</b> compresses 150 dims → 3D with
            <code>spread=2.0, min_dist=0.3</code> so points spread out instead of collapsing flat.
            Each point is then L2-normalised to land on a unit sphere surface.
          </p>
        </div>
        <div class="card card-accent" style="border-left-color:#a78bfa;margin-top:16px;">
          <div style="font-family:'Space Mono',monospace;color:#a78bfa;font-size:12px;font-weight:700;margin-bottom:12px;">🎨 Dynamic clusters — how they work</div>
          <p style="color:#8899cc;font-size:13px;line-height:1.9;margin:0;">
            Clusters are NOT hardcoded. <b style="color:#a0b8e0">KMeans</b> runs on the raw 150-d vectors
            and discovers groups automatically. Each word gets a cluster ID saved in the parquet file —
            so clicking any word immediately shows which cluster it belongs to.
          </p>
        </div>
        """, unsafe_allow_html=True)

    with g2:
        st.markdown("""
        <div class="card card-accent" style="border-left-color:#f472b6;">
          <div style="font-family:'Space Mono',monospace;color:#f472b6;font-size:12px;font-weight:700;margin-bottom:12px;">🧮 Cosine similarity</div>
          <div style="font-family:'Space Mono',monospace;font-size:12px;line-height:2.4;">
            <span style="color:#4ade80">1.00</span><span style="color:#4a6090"> → </span>near-synonyms<br>
            <span style="color:#60a5fa">0.7–0.9</span><span style="color:#4a6090"> → </span>strongly related<br>
            <span style="color:#a78bfa">0.4–0.7</span><span style="color:#4a6090"> → </span>same topic<br>
            <span style="color:#f472b6">&lt; 0.3</span><span style="color:#4a6090"> → </span>unrelated
          </div>
        </div>
        <div class="card card-accent" style="border-left-color:#fb923c;margin-top:16px;">
          <div style="font-family:'Space Mono',monospace;color:#fb923c;font-size:12px;font-weight:700;margin-bottom:12px;">🚀 How to explore</div>
          <div style="color:#8899cc;font-size:13px;line-height:2.2;">
            <b style="color:#a0b8e0">Globe</b> — full sphere coloured by KMeans cluster<br>
            <b style="color:#a0b8e0">Explorer</b> — type a word → see its cluster + neighbours<br>
            <b style="color:#a0b8e0">Compare</b> — enter groups → cluster membership table<br>
            <b style="color:#a0b8e0">Analogy</b> — king − man + woman = ?
          </div>
        </div>
        <div class="card card-accent" style="border-left-color:#FFD700;margin-top:16px;">
          <div style="font-family:'Space Mono',monospace;color:#FFD700;font-size:12px;font-weight:700;margin-bottom:12px;">⚠️ Limitations</div>
          <p style="color:#8899cc;font-size:13px;line-height:1.9;margin:0;">
            Word2Vec gives one vector per word — <i>bank</i> (river) and <i>bank</i> (money) share the same point.
            The 3D view also compresses information: nearby points on the globe may be farther apart in 150-d space.
          </p>
        </div>
        """, unsafe_allow_html=True)