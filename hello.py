# requirements


# neo4j
# pyvis
# openpyxl

import streamlit as st

st.set_page_config(layout="wide")

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from gemini_file_ import ask_gemini


from neo4j import GraphDatabase
from pyvis.network import Network
import streamlit.components.v1 as components
import pandas as pd
import io

# ── Theme toggle (adds CSS only, no UI structure change) ──────────
if "theme" not in st.session_state:
    st.session_state.theme = "dark"

def toggle_theme():
    st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"

is_dark = st.session_state.theme == "dark"

if is_dark:
    st.markdown("""
    <style>
    .stApp { background-color: #0e0e0e !important; color: #ffffff !important; }
    .stTabs [data-baseweb="tab-list"] { background: #1a1a2e; }
    .stTabs [data-baseweb="tab"] { color: #ffffff !important; }
    .stTabs [aria-selected="true"] { border-bottom: 3px solid #00FFFF !important; color: #00FFFF !important; }
    .stTextInput input { background-color: #1e1e1e !important; color: #fff !important; }
    .stMarkdown, .stText, p, label, h1, h2, h3 { color: #ffffff !important; }
    </style>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <style>
    .stApp { background-color: #f5f7fa !important; color: #111111 !important; }
    .stTabs [data-baseweb="tab-list"] { background: #ffffff; }
    .stTabs [data-baseweb="tab"] { color: #111111 !important; }
    .stTabs [aria-selected="true"] { border-bottom: 3px solid #0066ff !important; color: #0066ff !important; }
    .stTextInput input { background-color: #ffffff !important; color: #111 !important; }
    .stMarkdown, .stText, p, label, h1, h2, h3 { color: #111111 !important; }
    </style>
    """, unsafe_allow_html=True)

# Theme toggle button — top right, floated via HTML so it doesn't break layout
icon = "☀️ Light" if is_dark else "🌙 Dark"
st.markdown(f"""
<style>
#theme-btn-wrap {{
    position: fixed;
    top: 14px;
    right: 80px;
    z-index: 99999;
}}
#theme-btn-wrap button {{
    background: {"#1e1e1e" if is_dark else "#ffffff"};
    color: {"#00FFFF" if is_dark else "#0066ff"};
    border: 1px solid {"#00FFFF" if is_dark else "#0066ff"};
    border-radius: 8px;
    padding: 5px 14px;
    font-size: 13px;
    cursor: pointer;
    font-weight: 600;
}}
</style>
<div id="theme-btn-wrap">
  <form action="" method="get">
  </form>
</div>
""", unsafe_allow_html=True)
_tcol1, _tcol2 = st.columns([11, 1])
with _tcol2:
    st.button(icon, on_click=toggle_theme, key="theme_toggle")

# ── Original title (unchanged) ─────────────────────────────────────
# Title
# color:#00FFFF;
st.markdown(
    "<h1 style='text-align:center; '>AI-Powered Research Paper Summarizer & Insight Extractor</h1>",
    unsafe_allow_html=True
)

# Small description
st.markdown(
    "<p style='text-align:center; color:white;'>Ask questions and get AI-powered insights from research papers</p>",
    unsafe_allow_html=True
)

# Tabs

tab1, tab2 = st.tabs(['Research Paper QA', "Knowledge Graph Explorer"])


# Tab 1-> RAG Research Paper Question Answering 

with tab1:
    st.markdown("""
    <style>
    .stTextInput input {
        background-color: #F5F5F5;
        color: #000000;
        border-radius: 10px;
        border: 2px solid #00FFFF;
        padding: 10px;
    }
    </style>
    """, unsafe_allow_html=True)
    
    @st.cache_resource
    def load_vector_db():

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        vector_db = FAISS.load_local(
            "research_papers_faiss",
            embeddings,
            allow_dangerous_deserialization=True
        )

        return vector_db


    vector_db = load_vector_db()

    # Show total papers
    st.write("📚 Total Papers in Database:", vector_db.index.ntotal)

    # User input
    user_query = st.text_input("🔎 Ask a question about research papers:")

    # Search button
    if st.button("Search"):

        results = vector_db.similarity_search(user_query, k=3)

        content = ""

        for idx, doc in enumerate(results, 1):

            title = doc.metadata.get("title", f"Paper {idx}")

            content += f"""
            Paper Title: {title}

            Paper Content:
            {doc.page_content}

            """

        print("whole content",content )
        # Call Gemini
        with st.spinner("🤖 Analyzing research papers and generating insights..."):
            response = ask_gemini(content, user_query)
        print("gemini response", response)
        # -------------------------
        # Extract Answer and Paper
        # -------------------------

        answer = ""
        paper_titles = []

        if "Research Paper:" in response:
            parts = response.split("Research Paper:")
            
            answer = parts[0].replace("Answer:", "").strip()

            papers_text = parts[1].strip()

            # Split multiple papers by comma
            paper_titles = [p.strip() for p in papers_text.split(",")]

        else:
            answer = response.strip()

        # Show AI answer
        st.subheader("🤖 AI Generated Insight")
        st.write(answer)

        # -------------------------
        # Show Only Relevant Paper
        # -------------------------

        if paper_titles and "none" not in [p.lower() for p in paper_titles]:

            st.subheader("📄 Relevant Research Papers")

            for doc in results:

                title = doc.metadata.get("title", "")

                for p in paper_titles:

                    if title.lower() == p.lower():

                        with st.expander(f"📄 {title}"):

                            st.write(doc.page_content)

        else:
            st.warning("No relevant research paper found.")
            
            
            
with tab2:
    st.subheader("Knowledge Graph Explorer")            
    
    
    # Neo4j connection
    @st.cache_resource
    def get_driver():
        return GraphDatabase.driver(
            "neo4j://127.0.0.1:7687",
            auth=('neo4j','neo4j123')
        )
    
    driver = get_driver()
    
    # get domain
    
    @st.cache_data
    def get_domain():
        
        query=""" 
        MATCH (d:Domain)
        RETURN d.name as domain
        """
        
        with driver.session() as session:
            result = session.run(query)
            domains = [r["domain"] for r in result]
        
        normalized={}
        
        for d in domains:
            normalized[d.lower()]=d.title()
            
        return sorted(normalized.values())
        
        
    # domain selector
    domain = st.selectbox(
        "Select Research Domain",
        get_domain()
    )
    
    # Fetch Graph Data
    def get_graph_data(domain):
        
        query= """ 
        
        MATCH (p:Paper)-[:BELONGS_TO]->(d:Domain)
        WHERE toLower(d.name) = toLower($domain)
        
        OPTIONAL MATCH (p)<-[:WROTE]-(a:Author)
        OPTIONAL MATCH (p)-[:USES]-(m:Method)
        
        RETURN p.title AS paper,
        a.name AS author,
        m.name AS method,
        d.name AS domain
        """
        
        with driver.session() as session:
            result = session.run(query, domain=domain)
            return [r.data() for r in result]
        
    
    # Draw Graph — 3D connected graph, card preview + fullscreen page expand

    def draw_graph(data):
        import json

        nodes_map = {}
        edges_list = []

        def add_node(nid, label, color):
            if nid not in nodes_map:
                nodes_map[nid] = {"label": label, "color": color}

        # Build all nodes and edges so every node is connected
        for row in data:
            paper  = row["paper"]
            author = row["author"]
            method = row["method"]
            dom    = row["domain"]

            add_node(paper, paper, "#f97316")   # orange = paper

            if author:
                add_node(author, author, "#38bdf8")  # blue = author
                edges_list.append({"from": author, "to": paper})

            if method:
                add_node(method, method, "#22c55e")  # green = method
                edges_list.append({"from": paper, "to": method})

            if dom:
                add_node(dom, dom, "#a855f7")        # purple = domain
                edges_list.append({"from": paper, "to": dom})

        nodes_json = json.dumps([{"id": k, **v} for k, v in nodes_map.items()])
        edges_json = json.dumps(edges_list)

        html_3d = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
html, body {{ width:100%; height:100%; background:#111; overflow:hidden; font-family:sans-serif; }}

/* ── CARD (default small view) ── */
#card {{
  position: relative;
  width: 100%;
  height: 500px;
  background: #111;
  border-radius: 12px;
  border: 1px solid #2a2a2a;
  overflow: hidden;
}}
#graph-mini {{ width:100%; height:100%; }}

/* ── FULLSCREEN OVERLAY ── */
#overlay {{
  display: none;
  position: fixed;
  top: 0; left: 0;
  width: 100vw; height: 100vh;
  z-index: 2147483647;
  background: #0a0a0a;
}}
#overlay.show {{ display: block; }}
#graph-full {{ width:100%; height:100%; }}

/* ── EXPAND BUTTON on card ── */
#expand-btn {{
  position: absolute;
  top: 12px; right: 14px;
  z-index: 10;
  background: rgba(0,255,255,0.12);
  border: 1px solid #00FFFF;
  color: #00FFFF;
  padding: 6px 16px;
  border-radius: 8px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  letter-spacing: 0.5px;
}}
#expand-btn:hover {{ background: rgba(0,255,255,0.25); }}

/* ── CLOSE BUTTON inside fullscreen ── */
#close-btn {{
  position: fixed;
  top: 16px; right: 20px;
  z-index: 2147483647;
  background: rgba(220,50,50,0.85);
  border: none;
  color: #fff;
  padding: 8px 20px;
  border-radius: 8px;
  font-size: 14px;
  font-weight: 700;
  cursor: pointer;
}}
#close-btn:hover {{ background: rgb(220,50,50); }}

/* ── LEGEND ── */
.legend {{
  position: absolute;
  bottom: 14px; left: 14px;
  display: flex; gap: 14px; flex-wrap: wrap;
  z-index: 10;
}}
.leg {{ display:flex; align-items:center; gap:5px; font-size:11px; color:#bbb; }}
.dot {{ width:10px; height:10px; border-radius:50%; flex-shrink:0; }}
</style>
</head>
<body>

<!-- CARD VIEW -->
<div id="card">
  <div id="graph-mini"></div>
  <button id="expand-btn" onclick="openFull()">⛶ Expand to Full Screen</button>
  <div class="legend">
    <div class="leg"><div class="dot" style="background:#f97316"></div>Paper</div>
    <div class="leg"><div class="dot" style="background:#38bdf8"></div>Author</div>
    <div class="leg"><div class="dot" style="background:#22c55e"></div>Method</div>
    <div class="leg"><div class="dot" style="background:#a855f7"></div>Domain</div>
  </div>
</div>

<!-- FULLSCREEN VIEW -->
<div id="overlay">
  <div id="graph-full"></div>
  <button id="close-btn" onclick="closeFull()">✕ Close</button>
  <div class="legend" style="position:fixed; bottom:20px; left:20px;">
    <div class="leg"><div class="dot" style="background:#f97316"></div>Paper</div>
    <div class="leg"><div class="dot" style="background:#38bdf8"></div>Author</div>
    <div class="leg"><div class="dot" style="background:#22c55e"></div>Method</div>
    <div class="leg"><div class="dot" style="background:#a855f7"></div>Domain</div>
  </div>
</div>

<script src="https://unpkg.com/3d-force-graph@1.73.0/dist/3d-force-graph.min.js"></script>
<script>
const rawNodes = {nodes_json};
const rawEdges = {edges_json};

// Build graph data — all nodes and links connected
const gData = {{
  nodes: rawNodes.map(n => ({{ id: n.id, name: n.label, color: n.color }})),
  links: rawEdges.map(e => ({{ source: e.from, target: e.to }}))
}};

// Shared graph factory
function buildGraph(container, bgColor) {{
  const G = ForceGraph3D()(container)
    .backgroundColor(bgColor)
    .graphData(gData)
    .nodeLabel("name")
    .nodeColor(n => n.color)
    .nodeResolution(18)
    .nodeRelSize(8)
    .linkColor(() => "rgba(255,255,255,0.35)")
    .linkWidth(2)
    .linkDirectionalParticles(4)
    .linkDirectionalParticleSpeed(0.005)
    .linkDirectionalParticleWidth(2.5)
    .d3AlphaDecay(0.015)
    .d3VelocityDecay(0.25)
    .onNodeClick(node => {{
      const d = 160;
      const ratio = 1 + d / Math.hypot(node.x||1, node.y||1, node.z||1);
      G.cameraPosition(
        {{ x: node.x * ratio, y: node.y * ratio, z: node.z * ratio }},
        node, 900
      );
    }});
  return G;
}}

// Mini graph
const miniEl = document.getElementById("graph-mini");
const miniG = buildGraph(miniEl, "#111111");
miniG.width(miniEl.offsetWidth).height(500);

// Full graph — lazy init on first expand
let fullG = null;

function openFull() {{
  document.getElementById("overlay").classList.add("show");
  if (!fullG) {{
    const fullEl = document.getElementById("graph-full");
    fullG = buildGraph(fullEl, "#0a0a0a");
    fullG.width(window.innerWidth).height(window.innerHeight);
  }}
}}

function closeFull() {{
  document.getElementById("overlay").classList.remove("show");
}}

// Keep sizes correct on resize
window.addEventListener("resize", () => {{
  miniG.width(miniEl.offsetWidth).height(500);
  if (fullG) fullG.width(window.innerWidth).height(window.innerHeight);
}});
</script>
</body>
</html>"""

        with open("graph_3d.html", "w", encoding="utf-8") as f:
            f.write(html_3d)
        with open("graph_3d.html", "r", encoding="utf-8") as f:
            components.html(f.read(), height=520, scrolling=False)
    
    
    # display data
    if domain:
      st.subheader(f"Knowledge Graph for Domain: {domain}")  
      
      data = get_graph_data(domain)
      
      if len(data)==0:
          st.warning("No papers found")
          
      else:
        df= pd.DataFrame(data)
          
        papers = df['paper'].nunique()
        authors = df['author'].nunique()
        methods = df['method'].nunique()
          
        col1, col2, col3 =st.columns(3)
          
        col1.metric("Total Papers", papers)
        col2.metric("Total Authors", authors)
        col3.metric("Total Methods", methods)
          
        st.divider()
          
          
        st.subheader("Filtered Research Data")
        st.dataframe(df, use_container_width=True)
          
          
        #Export Excel Button
        
        excel_buffer = io.BytesIO()
        df.to_excel(excel_buffer, index=False)
        excel_buffer.seek(0)
        
        st.download_button(
            "Export Excel",
            excel_buffer,
            file_name=f"{domain}_research_data.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
          
        st.divider()
        
        st.subheader("Knowledge Graph Visualization")
        draw_graph(data)   # 3D — small by default, expand button to go fullscreen
          
          
        
            