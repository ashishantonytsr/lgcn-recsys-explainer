import pandas as pd
import torch
from models import LightGCN_PyG, PyG_CounterfactualGenerator, ScalableDataEngine
from torch_geometric.utils import k_hop_subgraph

import streamlit as st

# ==========================================
# 1. CORE CONFIGURATION & CACHING
# ==========================================
st.set_page_config(page_title="LightGCN Explainer", layout="wide")
DEVICE = torch.device('cpu') # Enforce CPU for local web stability
MOVIE_DATA_PATH = "data/movies.csv"
RATINGS_DATA_PATH = "data/ratings.csv"

@st.cache_data
def load_data():
    """Loads and processes CSV data, applying integer casting and global masks."""
    # 1. Load Data
    ratings_df = pd.read_csv(RATINGS_DATA_PATH)
    ratings_df.columns = ['UserID', 'MovieID', 'Rating', 'Timestamp']

    movies_df = pd.read_csv(MOVIE_DATA_PATH)
    movies_df.columns = ['MovieID', 'Title', 'Genres']
    movies_df['MovieID'] = movies_df['MovieID'].astype(int)
    movie_dict = movies_df.set_index('MovieID')['Title'].to_dict()
    genre_dict = movies_df.set_index("MovieID")["Genres"].to_dict()

    # 2. Initialize Engine to build exact PyG graph
    engine = ScalableDataEngine()
    pyg_data = engine.generate_pyg_data(file_path=RATINGS_DATA_PATH).to(DEVICE)

    # Reconstruct mappings
    user_mapping = {v: k for k, v in engine.user_decoder.items()}
    item_mapping = {v: k for k, v in engine.item_decoder.items()}

    return (
        engine,
        pyg_data,
        ratings_df,
        movie_dict,
        genre_dict,
        user_mapping,
        item_mapping,
    )

@st.cache_resource
def load_models(total_nodes):
    """Loads pre-trained weights safely into memory once."""
    lightgcn = LightGCN_PyG(total_nodes, embedding_dim=64, n_layers=3).to(DEVICE)
    generator = PyG_CounterfactualGenerator(emb_dim=64).to(DEVICE)
    
    lightgcn.load_state_dict(torch.load("models/lgcn_v2.pth", map_location=DEVICE, weights_only=True))
    generator.load_state_dict(torch.load("models/gen_v1_tuned.pth", map_location=DEVICE, weights_only=True))
    
    lightgcn.eval()
    generator.eval()
    return lightgcn, generator

# Boot Sequence
with st.spinner("Initializing Graph Data & Models..."):
    engine, pyg_data, ratings_df, movie_dict, genre_dict, user_mapping, item_mapping = (
        load_data()
    )
    lightgcn, generator = load_models(engine.total_nodes)

# ==========================================
# 2. INFERENCE FUNCTIONS
# ==========================================
def get_user_history(target_user):
    """Fetches full global history for a user."""
    global_seen_raw = (
        ratings_df[ratings_df["UserID"] == target_user]
        .sort_values(by="Rating", ascending=False)["MovieID"]
        .tolist()
    )
    global_seen_indices = [item_mapping[m] for m in global_seen_raw if m in item_mapping]
    seen_titles = [movie_dict.get(int(m), f"Unknown ID {m}") for m in global_seen_raw]
    return global_seen_raw, global_seen_indices, seen_titles

def get_recommendations(user_idx, global_seen_indices, k=10):
    """Generates Top-K using global masking."""
    with torch.no_grad():
        embs = lightgcn(pyg_data.edge_index)
        u_emb = embs[user_idx]
        i_embs = embs[engine.num_users:]
        
        scores = torch.matmul(i_embs, u_emb)
        # Apply global mask
        scores[torch.tensor(global_seen_indices).to(DEVICE)] = -float('inf')
        
        top_indices = torch.topk(scores, k).indices.tolist()
        return top_indices

def run_explainer(user_idx, target_idx, comp_idx, threshold=0.7):
    """Extracts 3-hop subgraph and calculates counterfactual mask."""
    subset, sub_edge_index, mapping, _ = k_hop_subgraph(
        node_idx=[user_idx, target_idx + engine.num_users, comp_idx + engine.num_users], 
        num_hops=3, edge_index=pyg_data.edge_index, relabel_nodes=True)
        
    local_u = mapping[0].item()
    neighbors = sub_edge_index[1][sub_edge_index[0] == local_u]
    if len(neighbors) == 0: 
        neighbors = sub_edge_index[0][sub_edge_index[1] == local_u]
    
    with torch.no_grad():
        base_sub = lightgcn.embedding.weight[subset]
        raw_logits = generator(base_sub[local_u], base_sub[mapping[1].item()], base_sub[mapping[2].item()], base_sub[neighbors])
        keep_probs = torch.softmax(raw_logits, dim=-1)[:, 1]
        
    dropped_local = neighbors[keep_probs < threshold]
    kept_local = neighbors[keep_probs >= threshold]
    
    dropped_global = subset[dropped_local] - engine.num_users
    kept_global = subset[kept_local] - engine.num_users
    
    dropped_items = [i.item() for i in dropped_global if i >= 0]
    kept_items = [i.item() for i in kept_global if i >= 0]
    
    return kept_items, dropped_items

# ==========================================
# 3. STREAMLIT UI LAYOUT
# ==========================================
st.title("LightGCN Counterfactual Explainer")
st.markdown("Interactive inference dashboard demonstrating graph over-smoothing and counterfactual vulnerabilities.")

# --- SIDEBAR ---
st.sidebar.header("Control Panel")
selected_user_id = st.sidebar.selectbox("Select User Profile", options=sorted(list(user_mapping.keys())), index=1) # Defaults to User 2
user_idx = user_mapping[selected_user_id]

# --- MAIN DASHBOARD ---
raw_history, history_indices, history_titles = get_user_history(selected_user_id)
top_10_indices = get_recommendations(user_idx, history_indices)

col1, col2 = st.columns(2)

with col1:
    st.header(f"History (User {selected_user_id})")
    st.markdown(f"*Total Movies Rated: {len(history_titles)}*")
    history_genres = [genre_dict.get(int(m), "-") for m in raw_history]
    history_df = pd.DataFrame({"Watched Movies": history_titles})
    st.dataframe(history_df, width="stretch", height=300)

with col2:
    st.header("Top Recommendations")
    st.markdown("*Based on global masking of history*")
    rec_titles = [movie_dict.get(int(engine.item_decoder[i]), f"Unknown ID {i}") for i in top_10_indices]
    rec_genres = [
        genre_dict.get(int(engine.item_decoder[i]), "-") for i in top_10_indices
    ]
    rec_df = pd.DataFrame({"Rank": range(1, 11), "Recommended Movie": rec_titles}).set_index("Rank")
    st.dataframe(rec_df, width="stretch", height=300)

# --- EXPLAINER DASHBOARD ---
st.divider()
st.header("The Explainer Engine")
st.markdown("Select the #1 Recommendation to see the structural anchors required to shift the prediction to the #2 alternative.") 

if st.button("Generate Counterfactual Explanation"):
    with st.spinner("Extracting 3-hop subgraph and running Gumbel-Softmax mask..."):
        target_idx = top_10_indices[0]
        comp_idx = top_10_indices[1]
        
        target_title = rec_titles[0]
        comp_title = rec_titles[1]
        
        kept, dropped = run_explainer(user_idx, target_idx, comp_idx)
        
        dropped_titles = [movie_dict.get(int(engine.item_decoder[i]), f"Unknown ID {i}") for i in dropped]
        kept_titles = [movie_dict.get(int(engine.item_decoder[i]), f"Unknown ID {i}") for i in kept]
        
        # Display Narrative
        st.subheader("Counterfactual Logic")
        if len(dropped_titles) == 0:
            st.warning(f"The recommendation '{target_title}' is too strongly anchored globally. No local edges could be dropped to change it to '{comp_title}'.")
        else:
            dropped_sample = ', '.join([f"**'{t}'**" for t in dropped_titles[:3]])
            others_text = f" and **{len(dropped_titles) - 3} others**" if len(dropped_titles) > 3 else ""
            st.success(f"If User {selected_user_id} had NOT interacted with {dropped_sample}{others_text}, the recommendation would change from **'{target_title}'** to **'{comp_title}'**.")
        
        # Display Split Details
        ex_col1, ex_col2 = st.columns(2)
        with ex_col1:
            with st.expander(f"✂️ View Severed History (Dropped: {len(dropped_titles)})"):
                for t in dropped_titles: 
                    st.write(f"- {t}")
        with ex_col2:
            with st.expander(f"🔗 View Structural Anchors (Kept: {len(kept_titles)})"):
                for t in kept_titles: 
                    st.write(f"- {t}")
