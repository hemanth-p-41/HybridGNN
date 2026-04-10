import streamlit as st
import torch
from torch_geometric.data import Data
import numpy as np

# Mocking or loading functionality
@st.cache_resource
def load_system():
    # Return mock structures for demo bounds since we may not have trained models readily available.
    try:
        from model import HybridGNN
        model = HybridGNN(in_channels=768+7, hidden_channels=64, out_channels=2)
        model.load_state_dict(torch.load("hybrid_model.pt", map_location='cpu'))
        model.eval()
        return model
    except:
        return None

st.title("🛡️ Social Bot Detection System")
st.markdown("Detect social media bots using Hybrid Adaptive GNNs (GCN+GAT) & Behavioral Analysis.")

model = load_system()
if model is None:
    st.warning("Model 'hybrid_model.pt' not found. Please train the model first by running `python main.py`.")

st.sidebar.header("Input Profile")
input_option = st.sidebar.radio("Provide User Data:", ("Upload JSON", "Manual Input"))

if input_option == "Manual Input":
    st.subheader("Simulate Node Features")
    followers = st.number_input("Followers count:", min_value=0, value=100)
    followings = st.number_input("Followings count:", min_value=0, value=200)
    tweets = st.number_input("Tweets count:", min_value=0, value=50)
    
    if st.button("Detect Bot"):
        if model is None:
            st.error("Model not trained!")
        else:
            with st.spinner("Analyzing graph structure & features..."):
                # Simulate feature injection
                sim_x = torch.zeros(1, 768+7)
                # Assign simple behavior proxy
                sim_x[0, -7] = (followers+1)/(followings+1) # follow ratio
                sim_x[0, -3] = np.log(tweets+1) # entropy proxy
                
                # Predict
                out = model(sim_x, torch.tensor([[0], [0]], dtype=torch.long))
                probs = torch.softmax(out, dim=1).detach().numpy()[0]
                
                bot_prob = probs[1]
                if bot_prob > 0.5:
                    st.error(f"🤖 BOT DETECTED! Probability: {bot_prob*100:.2f}%")
                else:
                    st.success(f"👤 HUMAN USER! Bot Probability: {bot_prob*100:.2f}%")

st.markdown("---")
st.markdown("### System Architecture")
st.markdown("- **Pre-computed Embeddings**: DistilRoBERTa on Twitter profiles.\n- **Graph Base**: User-Follower relationships encoded in `Edge Index`.\n- **Bot Core**: Hybrid GNN fusion block with GAT attention vectors.")
