import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.manifold import TSNE

# ------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------

st.set_page_config(
    page_title="t-SNE Dashboard",
    page_icon="🧠",
    layout="wide"
)

# ------------------------------------------------
# CSS
# ------------------------------------------------

st.markdown("""
<style>

h1{
text-align:center;
color:#1e3a8a;
}

[data-testid="metric-container"]{
background:white;
padding:15px;
border-radius:15px;
box-shadow:0px 2px 10px rgba(0,0,0,0.1);
}

</style>
""", unsafe_allow_html=True)

# ------------------------------------------------
# TITLE
# ------------------------------------------------

st.title("🧠 t-SNE Visualization Dashboard")

st.markdown(
"""
<h4 style='text-align:center;color:gray'>
MNIST Digit Visualization using t-SNE
</h4>
""",
unsafe_allow_html=True
)

st.divider()

# ------------------------------------------------
# LOAD DATA
# ------------------------------------------------

df = pd.read_csv(
    "data/train.csv"
)

# ------------------------------------------------
# SIDEBAR
# ------------------------------------------------

st.sidebar.title("⚙️ t-SNE Parameters")

sample_size = st.sidebar.slider(
    "Sample Size",
    500,
    5000,
    1000,
    step=500
)

perplexity = st.sidebar.slider(
    "Perplexity",
    5,
    50,
    30
)

# ------------------------------------------------
# SAMPLE DATA
# ------------------------------------------------

sample = df.sample(
    n=sample_size,
    random_state=42
)

y = sample["label"]

X = sample.drop(
    "label",
    axis=1
)

# ------------------------------------------------
# t-SNE
# ------------------------------------------------

tsne = TSNE(
    n_components=2,
    perplexity=perplexity,
    random_state=42
)

X_tsne = tsne.fit_transform(X)

# ------------------------------------------------
# KPI CARDS
# ------------------------------------------------

c1,c2,c3,c4 = st.columns(4)

with c1:
    st.metric(
        "Samples",
        sample_size
    )

with c2:
    st.metric(
        "Features",
        X.shape[1]
    )

with c3:
    st.metric(
        "Classes",
        len(y.unique())
    )

with c4:
    st.metric(
        "Perplexity",
        perplexity
    )

st.divider()

# ------------------------------------------------
# t-SNE VISUALIZATION
# ------------------------------------------------

st.subheader(
    "📊 Digit Clusters"
)

tsne_df = pd.DataFrame(
    {
        "TSNE1": X_tsne[:,0],
        "TSNE2": X_tsne[:,1],
        "Digit": y.astype(str)
    }
)

fig = px.scatter(
    tsne_df,
    x="TSNE1",
    y="TSNE2",
    color="Digit",
    title="MNIST Digit Clusters",
    height=700
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ------------------------------------------------
# CLASS DISTRIBUTION
# ------------------------------------------------

st.subheader(
    "📈 Digit Distribution"
)

count = y.value_counts()

pie = px.pie(
    values=count.values,
    names=count.index,
    hole=0.4
)

st.plotly_chart(
    pie,
    use_container_width=True
)

st.divider()

# ------------------------------------------------
# SAMPLE DATASET
# ------------------------------------------------

st.subheader(
    "📂 Sample Dataset"
)

st.dataframe(
    sample.head(20),
    use_container_width=True
)

st.divider()

# ------------------------------------------------
# TSNE OUTPUT
# ------------------------------------------------

st.subheader(
    "🎯 Reduced Features"
)

st.dataframe(
    tsne_df.head(20),
    use_container_width=True
)

# ------------------------------------------------
# DOWNLOAD
# ------------------------------------------------

csv = tsne_df.to_csv(
    index=False
)

st.download_button(
    "📥 Download t-SNE Output",
    csv,
    "TSNE_Output.csv",
    "text/csv"
)