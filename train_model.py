import pandas as pd
import joblib

from sklearn.manifold import TSNE

print("Loading Dataset...")

df = pd.read_csv("data/train.csv")

# Take sample
df = df.sample(
    n=2000,
    random_state=42
)

y = df["label"]

X = df.drop(
    "label",
    axis=1
)

# t-SNE
tsne = TSNE(
    n_components=2,
    random_state=42,
    perplexity=30
)

X_tsne = tsne.fit_transform(X)

# Save output
tsne_df = pd.DataFrame(
    {
        "TSNE1": X_tsne[:,0],
        "TSNE2": X_tsne[:,1],
        "Digit": y.values
    }
)

tsne_df.to_csv(
    "models/tsne_data.csv",
    index=False
)

joblib.dump(
    tsne,
    "models/tsne_model.pkl"
)

print("t-SNE Output Saved")