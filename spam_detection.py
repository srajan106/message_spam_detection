# =============================================================================
# SPAM MESSAGE DETECTION USING SVM AND ANN
# =============================================================================
# Dataset  : SMS Spam Collection (UCI / Kaggle)
# Models   : Support Vector Machine (SVM) & Artificial Neural Network (ANN)
# Libraries: scikit-learn, pandas, numpy, matplotlib, seaborn
# =============================================================================
# HOW TO GET THE DATASET
# -----------------------
# Option A (Kaggle):
#   kaggle datasets download -d uciml/sms-spam-collection-dataset
#   unzip sms-spam-collection-dataset.zip
#   Rename to: spam.csv
#
# Option B (direct download):
#   import urllib.request
#   url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
#   urllib.request.urlretrieve(url, "smsspamcollection.zip")
#   # Unzip and rename to spam.csv, columns: label, message
#
# The script auto-generates a representative synthetic dataset if the file
# is not found — so it runs out of the box with no downloads required.
# =============================================================================

import os
import re
import string
import warnings
import numpy  as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection    import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm                import SVC
from sklearn.neural_network     import MLPClassifier
from sklearn.metrics            import (accuracy_score, precision_score,
                                        recall_score, f1_score,
                                        confusion_matrix, classification_report)
from sklearn.preprocessing      import LabelEncoder

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 ▸ DATASET LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset(filepath: str = "spam.csv") -> pd.DataFrame:
    """
    Load the SMS Spam Collection dataset.

    The file can have two layouts:
      • UCI format  : two columns separated by \\t  (label \\t message)
      • Kaggle format: CSV with a 'label'/'v1' column and a 'message'/'v2' column

    Falls back to a synthetic dataset when the file is absent so the script
    runs without any downloads.
    """
    if os.path.exists(filepath):
        # ── try CSV (Kaggle layout) ──────────────────────────────────────────
        try:
            df = pd.read_csv(filepath, encoding="latin-1")
            # Kaggle file has extra unnamed columns — drop them
            df = df[["v1", "v2"]].copy() if "v1" in df.columns else df[["label", "message"]].copy()
            df.columns = ["label", "message"]
            print(f"[INFO] Loaded real dataset: {len(df):,} rows from '{filepath}'")
            return df
        except Exception:
            pass

        # ── try TSV (UCI layout) ─────────────────────────────────────────────
        try:
            df = pd.read_csv(filepath, sep="\t", header=None,
                             names=["label", "message"], encoding="latin-1")
            print(f"[INFO] Loaded real dataset (TSV): {len(df):,} rows from '{filepath}'")
            return df
        except Exception as exc:
            print(f"[WARN] Could not parse '{filepath}': {exc}. Using synthetic data.")

    # ── synthetic fallback ───────────────────────────────────────────────────
    print("[INFO] 'spam.csv' not found — generating a synthetic dataset (5 000 rows).")
    print("       To use real data, place spam.csv in the same directory.\n")

    spam_templates = [
        "WINNER! You have been selected for a FREE prize. Call {} now!",
        "Congratulations! Claim your ${}0 reward today. Text STOP to opt out.",
        "URGENT: Your account will be suspended. Verify at http://fake-{}.com",
        "You are entitled to a £{} cash refund. Reply YES to claim.",
        "FREE entry in our weekly competition. Text WIN to 8{}4.",
        "Sexy singles in your area! Reply for HOT chat. £1.50/msg.",
        "You have won a Nokia phone. To claim call {} or visit our site.",
        "Your mobile number has been awarded a prize. Reply CLAIM now!",
        "Reminder: You have an unpaid invoice. Pay now or face legal action {}.",
        "100% FREE ringtones & wallpapers! Text RINGTONE to 6{}5.",
    ]
    ham_templates = [
        "Hey, are you coming to the meeting at {}?",
        "Can you pick up some milk on the way home? Thanks {}.",
        "I'll be there in about {} minutes.",
        "Happy birthday {}! Hope you have a great day.",
        "Don't forget we have dinner at {} tonight.",
        "Just checking in — how are you feeling today {}?",
        "The project deadline has been moved to {}.",
        "Can we reschedule our call to {}?",
        "Thanks for the help earlier {}. Really appreciated it.",
        "I finished the report. Let me know if you need anything else {}.",
    ]

    rng   = np.random.default_rng(0)
    n_ham, n_spam = 3_500, 1_500
    hams  = [t.format(rng.integers(1, 99)) for t in rng.choice(ham_templates,  n_ham)]
    spams = [t.format(rng.integers(1, 99)) for t in rng.choice(spam_templates, n_spam)]

    df = pd.DataFrame({
        "label"  : ["ham"]  * n_ham + ["spam"] * n_spam,
        "message": hams + spams,
    }).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 ▸ TEXT PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

# Common English stopwords (inline — no external dependency required)
STOPWORDS = {
    "i","me","my","myself","we","our","ours","ourselves","you","your","yours",
    "yourself","yourselves","he","him","his","himself","she","her","hers",
    "herself","it","its","itself","they","them","their","theirs","themselves",
    "what","which","who","whom","this","that","these","those","am","is","are",
    "was","were","be","been","being","have","has","had","having","do","does",
    "did","doing","a","an","the","and","but","if","or","because","as","until",
    "while","of","at","by","for","with","about","against","between","into",
    "through","during","before","after","above","below","to","from","up","down",
    "in","out","on","off","over","under","again","further","then","once","here",
    "there","when","where","why","how","all","both","each","few","more","most",
    "other","some","such","no","nor","not","only","own","same","so","than",
    "too","very","s","t","can","will","just","don","should","now","d","ll","m",
    "o","re","ve","y","ain","aren","couldn","didn","doesn","hadn","hasn",
    "haven","isn","mightn","mustn","needn","shan","shouldn","wasn","weren",
    "won","wouldn",
}


def clean_text(text: str) -> str:
    """
    Full preprocessing pipeline for a single message:
      1. Lowercase
      2. Remove URLs
      3. Remove punctuation & special characters
      4. Tokenise (split on whitespace)
      5. Remove stopwords and short tokens
      6. Rejoin into a single string
    """
    text = text.lower()                                   # 1. lowercase
    text = re.sub(r"http\S+|www\.\S+", " ", text)        # 2. remove URLs
    text = re.sub(r"[^a-z\s]", " ", text)                # 3. keep only letters
    tokens = text.split()                                 # 4. tokenise
    tokens = [t for t in tokens                           # 5. filter
              if t not in STOPWORDS and len(t) > 2]
    return " ".join(tokens)                               # 6. rejoin


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Apply clean_text to every message and return an enriched DataFrame."""
    df = df.copy()
    df["cleaned"] = df["message"].apply(clean_text)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 ▸ FEATURE EXTRACTION  (TF-IDF)
# ─────────────────────────────────────────────────────────────────────────────

def extract_features(X_train_raw, X_test_raw,
                     max_features: int = 5_000):
    """
    Fit a TF-IDF vectoriser on training data and transform both splits.

    Parameters
    ----------
    X_train_raw : array-like of cleaned strings
    X_test_raw  : array-like of cleaned strings
    max_features: vocabulary cap (top N terms by corpus TF-IDF)

    Returns
    -------
    X_train, X_test : sparse matrices, vectorizer
    """
    vectorizer = TfidfVectorizer(
        max_features = max_features,
        ngram_range  = (1, 2),   # unigrams + bigrams
        sublinear_tf = True,     # log-scale TF
    )
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test  = vectorizer.transform(X_test_raw)
    print(f"[INFO] TF-IDF vocabulary size : {len(vectorizer.vocabulary_):,}")
    print(f"[INFO] Training matrix shape  : {X_train.shape}")
    print(f"[INFO] Test     matrix shape  : {X_test.shape}\n")
    return X_train, X_test, vectorizer


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 ▸ MODEL 1 — SUPPORT VECTOR MACHINE
# ─────────────────────────────────────────────────────────────────────────────

def train_svm(X_train, y_train) -> SVC:
    """
    Train a linear-kernel SVM.

    A linear kernel works well for high-dimensional sparse text features.
    C=1 is a sensible default; increase for less regularisation.
    """
    print("─" * 50)
    print("Training SVM …")
    model = SVC(
        kernel      = "linear",
        C           = 1.0,
        probability = True,   # needed for predict_proba
        random_state= 42,
    )
    model.fit(X_train, y_train)
    print("SVM training complete.\n")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 ▸ MODEL 2 — ARTIFICIAL NEURAL NETWORK (MLP)
# ─────────────────────────────────────────────────────────────────────────────

def train_ann(X_train, y_train) -> MLPClassifier:
    """
    Train a Multi-Layer Perceptron (ANN) via scikit-learn.

    Architecture
    ────────────
    Input layer  : TF-IDF feature dimension
    Hidden layer 1: 256 neurons  (ReLU)
    Hidden layer 2: 128 neurons  (ReLU)
    Output layer : 1 neuron      (Logistic / sigmoid)

    Equivalent to a Keras model:
        model = Sequential([
            Dense(256, activation='relu',    input_dim=X_train.shape[1]),
            Dense(128, activation='relu'),
            Dense(1,   activation='sigmoid'),
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy',
                      metrics=['accuracy'])
    """
    print("─" * 50)
    print("Training ANN (MLP) …")
    model = MLPClassifier(
        hidden_layer_sizes = (256, 128),  # two hidden layers
        activation         = "relu",
        solver             = "adam",      # adaptive learning-rate optimiser
        alpha              = 1e-4,        # L2 regularisation
        batch_size         = 64,
        max_iter           = 50,          # epochs
        learning_rate_init = 1e-3,
        early_stopping     = True,        # stop when val loss stops improving
        validation_fraction= 0.1,
        n_iter_no_change   = 5,
        random_state       = 42,
        verbose            = False,
    )
    model.fit(X_train, y_train)
    actual_epochs = len(model.loss_curve_)
    print(f"ANN training complete. Ran {actual_epochs} epoch(s).\n")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 ▸ EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, name: str) -> dict:
    """
    Compute accuracy, precision, recall, F1 and the confusion matrix.

    Returns a dict of scalar metrics and the confusion matrix array.
    """
    y_pred = model.predict(X_test)

    metrics = {
        "name"     : name,
        "accuracy" : accuracy_score (y_test, y_pred),
        "precision": precision_score(y_test, y_pred, pos_label=1),
        "recall"   : recall_score   (y_test, y_pred, pos_label=1),
        "f1"       : f1_score       (y_test, y_pred, pos_label=1),
        "cm"       : confusion_matrix(y_test, y_pred),
    }

    print(f"\n{'═'*50}")
    print(f"  {name} — Evaluation Report")
    print(f"{'═'*50}")
    print(f"  Accuracy  : {metrics['accuracy']  :.4f}")
    print(f"  Precision : {metrics['precision'] :.4f}")
    print(f"  Recall    : {metrics['recall']    :.4f}")
    print(f"  F1-Score  : {metrics['f1']        :.4f}")
    print()
    print(classification_report(y_test, y_pred,
                                target_names=["Ham (0)", "Spam (1)"]))
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 ▸ VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

def plot_results(svm_metrics: dict, ann_metrics: dict,
                 save_path: str = "spam_detection_results.png"):
    """
    Produce a 2×2 dashboard:
      [0,0] Bar chart  — metric comparison (Accuracy / Precision / Recall / F1)
      [0,1] Radar chart— same metrics on a spider plot
      [1,0] Confusion matrix — SVM
      [1,1] Confusion matrix — ANN
    """
    # ── styling ──────────────────────────────────────────────────────────────
    plt.rcParams.update({
        "font.family"  : "DejaVu Sans",
        "axes.spines.top"  : False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(16, 12), facecolor="#0f1117")
    fig.suptitle("Spam Detection — SVM vs ANN Performance Dashboard",
                 fontsize=18, fontweight="bold", color="white", y=0.98)

    gs = gridspec.GridSpec(2, 2, figure=fig,
                           hspace=0.45, wspace=0.35,
                           left=0.08, right=0.96,
                           top=0.93, bottom=0.07)

    DARK  = "#0f1117"
    PANEL = "#1c1f2e"
    SVM_C = "#4fc3f7"   # cyan
    ANN_C = "#ff7043"   # orange

    metric_keys   = ["accuracy", "precision", "recall", "f1"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    svm_vals = [svm_metrics[k] for k in metric_keys]
    ann_vals = [ann_metrics[k] for k in metric_keys]

    # ── [0,0] Grouped bar chart ───────────────────────────────────────────────
    ax0 = fig.add_subplot(gs[0, 0], facecolor=PANEL)
    x   = np.arange(len(metric_labels))
    w   = 0.35
    b1  = ax0.bar(x - w/2, svm_vals, w, label="SVM", color=SVM_C, alpha=0.9, zorder=3)
    b2  = ax0.bar(x + w/2, ann_vals, w, label="ANN", color=ANN_C, alpha=0.9, zorder=3)

    for bar in (*b1, *b2):
        ax0.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.005,
                 f"{bar.get_height():.3f}",
                 ha="center", va="bottom", fontsize=8, color="white")

    ax0.set_xticks(x); ax0.set_xticklabels(metric_labels, color="white")
    ax0.set_ylim(0, 1.12)
    ax0.set_title("Metric Comparison", color="white", fontsize=13, pad=10)
    ax0.tick_params(colors="white"); ax0.yaxis.label.set_color("white")
    ax0.set_facecolor(PANEL)
    for spine in ax0.spines.values(): spine.set_edgecolor("#333")
    ax0.grid(axis="y", color="#333", linestyle="--", linewidth=0.6, zorder=0)
    ax0.legend(facecolor=PANEL, labelcolor="white", framealpha=0.8)

    # ── [0,1] Radar chart ────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 1], polar=True, facecolor=PANEL)
    N   = len(metric_labels)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += angles[:1]                       # close the polygon

    svm_r = svm_vals + svm_vals[:1]
    ann_r = ann_vals + ann_vals[:1]

    ax1.plot(angles, svm_r, color=SVM_C, linewidth=2, linestyle="solid")
    ax1.fill(angles, svm_r, color=SVM_C, alpha=0.25, label="SVM")
    ax1.plot(angles, ann_r, color=ANN_C, linewidth=2, linestyle="solid")
    ax1.fill(angles, ann_r, color=ANN_C, alpha=0.25, label="ANN")

    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels(metric_labels, color="white", fontsize=10)
    ax1.set_ylim(0, 1)
    ax1.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_yticklabels(["0.2","0.4","0.6","0.8","1.0"],
                         color="#aaa", fontsize=7)
    ax1.set_facecolor(PANEL)
    ax1.tick_params(colors="white")
    ax1.spines["polar"].set_edgecolor("#444")
    ax1.grid(color="#444", linestyle="--", linewidth=0.5)
    ax1.set_title("Radar: Metric Coverage", color="white", fontsize=13, pad=18)
    ax1.legend(loc="upper right", bbox_to_anchor=(1.3, 1.15),
               facecolor=PANEL, labelcolor="white", framealpha=0.8)

    # ── [1,0] SVM confusion matrix ───────────────────────────────────────────
    def _plot_cm(ax, cm, title, colour):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Ham", "Spam"],
                    yticklabels=["Ham", "Spam"],
                    linewidths=0.5, linecolor="#333",
                    annot_kws={"size": 14, "weight": "bold"},
                    ax=ax, cbar=False)
        ax.set_facecolor(PANEL)
        ax.set_title(title, color=colour, fontsize=13, pad=10)
        ax.set_xlabel("Predicted", color="white", fontsize=10)
        ax.set_ylabel("Actual",    color="white", fontsize=10)
        ax.tick_params(colors="white")
        for spine in ax.spines.values(): spine.set_edgecolor("#333")

    ax2 = fig.add_subplot(gs[1, 0], facecolor=PANEL)
    _plot_cm(ax2, svm_metrics["cm"], "SVM — Confusion Matrix", SVM_C)

    ax3 = fig.add_subplot(gs[1, 1], facecolor=PANEL)
    _plot_cm(ax3, ann_metrics["cm"], "ANN — Confusion Matrix", ANN_C)

    # set all subplot backgrounds
    for ax in (ax0, ax2, ax3):
        ax.set_facecolor(PANEL)

    fig.patch.set_facecolor(DARK)
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=DARK, edgecolor="none")
    print(f"\n[INFO] Dashboard saved → {save_path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 ▸ SAMPLE PREDICTIONS
# ─────────────────────────────────────────────────────────────────────────────

def predict_samples(svm_model, ann_model, vectorizer):
    """Print predictions for a fixed set of example messages."""
    sample_messages = [
        "Congratulations! You've won a FREE iPhone. Click here to claim your prize now!",
        "Hey, are you free for lunch tomorrow around noon?",
        "URGENT: Your bank account has been compromised. Verify your details immediately at secure-bank.com",
        "Can you send me the report before the meeting? Thanks.",
        "You have been selected for a £1000 cash prize. Call 08712300150 to claim.",
        "Don't forget mom's birthday is this Saturday!",
        "FREE entry into our £250 weekly competition. Text WIN to 84025.",
        "Running a bit late, will be there in 10 minutes.",
    ]

    cleaned = [clean_text(m) for m in sample_messages]
    X       = vectorizer.transform(cleaned)

    svm_preds = svm_model.predict(X)
    ann_preds = ann_model.predict(X)

    label_map = {0: "✅ Ham (Not Spam)", 1: "🚨 SPAM"}

    print(f"\n{'═'*70}")
    print("  SAMPLE MESSAGE PREDICTIONS")
    print(f"{'═'*70}")
    print(f"  {'#':<3} {'SVM':<20} {'ANN':<20}  Message")
    print(f"  {'─'*3} {'─'*20} {'─'*20}  {'─'*30}")

    for i, (msg, sv, an) in enumerate(
            zip(sample_messages, svm_preds, ann_preds), 1):
        short = msg[:55] + "…" if len(msg) > 55 else msg
        print(f"  {i:<3} {label_map[sv]:<20} {label_map[an]:<20}  {short}")

    print()


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 ▸ BONUS — INTERACTIVE PREDICTOR
# ─────────────────────────────────────────────────────────────────────────────

def interactive_predictor(svm_model, ann_model, vectorizer):
    """
    Let the user type messages and see both models' predictions in real time.
    Type 'quit' or 'exit' to stop.
    """
    print(f"\n{'═'*60}")
    print("  INTERACTIVE SPAM DETECTOR")
    print("  Type a message → get instant SVM + ANN predictions.")
    print("  Type 'quit' or 'exit' to stop.")
    print(f"{'═'*60}\n")

    while True:
        try:
            msg = input("  Enter message: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  [Exiting interactive mode]")
            break

        if msg.lower() in {"quit", "exit", ""}:
            print("  [Exiting interactive mode]")
            break

        cleaned = clean_text(msg)
        X       = vectorizer.transform([cleaned])

        svm_pred  = svm_model.predict(X)[0]
        svm_prob  = svm_model.predict_proba(X)[0]
        ann_pred  = ann_model.predict(X)[0]
        ann_prob  = ann_model.predict_proba(X)[0]

        label = {0: "Ham (Not Spam)", 1: "SPAM"}
        emoji = {0: "✅", 1: "🚨"}

        print(f"\n  Cleaned text : '{cleaned}'")
        print(f"  SVM → {emoji[svm_pred]} {label[svm_pred]}  "
              f"(spam prob: {svm_prob[1]:.2%})")
        print(f"  ANN → {emoji[ann_pred]} {label[ann_pred]}  "
              f"(spam prob: {ann_prob[1]:.2%})\n")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10 ▸ CONCLUSION
# ─────────────────────────────────────────────────────────────────────────────

def print_conclusion(svm_metrics: dict, ann_metrics: dict):
    """Print a data-driven conclusion comparing SVM vs ANN."""
    winner = ("SVM" if svm_metrics["f1"] >= ann_metrics["f1"] else "ANN")

    print(f"""
{'═'*70}
  CONCLUSION — SVM vs ANN on Spam Detection
{'═'*70}

  ┌─────────────┬──────────┬──────────┐
  │  Metric     │   SVM    │   ANN    │
  ├─────────────┼──────────┼──────────┤
  │  Accuracy   │  {svm_metrics['accuracy']:.4f}  │  {ann_metrics['accuracy']:.4f}  │
  │  Precision  │  {svm_metrics['precision']:.4f}  │  {ann_metrics['precision']:.4f}  │
  │  Recall     │  {svm_metrics['recall']:.4f}  │  {ann_metrics['recall']:.4f}  │
  │  F1-Score   │  {svm_metrics['f1']:.4f}  │  {ann_metrics['f1']:.4f}  │
  └─────────────┴──────────┴──────────┘

  ▶ Winner by F1-Score: {winner}

  Key Observations
  ─────────────────
  • SVM with a linear kernel is a natural fit for high-dimensional sparse TF-IDF
    features. It tends to converge faster, requires little tuning, and is highly
    interpretable (the weight vector directly reflects feature importance).

  • ANN (MLP) captures non-linear patterns and feature interactions that the
    linear SVM misses. Given enough data and tuning it can match or surpass SVM,
    but it is more sensitive to hyper-parameters (learning rate, layer size,
    regularisation) and needs more data to generalise.

  • For spam detection with TF-IDF features, SVM is typically the go-to baseline
    because:
        – Sparse linear data → linear classifiers shine.
        – Training is fast and deterministic.
        – Very few false negatives (missed spam) with proper C tuning.

  • ANN becomes the better choice when:
        – You switch to dense embeddings (Word2Vec / BERT).
        – The dataset is large (100 k+ samples).
        – You need richer contextual understanding.

  Recommendation
  ──────────────
  Start with SVM for speed and interpretability.
  Graduate to a Transformer-based model (fine-tuned BERT) when accuracy on
  borderline messages matters more than inference speed.
{'═'*70}
""")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "═"*70)
    print("  SPAM MESSAGE DETECTION  |  SVM vs ANN")
    print("═"*70 + "\n")

    # ── 1. Load data ──────────────────────────────────────────────────────────
    df = load_dataset("spam.csv")
    print(f"\nDataset shape  : {df.shape}")
    print(f"Label counts   :\n{df['label'].value_counts().to_string()}\n")

    # ── 2. Preprocess ─────────────────────────────────────────────────────────
    df = preprocess(df)
    print("Sample cleaned messages:")
    print(df[["label", "message", "cleaned"]].head(6).to_string(index=False))
    print()

    # ── 3. Encode labels & split ──────────────────────────────────────────────
    le = LabelEncoder()              # ham → 0, spam → 1
    df["label_enc"] = le.fit_transform(df["label"])
    print(f"Label mapping  : {dict(zip(le.classes_, le.transform(le.classes_)))}")

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df["cleaned"], df["label_enc"],
        test_size=0.20, random_state=42, stratify=df["label_enc"],
    )
    print(f"Train size     : {len(X_train_raw):,}  |  Test size: {len(X_test_raw):,}\n")

    # ── 4. TF-IDF features ────────────────────────────────────────────────────
    X_train, X_test, vectorizer = extract_features(X_train_raw, X_test_raw)

    # ── 5. Train SVM ──────────────────────────────────────────────────────────
    svm_model = train_svm(X_train, y_train)

    # ── 6. Train ANN ──────────────────────────────────────────────────────────
    ann_model = train_ann(X_train, y_train)

    # ── 7. Evaluate both ──────────────────────────────────────────────────────
    svm_metrics = evaluate_model(svm_model, X_test, y_test, "SVM")
    ann_metrics = evaluate_model(ann_model, X_test, y_test, "ANN")

    # ── 8. Visualise ──────────────────────────────────────────────────────────
    plot_results(svm_metrics, ann_metrics,
                 save_path="spam_detection_results.png")

    # ── 9. Sample predictions ─────────────────────────────────────────────────
    predict_samples(svm_model, ann_model, vectorizer)

    # ── 10. Conclusion ────────────────────────────────────────────────────────
    print_conclusion(svm_metrics, ann_metrics)

    # ── Bonus: interactive ────────────────────────────────────────────────────
    interactive_predictor(svm_model, ann_model, vectorizer)


if __name__ == "__main__":
    main()
