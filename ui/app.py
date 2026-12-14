"""Seq-Sight Streamlit UI (deployed on Streamlit Cloud).

Secrets (Streamlit Cloud -> App settings -> Secrets, or .streamlit/secrets.toml locally):
  API_URL = "https://seq-sight-api.onrender.com"
  SUPABASE_URL = "https://<project-ref>.supabase.co"
  SUPABASE_ANON_KEY = "<anon public key>"
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import client  # noqa: E402
import plots  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
st.set_page_config(page_title="Seq-Sight", page_icon=":mag:", layout="wide")


def show_fig(fig):
    st.pyplot(fig, clear_figure=True)


def wilson(acc: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson confidence interval for an accuracy measured on n examples."""
    denom = 1 + z * z / n
    centre = (acc + z * z / (2 * n)) / denom
    half = z * np.sqrt(acc * (1 - acc) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def top_tokens(tokens, weights, k=8):
    pairs = sorted(zip(tokens, weights), key=lambda p: -p[1])[:k]
    return pd.DataFrame(pairs, columns=["word", "attention from <cls>"])


def render_prediction(res: dict, key: str):
    label, conf = res["label"], res["confidence"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Prediction", label.upper())
    c2.metric("Confidence", f"{conf:.1%}")
    c3.metric("Words used", res["n_tokens"])
    if res.get("uncertain"):
        st.warning("Low confidence (under 65%). Treat this as 'needs a human read', not as a score.")
    attn = res.get("attention")
    if not attn:
        st.info("The LSTM baseline has no attention matrix: its decision is spread across a hidden state "
                "that is updated word by word, so there is nothing comparable to display.")
        return
    tokens, cls = attn["labels"][1:], attn["cls"][1:]
    st.markdown("**Which words drove the result** (row 0 of the attention matrix: what the `<cls>` "
                "summary vector attended to; the classifier reads only that vector)")
    show_fig(plots.token_strip(tokens, cls))
    left, right = st.columns([1, 2])
    left.dataframe(top_tokens(tokens, cls), hide_index=True, width="stretch")
    left.caption(f"Weight on `<cls>` itself: {attn['cls'][0]:.3f}")
    with right.expander("Full self-attention matrix", expanded=False):
        show_fig(plots.attention_matrix(attn["labels"], attn["matrix"]))


def render_drilldown(row: dict):
    av = row.get("attention_vector_json")
    st.markdown(f"**#{row['id']}: {row['predicted_value_or_label']}** at {row['confidence']:.1%} · "
                f"model {row.get('model_type')} · run `{str(row.get('served_by_run_id'))[:8]}` · {row['created_at']}")
    if not av:
        st.info("This prediction was served by the LSTM baseline, which has no attention matrix.")
        return
    n = len(av["cls"]) - 1
    tokens = av.get("tokens") or [f"#{i + 1}" for i in range(n)]
    st.caption("words stored with the user's consent" if av.get("tokens") else
               "words not stored (privacy default), so positions are shown instead")
    show_fig(plots.token_strip(tokens, av["cls"][1:]))
    with st.expander("Full attention matrix"):
        show_fig(plots.attention_matrix(["<cls>"] + tokens, av["matrix"]))


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("Seq-Sight")
    st.caption("Sentiment scoring for student-survey free text, with attention explanations and an audit trail.")
    h = client.health()
    if h:
        st.success(f"API online, database: {h.get('database')}")
    else:
        st.warning("API asleep or unreachable. It wakes on the first request (up to ~1 min on Render's free tier). "
                   "Concepts and Model Card work offline.")
    st.caption(f"API: `{client.API_URL}`")
    st.caption("Supabase: " + ("connected (anon, read-only)" if client.supabase_enabled() else "secrets not set"))

tabs = st.tabs(["Concepts", "Try It", "Baseline vs. Attention", "Recent Predictions", "Failure Gallery", "Model Card"])

# ---------------------------------------------------------------- Concepts
with tabs[0]:
    st.header("Scaled dot-product attention")
    st.markdown("Each word $i$ is an embedding plus a positional encoding, stacked into "
                r"$X \in \mathbb{R}^{n \times d}$. Three learned projections give queries, keys and values:")
    st.latex(r"Q = XW_Q,\quad K = XW_K,\quad V = XW_V,\qquad W_Q, W_K \in \mathbb{R}^{d\times d_k},\; W_V \in \mathbb{R}^{d \times d_v}")
    st.markdown("Word $i$ scores its relevance to word $j$ with a dot product, the scores are normalised "
                "row-wise with a softmax, and the output is the weighted average of the values:")
    st.latex(r"s_{ij} = \frac{q_i \cdot k_j}{\sqrt{d_k}}, \qquad "
             r"\alpha_{ij} = \frac{\exp(s_{ij} + m_j)}{\sum_{l}\exp(s_{il} + m_l)}, \qquad "
             r"z_i = \sum_j \alpha_{ij} v_j")
    st.latex(r"\operatorname{Attention}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V")
    st.markdown(r"$M$ is the padding mask: $m_j = 0$ for a real word and $-\infty$ for padding, so "
                r"$\alpha_{ij}=0$ on padding and every row still sums to 1. The returned matrix $A=[\alpha_{ij}]$ is "
                "what the Try It tab draws.")

    st.subheader("Why divide by √d_k?")
    st.markdown(r"Assume the components of $q$ and $k$ are independent with mean 0 and variance 1 (roughly "
                "true after LayerNorm and standard initialisation). Then")
    st.latex(r"\mathbb{E}[q\cdot k] = \sum_{t=1}^{d_k}\mathbb{E}[q_t]\,\mathbb{E}[k_t] = 0,\qquad "
             r"\operatorname{Var}(q\cdot k) = \sum_{t=1}^{d_k}\operatorname{Var}(q_t k_t) = \sum_{t=1}^{d_k} 1 = d_k")
    st.markdown(r"so raw scores have standard deviation $\sqrt{d_k}$. Dividing by $\sqrt{d_k}$ brings them back "
                r"to variance 1 for every $d_k$. Without it the softmax **saturates**: the largest score wins almost "
                "all the weight, and the softmax Jacobian")
    st.latex(r"\frac{\partial \alpha_i}{\partial s_j} = \alpha_i(\delta_{ij} - \alpha_j)")
    st.markdown(r"goes to zero when one $\alpha_i \to 1$ and the rest $\to 0$. Gradients vanish and the "
                r"attention stops learning. Our model uses $d_k = 128$: unscaled scores would have a standard "
                r"deviation of $\sqrt{128} \approx 11.3$, so two keys one standard deviation apart differ by a "
                r"factor of $e^{11.3}\approx 80{,}000$ in weight. Scaled, the same gap is a factor of $e^{1}\approx 2.7$.")

    st.subheader("Worked numerical example (3 words, d_k = 4)")
    words = ["<cls>", "not", "good"]
    Q = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 2.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    K = np.array([[1.0, 0.0, 0.0, 1.0], [2.0, 1.0, 2.0, 0.0], [0.0, 1.0, 1.0, 2.0]])
    V = np.array([[0.1, 0.0], [-1.0, 0.5], [1.0, 0.8]])
    S = Q @ K.T
    Ss = S / np.sqrt(4)

    def softmax(a):
        e = np.exp(a - a.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    A, A_raw = softmax(Ss), softmax(S)
    fmt = lambda m, cols: pd.DataFrame(m, index=words, columns=cols).round(3)  # noqa: E731
    c1, c2, c3 = st.columns(3)
    c1.markdown("**Q**"); c1.dataframe(fmt(Q, [f"d{i}" for i in range(4)]))
    c2.markdown("**K**"); c2.dataframe(fmt(K, [f"d{i}" for i in range(4)]))
    c3.markdown("**V** (d_v = 2)"); c3.dataframe(fmt(V, ["v0", "v1"]))
    st.markdown(r"Step 1, raw scores $QK^\top$. Row `<cls>`: $q_{cls}\cdot k_{not} = 1\cdot2+0\cdot1+1\cdot2+0\cdot0 = 4$, and so on.")
    st.dataframe(fmt(S, words))
    st.markdown(r"Step 2, divide by $\sqrt{d_k} = 2$, then softmax each row. Row `<cls>`: "
                rf"$\operatorname{{softmax}}(0.5, 2, 1) = ({A[0,0]:.3f}, {A[0,1]:.3f}, {A[0,2]:.3f})$.")
    c1, c2 = st.columns(2)
    c1.markdown("**A = softmax(QKᵀ/√d_k)**"); c1.dataframe(fmt(A, words))
    c2.markdown("**Unscaled softmax(QKᵀ)** (sharper)"); c2.dataframe(fmt(A_raw, words))
    Z = A @ V
    st.markdown(r"Step 3, $Z = AV$. Row `<cls>`: "
                rf"${A[0,0]:.3f}\,(0.1, 0) + {A[0,1]:.3f}\,(-1, 0.5) + {A[0,2]:.3f}\,(1, 0.8) = ({Z[0,0]:.3f}, {Z[0,1]:.3f})$. "
                "This vector is what the classifier would read.")
    st.dataframe(fmt(Z, ["z0", "z1"]))

    st.subheader("Saturation, measured")
    st.caption("Random q and 10 random keys with N(0,1) components, 400 trials per d_k: the mean weight given to the top key.")
    rng = np.random.default_rng(0)
    dks = [2, 4, 16, 64, 128, 256, 1024]
    scaled, unscaled = [], []
    for dk in dks:
        q = rng.standard_normal((400, 1, dk)); k = rng.standard_normal((400, 10, dk))
        s = (q * k).sum(-1)
        unscaled.append(softmax(s).max(1).mean()); scaled.append(softmax(s / np.sqrt(dk)).max(1).mean())
    show_fig(plots.saturation_curve(dks, scaled, unscaled))

    st.subheader("Recurrent step vs. attention step")
    st.latex(r"\text{LSTM: } f_t=\sigma(W_f[h_{t-1},x_t]+b_f),\; i_t=\sigma(\cdot),\; o_t=\sigma(\cdot),\; "
             r"c_t=f_t\odot c_{t-1}+i_t\odot\tanh(W_c[h_{t-1},x_t]+b_c),\; h_t=o_t\odot\tanh(c_t)")
    st.table(pd.DataFrame({
        "Property": ["Update rule", "Sequential steps per layer", "Path length between words i and j",
                     "Cost per layer", "Variable lengths", "Word order", "Explanation available",
                     "Seq-Sight implementation"],
        "LSTM (baseline)": ["h_t = f(h_{t-1}, x_t)", "O(n): step t waits for step t-1", "O(|i - j|) gated steps",
                            "O(n d²)", "pack_padded_sequence (stops at true length)", "built in (recurrence)",
                            "none directly (state is a blend of all words)", "BiLSTM, 96 units per direction"],
        "Self-attention": ["z_i = Σ_j α_ij v_j", "O(1): all positions at once (one matmul)", "O(1): every word sees every word",
                           "O(n² d)", "-inf mask on padded keys", "must be added (sinusoidal positional encoding)",
                           "α matrix, returned with every prediction", "1 hand-written head, d_k = 128, <cls> pooling"],
    }))

# ---------------------------------------------------------------- Try It
with tabs[1]:
    st.header("Score a free-text answer")
    examples = {
        "(write your own)": "",
        "Positive": "The workshop was excellent, the instructor explained everything clearly and I learned a lot.",
        "Negative": "Honestly a waste of time. The sessions were disorganized and nobody answered our questions.",
        "Mixed / contrast": "The venue was cramped and the start was late, but the keynote was inspiring and worth it.",
        "Negation": "The food was not bad at all and the staff were not unfriendly.",
    }
    pick = st.selectbox("Start from an example", list(examples))
    text = st.text_area("Text (up to 256 words)", value=examples[pick], height=120)
    c1, c2 = st.columns(2)
    model = c1.radio("Model", ["attention", "lstm"], horizontal=True,
                     help="The attention model returns its weights; the LSTM baseline returns only a score.")
    share = c2.checkbox("Store my words with the prediction for the weekly review",
                        help="Off by default. When off, only a keyed hash of the text and the attention numbers are stored.")
    if st.button("Predict", type="primary", disabled=not text.strip()):
        try:
            r = client.api("POST", "/predict", {"text": text, "model": model, "share_tokens": share})
            if r.status_code == 422:
                st.error("Input rejected: " + "; ".join(d.get("msg", "") for d in r.json().get("detail", [])))
            else:
                r.raise_for_status()
                st.session_state["last"] = r.json()
                client.recent_predictions.clear()
        except client.ApiUnavailable as e:
            st.error(str(e))
    if "last" in st.session_state:
        res = st.session_state["last"]
        render_prediction(res, "try")
        st.caption(f"Served by run `{(res.get('run_id') or '')[:8]}` · logged to Supabase: {res['logged']} · "
                   f"prediction id {res.get('prediction_id')} · input hash `{res['input_hash'][:12]}…`")

# ---------------------------------------------------------------- Baseline vs Attention
with tabs[2]:
    st.header("Baseline vs. Attention")
    runs = {r["model_type"]: r for r in client.runs()}
    if not runs:
        st.info("No runs available yet (API asleep and Supabase secrets not set). Try again in a minute.")
    else:
        names = [t for t in ("lstm", "attention") if t in runs]
        cols = st.columns(len(names))
        for col, t in zip(cols, names):
            m = runs[t]["metrics"]
            col.subheader("LSTM baseline" if t == "lstm" else "Self-attention")
            a, b, c = col.columns(3)
            a.metric("Test accuracy", f"{m['test_accuracy']:.2%}")
            b.metric("Test F1", f"{m['test_f1']:.3f}")
            c.metric("Calibration error", f"{m['test_ece']:.3f}")
            col.caption(f"run `{runs[t]['id'][:8]}` · {runs[t]['n_params']:,} params · seed {runs[t]['seed']} · "
                        f"{m['epochs_run']} epochs · {m['train_seconds']:.0f}s training")
        table = pd.DataFrame({t: {
            "test accuracy": runs[t]["metrics"]["test_accuracy"],
            "95% CI low": wilson(runs[t]["metrics"]["test_accuracy"], runs[t]["metrics"]["n_test"])[0],
            "95% CI high": wilson(runs[t]["metrics"]["test_accuracy"], runs[t]["metrics"]["n_test"])[1],
            "test F1": runs[t]["metrics"]["test_f1"],
            "precision": runs[t]["metrics"]["test_precision"], "recall": runs[t]["metrics"]["test_recall"],
            "ECE (lower is better)": runs[t]["metrics"]["test_ece"],
            "confidently wrong (p≥0.9) rate": runs[t]["metrics"]["test_confident_wrong_rate"],
            "accuracy on reviews with negation": runs[t]["metrics"].get("accuracy_with_negation"),
            "seconds per epoch": runs[t]["metrics"]["seconds_per_epoch"],
            "inference ms (64 × 256 words)": runs[t]["metrics"]["infer_ms_batch64_len256"],
            "parameters": runs[t]["n_params"]} for t in names})
        st.dataframe(table.style.format(precision=4), width="stretch")
        st.caption("Matched conditions: same Supabase rows, tokenizer, vocabulary, 256-word truncation, seed, batch order, "
                   "optimizer (AdamW, lr 2e-3), epoch cap and early-stopping rule.")
        c1, c2 = st.columns(2)
        with c1:
            show_fig(plots.curves({t: runs[t]["metrics"]["history"] for t in names}))
        with c2:
            groups = list(runs[names[0]]["metrics"]["accuracy_by_length"])
            show_fig(plots.grouped_bars([f"{g} words" for g in groups],
                                        {t: [runs[t]["metrics"]["accuracy_by_length"][g]["accuracy"] for g in groups] for t in names},
                                        "test accuracy"))
        ex = runs.get("attention", {}).get("examples") or {}
        if ex.get("illustrative"):
            st.subheader("Three illustrative inputs")
            for i, e in enumerate(ex["illustrative"], 1):
                a, l = e["attention"], e["lstm"]
                st.markdown(f"**{i}.** _{e['text']}_")
                st.markdown(f"Attention: **{a['label']}** ({a['confidence']:.1%}) · "
                            f"LSTM: **{l['label']}** ({l['confidence']:.1%})")
                show_fig(plots.token_strip(a["attention"]["labels"][1:], a["attention"]["cls"][1:]))
            st.markdown(
                "How to read these: the `<cls>` row is a single softmax over all words, so weight given to one word "
                "is taken from the others. On clear-cut text it concentrates on a few polar words. On a contrast "
                "sentence (example 3) it can lock onto one strongly polar word from either half and answer with high "
                "confidence, because a single head in a single layer has no step that composes *but* with what follows "
                "it. The LSTM reads in order and gets that composition from its recurrence, though it can fail too.")
        if ex.get("disagreement"):
            d = ex["disagreement"]
            b_, c_ = d["attention_wrong_lstm_right"], d["lstm_wrong_attention_right"]
            chi2 = (abs(b_ - c_) - 1) ** 2 / max(b_ + c_, 1)
            from math import erfc, sqrt
            p_val = erfc(sqrt(chi2 / 2))
            st.markdown(f"**Is the gap real?** The attention model is wrong where the LSTM is right {b_:,} times; the reverse "
                        f"happens {c_:,} times; both are wrong {d['both_wrong']:,} times. McNemar's test on the "
                        f"{b_ + c_:,} reviews where exactly one model errs gives χ² = {chi2:.2f}, p = {p_val:.3f}. "
                        "The 95% intervals above show how precisely each accuracy is known from 25,000 test reviews.")

# ---------------------------------------------------------------- Recent Predictions
with tabs[3]:
    st.header("Recent predictions (audit trail)")
    c1, c2 = st.columns([1, 5])
    if c1.button("Refresh"):
        client.recent_predictions.clear()
    try:
        rows, source = client.recent_predictions(200, wake=st.session_state.get("wake", False))
    except client.ApiUnavailable as e:
        rows, source = [], None
        st.info(str(e))
        if st.button("Wake the API and load"):
            st.session_state["wake"] = True
            st.rerun()
    except Exception as e:  # noqa: BLE001
        rows, source = [], None
        st.error(f"Could not load predictions: {e}")
    if source:
        st.caption(f"Source: {source}. Raw text is never stored, only a keyed hash.")
    if rows:
        df = pd.DataFrame(rows)
        df["created_at"] = pd.to_datetime(df["created_at"], format="ISO8601", utc=True)
        view = df[["id", "created_at", "model_type", "predicted_value_or_label", "confidence", "uncertain",
                   "n_tokens", "latency_ms", "input_hash", "served_by_run_id"]].rename(
            columns={"predicted_value_or_label": "label", "served_by_run_id": "run_id"})
        c1, c2, c3 = st.columns(3)
        c1.metric("Predictions shown", len(df))
        c2.metric("Share positive", f"{(df['predicted_value_or_label'] == 'positive').mean():.0%}")
        c3.metric("Flagged uncertain", f"{df['uncertain'].mean():.0%}")
        st.dataframe(view, hide_index=True, width="stretch",
                     column_config={"confidence": st.column_config.ProgressColumn(min_value=0.5, max_value=1.0, format="%.3f")})
        st.subheader("Drill down")
        mode = st.radio("Pick a prediction", ["From the table above", "Any past prediction by id"], horizontal=True)
        row = None
        if mode == "From the table above":
            with_attn = df[df["attention_vector_json"].notna()]
            if with_attn.empty:
                st.info("None of these predictions carry attention weights (LSTM predictions have none).")
            else:
                pid = st.selectbox("Prediction id", with_attn["id"].tolist())
                row = with_attn[with_attn["id"] == pid].iloc[0].to_dict()
        else:
            pid = st.number_input("Prediction id", min_value=1, step=1, value=int(df["id"].min()))
            try:
                row = client.get_prediction(int(pid))
            except Exception as e:  # noqa: BLE001
                st.error(f"Lookup failed: {e}")
            if row is None:
                st.info(f"No prediction with id {pid}.")
        if row is not None:
            render_drilldown(row)
    elif source:
        st.info("No predictions yet. Make one in the Try It tab.")

# ---------------------------------------------------------------- Failure Gallery
with tabs[4]:
    st.header("Failure gallery: confidently wrong")
    runs = {r["model_type"]: r for r in client.runs()}
    ex = (runs.get("attention") or {}).get("examples") or {}
    gallery = ex.get("failure_gallery") or []
    if not gallery:
        st.info("Gallery unavailable until the runs load.")
    else:
        st.markdown(f"Test-set reviews where the attention model was wrong with at least 90% confidence "
                    f"({ex.get('n_confident_wrong_attention', '?'):,} such reviews out of "
                    f"{runs['attention']['metrics']['n_test']:,}). The shortest examples are shown so they can be read in full.")
        contrast = {"but", "however", "although", "though", "yet", "except"}
        negation = {"not", "no", "never", "nothing", "isn't", "wasn't", "don't", "didn't", "doesn't", "can't"}
        for i, g in enumerate(gallery, 1):
            a = g["attention"]
            tokens, cls = a["attention"]["labels"][1:], a["attention"]["cls"][1:]
            st.subheader(f"Case {i}: true {g['true_label']}, predicted {a['label']} at {a['confidence']:.1%}")
            st.markdown(f"> {g['text']}")
            st.caption(f"LSTM baseline on the same review: {g['lstm']['label']} (P(positive) = {g['lstm']['p_positive']:.2f})")
            show_fig(plots.token_strip(tokens, cls))
            top = [t for t, _ in sorted(zip(tokens, cls), key=lambda p: -p[1])[:6]]
            notes = [f"Most-attended words: *{', '.join(top)}*."]
            if contrast & set(tokens):
                notes.append("The review turns on a contrast word (" + ", ".join(sorted(contrast & set(tokens))) +
                             "). The `<cls>` softmax weighs both halves at once and has no step that says "
                             "'what comes after *but* wins'.")
            if negation & set(tokens):
                notes.append("It contains negation (" + ", ".join(sorted(negation & set(tokens))) + "). A single "
                             "attention layer scores *not* and the word it negates separately, so *not good* can still "
                             "read as *good*.")
            if not (contrast & set(tokens)) and not (negation & set(tokens)):
                notes.append("No negation or contrast: the error comes from words whose usual sentiment does not apply "
                             "here (plot descriptions, sarcasm, or genre words such as *horror* or *funny*).")
            st.markdown(" ".join(notes))
        st.subheader("What the gallery says about the architecture")
        st.markdown(
            "* **Bag-of-salient-words behaviour.** With one layer and one head, the `<cls>` output is a convex "
            "combination of value vectors. Word order enters only through the added positional encoding, so polar words "
            "dominate and their context (negation, contrast, sarcasm) is under-weighted.\n"
            "* **Confidence is not correctness.** Softmax over a few strong words produces large logits, so wrong answers "
            "are often given with high confidence. That is why Seq-Sight shows the probability, flags anything under 65%, "
            "and reports calibration error next to accuracy.\n"
            "* **Attention is an explanation of what was read, not proof of why.** High weight shows which value vectors "
            "fed the decision; it does not show that removing the word would flip it. Reviewers should treat the heatmap "
            "as a lead to check, not a verdict.")

# ---------------------------------------------------------------- Model Card
with tabs[5]:
    card = ROOT / "MODEL_CARD.md"
    st.markdown(card.read_text() if card.exists() else "Model card not found.")
    runs = {r["model_type"]: r for r in client.runs()}
    if runs:
        st.subheader("Live numbers from the runs table")
        st.json({t: {"run_id": r["id"], "test_accuracy": r["metrics"]["test_accuracy"],
                     "test_f1": r["metrics"]["test_f1"], "ece": r["metrics"]["test_ece"]} for t, r in runs.items()})
