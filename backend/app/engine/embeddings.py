"""Text & Embedding Drift detection via TF-IDF/SVD embeddings, Cosine shift, and RBF MMD."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, rbf_kernel
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import make_pipeline

EMBEDDING_PRESETS: dict[str, dict[str, Any]] = {
    "support_outage": {
        "id": "support_outage",
        "name": "SaaS Support Tickets — Billing Baseline vs. Outage Spike",
        "description": "Simulates incoming customer support text shifting from routine billing/account questions to API latency & database outage incidents.",
        "reference_texts": [
            "How do I update my credit card on the monthly invoice?",
            "Can we add three more team seats to our annual subscription?",
            "Where can I download last quarter PDF receipts for accounting?",
            "Need help changing the primary billing contact email address.",
            "Does the pro plan include SSO SAML authentication for our org?",
            "Please reset two-factor authentication for a team member.",
            "How do I export usage CSV reports from the admin panel?",
            "We want to upgrade from starter tier to enterprise annual billing.",
            "Can you clarify the prorated charge after adding two seats?",
            "Looking for instructions to invite read-only analysts to workspace.",
            "Invoice #4021 shows the old tax ID, can you regenerate it?",
            "Where do I configure role permissions for junior analysts?",
            "Requesting W-9 form and vendor onboarding questionnaire.",
            "How to switch billing cycle from monthly to yearly renewal?",
            "User cannot find the password reset email in their inbox.",
            "Need documentation for setting up Okta single sign-on.",
        ],
        "current_texts": [
            "Production API returning 504 gateway timeout across EU region.",
            "Dashboard charts fail to load with WebSocket connection dropped error.",
            "Database query latency spiked above 12 seconds since deployment.",
            "All webhook deliveries are failing with SSL handshake timeout.",
            "Getting 502 bad gateway on /api/v1/predict endpoint right now.",
            "Urgent: ingestion pipeline stalled and queue backlog is growing.",
            "Stream worker pod keeps crashing with OOMKilled every 5 minutes.",
            "Authentication token endpoint throwing 500 internal server error.",
            "Real-time alerts stopped firing during the East Coast outage.",
            "Service health check failing intermittently for the last 20 minutes.",
            "Cannot connect to PostgreSQL read replica, connection pool exhausted.",
            "Latency on inference cluster jumped 8x after traffic surge.",
            "How do I check current incident status and post-mortem ETA?",
            "WebSocket stream disconnects immediately with code 1006.",
            "Batch job stuck in pending state because worker nodes unreachable.",
            "Urgent escalation: entire analytics portal down for our org.",
        ],
    },
    "ecommerce_seasonal": {
        "id": "ecommerce_seasonal",
        "name": "E-Commerce Reviews — Audio Electronics vs. Winter Apparel Shift",
        "description": "Demonstrates domain/topic covariate drift in customer product reviews across seasonal catalog shifts.",
        "reference_texts": [
            "Bluetooth headphones have crisp bass and 30-hour battery life.",
            "USB-C fast charger works great with my laptop and tablet.",
            "Noise cancellation on these earbuds blocks airplane engine hum.",
            "Wireless mechanical keyboard feels tactile with low latency.",
            "4K monitor color accuracy is impressive out of the box.",
            "Portable SSD transfer speeds hit 950 MB/s over Thunderbolt.",
            "Webcam autofocus struggles slightly in dim office lighting.",
            "Smartwatch heart rate sensor tracks runs accurately with GPS.",
            "HDMI cable supports 120Hz refresh rate without screen flicker.",
            "Gaming mouse is lightweight and the optical sensor is precise.",
            "Microphone pickup is clear for podcasting and Zoom calls.",
            "Laptop cooling pad reduced CPU temperatures during rendering.",
            "Router Wi-Fi 6 coverage easily reaches the upstairs studio.",
            "Speaker audio distorts slightly above 85 percent volume.",
        ],
        "current_texts": [
            "Waterproof winter parka keeps me warm even in freezing wind.",
            "Merino wool socks are breathable and comfortable for hiking.",
            "Fleece-lined gloves work with phone touchscreens in snow.",
            "Insulated snow boots have solid rubber grip on icy sidewalks.",
            "Cashmere scarf feels soft and does not itch around the neck.",
            "Thermal base layer fits snugly under a heavy ski jacket.",
            "Down puffer coat packs small into a carry-on backpack.",
            "Beanie hat stays put while jogging in cold morning air.",
            "Rain shell zipper is seam-sealed and blocks heavy downpour.",
            "Flannel shirt shrinks slightly after the first warm wash.",
            "Ski goggles anti-fog coating stayed clear all afternoon.",
            "Hoodie fleece lining is thick and cozy for winter lounging.",
            "Jacket sleeves run a little short for taller buyers.",
            "Snow pants reinforced knees held up well on rough trails.",
        ],
    },
}


def _mmd_rbf_permutation(
    X: np.ndarray,
    Y: np.ndarray,
    gamma: float | None = None,
    n_perm: int = 120,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute unbiased RBF-kernel MMD^2 and permutation p-value."""
    n, m = len(X), len(Y)
    Z = np.vstack([X, Y])
    if gamma is None:
        # Median heuristic fallback to 1 / n_features
        gamma = 1.0 / max(1, Z.shape[1])

    K = rbf_kernel(Z, Z, gamma=gamma)

    def _mmd2(idx_x: np.ndarray, idx_y: np.ndarray) -> float:
        k_xx = K[np.ix_(idx_x, idx_x)]
        k_yy = K[np.ix_(idx_y, idx_y)]
        k_xy = K[np.ix_(idx_x, idx_y)]
        # Unbiased estimator excluding diagonal
        sum_xx = (np.sum(k_xx) - np.trace(k_xx)) / max(1, len(idx_x) * (len(idx_x) - 1))
        sum_yy = (np.sum(k_yy) - np.trace(k_yy)) / max(1, len(idx_y) * (len(idx_y) - 1))
        sum_xy = 2.0 * np.mean(k_xy)
        return float(sum_xx + sum_yy - sum_xy)

    obs = _mmd2(np.arange(n), np.arange(n, n + m))
    rng = np.random.default_rng(seed)
    all_idx = np.arange(n + m)
    ge_count = 0
    for _ in range(n_perm):
        perm = rng.permutation(all_idx)
        val = _mmd2(perm[:n], perm[n:])
        if val >= obs:
            ge_count += 1
    p_val = (ge_count + 1) / (n_perm + 1)
    return max(0.0, obs), float(p_val)


def compute_embedding_drift(
    ref_texts: list[str],
    cur_texts: list[str],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Embed two text batches via TF-IDF + SVD, test MMD & Cosine centroid shift, and project 2D."""
    ref_clean = [t.strip() for t in ref_texts if t and t.strip()]
    cur_clean = [t.strip() for t in cur_texts if t and t.strip()]
    if len(ref_clean) < 4 or len(cur_clean) < 4:
        raise ValueError("Both reference and current text batches require at least 4 non-empty items.")

    all_texts = ref_clean + cur_clean
    vec = TfidfVectorizer(max_features=600, stop_words="english", ngram_range=(1, 2))
    tfidf = vec.fit_transform(all_texts)

    n_comp = max(2, min(24, tfidf.shape[0] - 1, tfidf.shape[1] - 1))
    svd = make_pipeline(TruncatedSVD(n_components=n_comp, random_state=42), Normalizer(copy=False))
    emb = svd.fit_transform(tfidf)

    ref_emb = emb[: len(ref_clean)]
    cur_emb = emb[len(ref_clean) :]

    # Cosine centroid distance
    ref_centroid = np.mean(ref_emb, axis=0, keepdims=True)
    cur_centroid = np.mean(cur_emb, axis=0, keepdims=True)
    cos_sim = float(cosine_similarity(ref_centroid, cur_centroid)[0, 0])
    cosine_distance = float(np.clip(1.0 - cos_sim, 0.0, 2.0))

    # RBF MMD^2 + permutation test
    mmd2, p_value = _mmd_rbf_permutation(ref_emb, cur_emb)

    # 2D PCA projection for visual cluster scatter
    pca2 = PCA(n_components=2, random_state=42)
    coords = pca2.fit_transform(emb)
    ref_pts = [
        {"x": round(float(coords[i, 0]), 4), "y": round(float(coords[i, 1]), 4), "text": ref_clean[i][:90]}
        for i in range(len(ref_clean))
    ]
    cur_pts = [
        {
            "x": round(float(coords[len(ref_clean) + i, 0]), 4),
            "y": round(float(coords[len(ref_clean) + i, 1]), 4),
            "text": cur_clean[i][:90],
        }
        for i in range(len(cur_clean))
    ]

    # Top emerging & declining vocabulary tokens
    terms = np.array(vec.get_feature_names_out())
    ref_tfidf_mean = np.asarray(tfidf[: len(ref_clean)].mean(axis=0)).ravel()
    cur_tfidf_mean = np.asarray(tfidf[len(ref_clean) :].mean(axis=0)).ravel()
    diff = cur_tfidf_mean - ref_tfidf_mean
    top_cur_idx = np.argsort(diff)[::-1][:6]
    top_ref_idx = np.argsort(diff)[:6]

    return {
        "drift_detected": bool(p_value < alpha),
        "alpha": alpha,
        "mmd_squared": round(mmd2, 5),
        "p_value": round(p_value, 4),
        "cosine_distance": round(cosine_distance, 4),
        "cosine_similarity": round(cos_sim, 4),
        "ref_count": len(ref_clean),
        "cur_count": len(cur_clean),
        "embedding_dim": int(n_comp),
        "ref_points": ref_pts,
        "cur_points": cur_pts,
        "emerging_terms": [
            {"term": str(terms[i]), "delta": round(float(diff[i]), 4)}
            for i in top_cur_idx
            if diff[i] > 0
        ],
        "declining_terms": [
            {"term": str(terms[i]), "delta": round(float(diff[i]), 4)}
            for i in top_ref_idx
            if diff[i] < 0
        ],
    }
