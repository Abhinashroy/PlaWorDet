import streamlit as st
import pandas as pd
import re
import time

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PlaWorDet - Player Worth Determination",
    page_icon="⚽",
    layout="centered",
)

# ── Minimal custom CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
    .result-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 1rem;
        text-align: center;
        margin: 1rem 0;
    }
    .result-box h2 { color: #fff; margin: 0 0 0.5rem 0; font-size: 1.2rem; }
    .result-box h1 { color: #fff; margin: 0; font-size: 2.8rem; }
    .result-box p  { color: rgba(255,255,255,0.8); margin: 0.5rem 0 0 0; font-size: 0.9rem; }
    .pipeline-step {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
        border-left: 4px solid #667eea;
    }
    .pipeline-step strong { color: #667eea; }
</style>
""", unsafe_allow_html=True)


# ── Load data (cached so it only runs once) ─────────────────────────────────
@st.cache_data
def load_player_and_club_lists():
    """Load unique player names and club names from the dataset.

    Returns display-friendly (cleaned) lists **and** mappings back to the
    original values stored in MergedData.csv so the predictor can look them up.
    """
    df = pd.read_csv("./Data/MergedData.csv")

    # Some names have a numeric prefix + non-breaking space, e.g. "12\xa0A. Diego"
    _prefix_re = re.compile(r"^\d+\xa0")

    def clean_name(raw: str) -> str:
        s = raw.strip()
        s = _prefix_re.sub("", s)       # remove "12\xa0" style prefix
        s = s.replace("\xa0", " ")       # replace remaining NBSP with space
        return s.strip()

    # Build mapping: clean display name -> original raw name (keep first)
    raw_players = df["Name"].dropna().unique().tolist()
    player_map: dict[str, str] = {}
    for raw in raw_players:
        clean = clean_name(raw)
        if clean and clean not in player_map:
            player_map[clean] = raw

    raw_clubs = df["Club"].dropna().unique().tolist()
    club_map: dict[str, str] = {}
    for raw in raw_clubs:
        clean = raw.strip()
        if clean and clean not in club_map:
            club_map[clean] = raw

    players = sorted(player_map.keys())
    clubs = sorted(club_map.keys())
    return players, clubs, player_map, club_map


@st.cache_resource
def load_predictor():
    """Instantiate the predictor model (heavy – only once)."""
    from price_predictor import predictor
    return predictor()


# ── Sidebar navigation ──────────────────────────────────────────────────────
page = st.sidebar.radio("Navigate", ["⚽ Prediction", "ℹ️ About"], index=0)

# ── PREDICTION PAGE ─────────────────────────────────────────────────────────
if page == "⚽ Prediction":
    st.title("⚽ Player Price Prediction")
    st.write("Enter a player's details to estimate their market value for a specific club and position.")
    st.divider()

    # Load data for suggestions
    players, clubs, player_map, club_map = load_player_and_club_lists()

    positions = ["ST", "CF", "LW", "RW", "CAM", "CM", "CDM",
                 "LM", "RM", "LB", "RB", "LWB", "RWB", "CB", "GK"]

    # --- Input form ---
    col1, col2 = st.columns(2)

    with col1:
        # Searchable player select box
        name = st.selectbox(
            "👤 Player Name",
            options=players,
            index=None,
            placeholder="Type to search a player…",
        )

    with col2:
        club = st.selectbox(
            "🏟️ Club Name",
            options=clubs,
            index=None,
            placeholder="Type to search a club…",
        )

    position = st.selectbox("📍 Position", options=positions, index=0)

    # --- Predict button ---
    predict_clicked = st.button("Calculate Price", type="primary", use_container_width=True)

    if predict_clicked:
        # Validation
        if not name:
            st.warning("Please select a player name.")
            st.stop()
        if not club:
            st.warning("Please select a club name.")
            st.stop()

        # Run prediction
        with st.spinner("Calculating…"):
            pred = load_predictor()

            # Map display names back to original dataset names
            dataset_name = player_map.get(name, name)
            dataset_club = club_map.get(club, club)

            try:
                price = pred(dataset_name, dataset_club, position)
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                st.stop()

        if price is None or (isinstance(price, float) and price != price):
            st.error("Could not compute a valid price for this player–club combination. "
                     "The player may not have enough data or the club is not in the similarity dataset.")
        else:
            st.markdown(f"""
            <div class="result-box">
                <h2>Estimated Market Value</h2>
                <h1>€ {price:,.2f} M</h1>
                <p>{name} → {club} ({position})</p>
            </div>
            """, unsafe_allow_html=True)

            # Expandable breakdown
            with st.expander("How is this calculated?"):
                st.markdown("""
                1. **Base Price** – An MLP neural network predicts a raw price from the player's core stats.
                2. **Similarity Score** – A weighted Pearson correlation measures how well the player fits the club's current squad philosophy.
                3. **Stacking Model** – A stacking ensemble (Linear, Ridge, Lasso, XGBoost) refines the price using the base price and similarity score.
                4. **Position Adjustment** – A binary position-tree computes the distance between the player's best position and the requested position, reducing the price accordingly.
                """)

# ── ABOUT PAGE ──────────────────────────────────────────────────────────────
else:
    st.title("ℹ️ About PlaWorDet")
    st.write("**PlaWorDet-WARP24** – FIFA Player Worth Determination Model")
    st.divider()

    st.subheader("What is this project?")
    st.write(
        "PlaWorDet is an AI/ML system that estimates the market value of football players. "
        "Unlike generic valuation tools, it provides **club-specific** prices by considering "
        "how well a player fits into a particular team's playing style, chemistry, and positional needs."
    )

    st.subheader("Key Features")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("🧠 **Performance Analysis**")
        st.caption("MLP model analyses player performance metrics for base valuation.")
        st.markdown("🔄 **Team Chemistry**")
        st.caption("Similarity scoring algorithm evaluates player-team fit.")
    with col2:
        st.markdown("📊 **Positional Fit**")
        st.caption("Binary position tree measures how well a player matches the required position.")
        st.markdown("💰 **Stacking Ensemble**")
        st.caption("XGBoost + Linear models refine the final prediction.")

    st.divider()

    st.subheader("Pipeline")
    steps = [
        ("1. Input", "User provides player name, target club, and desired position."),
        ("2. Base Price MLP", "A neural network predicts a raw starting price from core stats (Dribbling, Passing, Overall, etc.)."),
        ("3. Position Prediction", "Another MLP predicts the player's best natural position from 19 skill attributes."),
        ("4. Similarity Score", "Weighted Pearson correlation compares the player to the club's current squad philosophy."),
        ("5. Stacking Regressor", "An ensemble of Linear Regression, Ridge, Lasso, and XGBoost refines the price."),
        ("6. Position Adjustment", "Distance in a binary position tree penalises positional mismatch, reducing the final value."),
    ]
    for title, desc in steps:
        st.markdown(f"""<div class="pipeline-step"><strong>{title}</strong><br>{desc}</div>""", unsafe_allow_html=True)

    st.divider()

    st.subheader("Datasets")
    st.write(
        "The model is trained on official FIFA datasets spanning **FIFA 17 – FIFA 23**, "
        "covering **~50,000 unique players** across **1,100+ clubs**. "
        "Key features include overall rating, skill moves, physical stats, positional attributes, and market value."
    )

    st.subheader("Tech Stack")
    st.markdown("""
    - **PyTorch** – MLP models for price & position prediction
    - **scikit-learn** – Stacking regressor, scalers, feature selection
    - **XGBoost** – Gradient boosting in the ensemble
    - **Streamlit** – Interactive web application
    - **Pandas / NumPy** – Data processing
    """)

    st.divider()
    st.caption("PlaWorDet-WARP24 • Built by Abhinash Roy")
