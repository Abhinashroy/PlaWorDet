# PlayerWorth AI ⚽

<div align="center">
<img src="Fifa.jpg" width="800" title="PlayerWorth AI">
</div>

**PlayerWorth AI** is an AI/ML system that estimates the market value of football players with **club-specific pricing**. It factors in player performance statistics, team chemistry, and positional fit to produce accurate, context-aware valuations — useful for FIFA auction bidding and transfer analysis.

---

## 🌐 Live Demo

> **Try the app →** [YOUR_STREAMLIT_LINK_HERE](YOUR_STREAMLIT_LINK_HERE)
>
> *(Replace with your Streamlit Cloud URL once deployed)*

---

## 🎯 Objective

Provide accurate player worth estimation by incorporating:

| Factor | Description |
|--------|-------------|
| **Player Statistics** | Detailed analysis of performance metrics (Dribbling, Passing, Overall, etc.) |
| **Team Chemistry** | Similarity scoring evaluates how well a player fits into a club's existing squad |
| **Positional Fit** | Binary position tree measures distance between preferred and required positions |

## ✨ Features

- **Club-Specific Valuation** — Same player, different price for different clubs based on team chemistry
- **Searchable Interface** — Type-to-search dropdowns for 33,000+ players and 1,100+ clubs
- **Position Adjustment** — Price penalty based on positional mismatch
- **Stacking Ensemble** — XGBoost, Ridge, Lasso, and Linear regression combined for robust predictions
- **Interactive Streamlit App** — Clean UI with instant results

## 🔧 Pipeline

```
User Input → Base Price MLP → Position MLP → Similarity Score → Stacking Regressor → Position Adjustment → Final Price
```

<details>
<summary><strong>Detailed steps</strong></summary>

1. **Input** — User provides player name, target club, and desired position
2. **Base Price MLP** — Neural network predicts raw price from core stats
3. **Position Prediction** — Another MLP predicts optimal position from 19 skill attributes
4. **Similarity Score** — Weighted Pearson correlation compares player to club's squad philosophy
5. **Stacking Regressor** — Ensemble of Linear, Ridge, Lasso, XGBoost refines the price
6. **Position Adjustment** — Binary tree distance penalises positional mismatch

</details>

<div align="center">
<img src="plots/pipeline.png" width="700" title="Pipeline">
</div>

## 🚀 Installation

```bash
git clone https://github.com/Abhinashroy/PlaWorDet.git
cd PlaWorDet
pip install -r requirements.txt
```

## 📖 Usage

```bash
streamlit run Src/app.py
```

Open `http://localhost:8501` in your browser. Select a player, club, and position, then click **Calculate Price**.

## 📁 Project Structure

```
PlayerWorth-AI/
├── Data/                        # FIFA 17–23 datasets
├── model/                       # Trained model weights & scalers
│   ├── app2_f1.pth             # Worth prediction MLP
│   ├── pos_model_file.pth      # Position classifier MLP
│   ├── best_params.json        # Tuned hyperparameters
│   ├── label_encoder.pkl       # Position label encoder
│   └── *.pkl                   # Saved scalers
├── plots/                       # Accuracy, loss, pipeline diagrams
├── result/                      # Prediction output CSVs
├── Src/
│   ├── app.py                  # Streamlit web app
│   ├── price_predictor.py      # Main inference pipeline
│   ├── Similarity_Score.py     # Club-player similarity scoring
│   ├── position_tree.py        # Binary position tree
│   ├── PositionPredictor.py    # Position classifier training
│   ├── worthpredictionbasic.py # Worth MLP training
│   ├── FIFA01_merge.py         # Dataset merging
│   ├── preprocess_data.py      # Data preprocessing
│   └── analysis*.py            # Analysis & visualization
├── requirements.txt
├── LICENSE
└── README.md
```

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Neural Networks | PyTorch |
| Ensemble Model | scikit-learn, XGBoost |
| Web App | Streamlit |
| Data Processing | Pandas, NumPy |

## 📊 Datasets

Trained on official FIFA datasets spanning **FIFA 17 – FIFA 23**, covering **~50,000 unique players** across **1,100+ clubs**.

## 🔮 Future Scope

- Real-time stats integration during live matches
- Player injury and transfer history data
- Expansion to other sports
- Personalized bidding recommendations

## 📜 License

This project is licensed under the [GNU GPL v3](LICENSE).

---

<div align="center">
<strong>Built by Abhinash Roy</strong><br>
<a href="https://github.com/Abhinashroy">GitHub</a>
</div>
