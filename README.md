# Credit Scoring Model Interpretability (SHAP & LIME)

An end-to-end model interpretability workflow for credit risk scoring using **Scikit-Learn**, **SHAP**, and **LIME** inside a Jupyter notebook.

## Project Structure

- `train_and_explain.py` — Trains a credit scoring model, saves the model and test split, computes global SHAP explanations, runs LIME local explanations for 3 applicants, compares SHAP vs. LIME insights, and generates a complete interpretability notebook (`credit_scoring_interpretability.ipynb`).
- `credit_scoring_interpretability.ipynb` — Generated notebook containing code, visualizations, and Markdown findings.
- `requirements.txt` — Python package dependencies.
- `.gitignore` — Git ignore rules for Python and Jupyter artifacts.
- `README.md` — Project overview and setup instructions.

## Key Steps Covered
1. Load/train credit scoring model and test dataset.
2. Compute SHAP values and plot global feature importance.
3. Select 3 individual applicants (high risk, low risk, borderline/moderate risk) and run LIME explanations.
4. Compare global SHAP rankings with local LIME feature weights.
5. Document findings with charts and Markdown notes.