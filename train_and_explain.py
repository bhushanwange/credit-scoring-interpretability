import joblib
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
import nbformat as nbf
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

# 1. Create realistic synthetic credit scoring dataset and train/save model
rng = np.random.default_rng(42)
n_samples = 800

age = rng.integers(21, 65, size=n_samples)
annual_income = rng.integers(25000, 140000, size=n_samples)
credit_score = rng.integers(480, 830, size=n_samples)
loan_amount = rng.integers(3000, 45000, size=n_samples)
dti_ratio = np.round(rng.uniform(5.0, 52.0, size=n_samples), 1)

risk_score = (
    -0.025 * (credit_score - 650)
    + 0.08 * (dti_ratio - 25.0)
    + 0.00003 * (loan_amount - 15000)
    - 0.000015 * (annual_income - 65000)
    - 0.015 * (age - 38)
)
default_prob = 1 / (1 + np.exp(-risk_score))
default_flag = (default_prob > 0.5).astype(int)

df = pd.DataFrame({
    "age": age,
    "annual_income": annual_income,
    "credit_score": credit_score,
    "loan_amount": loan_amount,
    "dti_ratio": dti_ratio,
    "default": default_flag,
})

features = ["age", "annual_income", "credit_score", "loan_amount", "dti_ratio"]
X = df[features]
y = df["default"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=150, max_depth=8, random_state=42
)
model.fit(X_train, y_train)

joblib.dump(model, "credit_model.joblib")
X_test.to_csv("X_test.csv", index=False)
y_test.to_csv("y_test.csv", index=False)

# 2. Load trained model and test set
loaded_model = joblib.load("credit_model.joblib")
X_test_loaded = pd.read_csv("X_test.csv")
y_test_loaded = pd.read_csv("y_test.csv")["default"]

preds = loaded_model.predict(X_test_loaded)
probs = loaded_model.predict_proba(X_test_loaded)[:, 1]
print(f"Test Accuracy: {accuracy_score(y_test_loaded, preds):.3f}")
print(f"Test ROC-AUC:  {roc_auc_score(y_test_loaded, probs):.3f}")

# 3. Compute SHAP values and plot global importance
explainer = shap.TreeExplainer(loaded_model)
shap_values = explainer.shap_values(X_test_loaded)

# Handle binary classification output shapes across SHAP versions
if isinstance(shap_values, list):
    sv_class1 = np.array(shap_values[1])
elif np.ndim(shap_values) == 3:
    sv_class1 = shap_values[:, :, 1]
else:
    sv_class1 = shap_values

mean_abs_shap = np.abs(sv_class1).mean(axis=0)
shap_importance = pd.DataFrame({
    "feature": features,
    "mean_abs_shap": mean_abs_shap,
}).sort_values("mean_abs_shap", ascending=True)

plt.figure(figsize=(8, 4.5))
plt.barh(shap_importance["feature"], shap_importance["mean_abs_shap"], color="#2563eb")
plt.xlabel("Mean |SHAP Value| (Impact on Default Prediction)")
plt.title("Global Feature Importance (SHAP)")
plt.tight_layout()
plt.savefig("shap_global_importance.png", dpi=150)
plt.close()

# 4. Select 3 individual applicants and run LIME explanations
lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_train.values,
    feature_names=features,
    class_names=["Low Risk (0)", "High Risk (1)"],
    mode="classification",
    random_state=42,
)

test_with_prob = X_test_loaded.copy()
test_with_prob["prob_default"] = probs
test_with_prob["actual"] = y_test_loaded.values

high_risk_idx = int(test_with_prob["prob_default"].idxmax())
low_risk_idx = int(test_with_prob["prob_default"].idxmin())
borderline_idx = int((test_with_prob["prob_default"] - 0.5).abs().idxmin())
selected_indices = [high_risk_idx, low_risk_idx, borderline_idx]

for rank, idx in enumerate(selected_indices, start=1):
    row = X_test_loaded.loc[idx]
    exp = lime_explainer.explain_instance(
        data_row=row.values,
        predict_fn=loaded_model.predict_proba,
        num_features=len(features),
    )
    fig = exp.as_pyplot_figure()
    fig.set_size_inches(8, 4)
    plt.title(
        f"Applicant #{rank} (Index {idx}, Pred Default Prob: {probs[idx]:.2f}) - LIME"
    )
    plt.tight_layout()
    plt.savefig(f"lime_applicant_{rank}.png", dpi=150)
    plt.close(fig)

# 5. Build Jupyter Notebook (credit_scoring_interpretability.ipynb)
nb = nbf.v4.new_notebook()

cells = [
    nbf.v4.new_markdown_cell(
        "# Credit Scoring Model Interpretability (SHAP & LIME)\n\n"
        "This notebook evaluates a Random Forest credit risk model using **SHAP** for global "
        "feature importance and **LIME** for local explanations across three individual applicants."
    ),
    nbf.v4.new_code_cell(
        "import joblib\n"
        "import pandas as pd\n"
        "import numpy as np\n"
        "import shap\n"
        "import lime.lime_tabular\n"
        "import matplotlib.pyplot as plt\n"
        "from IPython.display import Image, display\n\n"
        "model = joblib.load('credit_model.joblib')\n"
        "X_test = pd.read_csv('X_test.csv')\n"
        "y_test = pd.read_csv('y_test.csv')['default']\n"
        "probs = model.predict_proba(X_test)[:, 1]\n"
        "print('Loaded test rows:', len(X_test))"
    ),
    nbf.v4.new_markdown_cell(
        "## 1. Global Feature Importance (SHAP)\n\n"
        "SHAP computes exact or tree-based marginal contributions across the full test set, "
        "showing which credit attributes drive default risk overall."
    ),
    nbf.v4.new_code_cell("display(Image(filename='shap_global_importance.png'))"),
    nbf.v4.new_markdown_cell(
        "## 2. Local Explanations for 3 Individual Applicants (LIME)\n\n"
        "LIME perturbs data points around each single applicant to fit a local surrogate model, "
        "highlighting why an individual decision leans toward approval (`0`) or default (`1`)."
    ),
    nbf.v4.new_code_cell(
        f"selected = {selected_indices}\n"
        "for i, idx in enumerate(selected, start=1):\n"
        "    print(f'--- Applicant {i} (Row {idx}, Default Prob = {probs[idx]:.2f}) ---')\n"
        "    display(X_test.loc[[idx]])\n"
        "    display(Image(filename=f'lime_applicant_{i}.png'))"
    ),
    nbf.v4.new_markdown_cell(
        "## 3. SHAP vs. LIME Comparison & Key Findings\n\n"
        "- **Scope:** SHAP aggregates consistent attribution scores across the entire dataset (global view), "
        "whereas LIME approximates decision boundaries locally around a single applicant.\n"
        "- **Stability vs. Locality:** SHAP rankings remain consistent across runs and cohorts; "
        "LIME weights reflect local thresholds near an applicant's exact `credit_score`, `dti_ratio`, and `annual_income`.\n"
        "- **Practical Takeaway:** Use **SHAP** to audit overall model fairness and top risk drivers, "
        "and use **LIME** to explain individual loan rejections or borderline applications."
    ),
]

nb["cells"] = cells
with open("credit_scoring_interpretability.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Generated credit_scoring_interpretability.ipynb and plots successfully.")