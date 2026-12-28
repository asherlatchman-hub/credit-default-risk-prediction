# %% [1] Setup and data access
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
from urllib.request import urlopen
import hashlib
import json
import platform

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss,
    confusion_matrix, RocCurveDisplay, PrecisionRecallDisplay
)
from sklearn.calibration import CalibrationDisplay
from sklearn.inspection import permutation_importance

SEED = 42
ROOT = Path.cwd()
DATA = ROOT / "data" / "default of credit card clients.xls"
URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
TARGET = "default payment next month"
DEMO = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]
for directory in ["data", "results", "figures"]:
    (ROOT / directory).mkdir(exist_ok=True)

def get_data():
    if not DATA.exists():
        with urlopen(URL, timeout=120) as response:
            archive = ZipFile(BytesIO(response.read()))
            DATA.write_bytes(archive.read(DATA.name))
    frame = pd.read_excel(DATA, header=1)
    assert frame.shape == (30000, 25), frame.shape
    assert frame["ID"].is_unique
    assert set(frame[TARGET].unique()) == {0, 1}
    assert not frame.isna().any().any()
    return frame

df = get_data()
print("Shape:", df.shape)
print("Target counts:", df[TARGET].value_counts().to_dict())
print("Missing cells:", int(df.isna().sum().sum()))
print("Duplicate IDs:", int(df.ID.duplicated().sum()))
print("Data SHA256:", hashlib.sha256(DATA.read_bytes()).hexdigest())
print("Repayment-status codes:", sorted(df.PAY_0.unique().tolist()))

# %% [2] Split and exploratory analysis
# Keep the test set untouched during model and threshold choice.
# Exclude IDs and demographic inputs; retain demographics only for audit.
X = df.drop(columns=["ID", TARGET] + DEMO)
y = df[TARGET]
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED
)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED
)
assert len(X_train) == 18000 and len(X_val) == len(X_test) == 6000
assert not set(X_train.index) & set(X_test.index)
assert not set(X_train.index) & set(X_val.index)
assert not set(X_val.index) & set(X_test.index)
assert not set(DEMO + ["ID", TARGET]) & set(X.columns)
print("Predictors:", X.shape[1])
print("Split sizes:", len(X_train), len(X_val), len(X_test))
print("Training default rate:", round(y_train.mean(), 4))

def finish_plot(name):
    plt.tight_layout()
    plt.savefig(ROOT / "figures" / name, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()

plt.style.use("seaborn-v0_8-whitegrid")
train = X_train.assign(default=y_train)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
y_train.value_counts().sort_index().rename(index={0:"No default",1:"Default"}).plot.bar(
    ax=axes[0], color=["#416788", "#d36b41"], rot=0)
axes[0].set(title="Class balance (training)", ylabel="Customers", xlabel="")
rates = train.groupby("PAY_0")["default"].agg(["mean","size"])
rates["mean"].plot.bar(ax=axes[1], color="#416788", rot=0)
axes[1].set(title="Default rate by latest repayment code", ylabel="Observed default fraction",
            xlabel="PAY_0 (raw UCI code)")
for i, (_, row) in enumerate(rates.iterrows()):
    axes[1].text(i, row["mean"] + .015, f'n={int(row["size"])}', ha="center", fontsize=7, rotation=90)
axes[1].set_ylim(0, 1.18)
finish_plot("01_training_eda.png")

# %% [3] Fit fixed candidate models
# Standardisation is fitted only inside the training pipeline.
# Financial variables are deliberately retained as recorded (including negative balances).
# No oversampling, no test-driven hyperparameter tuning.
models = {
    "Dummy baseline": DummyClassifier(strategy="prior"),
    "Logistic regression": make_pipeline(StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=SEED)),
    "Random forest": RandomForestClassifier(n_estimators=250, max_depth=12,
        min_samples_leaf=20, random_state=SEED, n_jobs=-1)
}
for name, model in models.items():
    model.fit(X_train, y_train)
    print("Fitted:", name)

def score_at(y_true, probabilities, threshold):
    pred = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0,1]).ravel()
    return {
        "threshold": float(threshold), "accuracy": accuracy_score(y_true,pred),
        "precision": precision_score(y_true,pred,zero_division=0),
        "recall": recall_score(y_true,pred,zero_division=0),
        "f1": f1_score(y_true,pred,zero_division=0),
        "roc_auc": roc_auc_score(y_true,probabilities),
        "average_precision": average_precision_score(y_true,probabilities),
        "brier": brier_score_loss(y_true,probabilities),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "illustrative_cost": int(fp + 5*fn)
    }

# %% [4] Select model and review threshold on validation data only
# Illustrative cost, not actual pound losses, Barclays policy or a lending rule.
validation = {}
thresholds = {}
curves = []
for name, model in models.items():
    p_val = model.predict_proba(X_val)[:,1]
    validation[name] = score_at(y_val, p_val, .5)
    # Include endpoints; tie-break to higher threshold (fewer reviews).
    grid = np.r_[0.0, np.arange(.01, 1.0, .01), 1.0]
    choices = []
    for t in grid:
        pred = p_val >= t
        fp = int(((y_val == 0) & pred).sum())
        fn = int(((y_val == 1) & ~pred).sum())
        choices.append((fp + 5*fn, -float(t)))
        curves.append({"model":name,"threshold":float(t),"cost":fp+5*fn})
    thresholds[name] = round(-min(choices)[1], 2)

selected = max(["Logistic regression","Random forest"],
               key=lambda name: validation[name]["average_precision"])
print("Validation results at threshold 0.5:")
print(pd.DataFrame(validation).T.round(4).to_string())
print("Selected by validation average precision:", selected)
print("Validation-derived thresholds:", thresholds)
cost_df = pd.DataFrame(curves)
fig, ax = plt.subplots(figsize=(8,4))
for name in models:
    sub = cost_df[cost_df.model == name]
    ax.plot(sub.threshold, sub.cost, label=name)
ax.axvline(thresholds[selected], color="black", linestyle="--", label="Selected threshold")
ax.set(xlabel="Review threshold",ylabel="Illustrative cost units",title="Validation cost sensitivity (5 FN : 1 FP)")
ax.legend()
finish_plot("02_validation_threshold.png")

# %% [5] One final evaluation on held-out test data
test_probs = {name: m.predict_proba(X_test)[:,1] for name,m in models.items()}
rows = []
for name,p in test_probs.items():
    for policy,t in [("default_0.50", .5),("validation_cost", thresholds[name])]:
        rows.append({"model":name,"policy":policy,**score_at(y_test,p,t)})
results = pd.DataFrame(rows)
results.to_csv(ROOT/"results"/"test_metrics.csv",index=False)
pd.DataFrame(validation).T.to_csv(ROOT/"results"/"validation_metrics.csv")
cost_df.to_csv(ROOT/"results"/"validation_thresholds.csv",index=False)
print(results.round(4).to_string(index=False))

fig, axes = plt.subplots(1,3,figsize=(15,4.5))
for name,p in test_probs.items():
    RocCurveDisplay.from_predictions(y_test,p,name=name,ax=axes[0])
    PrecisionRecallDisplay.from_predictions(y_test,p,name=name,ax=axes[1])
    CalibrationDisplay.from_predictions(y_test,p,name=name,n_bins=10,strategy="quantile",ax=axes[2])
axes[0].set_title("Held-out ROC")
axes[1].axhline(y_test.mean(), color="gray",linestyle=":",label="Default prevalence")
axes[1].set_title("Held-out precision–recall"); axes[1].legend(fontsize=8)
axes[2].set_title("Held-out probability calibration")
for ax in axes: ax.legend(fontsize=7)
finish_plot("03_test_curves.png")

fig, axes = plt.subplots(1,2,figsize=(8,4))
for ax, t, label in zip(axes,[.5,thresholds[selected]],["Standard 0.50","Validation cost"]):
    matrix = confusion_matrix(y_test,test_probs[selected]>=t,labels=[0,1])
    ax.imshow(matrix,cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f"{matrix[i,j]:,}",ha="center",va="center",
                    color="white" if matrix[i,j] > matrix.max()/2 else "black")
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["No review","Review"],
           yticklabels=["No default","Default"],xlabel="Predicted class",ylabel="Actual class",
           title=f"{label} (t={t:.2f})")
fig.suptitle(selected + ": review trade-off")
finish_plot("04_confusion_matrices.png")

# %% [6] Explainability and group audit (descriptive, not proof of fairness)
# Permute validation features, not the test set. Correlation can obscure importance.
importance = permutation_importance(models[selected],X_val,y_val,
    scoring="average_precision",n_repeats=3,random_state=SEED,n_jobs=1)
feature_table = pd.DataFrame({"feature":X.columns,"mean_ap_drop":importance.importances_mean,
                              "sd":importance.importances_std}).sort_values("mean_ap_drop",ascending=False)
feature_table.to_csv(ROOT/"results"/"feature_importance.csv",index=False)
print("Top 10 validation permutation importances:")
print(feature_table.head(10).round(5).to_string(index=False))
fig,ax = plt.subplots(figsize=(8,5))
top = feature_table.head(10).iloc[::-1]
ax.barh(top.feature,top.mean_ap_drop,xerr=top.sd,color="#416788",alpha=.9)
ax.set(xlabel="Mean drop in average precision",title="Validation permutation importance (±1 SD)")
finish_plot("05_feature_importance.png")

audit = df.loc[X_test.index,DEMO].copy()
audit["actual"] = y_test
audit["probability"] = test_probs[selected]
audit["review"] = (audit.probability >= thresholds[selected]).astype(int)
audit["age_band"] = pd.cut(audit.AGE,[0,29,39,49,59,120],labels=["Under 30","30–39","40–49","50–59","60+"])
audit["sex_code"] = audit.SEX.map({1:"Male (UCI code 1)",2:"Female (UCI code 2)"})
audit_rows = []
for grouping in ["sex_code","age_band"]:
    for group,s in audit.groupby(grouping,observed=True):
        tn,fp,fn,tp = confusion_matrix(s.actual,s.review,labels=[0,1]).ravel()
        audit_rows.append({"grouping":grouping,"group":str(group),"n":len(s),
           "actual_defaults":int(s.actual.sum()),"default_rate":s.actual.mean(),
           "review_rate":s.review.mean(),"recall":tp/(tp+fn) if tp+fn else np.nan,
           "false_positive_rate":fp/(fp+tn) if fp+tn else np.nan})
audit_table = pd.DataFrame(audit_rows)
audit_table.to_csv(ROOT/"results"/"group_audit.csv",index=False)
print(audit_table.round(4).to_string(index=False))

# %% [7] Save provenance and summary
summary = {
    "source":"Yeh, I. (2009), UCI Default of Credit Card Clients, DOI 10.24432/C55S3H",
    "data_sha256":hashlib.sha256(DATA.read_bytes()).hexdigest(),
    "rows":len(df),"features_used":X.shape[1],"defaults":int(y.sum()),
    "train":len(X_train),"validation":len(X_val),"test":len(X_test),"seed":SEED,
    "selected_model":selected,"selection_metric":"validation average precision",
    "selected_threshold":thresholds[selected],"cost_ratio":"5 missed defaults : 1 false alert",
    "python":platform.python_version(),"pandas":pd.__version__,"numpy":np.__version__,
    "sklearn":sklearn.__version__
}
(ROOT/"results"/"run_summary.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
