"""Create a standard executed Jupyter notebook from the exact analysis script.
Run at repo root; executes each cell in order and captures stdout and figures.
"""
import base64
import contextlib
import io
import json
import os
import re
from pathlib import Path
os.environ["MPLBACKEND"] = "Agg"

source = Path("credit_risk.py").read_text()
sections = re.split(r"^# %% \[(\d+)\] .*?$",source,flags=re.M)
intro = [
"# Credit default risk prediction\n",
"Educational banking analytics project | Python & scikit-learn\n\n",
"**Question:** Can prior repayment behaviour predict next-month credit-card default? This is an independent learning exercise, not a Barclays model or lending recommendation. Data: [UCI Default of Credit Card Clients](https://doi.org/10.24432/C55S3H) (CC BY 4.0). Run from the repository root or, in an empty Colab runtime, install dependencies first and run all cells; the first analysis cell downloads the data if missing.\n"
]
notes = [
"## 1. Data provenance and quality\nLoad the original UCI spreadsheet and validate row count, ID uniqueness, label values and missing data. No simulated observations are used.",
"## 2. Isolate training, validation and test sets\nUse a reproducible stratified 60/20/20 split. Exclude ID and demographics from predictors; these remain available for a descriptive audit. Explore the training set only. Codes and monetary values are kept as supplied.",
"## 3. Fit candidate models\nA prior-only dummy is a reference point. Logistic regression estimates probabilities from scaled financial features; scaling is learned in the pipeline on training data only. A random forest models nonlinear relationships using many decision trees. Configurations are fixed rather than tuned on the test set.",
"## 4. Choose on validation data\nAverage precision (AP) rewards ranking actual defaults above non-defaults. Select the stronger learned model by validation AP. Separately choose a threshold minimising a hypothetical cost of five units per missed default versus one per false alert. This ratio is illustrative, not actual economic loss.",
"## 5. Evaluate the held-out test set\nCompare the frozen models at the standard 0.50 and validation-selected thresholds. Accuracy can conceal missed defaults. ROC-AUC and AP assess ranking; Brier score assesses probability error. A review alert is not an automated credit decision. No further model choice or tuning is made using test outcomes.",
"## 6. Explainability and group audit\nMeasure permutation importance on validation data. A feature's importance is not causality; correlated predictors can mask each other. Describe recall, false-positive and review rates across available demographic groups on the held-out test set. Excluding demographics alone does not establish fairness.",
"## 7. Reproducibility and limitations\nRecord data fingerprint, split, versions and selection procedure. Historical Taiwan data is not representative of modern UK customers. No temporal/external validation or deployment-grade calibration, affordability, financial-loss or fairness assessment is performed."
]
def markdown(s):
    return {"cell_type":"markdown","metadata":{},"source":s.splitlines(keepends=True)}
cells = [markdown("".join(intro)),markdown("### Optional setup (Colab)\nUncomment the installation line if needed. Local setup uses requirements.txt.")]
cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":["# %pip install numpy==2.3.5 pandas==2.2.3 scikit-learn==1.8.0 matplotlib==3.10.8 xlrd==2.0.1\n"]})
namespace = {"__name__":"__main__"}
for k in range(1,len(sections),2):
    index = int(sections[k])
    code = sections[k+1].strip()+"\n"
    cells.append(markdown(notes[index-1]))
    before = set(Path("figures").glob("*.png"))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(code,f"cell_{index}","exec"),namespace)
    outputs = [{"output_type":"stream","name":"stdout","text":buf.getvalue().splitlines(keepends=True)}]
    # Capture expected plots from this cell even if files were written by a prior script run.
    chart_ids = {2:["01"],4:["02"],5:["03","04"],6:["05"]}.get(index,[])
    for prefix in chart_ids:
        path = next(Path("figures").glob(prefix+"*.png"))
        outputs.append({"output_type":"display_data","data":{"image/png":base64.b64encode(path.read_bytes()).decode(),"text/plain":[path.name]},"metadata":{}})
    cells.append({"cell_type":"code","execution_count":index,"metadata":{},"outputs":outputs,"source":code.splitlines(keepends=True)})
    print(f"Executed cell {index}",flush=True)
nb = {"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.12"}},"nbformat":4,"nbformat_minor":4}
Path("Credit_Default_Prediction.ipynb").write_text(json.dumps(nb,indent=1))
