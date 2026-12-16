"""Chronological ML evaluation and latest-snapshot screening exports.

Educational use only: synthetic labels and scores are not validated for real
maintenance or safety decisions.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
    recall_score, f1_score, fbeta_score, accuracy_score, confusion_matrix,
    roc_curve, precision_recall_curve)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
TARGET = "failure_next_24h"
NUM = ["temperature_c","vibration_mm_s","rotational_speed_rpm","motor_current_a",
       "ambient_temperature_c","operating_hours","hours_since_maintenance","load_pct"]
CAT = ["machine_type"]
FEATURES = NUM + CAT
ID = ["snapshot_date", "machine_id"]

def read_inputs():
    h = pd.read_csv(ROOT/"sensor_data.csv", parse_dates=["snapshot_date"])
    c = pd.read_csv(ROOT/"current_snapshot.csv", parse_dates=["snapshot_date"])
    for frame in (h,c):
        if frame[ID + FEATURES].isna().any().any() or frame.duplicated(ID).any():
            raise ValueError("Missing or duplicate sensor snapshots.")
        if not np.isfinite(frame[NUM].to_numpy(dtype=float)).all():
            raise ValueError("Non-finite sensor value.")
    if not h[TARGET].isin([0,1]).all() or TARGET in c.columns:
        raise ValueError("Historical outcomes must be binary; current data must be unlabeled.")
    if c.snapshot_date.min() <= h.snapshot_date.max() or c.machine_id.duplicated().any():
        raise ValueError("Latest machine snapshots must follow the training history.")
    return h, c

def split_history(h):
    dates = sorted(h["snapshot_date"].unique())
    train_end, val_end = dates[int(.60*len(dates))], dates[int(.80*len(dates))]
    train = h[h.snapshot_date < train_end].copy()
    val = h[(h.snapshot_date >= train_end) & (h.snapshot_date < val_end)].copy()
    test = h[h.snapshot_date >= val_end].copy()
    for data in (train,val,test):
        if data[TARGET].nunique() != 2:
            raise ValueError("Each chronological period must include failures and non-failures.")
    return train,val,test

def model_pipeline(estimator):
    pre = ColumnTransformer([("numeric", StandardScaler(),NUM),
                             ("category",OneHotEncoder(handle_unknown="ignore"),CAT)])
    return Pipeline([("preprocess", pre),("model",estimator)])

def choose_threshold(y, scores):
    # Choose the F2-optimal threshold on validation only; prefer higher
    # thresholds on exact ties. F2 weights recall more heavily than precision.
    candidates = np.arange(.05,.81,.01)
    return float(max(candidates, key=lambda t: (
        fbeta_score(y, scores>=t,beta=2,zero_division=0), t)))

def measure(y, scores, threshold):
    flags = (scores>=threshold).astype(int)
    tn,fp,fn,tp = confusion_matrix(y,flags,labels=[0,1]).ravel()
    return dict(test_rows=len(y), test_failures=int(sum(y)), accuracy=accuracy_score(y,flags),
                precision=precision_score(y,flags,zero_division=0), recall=recall_score(y,flags,zero_division=0),
                f1=f1_score(y,flags,zero_division=0), roc_auc=roc_auc_score(y,scores),
                average_precision=average_precision_score(y,scores),
                true_negatives=int(tn),false_positives=int(fp),false_negatives=int(fn),true_positives=int(tp))

def fitted_models(train,val):
    estimators = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=180,min_samples_leaf=8,
                                                max_features="sqrt",random_state=42,n_jobs=2)
    }
    models, validation = {}, {}
    for name,est in estimators.items():
        pipeline = model_pipeline(est)
        pipeline.fit(train[FEATURES],train[TARGET])
        scores = pipeline.predict_proba(val[FEATURES])[:,1]
        threshold = choose_threshold(val[TARGET],scores)
        validation[name] = (average_precision_score(val[TARGET],scores), threshold)
        models[name] = pipeline
    selected = max(validation,key=lambda name: validation[name][0])
    return models,validation,selected

def make_plots(test, test_scores, selected, metrics):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelcolor":"#243C4C","text.color":"#243C4C"})
    fig,axes = plt.subplots(1,2,figsize=(11.5,5),layout="constrained")
    colors=["#07827C","#C05A38"]
    y = test[TARGET]
    for (name,scores), color in zip(test_scores.items(), colors):
        fpr,tpr,_=roc_curve(y,scores)
        precision,recall,_=precision_recall_curve(y,scores)
        row=metrics.loc[metrics.model==name].iloc[0]
        axes[0].plot(fpr,tpr,color=color,lw=2.3,label=f"{name} · {row.roc_auc:.3f}")
        axes[1].plot(recall,precision,color=color,lw=2.3,label=f"{name} · {row.average_precision:.3f}")
    axes[0].plot([0,1],[0,1],"--",color="#A5ADB3",lw=1,label="Chance")
    axes[1].axhline(y.mean(),linestyle="--",color="#A5ADB3",lw=1,label="Test prevalence")
    axes[0].set(title="ROC curve (AUC)",xlabel="False positive rate",ylabel="True positive rate")
    axes[1].set(title="Precision–recall curve (AP)",xlabel="Recall",ylabel="Precision")
    for ax in axes:
        ax.set(xlim=(0,1),ylim=(0,1.02))
        ax.grid(alpha=.18)
        ax.legend(loc="lower right",fontsize=9)
    fig.suptitle("Machine failure screening | Chronological test period",fontsize=16,fontweight="bold")
    fig.savefig(OUT/"Model-Evaluation.png",dpi=180,facecolor="white")
    plt.close(fig)
    r=metrics.loc[metrics.model==selected].iloc[0]
    matrix=np.array([[r.true_negatives,r.false_positives],[r.false_negatives,r.true_positives]],dtype=int)
    fig,ax=plt.subplots(figsize=(6,5),layout="constrained")
    image=ax.imshow(matrix,cmap="Blues",vmin=0)
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f"{matrix[i,j]:,}",ha="center",va="center",fontsize=18,
                    color="white" if matrix[i,j]>matrix.max()*.55 else "#243C4C")
    ax.set_xticks([0,1],["Monitor","Review"])
    ax.set_yticks([0,1],["No failure","Failure"])
    ax.set(xlabel="Model flag",ylabel="Simulated outcome",title=f"{selected}: test confusion matrix")
    fig.colorbar(image,ax=ax,shrink=.82,label="Snapshots")
    fig.savefig(OUT/"Confusion-Matrix.png",dpi=180,facecolor="white")
    plt.close(fig)

def main():
    OUT.mkdir(exist_ok=True)
    hist,current=read_inputs()
    train,val,test=split_history(hist)
    models,validation,selected=fitted_models(train,val)
    reports,test_scores=[],{}
    for name,pipeline in models.items():
        ap,threshold=validation[name]
        scores=pipeline.predict_proba(test[FEATURES])[:,1]
        test_scores[name]=scores
        reports.append({"model":name,"selected":int(name==selected),
                        "validation_average_precision":ap,"threshold":threshold,
                        **measure(test[TARGET],scores,threshold)})
    metrics=pd.DataFrame(reports)
    metrics.to_csv(OUT/"model_metrics.csv",index=False,float_format="%.8f")
    threshold=validation[selected][1]
    detail=test.copy()
    detail["model"]=selected
    detail["risk_score"]=test_scores[selected]
    detail["predicted_flag"]=(detail.risk_score>=threshold).astype(int)
    detail.to_csv(OUT/"test_predictions.csv",index=False,date_format="%Y-%m-%d",float_format="%.8f")
    latest=current.copy()
    latest["model"]=selected
    latest["risk_score"]=models[selected].predict_proba(current[FEATURES])[:,1]
    latest["review_threshold"]=threshold
    latest["review_flag"]=(latest.risk_score>=threshold).astype(int)
    latest["review_status"]=np.where(latest.review_flag==1,"Review","Monitor")
    latest.sort_values("risk_score",ascending=False).to_csv(
        OUT/"machine_risk.csv",index=False,date_format="%Y-%m-%d",float_format="%.8f")
    make_plots(test,test_scores,selected,metrics)
    lines=["INDUSTRIAL PREDICTIVE MAINTENANCE | SIMULATED DATA",
           f"Historical records: {len(hist):,} | Simulated failures: {hist[TARGET].sum():,}",
           f"Feature count: {len(FEATURES)} (no machine ID, date or future outcome)",
           ""]
    for name,frame in [("Training",train),("Validation",val),("Test",test)]:
        lines.append(f"{name:10s}: {len(frame):,} rows | {frame.snapshot_date.min():%Y-%m-%d} to {frame.snapshot_date.max():%Y-%m-%d} | failures {frame[TARGET].sum()}")
    lines.extend(["","MODEL COMPARISON (chronological test period)",
                  metrics[["model","roc_auc","average_precision","precision","recall","f1"]].to_string(index=False,float_format=lambda x:f"{x:.3f}"),
                  "",f"Selected model (validation AP): {selected}",
                  f"Review threshold (validation F2): {threshold:.2f}",
                  f"Latest snapshots: {len(latest)} | Review flags: {latest.review_flag.sum()}",
                  "", "Latest snapshot risk scores are uncalibrated screening scores.",
                  "Synthetic data only; no real-world predictive or safety validity.",
                  "Outputs: model_metrics.csv, test_predictions.csv, machine_risk.csv,",
                  "Model-Evaluation.png, Confusion-Matrix.png"])
    report="\n".join(lines)+"\n"
    (OUT/"analysis_report.txt").write_text(report,encoding="utf-8")
    print(report)

if __name__=="__main__":
    main()
