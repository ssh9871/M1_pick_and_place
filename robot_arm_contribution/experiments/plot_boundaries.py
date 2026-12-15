"""Render decision regions for three models fit to the same development data."""
import os
from pathlib import Path
import json

for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from pair_ablation import build
from representations import SOURCE, TEMPO

OUT=Path(__file__).resolve().parent
PAIR=["motion_early_arm","elapsed_middle_wrist"]


def main():
    source=SOURCE/"results/preprocessing"
    dev=pd.read_csv(source/"features.csv")
    held=pd.read_csv(source/"test_features.csv")
    all_cases=pd.concat([dev,held])
    pair=all_cases[PAIR].to_numpy()
    low=pair.min(0)-.04
    high=pair.max(0)+.04
    x,y=np.meshgrid(np.linspace(low[0],high[0],300),np.linspace(low[1],high[1],300))
    grids=np.column_stack([x.ravel(),y.ravel()])
    frozen=json.loads((OUT/"pair_frozen.json").read_text(encoding="utf-8"))
    tree=DecisionTreeClassifier(max_depth=2,min_samples_leaf=5,random_state=42).fit(dev[TEMPO].to_numpy(),dev.label)
    rbf=build("pair_rbf",frozen["pair_rbf|none"][0]).fit(dev[PAIR].to_numpy(),dev.label)
    qda=build("pair_qda",frozen["pair_qda|none"][0]).fit(dev[PAIR].to_numpy(),dev.label)
    projected=np.tile(dev[TEMPO].median().to_numpy(),(len(grids),1))
    for col,target in enumerate(PAIR):
        projected[:,TEMPO.index(target)]=grids[:,col]
    guesses=[tree.predict(projected),rbf.predict(grids),qda.predict(grids)]
    # Confirm the leaf with the omitted early-wrist coordinate does not change class.
    reduced=dev[["motion_early_arm","elapsed_middle_wrist"]].to_numpy()
    hard_rule=(reduced[:,0]>.73580053)&(reduced[:,1]<=1.30436844)
    assert np.array_equal(hard_rule,tree.predict(dev[TEMPO].to_numpy())=="fail")
    labels=["Depth-2 tree  ·  15/19","RBF SVM  ·  13/19","Shrinkage QDA  ·  16/19"]
    fig, axes=plt.subplots(1,3,figsize=(13,4.9),sharex=True,sharey=True)
    fig.patch.set_facecolor("#ffffff")
    palette={"fail":"#a74230","success":"#165e80"}
    for axis, title, decision in zip(axes,labels,guesses):
        axis.contourf(x,y,(decision=="success").reshape(x.shape),levels=[-.5,.5,1.5],
                      cmap=ListedColormap(["#f6e3dc","#e0eff6"]),zorder=0)
        for domain,marker in [("real","o"),("sim","^")]:
            for label,color in palette.items():
                tr=dev[dev.domain.eq(domain)&dev.label.eq(label)]
                te=held[held.domain.eq(domain)&held.label.eq(label)]
                axis.scatter(tr[PAIR[0]],tr[PAIR[1]],s=25,marker=marker,c=color,alpha=.48,
                             linewidths=.2,edgecolor="#ffffff",zorder=1)
                axis.scatter(te[PAIR[0]],te[PAIR[1]],s=59,marker=marker,c=color,
                             linewidths=1.05,edgecolor="#101820",zorder=2)
        axis.set_title(title,fontweight="bold",fontsize=11)
        axis.set_xlabel("Early active-arm relative speed")
        axis.grid(color="white",alpha=.65,linewidth=.8)
    axes[0].set_ylabel("Middle full-record wrist relative speed")
    fig.suptitle("Decision regions from two relative-speed features",fontsize=16,fontweight="bold")
    fig.text(.5,.86,"Colored regions show model predictions; points show observed labels. Scores are for the 19 reused test episodes.",
             fontsize=10,ha="center")
    handles=[Line2D([],[],marker="o",linestyle="none",color="#505050",label="Real"),
             Line2D([],[],marker="^",linestyle="none",color="#505050",label="Sim"),
             Line2D([],[],marker="o",linestyle="none",color=palette["fail"],label="Observed failure"),
             Line2D([],[],marker="o",linestyle="none",color=palette["success"],label="Observed success"),
             Line2D([],[],marker="o",linestyle="none",markeredgecolor="#101820",markerfacecolor="#ffffff",
                    color="#ffffff",label="Outlined: test")]
    fig.legend(handles=handles,loc="lower center",ncol=5,frameon=False)
    fig.subplots_adjust(left=.075,right=.985,bottom=.19,top=.78,wspace=.09)
    fig.savefig(OUT/"decision_regions.png",dpi=180)


if __name__=="__main__":
    main()
