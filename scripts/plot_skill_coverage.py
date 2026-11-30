"""A static, reproducible paired representation result figure."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument("--audit",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    summary=json.loads((a.audit/"summary.json").read_text())
    reps=["world","episode","goal_live","goal_snapshot"]
    labels=["World axes","Robot start frame","Live goal frame","Goal frame + pose memory"]
    cases=list(dict.fromkeys(r["case"] for r in summary["results"]))
    values=np.full((len(reps),len(cases)),np.nan)
    for r in summary["results"]:
        values[reps.index(r["representation"]),cases.index(r["case"])]=float(r["success"]) if r["physics_executed"] else np.nan
    fig,(ax,bx)=plt.subplots(2,1,figsize=(13,8),gridspec_kw={"height_ratios":[1,1.3]},layout="constrained")
    colors=["#315e9a","#ec9d47"]
    x=np.arange(len(reps))
    for j,axis in enumerate(["global_transform","independent_start_or_goal"]):
        counts=[]
        for rep in reps:
            rows=[r for r in summary["results"] if r["representation"]==rep and r["axis"]==axis]
            counts.append((sum(r["success"] for r in rows),len(rows)))
        ys=[100*s/n if n else 0 for s,n in counts]
        bars=ax.bar(x+(j-.5)*.35,ys,.35,color=colors[j],label=["Whole-workcell transforms","Independent starts / goals"][j])
        for bar,(s,n) in zip(bars,counts):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+2,f"{s}/{n}",ha="center",fontsize=10)
    ax.set(xticks=x,xticklabels=labels,ylim=(0,117),ylabel="Task success (%)",
           title=f"Paired representation audit — {summary['completed']}/{summary['planned']} cases, {summary['status']}")
    ax.legend(loc="upper right",frameon=False);ax.spines[["top","right"]].set_visible(False)
    cmap=matplotlib.colors.ListedColormap(["#f3d5ce","#39795a"]);cmap.set_bad("#d0d0d0")
    bx.imshow(values,aspect="auto",cmap=cmap,vmin=0,vmax=1)
    bx.set(yticks=np.arange(len(reps)),yticklabels=labels,xticks=np.arange(len(cases)),xticklabels=cases,
           title="Individual cases: green = success; pale red = executed failure; grey = not executed")
    plt.setp(bx.get_xticklabels(),rotation=35,ha="right")
    for i in range(len(reps)):
        for j in range(len(cases)):
            if np.isfinite(values[i,j]):bx.text(j,i,"✓" if values[i,j] else "×",ha="center",va="center",color="white" if values[i,j] else "#663b34")
    fig.text(.01,.005,"Global frame covariance does not establish robustness to independent starts. These are targeted diagnostic cases, not an estimated population success rate.",fontsize=9)
    a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=180);plt.close(fig)


if __name__=="__main__":main()
