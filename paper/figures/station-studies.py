"""Rebuild the working draft's Section 6 figure from the appendix tables."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype":42})
blue, orange = "#235F96", "#B44D13"
fig, (a,b) = plt.subplots(1,2,figsize=(6.15,2.6), layout="constrained")
x=[2,6,18]
y=[6.66,10.02,10.87]
low=[13.57,18.47,22.30]
high=[14.39,22.13,23.00]
a.errorbar(x,y,yerr=[[m-.48*l for m,l in zip(y,low)],[.48*h-m for m,h in zip(y,high)]],
           fmt='o-',color=blue,capsize=3,ms=4)
a.set(xticks=x,xlim=(0.5,19.5),xlabel="Wind levels during training",ylim=(6,11.5))
a.set_title("(a) Training resolution",fontsize=10)
e=[1,3.2,5,5.7]
b.plot(e,[19.91,15.59,13.39,11.73],'o-',color=blue,label="FOMPC",ms=4)
b.errorbar(e,[15.28,14.86,14.14,13.96],yerr=[.37,.38,.40,.40],fmt='s--',color=orange,capsize=3,ms=4,label="QR-DQN")
b.set(xticks=e,xlim=(.7,6),ylim=(11,20.7),xlabel="Error per wind component (m/s)")
b.set_title("(b) Forecast error at evaluation",fontsize=10)
b.legend(frameon=False,fontsize=8,loc="upper right")
for ax in (a,b):
    ax.set_ylabel("Hours within 50 km")
    ax.grid(axis="y",lw=.4,color="#CFD5D9")
fig.savefig(Path(__file__).with_suffix(".pdf"))
