"""Static source/metric-mesh appearance review; not a held-out accuracy metric."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    names=['freiburg1_room','freiburg2_desk','freiburg3_long_office_household']
    fig,axes=plt.subplots(3,2,figsize=(11,12),layout='constrained')
    for row,name in enumerate(names):
        folder=a.root/name
        frame=json.loads((folder/'metric_rgbd/pose_operation.json').read_text())['response']['frames'][0]
        source=Path(frame['imageAsset']['path'])
        render=folder/'metric_mesh_review/source_000.png'
        for ax,path in zip(axes[row],[source,render]):
            ax.imshow(plt.imread(path));ax.axis('off')
        axes[row,0].set_title(name+' — measured RGB',fontsize=11)
        axes[row,1].set_title('Local measured-depth TSDF mesh',fontsize=11)
    fig.suptitle('Indoor capture appearance review — first measured camera',fontsize=15)
    fig.supxlabel('Training views for appearance review only; held-out depth metrics are separate.\nTUM RGB-D, Sturm et al., IROS 2012, CC BY 4.0. Holes and blur are retained.',fontsize=10)
    a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=140);plt.close(fig)


if __name__=='__main__':main()
