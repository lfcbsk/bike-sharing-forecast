"""Reproducible high-level diagrams of the default model in src/model.py.

Creates portrait and landscape candidates, then exports the portrait candidate
at thesis figure width. All labels and paths are set explicitly for inspection.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parent
STYLE = dict(fill="#F5F5F5", edge="#444444", ink="#111111",
             main=1.05, auxiliary=.82, recurrent=.82, boundary=.72)
plt.rcParams.update({"font.family":"serif", "font.serif":["Times New Roman","STIXGeneral","DejaVu Serif"],
                     "mathtext.fontset":"stix", "pdf.fonttype":42, "svg.fonttype":"none"})

class Diagram:
    def __init__(self, size, limits):
        self.fig, self.ax = plt.subplots(figsize=size)
        self.ax.set(xlim=limits[0], ylim=limits[1]); self.ax.axis("off")
        self.fig.subplots_adjust(left=.015,right=.985,bottom=.015,top=.985)

    def blocks(self, nodes):
        for x,y,w,h,label,font in nodes:
            self.ax.add_patch(Rectangle((x,y),w,h,facecolor=STYLE["fill"],
                              edgecolor=STYLE["edge"],lw=.8,zorder=2))
            self.ax.text(x+w/2,y+h/2,label,ha="center",va="center",fontsize=font,
                         color=STYLE["ink"],linespacing=1.18,zorder=3)

    def arrows(self, paths):
        for points, kind in paths:
            dashed = kind == "recurrent"
            ls=(0,(3.3,2.7)) if dashed else "solid"
            width=STYLE[kind]
            for a,b in zip(points[:-2],points[1:-1]):
                self.ax.plot((a[0],b[0]),(a[1],b[1]),color=STYLE["ink"],
                             lw=width,ls=ls,zorder=1)
            self.ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle="-|>",
                mutation_scale=8.5,color=STYLE["ink"],lw=width,linestyle=ls,zorder=1))

    def labels(self, labels):
        for x,y,text,font,ha in labels:
            self.ax.text(x,y,text,ha=ha,va="center",fontsize=font,color=STYLE["ink"],zorder=4)

    def boundary(self, x,y,w,h,label,label_x,label_y):
        self.ax.add_patch(Rectangle((x,y),w,h,fill=False,edgecolor=STYLE["edge"],
                          lw=STYLE["boundary"],ls=(0,(4,3)),zorder=0))
        self.ax.text(label_x,label_y,label,fontsize=9.3,ha="right",va="center",
                     color=STYLE["ink"])

    def save(self, stem, png_dpi=220):
        self.fig.savefig(OUT/f"{stem}.pdf",facecolor="white")
        self.fig.savefig(OUT/f"{stem}.png",dpi=png_dpi,facecolor="white")


def vertical():
    # Designed for insertion at 5.7 inches wide in the thesis.
    d=Diagram((5.7,8.1),((-0.22,5.92),(-.10,8.18)))
    nodes=[
        (1.82,7.40,2.08,.52,"Historical input $X$\n$24\\times19$",10.2),
        (1.82,6.48,2.08,.59,"LSTM Encoder\n2 layers, $H=64$",10.2),
        (1.82,5.24,2.08,.65,"Bahdanau Attention\nquery $h_{s-1}^{(2)}$",10.1),
        (.22,3.98,1.35,.57,"Previous value\n$y_0=y_t$",9.6),
        (1.82,3.88,2.08,.76,"LSTM Decoder\n$[y_{s-1};a_s]\\in\\mathbb{R}^{65}$\n2 layers, $H=64$",9.0),
        (1.72,2.43,2.28,.85,"Readout MLP\n$[o_s;a_s;y_{s-1}]\\in\\mathbb{R}^{129}$\n$129\\to64\\to\\mathrm{ReLU}\\to1$",8.8),
        (1.82,1.52,2.08,.50,"Current prediction $\\hat y_s$\nscalar",9.8),
        (1.82,.31,2.08,.55,"Five-step forecast\n$[\\hat y_1,\\ldots,\\hat y_5]$",9.9),
    ]
    paths=[
        ([(2.86,7.40),(2.86,7.07)],"main"),
        ([(2.86,6.48),(2.86,5.89)],"main"),
        ([(1.82,6.77),(1.64,6.77),(1.64,4.40),(1.82,4.40)],"auxiliary"),
        ([(2.86,5.24),(2.86,4.64)],"main"),
        ([(1.57,4.26),(1.82,4.26)],"auxiliary"),
        ([(3.90,5.75),(4.81,5.75),(4.81,2.83),(4.00,2.83)],"auxiliary"),
        ([(.90,3.98),(.90,2.84),(1.72,2.84)],"auxiliary"),
        ([(2.86,3.88),(2.86,3.28)],"main"),
        ([(2.86,2.43),(2.86,2.02)],"main"),
        ([(2.86,1.52),(2.86,.86)],"main"),
        # Previous top-layer state is the next attention query.
        ([(3.90,4.48),(4.19,4.48),(4.19,5.59),(3.90,5.59)],"recurrent"),
        # Hidden and cell states are both carried between decoder steps.
        ([(3.90,4.02),(4.38,4.02),(4.38,3.71),(3.55,3.71),(3.55,3.88)],"recurrent"),
        # Prediction supplies the next scalar input in inference.
        ([(1.82,1.76),(.01,1.76),(.01,4.26),(.22,4.26)],"recurrent"),
    ]
    labels=[
        (3.17,6.25,"$E:24\\times64$",8.7,"left"),
        (1.47,6.31,"init. $(h_0,c_0)$",8.4,"right"),
        (3.12,4.91,"context $a_s\\in\\mathbb{R}^{64}$",8.3,"left"),
        (3.18,3.55,"dropout $p=0.2$",8.4,"left"),
        (4.00,3.35,"$(h_s,c_s)$ next",7.8,"left"),
        (.38,1.40,"$\\hat y_s$ to next step",8.1,"left"),
    ]
    d.boundary(-.10,1.31,5.77,4.78,"Autoregressive decoding (5 steps)",5.48,5.98)
    d.blocks(nodes); d.arrows(paths); d.labels(labels)
    return d


def horizontal():
    # A wide candidate with the same modules, notation, and dependencies.
    d=Diagram((11.3,4.5),((-.15,11.65),(-.10,4.58)))
    nodes=[
        (.16,2.03,1.36,.66,"Historical input $X$\n$24\\times19$",9.8),
        (1.80,2.03,1.45,.66,"LSTM Encoder\n2 layers, $H=64$",9.8),
        (3.56,2.03,1.55,.66,"Bahdanau\nAttention",9.8),
        (5.40,.47,1.45,.60,"Previous value\n$y_0=y_t$",9.3),
        (5.40,2.00,1.45,.72,"LSTM Decoder\n$[y_{s-1};a_s]:65$\n2 layers, $H=64$",8.9),
        (7.26,1.97,1.62,.78,"Readout MLP\n$[o_s;a_s;y_{s-1}]:129$\n$129\\to64\\to\\mathrm{ReLU}\\to1$",8.1),
        (9.20,2.03,1.12,.66,"Current $\\hat y_s$\nscalar",9.6),
        (10.58,2.03,.91,.66,"Five-step\nforecast",9.1),
    ]
    paths=[
        ([(1.52,2.36),(1.80,2.36)],"main"),
        ([(3.25,2.36),(3.56,2.36)],"main"),
        ([(5.11,2.36),(5.40,2.36)],"main"),
        ([(6.85,2.36),(7.26,2.36)],"main"),
        ([(8.88,2.36),(9.20,2.36)],"main"),
        ([(10.32,2.36),(10.58,2.36)],"main"),
        ([(2.52,2.69),(2.52,3.72),(6.12,3.72),(6.12,2.72)],"auxiliary"),
        ([(4.34,2.69),(4.34,3.26),(8.04,3.26),(8.04,2.75)],"auxiliary"),
        ([(6.12,1.07),(6.12,2.00)],"auxiliary"),
        ([(6.85,.80),(7.45,.80),(7.45,1.97)],"auxiliary"),
        ([(6.47,2.72),(6.47,3.04),(4.82,3.04),(4.82,2.69)],"recurrent"),
        ([(6.58,2.00),(6.58,1.75),(5.72,1.75),(5.72,2.00)],"recurrent"),
        ([(9.75,2.03),(9.75,.20),(6.12,.20),(6.12,.47)],"recurrent"),
    ]
    labels=[
        (3.39,2.92,"$E:24\\times64$",8.1,"center"),
        (4.24,3.91,"init. $(h_0,c_0)$",8.5,"center"),
        (5.98,3.44,"context $a_s:64$",8.4,"center"),
        (7.07,2.92,"dropout $p=.2$",8.2,"center"),
        (5.04,2.96,"next query",8.0,"center"),
        (6.95,1.60,"$(h_s,c_s)$ next",8.0,"center"),
        (8.15,.34,"$\\hat y_s$ to next step",8.0,"center"),
    ]
    d.boundary(3.39,.07,6.98,3.78,"Autoregressive decoding (5 steps)",10.20,3.74)
    d.blocks(nodes); d.arrows(paths); d.labels(labels)
    return d


if __name__ == "__main__":
    a=vertical(); a.save("architecture_vertical",220)
    a.fig.savefig(OUT/"model_architecture.pdf",facecolor="white")
    a.fig.savefig(OUT/"model_architecture.svg",facecolor="white")
    a.fig.savefig(OUT/"model_architecture.png",dpi=600,facecolor="white")
    plt.close(a.fig)
    b=horizontal(); b.save("architecture_horizontal",220)
    plt.close(b.fig)

