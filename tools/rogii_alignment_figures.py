"""Regenerate the schematic plots and selector map for the ROGII alignment post.

Run from anywhere with Python, Matplotlib and NumPy. Coordinates and curves
are illustrative except for the selector's settings and three notebook wells.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import ConnectionPatch
import numpy as np

OUT = Path(__file__).resolve().parents[1] / 'assets/img/posts/2026-06-04-rogii-target-free-tvt-alignment'
ink, teal, rust, blue, plum = '#182f49', '#00736f', '#b14c24', '#435eaa', '#76508a'
pale, sand = '#e6f1f0', '#f8ece2'
plt.rcParams.update({'font.size': 13, 'text.color': ink, 'axes.labelcolor': ink,
                     'axes.edgecolor': ink, 'axes.titlecolor': ink, 'axes.titlepad': 12,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'axes.titlesize': 15,
                     'xtick.color': ink, 'ytick.color': ink, 'legend.frameon': False,
                     'lines.linewidth': 2.1})


def plot(title, h=5, **kw):
    fig = plt.figure(figsize=(11.4, h), layout='constrained')
    fig.set_constrained_layout_pads(w_pad=.24, h_pad=.22)
    fig.suptitle(title, size=19, weight='bold')
    return fig, fig.subplots(**kw)


def stamp(fig, i):
    fig.savefig(OUT / f'fig-{i:02d}.png', dpi=165)
    plt.close(fig)


def label(ax, x, y, s, c=ink, **kw):
    ax.text(x, y, s, color=c, ha='center', va='center', **kw)


def axes(ax, x, y, title=''):
    ax.set(xlabel=x, ylabel=y, xticks=[], yticks=[], title=title)


x = np.linspace(0, 1, 501)
cut = 160
t = x[cut]
# A synthetic GR log sampled along a non-monotone alignment path.
z = np.linspace(0, 1, 901)
gr = 0.45 + 0.14*np.sin(28*z) + .1*np.cos(52*z) + .2*np.sin(78*z) + .04*np.sin(406*z)
track = .18 + .63*x + .09*np.sin(12*x) + .028*np.sin(26*x)
log = np.interp(track, z, gr)
well = -.48 + .045*np.sin(6*x)
surface = well + .32*track


def interval(ax):
    ax.axvspan(0, t, color=pale, zorder=-1)
    ax.axvspan(t, 1, color=sand, zorder=-1)
    ax.axvline(t, lw=1.2, color=ink, ls='--')
    ax.set_xlim(0, 1)


def horizontal(ax):
    axes(ax, 'MD →', 'GR', 'Horizontal well')
    interval(ax)
    ax.plot(x[:cut+1], log[:cut+1], color=teal)
    ax.plot(x[cut:], log[cut:], color=rust)
    ax.set_ylim(-.1, 1.28)
    label(ax, .16, 1.12, 'Prefix GR', teal)
    label(ax, .66, 1.12, 'Tail GR (observed)', rust)


def reference(ax):
    axes(ax, 'GR →', 'TVT ↓', 'Typewell')
    ax.plot(gr, z, color=teal, lw=1.6)
    ax.set_ylim(1, 0)


def paths(ax, legend=False):
    axes(ax, 'MD →', '', 'Beam alignment')
    interval(ax)
    ax.plot(x[:cut+1], track[:cut+1], color=ink)
    for i,(color,name) in enumerate(zip([blue, rust, plum, teal],['Conservative','Loose','Smoothed','Very loose'])):
        drift = .11*np.sin((i+1)*x*3) * (x-t) * (i+1)/3
        ax.plot(x[cut:], (track+drift)[cut:], color=color, label=name, lw=1.8)
    if legend:
        ax.legend(loc='lower left', ncol=2, fontsize=11)
    ax.set_ylim(1, 0)


def geometry(ax):
    axes(ax, 'Horizontal distance →', 'Elevation Z ↑', 'Formation geometry')
    ax.fill_between(x, surface, -.66, color=pale)
    ax.plot(x, surface, color=teal)
    ax.plot(x, well, color=rust)
    ax.set(xlim=(0, 1), ylim=(-.66, -.07))
    label(ax, .67, -.16, 'Formation surface S(X, Y)', teal)
    label(ax, .29, -.555, 'Well path', rust)


def make_overview():
    fig, grid = plot('Estimating the missing TVT along a well', 7, nrows=2, ncols=2, width_ratios=[1,2])
    reference(grid[0,0])
    horizontal(grid[0,1])
    reference(grid[1,0])
    paths(grid[1,1])
    grid[1,1].set_ylabel('TVT ↓')
    label(grid[1,1], .19, .8, 'Known TVT', teal)
    label(grid[1,1], .69, .17, 'Candidate paths', rust)
    stamp(fig, 2)
    fig, grid = plot('Two sources of evidence for a TVT estimate', 5.2, ncols=2)
    geometry(grid[0])
    horizontal(grid[1])
    stamp(fig, 3)


def contacts():
    fig, grid = plot('Two information sets for estimating the tail', 5, ncols=2)
    for ax, title, lines, fill in zip(grid, ['Target-free alignment', 'Same-well overlap only'],
        [['Typewell and observed GR', 'Prefix calibration', 'Particle filter and beam search', 'Estimated tail TVT'],
         ['Registered contact in a training well', 'Same well in the test set', r'Elevation difference  $Z_{\rm contact}-Z$',
          r'$TVT_{\rm est}=TVT_{\rm contact}+(Z_{\rm contact}-Z)+b_w$']], [pale, sand]):
        ax.axis('off')
        ax.set_title(title)
        for i, line in enumerate(lines):
            label(ax,.5,.88-i*.25,line,bbox=dict(boxstyle='round,pad=.51',fc=fill,ec='none'))
            if i<3:
                ax.annotate('', (.5,.713-i*.25), (.5,.798-i*.25),arrowprops=dict(arrowstyle='->',color=ink))
    stamp(fig, 7)
    fig, grid = plot('Contact transfer requires the same well', 5.4, ncols=2)
    for i,ax in enumerate(grid):
        axes(ax,'MD →','Elevation Z ↑',['Training well','Test well'][i])
        if i:
            interval(ax)
        ax.plot(x, well, color=ink)
        ax.plot(x, surface, color=teal)
        ax.set(xlim=(0,1),ylim=(-.68,-.06))
        label(ax,.53,-.135,'Contact surface',teal)
        for n in range(20,500,40):
            ax.plot(x[n], well[n], marker='o',ms=7,mfc='white' if i and n>cut else teal,
                    mec=rust if i and n>cut else teal, mew=1.7)
        if i:
            label(ax,.16,-.61,'Known prefix',fontsize=11)
            label(ax,.66,-.61,'Hidden TVT (evaluation tail)',fontsize=11)
        else:
            label(ax,.5,-.61,'Known TVT (training)',fontsize=12)
        if i:
            ax.annotate(r'$T_L$', (t,well[cut]), xytext=(t-.08,-.28),
                        arrowprops=dict(arrowstyle='->',color=ink))
    stamp(fig, 8)


def residuals():
    fig, ax = plot('Residual TVT relative to the last known value',4.6)
    axes(ax, 'Measured depth (MD) →','TVT ↓')
    v = .18*np.sin(12*x)+.115*np.sin(19*x)
    ax.plot(x,v,color=rust)
    ax.axhline(0,ls='--',color=teal)
    ax.scatter(0,0,s=80,color=teal,zorder=5)
    label(ax,.04,-.065,r'$T_L$',teal,fontsize=17)
    for n in [52,190,315,462]:
        ax.annotate('',(x[n],v[n]),(x[n],0), arrowprops=dict(arrowstyle='<->',color=ink))
    ax.set_ylim(.34,-.36)
    label(ax,.62,-.29,r'$\Delta TVT = TVT - T_L$',fontsize=17)
    stamp(fig,9)
    fig, ax = plot('From formation elevation to TVT',5.1)
    geometry(ax)
    ax.set_title('')
    for n in [60,160,240]:
        ax.vlines(x[n],-.65,-.11,colors=ink,linestyles=':',linewidths=1)
        ax.scatter(x[n],surface[n],color=ink,s=38)
    label(ax,.28,-.615,'Neighboring wells')
    n=385
    ax.annotate('',(x[n],surface[n]),(x[n],well[n]),arrowprops=dict(arrowstyle='<->',color=ink,lw=2))
    label(ax,.77,-.406,r'$S-Z=TVT-b_w$',bbox=dict(fc='white',ec='none',pad=3))
    stamp(fig,18)


def alignments():
    fig, (left,right) = plot('Matching gamma-ray patterns across two depth scales',5.25,ncols=2,width_ratios=[1,2.3])
    reference(left)
    horizontal(right)
    for n in [64,241,430]:
        p,zv=log[n],track[n]
        fig.add_artist(ConnectionPatch((p,zv),(x[n],p),'data','data',axesA=left,axesB=right,
                                       arrowstyle='->',linestyle=':',linewidth=1.6,color=ink,alpha=.65))
        left.scatter(p,zv,s=55,color=ink)
        right.scatter(x[n],p,s=55,color=ink)
    stamp(fig,13)
    for i,title in [(15,'From observed logs to candidate alignments'),(32,'Four beam paths for the same gamma-ray log')]:
        fig = plt.figure(figsize=(11.4,6.35), layout='constrained')
        fig.set_constrained_layout_pads(w_pad=.2,h_pad=.15)
        fig.suptitle(title,fontsize=19,weight='bold')
        gs=fig.add_gridspec(2,2,width_ratios=[1,2.7],height_ratios=[1,1.75])
        ref=fig.add_subplot(gs[1,0])
        reference(ref)
        horiz=fig.add_subplot(gs[0,1])
        horizontal(horiz)
        alignment=fig.add_subplot(gs[1,1],sharey=ref)
        paths(alignment,True)
        if i==15:
            label(alignment,.67,.14,'Compare path agreement')
        stamp(fig,i)


def selector():
    fig,ax=plot('Particle-filter selector by tail length and elevation span',6.55)
    xedges=[3000,4840,6680]
    zedges=[80,136.73000000000016,185.5133333333342,240]
    variants=[(5,0,.2),(3,0,.15),(12,.2,.15),(5,0,.15),(5,.05,.05),(12,.2,.05)]
    for i,(scale,beam,hold) in enumerate(variants):
        col,row=i%2,i//2
        lo,hi=zedges[row:row+2]
        ax.fill_between(xedges[col:col+2],lo,hi,color=[pale,sand][(col+row)%2])
        mid=xedges[col]+920
        label(ax,mid,hi-9 if i!=3 else hi-26,f'Region {i}   ·   PF scale {scale}',weight='bold')
        label(ax,mid,hi-19 if i!=3 else hi-37,f'Beam {beam:.0%}    Hold {hold:.0%}')
    for count,span,name,region in [(3836,100.02,'000d7d20',0),(6014,176.49,'00bbac68',3),(4301,144.81,'00e12e8b',2)]:
        assert region == int(count>4840)+2*np.searchsorted(zedges[1:3],span,side='right')
        ax.scatter(count,span,color=teal,s=62)
        ax.annotate(name,(count,span),xytext=(count-550,zedges[region//2]+9 if region!=3 else span),fontsize=11,
                    color=teal,arrowprops=dict(arrowstyle='-',color=teal))
    for span in zedges[1:-1]:
        ax.axhline(span,ls='--',lw=1,color=ink)
    ax.axvline(4840,ls='--',lw=1,color=ink)
    ax.set(xlim=(3000,6680),ylim=(80,240),xlabel='Evaluation rows  (n_eval)',ylabel='Z span on the evaluation tail')
    ax.set_yticks(zedges,labels=['80','136.73','185.51','240'])
    ax.set_xticks([3000,4000,4840,6000,6680])
    stamp(fig,29)


if __name__ == '__main__':
    make_overview()
    contacts()
    residuals()
    alignments()
    selector()


def geosteering_note():
    folder = Path(__file__).resolve().parents[1] / 'assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering'
    def save_note(fig, name):
        fig.savefig(folder / name, dpi=180)
        plt.close(fig)

    fig, grid = plot('Predicting TVT along the evaluation tail', 6.2, nrows=2, ncols=2)
    ax = grid[0,0]
    horizontal(ax)
    grid[0,0].set_title('Observed gamma ray')
    ax = grid[0,1]
    axes(ax, 'MD →', 'TVT ↓', 'Independent row predictions')
    interval(ax)
    ax.set_ylim(1,0)
    ax.plot(x[:cut+1],track[:cut+1],color=teal)
    ax.scatter(x[cut::8],track[cut::8]+.16*np.sin(170*x[cut::8]),color=rust,s=23)
    ax = grid[1,0]
    geometry(ax)
    ax = grid[1,1]
    axes(ax, 'Measured depth (MD) →','Elevation Z ↑','Path aligned to the formation')
    interval(ax)
    ax.plot(x,surface,color=teal)
    ax.plot(x,well,color=ink)
    ax.set_ylim(-.6,-.09)
    label(ax,.35,-.18,'Formation',teal)
    label(ax,.29,-.515,'Well')
    for i in (230,310,390,470):
        ax.annotate('',(x[i],well[i]),(x[i],surface[i]),arrowprops=dict(arrowstyle='->',color=rust))
    label(ax,.67,-.572,'TVT increases downward',rust,fontsize=11)
    save_note(fig,'fig-01-tabular-vs-geosteering.png')

    fig = plt.figure(figsize=(11.4,5.4), layout='constrained')
    fig.set_constrained_layout_pads(w_pad=.22,h_pad=.2)
    fig.suptitle('Sources of error in a predicted TVT path',size=19,weight='bold')
    gs=fig.add_gridspec(2,3,height_ratios=[1,3.2])
    ax=fig.add_subplot(gs[0,:])
    ax.set_ylim(0,1)
    ax.axis('off')
    ax.axvspan(0,t,ymin=.2,ymax=.85,color=pale)
    ax.axvspan(t,1,ymin=.2,ymax=.85,color=sand)
    label(ax,.16,.52,'Observed prefix',teal,weight='bold')
    label(ax,.66,.52,'Hidden TVT tail = prediction interval',rust,weight='bold')
    label(ax,t,.52,r'$T_L$',ink,fontsize=15,bbox=dict(boxstyle='circle',fc='white',ec=ink))
    series=[(.3+.22*x, .46+.22*x),(.25+.12*np.sin(7*x),.66+.12*np.sin(7*x)),(.3+.36*x,.3+.15*np.sin(6*x))]
    for i, (title,(actual,pred)) in enumerate(zip(['Within-mode offset','Wrong bundle','Slope or curvature'],series)):
        ax=fig.add_subplot(gs[1,i])
        axes(ax,'Tail MD →','TVT ↓' if not i else '',title)
        ax.plot(x,actual,color=teal,label='True TVT')
        ax.plot(x,pred,color=rust,ls='--',label='Prediction')
        ax.set_ylim(1,0)
        ax.legend(loc='lower center',ncols=2,fontsize=10,handlelength=1.3)
    save_note(fig,'fig-06-error-anatomy.png')

    # Pooled RMSE over 3,783,989 rows in the 773-well notebook output.
    labels=['datum_only','oracle_constant','oracle_slope_through_datum',
            'oracle_quadratic_through_datum','smooth_shape_oracle','prefix_slope']
    values=[15.901786,9.035410,8.500828,6.071741,3.045758,76.387757]
    colors=['#5B7CFA','#8A8F98','#B07AA1','#59A14F','#0B9A74','#E8743B']
    fig,ax=plt.subplots(figsize=(12,6.3),layout='constrained')
    ax.bar(labels,values,color=colors)
    for i,y in enumerate(values):
        ax.text(i,y+.5,f'{y:.2f}',ha='center',va='bottom',fontsize=11)
    ax.set_ylabel('Pooled RMSE (ft, lower is better)')
    ax.set_title('Oracle ladder from the carry-last baseline')
    ax.set_xlabel('Shape assumption')
    ax.grid(axis='y',alpha=.25)
    plt.xticks(rotation=22,ha='right',fontsize=11)
    save_note(fig,'fig-07-shape-slope-decomposition.png')


if __name__ == '__main__':
    geosteering_note()
