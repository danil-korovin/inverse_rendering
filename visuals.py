import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from data import NOISE, OCC, PAIR_OCC
from experiment import interval, table

METHOD_LABELS=('CNN','HIR isotropic')
COLORS=("#ff5500","#0088ff")
LABELS={'gray':'Синтетические фигуры','digits':'Рукописные цифры','pairs':'Две наложенные фигуры'}



def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def save(fig,path):
    fig.tight_layout()
    fig.savefig(path,dpi=160,bbox_inches='tight')
    plt.close(fig)


def add_bar(ax, values, names=METHOD_LABELS, digits=3, colors=COLORS):
    bars=ax.bar(names,values,color=colors)
    ax.bar_label(bars,fmt=f'%.{digits}f',padding=2,fontsize=9)
    ax.set_ylim(0,max(values)*1.2+1e-8)
    ax.grid(axis='y',alpha=0.15)


def training(path):
    rows = read(path/'training.csv')
    info = json.loads((path/'run.json').read_text())
    fig,axes = plt.subplots(2,2,figsize=(10,6))
    for j,key in enumerate(('train_loss','val_loss','train_iou','val_iou')):
        ax = axes.flat[j]
        for m, recipe in enumerate(('weighted','equal')):
            group=[r for r in rows if r['recipe'] == recipe]
            ax.plot([int(r['epoch']) for r in group],[float(r[key]) for r in group],
                    ('-','--')[m], color=COLORS[m], label=('Заданные веса','Равные веса')[m])
        ax.axvline(info['selected_epoch'],color="#000000",linestyle=':',linewidth=1,
                   label='Выбранная эпоха' if j==3 else None)
        if j==3:
            chosen=next(r for r in rows if r['recipe']==info['recipe'] and int(r['epoch']) == info['selected_epoch'])
            ax.scatter([info['selected_epoch']],[float(chosen[key])],
                       color=COLORS[('weighted','equal').index(info['recipe'])],
                       edgecolor='white', linewidth=0.75, zorder=4)
            ax.legend(loc='lower right',fontsize=8)
        ax.set(xlabel='Эпоха', ylabel = ('Потери' if j<2 else 'IoU'),
               title=('Обучение' if j % 2 == 0 else 'Валидация'))
        ax.grid(alpha=0.2)
    axes[0,0].legend(fontsize=8)
    save(fig,path/'training.png')


def metric_bars(path, values):
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.6))
    titles = (
        "IoU полного силуэта",
        "IoU скрытой части",
        "Ошибка сдвига, пикс.",
        "Ошибка угла, °",
    )
    for f, (ax, title) in enumerate(zip(axes.flat, titles)):
        subset = values[:, :, 0, f] if f == 1 else values[..., f]
        scores = [np.nanmean(subset[:, method]) for method in range(2)]
        digits = 2 if f in (2, 3) else 3
        add_bar(ax, scores, digits=digits)
        ax.set_title(title, fontsize=10)
    save(fig, path / "metrics.png")


def factor_graphs(path, data, levels):
    values = data["values"]
    grid = values.reshape(-1, 5, 5, 2, values.shape[2], 6)
    iou = grid[..., 0].mean(-1)
    gain = iou[..., 1] - iou[..., 0]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for j, (x, axis, title) in enumerate(
        ((levels, 2, "Перекрытие"), (NOISE, 1, "Шум"))
    ):
        mean = iou.mean((0, axis))
        change = gain.mean(axis)
        lo, hi = interval(change)
        for k, method in enumerate(METHOD_LABELS):
            axes[0, j].plot(
                x, mean[:, k], ("-o", "--s")[k],
                color=COLORS[k], label=method,
            )

        axes[0, j].legend(fontsize=8)
        axes[0, j].set(xticks=x, ylabel="Средний IoU")
        axes[1, j].plot(x, 100 * change.mean(0), "-o", color=COLORS[1])
        axes[1, j].axhline(0, color="0.45", linestyle=":")
        axes[1, j].set(xticks=x, xlabel=title, ylabel="ΔIoU, п. п.")
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    save(fig, path / "curves.png")
    return grid


def example_panels(path, data):
    values = data["values"]
    ids = data["ids"]
    pictures = data["pictures"]
    iou_change = (values[:, 1, :, 0] - values[:, 0, :, 0]).mean(axis=1)
    two_figures = values.shape[2] == 2
    indices = [int(iou_change.argmax()), int(iou_change.argmin())] # Лучшие и худшие результаты
    indices.extend(index for index in (2, 12, 22) if index < len(iou_change))
    indices = list(dict.fromkeys(indices))
    remaining = np.setdiff1d(np.arange(len(iou_change)), indices) # 10 примеров без повторов
    extra_count = min(10 - len(indices), len(remaining))
    extra_positions = np.linspace(0, len(remaining) - 1, num=extra_count, dtype=int)
    indices.extend(remaining[extra_positions].tolist())
    fig, axes = plt.subplots(
        nrows=len(indices),
        ncols=5,
        figsize=(10, 1.6 * len(indices)),
        squeeze=False,
    )
    titles = ("Кадр", "Шаблон", "Эталонный кадр", "CNN", "HIR isotropic")
    if two_figures:
        titles = (
            "Кадр",
            "Два шаблона",
            "Два эталонных слоя",
            "Два слоя CNN",
            "Два слоя HIR isotropic",
        )
    for row_index, example_index in enumerate(indices):
        overlap, noise = ids[example_index, 1:3]
        images = pictures[example_index] / 255.0
        if two_figures:
            panels = [images[0]]
            for layer in (1, 3, 5, 7):
                panels.append(
                    np.concatenate((images[layer], images[layer + 1]), axis=1)
                )
        else:
            panels = list(images)
        for column, (ax, panel) in enumerate(zip(axes[row_index], panels)):
            ax.imshow(panel, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            if row_index == 0:
                ax.set_title(titles[column], fontsize=8.5)
            if column == 0:
                ax.set_ylabel(
                    f"{overlap:.0%} / {noise:.3f}",
                    rotation=0,
                    ha="right",
                    va="center",
                    fontsize=8,
                )
            if column >= 3:
                method_index = column - 3
                iou = values[example_index, method_index, :, 0]
                iou_label = " / ".join(f"{score:.2f}" for score in iou)
                ax.set_xlabel(f"IoU {iou_label}", fontsize=8)
    save(fig, path / "examples.png")


def pair_graphs(path,data,grid,levels):
    fig,axes=plt.subplots(1,2,figsize=(9.4,3.75))
    hidden=grid[:,:,:,:,0,1]
    for m,method in enumerate(METHOD_LABELS):
        for j,(x,r) in enumerate(((levels,2),(NOISE,1))):
            axes[j].plot(x,np.nanmean(hidden[:,:,:,m],(0,r)),('-o','--s')[m],
                         color=COLORS[m],label=method)
    for j,ax in enumerate(axes):
        ax.set(xticks=(levels if j==0 else NOISE),xlabel=('Перекрытие' if j==0 else 'Шум σ'),
               ylabel='Hidden IoU задней фигуры')
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    save(fig,path/'hidden.png')


def render_results(path,name):
    levels=PAIR_OCC if name=='pairs' else OCC
    training(path)
    with np.load(path/'figures_data.npz') as data:
        cache = {k:data[k] for k in data.files}
    metric_bars(path, cache['values'])
    grid = factor_graphs(path, cache, levels)
    example_panels(path, cache)
    if name=='pairs':
        pair_graphs(path, cache, grid, levels)

