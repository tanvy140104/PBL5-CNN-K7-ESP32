"""Plot all metrics recorded by the current training pipeline."""
import argparse
import csv
import json
from pathlib import Path

from data import ROOT


def plot_history(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    with (folder / 'history.csv').open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout='constrained')
    specifications = [('Train loss', ['train_loss']), ('Validation mAP', ['val_map_50', 'val_map_50_95']),
                      ('Image presence accuracy (not box accuracy)', ['val_image_presence_accuracy']),
                      ('Validation macro precision', ['val_precision']), ('Validation macro recall', ['val_recall']),
                      ('Validation macro F1', ['val_f1'])]
    for axis, (title, keys) in zip(axes.flat, specifications):
        found = False
        for key in keys:
            values = [(int(row['epoch']), float(row[key])) for row in rows if row.get(key)]
            if values:
                found = True
                axis.plot([x for x, _ in values], [y for _, y in values], marker='o', markersize=3, label=key.removeprefix('val_'))
        axis.set(title=title, xlabel='Fine-tuning epoch')
        axis.grid(alpha=.2)
        if found:
            axis.legend(fontsize=8)
            if title != 'Train loss':
                axis.yaxis.set_major_formatter(PercentFormatter(1))
        else:
            axis.text(.5, .5, 'Not recorded in this run', ha='center', va='center', transform=axis.transAxes)
    fig.suptitle('CNN K7 + Faster R-CNN | training and validation', fontsize=14, fontweight='bold')
    target = folder / 'training_metrics.png'
    fig.savefig(target, dpi=160)
    plt.close(fig)
    print('Saved', target, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'outputs/homefire_k7_tuned')
    plot_history(parser.parse_args().run_dir)
