"""Export a reproducible comparison figure using measured test metrics only."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent


def main():
    load = lambda p: json.loads(p.read_text(encoding='utf-8-sig'))
    measurements = [('Baseline', load(ROOT/'outputs/homefire_k7/test_metrics_full.json')),
                    ('V2', load(ROOT/'outputs/homefire_k7_tuned_v2/test_metrics_full.json'))]
    registry = ROOT/'reports/BEST_MODEL.json'
    if registry.exists():
        best = load(registry)
        if not best.get('test_pending', True) and best['run_id'] != 'HF-003':
            measurements.append((best['run_id'], best['test']))
    keys = [('mAP50','map_50'),('mAP50-95','map_50_95'),('Image accuracy','image_presence_accuracy'),
            ('Macro precision','macro_precision'),('Macro recall','macro_recall'),('Macro F1','macro_f1')]
    fig, ax = plt.subplots(figsize=(12,5.5), layout='constrained')
    x = np.arange(len(keys)); width = .7 / len(measurements)
    colors = ['#8b99a6','#247c9f','#d07728']
    for index, (name, metric) in enumerate(measurements):
        point = metric.get('operating_point', {})
        values = [100*(metric.get(key) if metric.get(key) is not None else point[key]) for _,key in keys]
        bars = ax.bar(x + (index-(len(measurements)-1)/2)*width, values, width, label=name, color=colors[index])
        ax.bar_label(bars, fmt='%.1f', fontsize=8, padding=3)
    ax.set(xticks=x,xticklabels=[name for name,_ in keys],ylim=(0,100),ylabel='Percent',
           title='HomeFire | same 1,300 test images | CNN K7 + Faster R-CNN')
    ax.legend();ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    fig.supxlabel('P/R/F1: confidence 0.5, IoU 0.5. Image accuracy ignores box localization.',fontsize=10)
    output=ROOT/'reports/figures';output.mkdir(parents=True,exist_ok=True)
    fig.savefig(output/'test_metric_progression.png',dpi=180)
    print(output/'test_metric_progression.png')


if __name__=='__main__':main()
