"""Reproduce the two campaign-vs-control comparisons in the Hillstrom experiment."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import NormalDist
from urllib.request import urlopen

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt


SOURCE_URL = ('https://github.com/maks-sh/scikit-uplift-data/releases/download/'
              'hillstrom-v1/hillstorm_no_indices.csv.gz')
SOURCE_SHA256 = '00a6a868e05a9ffe7382da51629f6d6dce88c5acfc945e79d314ebc78fd3a2c0'
CONTROL = 'No E-Mail'
VARIANTS = ('Mens E-Mail', 'Womens E-Mail')
LABELS = {'Mens E-Mail': 'Мужской ассортимент', 'Womens E-Mail': 'Женский ассортимент'}
SUCCESSES = ('visit', 'conversion')
NUMERIC_BASELINE = ('recency', 'history', 'mens', 'womens', 'newbie')
CATEGORICAL_BASELINE = ('zip_code', 'channel')
ALPHA = 0.05
BOOTSTRAP_DRAWS = 20_000
SEED = 42


def load_experiment(path: Path | None) -> dict:
    if path is None:
        with urlopen(SOURCE_URL, timeout=30) as response:
            data = gzip.decompress(response.read())
        if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
            raise ValueError('The downloaded Hillstrom file does not match the pinned release.')
    else:
        data = path.read_bytes()
        if data.startswith(b'\x1f\x8b'):
            data = gzip.decompress(data)

    reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig')), skipinitialspace=True)
    reader.fieldnames = [name.strip().lower() for name in reader.fieldnames or []]
    fields = (*SUCCESSES, 'spend', *NUMERIC_BASELINE, *CATEGORICAL_BASELINE)
    if not {'segment', *fields}.issubset(reader.fieldnames):
        raise ValueError('CSV does not have the expected Hillstrom columns.')

    groups = {name: {field: [] for field in fields} for name in (CONTROL, *VARIANTS)}
    for row in reader:
        try:
            group = groups[row['segment'].strip()]
            for field in fields:
                value = row[field].strip()
                group[field].append(value if field in CATEGORICAL_BASELINE else float(value))
        except (AttributeError, KeyError, ValueError) as error:
            raise ValueError(f'Invalid experiment value or group at line {reader.line_num}.') from error

    for name, group in groups.items():
        groups[name] = {field: np.asarray(values) for field, values in group.items()}
        if len(group['spend']) < 2 or any('' in group[field] for field in CATEGORICAL_BASELINE):
            raise ValueError(f'Missing baseline values or insufficient rows in {name}.')
        if not all(np.isfinite(groups[name][field]).all() for field in (*SUCCESSES, 'spend', *NUMERIC_BASELINE)):
            raise ValueError(f'Non-finite numeric values in {name}.')
        if not all(np.isin(groups[name][field], [0, 1]).all() for field in (*SUCCESSES, 'mens', 'womens', 'newbie')):
            raise ValueError(f'Expected binary indicators in {name}.')
        if (groups[name]['spend'] < 0).any():
            raise ValueError(f'Unexpected negative spending in {name}.')
    return groups


def group_metrics(group: dict) -> dict:
    return {
        'customers': len(group['conversion']),
        'buyers': int(group['conversion'].sum()),
        'visits': int(group['visit'].sum()),
        'purchase_rate': float(group['conversion'].mean()),
        'visit_rate': float(group['visit'].mean()),
        'revenue_per_customer_usd': float(group['spend'].mean()),
    }


def purchase_effect(variant: dict, control: dict) -> dict:
    p1, p0 = variant['purchase_rate'], control['purchase_rate']
    n1, n0 = variant['customers'], control['customers']
    difference = p1 - p0
    pooled = (variant['buyers'] + control['buyers']) / (n1 + n0)
    null_se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n0))
    p_value = math.erfc(abs(difference) / (null_se * math.sqrt(2))) if null_se else 1.0
    se = math.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    # One family contains two campaign-vs-control comparisons.
    z = NormalDist().inv_cdf(1 - ALPHA / (2 * len(VARIANTS)))
    return {
        'difference_pp': 100 * difference,
        'relative_lift': difference / p0 if p0 else None,
        'simultaneous_95_ci_pp': [100 * (difference - z * se), 100 * (difference + z * se)],
        'p_bonferroni': min(1.0, p_value * len(VARIANTS)),
    }


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # Resampling counts of each observed value is equivalent to resampling customers.
    unique, counts = np.unique(values, return_counts=True)
    draws = rng.multinomial(len(values), counts / len(values), size=BOOTSTRAP_DRAWS)
    return draws @ unique / len(values)


def baseline_balance(variant: dict, control: dict) -> dict:
    def standardized_difference(x, y):
        difference = x.mean() - y.mean()
        denominator = math.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
        return float(difference / denominator) if denominator else None

    scores = {field: standardized_difference(variant[field], control[field]) for field in NUMERIC_BASELINE}
    for field in CATEGORICAL_BASELINE:
        levels = np.union1d(variant[field], control[field])
        for level in levels:
            scores[f'{field}={level}'] = standardized_difference(variant[field] == level, control[field] == level)
    return scores


def analyze(groups: dict, data_source: str) -> dict:
    metrics = {name: group_metrics(group) for name, group in groups.items()}
    observed = [group['customers'] for group in metrics.values()]
    expected = sum(observed) / len(observed)
    chi_square = sum((count - expected) ** 2 / expected for count in observed)
    rng = np.random.default_rng(SEED)
    control_bootstrap = bootstrap_mean(groups[CONTROL]['spend'], rng)
    results = {}
    for name in VARIANTS:
        differences = bootstrap_mean(groups[name]['spend'], rng) - control_bootstrap
        results[name] = {
            'purchase': purchase_effect(metrics[name], metrics[CONTROL]),
            'spend': {
                'difference_usd': metrics[name]['revenue_per_customer_usd'] - metrics[CONTROL]['revenue_per_customer_usd'],
                'exploratory_95_ci_usd': np.percentile(differences, [2.5, 97.5]).tolist(),
            },
            'baseline_standardized_differences': baseline_balance(groups[name], groups[CONTROL]),
        }
    return {
        'data_source': data_source,
        'customers': sum(observed),
        'allocation_check': {'expected_per_group': expected, 'chi_square': chi_square, 'df': 2,
                             'p_value': math.exp(-chi_square / 2)},
        'bootstrap': {'draws': BOOTSTRAP_DRAWS, 'seed': SEED},
        'groups': metrics,
        'comparisons_vs_control': results,
    }


def plot_effects(result: dict, destination: Path) -> None:
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': '#172b39',
                         'axes.labelcolor': '#415566', 'xtick.color': '#415566', 'ytick.color': '#172b39'})
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 3.65), sharey=True, facecolor='#f6f8fa')
    panels = (
        ('purchase', 'difference_pp', 'simultaneous_95_ci_pp',
         'Конверсия в покупку', 'Изменение, п. п.'),
        ('spend', 'difference_usd', 'exploratory_95_ci_usd',
         'Выручка на клиента', 'Изменение, USD'),
    )
    positions = [1, 0]
    figure.subplots_adjust(left=0.235, right=0.965, top=0.69, bottom=0.26, wspace=0.32)
    figure.text(0.055, 0.90, 'Эффект рассылок относительно контроля', fontsize=18, weight='bold')
    figure.text(0.055, 0.81, f"Hillstrom · {result['customers']:,} клиентов · 14 дней".replace(',', ' '),
                color='#415566', fontsize=10)
    figure.text(0.055, 0.065, '95%-е интервалы: конверсия с поправкой Бонферрони, выручка без поправки.',
                color='#415566', fontsize=9)
    for axis, (metric, point, interval, title, xlabel) in zip(axes, panels):
        axis.set_facecolor('#ffffff')
        axis.set_title(title, fontsize=11, loc='left', weight='bold', pad=9)
        axis.set_xlabel(xlabel, labelpad=5)
        axis.axvline(0, color='#677988', linestyle='--', linewidth=1)
        axis.grid(axis='x', color='#e5ebf0', linewidth=0.8)
        axis.set_axisbelow(True)
        axis.set_ylim(-0.5, 1.5)
        axis.tick_params(axis='y', length=0, pad=8)
        for spine in axis.spines.values():
            spine.set_color('#d6dfe7')
        for index, name in enumerate(VARIANTS):
            row = result['comparisons_vs_control'][name][metric]
            lo, hi = row[interval]
            axis.errorbar(row[point], positions[index], xerr=[[row[point] - lo], [hi - row[point]]],
                          color=['#006c62', '#355b9e'][index], marker='o', capsize=4,
                          markersize=6, linewidth=2)
        axis.margins(x=0.13)
    axes[0].set_yticks(positions, [LABELS[name] for name in VARIANTS])
    figure.savefig(destination, dpi=145)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='Use a local Hillstrom CSV or CSV.GZ.')
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    groups = load_experiment(args.data)
    result = analyze(groups, 'Hillstrom / MineThatData')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'results.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    plot_effects(result, args.output / 'email_campaign_effects.png')
    print(f"Analyzed {result['customers']:,} customers. Results saved to {args.output}.")


if __name__ == '__main__':
    main()
