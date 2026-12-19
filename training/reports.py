"""CSV/JSON reports and plots; architecture selection uses validation only."""
import csv
import statistics as stats
from pathlib import Path



METRICS = ('MRR', 'Hits@1', 'Hits@3', 'Hits@10', 'Optimistic_MRR',
           'Tie_query_fraction', 'Mean_tied_candidates', 'Max_tied_candidates')


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export_run(directory, result):
    directory = Path(directory)
    rows = []
    for entry in result['history']:
        row = {k: v for k, v in entry.items() if k != 'validation'}
        row.update({'val_' + k: v for k, v in entry.get('validation', {}).items()})
        rows.append(row)
    write_csv(directory / 'history.csv', rows)
    write_csv(directory / 'metrics.csv', [{'split': split, **result[split]} for split in ('validation', 'test') if result.get(split) is not None])




def mean_sd(values):
    return {'mean': stats.mean(values), 'std': stats.stdev(values) if len(values) > 1 else None}
