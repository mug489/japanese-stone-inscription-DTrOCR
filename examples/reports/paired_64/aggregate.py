"""Total scores on the 64 photographs of stone inscriptions.

python aggregate.py /path/to/real_scores_per_photo.csv

The input is the private per-photo output (references and predictions).
Only totals are written: summary.csv and by_script.csv in the current directory.
"""
import sys
import pandas as pd

# Printed information boards are not stone inscriptions.
BOARDS = ['IMG_9730', 'IMG_9735', 'IMG_9768', 'PXL_20260705_072339797']
# These two show the same monuments as photographs labeled mixed.
MIXED = ['507C1C75', 'DD67BE82']
# IMG_9775 shows the same monument as IMG_9774 but had the text of another one.
SAME_MONUMENT = {'IMG_9775': 'IMG_9774'}
PHOTOS, CHARACTERS = 64, 5690


def edits(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = row
    return previous[-1]


def lcs(a, b):
    previous = [0] * (len(b) + 1)
    for x in a:
        row = [0]
        for j, y in enumerate(b):
            row.append(previous[j] + 1 if x == y else max(previous[j + 1], row[j]))
        previous = row
    return previous[-1]


def correct(d):
    d = d.loc[~d.key.isin(BOARDS)].copy()
    d.loc[d.key.str.startswith(tuple(MIXED)), 'script'] = '混在'
    for key, source in SAME_MONUMENT.items():
        truth, script = d.loc[d.key == source, ['truth', 'script']].iloc[0]
        for i in d.index[d.key == key]:
            pred = d.at[i, 'pred']
            d.loc[i, ['truth', 'script', 'n_truth', 'edit', 'lcs']] = [
                truth, script, len(truth), edits(pred, truth), lcs(pred, truth)]
    return d


def aggregate(x):
    n, m, k = x.n_truth.sum(), x.n_pred.sum(), x.lcs.sum()
    return [len(x), n, m, k, x.edit.sum(), k / n, k / max(m, 1), 2 * k / (n + m),
            (2 * x.lcs / (x.n_truth + x.n_pred)).astype(float).mean(), x.edit.sum() / n,
            (x.edit == 0).mean(), (x.lcs == 0).sum()]


def main(path, models=None):
    keys = ['model', 'variant', 'method', 'which']
    d = correct(pd.read_csv(path, keep_default_na=False))
    if models:
        d = d.loc[d.model.isin(models)]
    assert not d.duplicated(keys + ['key']).any() and d.key.nunique() == PHOTOS
    assert (d.truth.str.len() == d.n_truth).all() and (d.pred.str.len() == d.n_pred).all()
    assert d.groupby(keys).size().eq(PHOTOS).all() and d.groupby(keys).n_truth.sum().eq(CHARACTERS).all()
    d = d.replace({'variant': {'改良版': 'improved', '標準': 'standard'},
                   'method': {'1字ずつ': 'single', 'かたまり': 'chunk'},
                   'which': {'全部': 'all', '確信度高': 'high'},
                   'script': {'楷書': 'regular', '混在': 'mixed'}})
    metrics = ('photos reference predicted lcs edits recall precision micro_f1 '
               'macro_f1 cer exact_match zero_lcs').split()
    for name, columns in (('summary', keys), ('by_script', keys + ['script'])):
        rows = [[*k, *aggregate(x)] for k, x in d.groupby(columns)]
        pd.DataFrame(rows, columns=columns + metrics).to_csv(name + '.csv', index=False, float_format='%.9f')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
