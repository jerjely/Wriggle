"""Group comparison statistics for the Compare tab.

compare(data, names, mode) picks the test, runs it and the post-hoc comparisons.

Automatic choice (mode='auto'):
  * every group looks normal (Shapiro-Wilk p > alpha) -> parametric
      2 groups : Welch's t-test (does not assume equal variances)
      3+ groups: equal variances (Brown-Forsythe / Levene on medians, p > alpha)
                   -> one-way ANOVA, then Tukey's HSD
                 unequal variances
                   -> Welch's ANOVA, then Games-Howell
  * otherwise -> non-parametric
      2 groups : Mann-Whitney U
      3+ groups: Kruskal-Wallis, then Dunn's test with Holm correction
mode='parametric' / 'nonparametric' forces the family; the variance rule still
picks between the two parametric versions.
"""
from itertools import combinations

import numpy as np

ALPHA = 0.05
MIN_N = 3


def _summary(v):
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return dict(n=len(v), mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                median=float(med), q1=float(q1), q3=float(q3))


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    out = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        out[i] = run
    return out


def welch_anova(data):
    from scipy import stats
    k = len(data)
    n = np.array([len(d) for d in data], float)
    m = np.array([np.mean(d) for d in data])
    var = np.array([np.var(d, ddof=1) for d in data])
    w = n / var
    W = w.sum()
    mw = (w * m).sum() / W
    a = (w * (m - mw) ** 2).sum() / (k - 1)
    tmp = ((1 - w / W) ** 2 / (n - 1)).sum()
    b = 1 + 2 * (k - 2) / (k ** 2 - 1) * tmp
    F = a / b
    df1, df2 = k - 1, (k ** 2 - 1) / (3 * tmp)
    return F, df1, df2, float(stats.f.sf(F, df1, df2))


def games_howell(data):
    from scipy import stats
    k = len(data)
    out = {}
    for i, j in combinations(range(k), 2):
        a, b = data[i], data[j]
        va, vb = np.var(a, ddof=1) / len(a), np.var(b, ddof=1) / len(b)
        se = np.sqrt(va + vb)
        t = abs(np.mean(a) - np.mean(b)) / se
        df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
        out[i, j] = float(stats.studentized_range.sf(t * np.sqrt(2), k, df))
    return out


def dunn(data):
    """Dunn's test (with the tie correction), raw two-sided p values."""
    from scipy import stats
    allv = np.concatenate(data)
    N = len(allv)
    ranks = stats.rankdata(allv)
    _, counts = np.unique(allv, return_counts=True)
    ties = ((counts ** 3 - counts).sum()) / (12.0 * (N - 1))
    idx = np.cumsum([0] + [len(d) for d in data])
    mr = [ranks[idx[g]:idx[g + 1]].mean() for g in range(len(data))]
    out = {}
    for i, j in combinations(range(len(data)), 2):
        se = np.sqrt((N * (N + 1) / 12.0 - ties) * (1.0 / len(data[i]) + 1.0 / len(data[j])))
        z = (mr[i] - mr[j]) / se if se > 0 else 0.0
        out[i, j] = float(2 * stats.norm.sf(abs(z)))
    return out


def stars(p):
    if p is None or not np.isfinite(p):
        return ''
    return '****' if p < 1e-4 else '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < 0.05 else 'ns'


def compare(data, names, mode='auto', alpha=ALPHA):
    """data: list of 1-D arrays (finite values), names: group names.
    Returns a dict; 'error' is set when no test can be run."""
    from scipy import stats
    data = [np.asarray(d, float) for d in data]
    res = dict(names=list(names), groups=[_summary(d) if len(d) else None for d in data],
               normal=[None] * len(data), family=None, reason='', omnibus=None, pairs=[], error=None)
    if len(data) < 2:
        res['error'] = 'Add a second group to compare.'
        return res
    if any(len(d) < MIN_N for d in data):
        res['error'] = f'A test needs at least {MIN_N} recordings in every group.'
        return res
    k = len(data)
    flat = [float(np.std(d)) == 0.0 for d in data]
    for g, d in enumerate(data):
        if not flat[g]:
            res['normal'][g] = float(stats.shapiro(d).pvalue)
    looks_normal = not any(flat) and all(p > alpha for p in res['normal'])
    if mode == 'parametric':
        family = 'parametric'
        res['reason'] = 'parametric (chosen by you)'
    elif mode == 'nonparametric':
        family = 'nonparametric'
        res['reason'] = 'non-parametric (chosen by you)'
    else:
        family = 'parametric' if looks_normal else 'nonparametric'
        if looks_normal:
            res['reason'] = 'parametric: every group looks normal (Shapiro–Wilk p > 0.05)'
        elif any(flat):
            res['reason'] = 'non-parametric: a group has identical values'
        else:
            bad = [names[g] for g, p in enumerate(res['normal']) if p is not None and p <= alpha]
            res['reason'] = 'non-parametric: not normal in ' + ', '.join(bad) + ' (Shapiro–Wilk p ≤ 0.05)'
    if family == 'parametric' and any(flat):
        family = 'nonparametric'
        res['reason'] = 'non-parametric: a group has identical values, so parametric tests cannot be run'
    res['family'] = family
    pairs = list(combinations(range(k), 2))
    if np.ptp(np.concatenate(data)) == 0:
        res['omnibus'] = dict(test='Kruskal–Wallis test' if k > 2 else 'Mann–Whitney U test', stat='', p=1.0)
        res['posthoc'] = "Dunn's test, Holm-corrected" if k > 2 else None
        res['pairs'] = [(i, j, 1.0) for i, j in pairs] if k > 2 else []
        res['reason'] = 'every recording has the same value'
        return res
    if family == 'parametric':
        if k == 2:
            r = stats.ttest_ind(data[0], data[1], equal_var=False)
            res['omnibus'] = dict(test="Welch's t-test", stat=f't = {r.statistic:.3g}', p=float(r.pvalue))
        else:
            lev = float(stats.levene(*data, center='median').pvalue)
            res['levene'] = lev
            if lev > alpha:
                r = stats.f_oneway(*data)
                n = sum(len(d) for d in data)
                res['omnibus'] = dict(test='One-way ANOVA', stat=f'F({k - 1}, {n - k}) = {r.statistic:.3g}', p=float(r.pvalue))
                tk = stats.tukey_hsd(*data).pvalue
                res['posthoc'] = "Tukey's HSD"
                res['pairs'] = [(i, j, float(tk[i, j])) for i, j in pairs]
                res['reason'] += '; equal variances (Brown–Forsythe p > 0.05)'
            else:
                F, d1, d2, p = welch_anova(data)
                res['omnibus'] = dict(test="Welch's ANOVA", stat=f'F({d1}, {d2:.1f}) = {F:.3g}', p=p)
                gh = games_howell(data)
                res['posthoc'] = 'Games–Howell'
                res['pairs'] = [(i, j, gh[i, j]) for i, j in pairs]
                res['reason'] += '; unequal variances (Brown–Forsythe p ≤ 0.05)'
    else:
        try:
            if k == 2:
                r = stats.mannwhitneyu(data[0], data[1], alternative='two-sided')
                res['omnibus'] = dict(test='Mann–Whitney U test', stat=f'U = {r.statistic:.3g}', p=float(r.pvalue))
            else:
                r = stats.kruskal(*data)
                res['omnibus'] = dict(test='Kruskal–Wallis test', stat=f'H({k - 1}) = {r.statistic:.3g}', p=float(r.pvalue))
                raw = dunn(data)
                adj = holm([raw[ij] for ij in pairs])
                res['posthoc'] = "Dunn's test, Holm-corrected"
                res['pairs'] = [(i, j, float(p)) for (i, j), p in zip(pairs, adj)]
        except ValueError:       # every value identical in all groups
            res['omnibus'] = dict(test='Kruskal–Wallis test' if k > 2 else 'Mann–Whitney U test', stat='', p=1.0)
            res['pairs'] = [(i, j, 1.0) for i, j in pairs] if k > 2 else []
            res['posthoc'] = "Dunn's test, Holm-corrected" if k > 2 else None
    return res


def html(res, fmt=lambda v: f'{v:.3g}'):
    """Short HTML text for the Compare tab."""
    if res['error']:
        return res['error']
    o = res['omnibus']
    lines = [f"<i>Test: {res['reason']}</i>",
             f"<b>{o['test']}</b>: {o['stat']}{', ' if o['stat'] else ''}p = {o['p']:.3g} {stars(o['p'])}"]
    if res['pairs']:
        lines.append(f"{res['posthoc']}:" + ('' if o['p'] < ALPHA else ' <i>(overall test not significant)</i>'))
        lines += [f"&nbsp;&nbsp;{res['names'][i]} vs {res['names'][j]}: p = {p:.3g} {stars(p)}" for i, j, p in res['pairs']]
    return '<br>'.join(lines)


def rows(res):
    """(comparison, test, statistic, p) rows for the statistics CSV."""
    if res['error']:
        return [('', '', res['error'], '')]
    o = res['omnibus']
    out = [('all groups' if len(res['names']) > 2 else f"{res['names'][0]} vs {res['names'][1]}", o['test'], o['stat'], o['p'])]
    for i, j, p in res['pairs']:
        out.append((f"{res['names'][i]} vs {res['names'][j]}", res['posthoc'], '', p))
    return out
