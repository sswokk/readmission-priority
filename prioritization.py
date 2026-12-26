"""Retrospective, capacity-matched evaluation. Output contains aggregates only."""
from contextlib import closing
import json

import numpy as np
import pandas as pd

from data_access import ROOT, connect, insert, query

# Defined in advance for this extension. The test patients were also used by the
# original readmission project. A genuinely external validation is still missing.
FIXED_PERCENT = 10
DRAW_COUNT = 2000
TIE_SEED = 8301
BOOT_SEED = 8102


def slots(total, percent):
    """Round down so a queue cannot exceed the stated budget."""
    if not isinstance(percent, (int, np.integer)) or not 0 <= percent <= 100 or total < 0:
        raise ValueError("Use a whole percent from 0 to 100 and a nonnegative total.")
    return total * percent // 100


def rankings(db, risk, history, seed=TIE_SEED):
    """Return index orders from SQL. Neither patient IDs nor labels are passed."""
    n = len(risk)
    if not n or n != len(history) or not np.isfinite(risk).all():
        raise ValueError("Scores and visit counts must be complete and aligned.")
    if np.any(np.asarray(risk) < 0) or np.any(np.asarray(risk) > 1):
        raise ValueError("Risk scores must be in [0, 1].")
    frame = pd.DataFrame(dict(seq=np.arange(n), risk=np.asarray(risk, dtype=float),
                              prior_stays=np.asarray(history, dtype=int),
                              break_tie=np.random.default_rng(seed).permutation(n)))
    cur = db.cursor()
    cur.execute("""CREATE TEMPORARY TABLE scored_stays (
        seq INTEGER PRIMARY KEY, risk DOUBLE NOT NULL,
        prior_stays INTEGER NOT NULL, break_tie INTEGER NOT NULL)""")
    cur.close()
    insert(db, "scored_stays", frame)
    r = query(db, "05_priorities.sql")
    assert np.array_equal(r.seq, np.arange(n))
    result = {}
    for name in ("model", "history"):
        rank = r[name + "_rank"].to_numpy(dtype=int)
        assert np.array_equal(np.sort(rank), np.arange(1, n + 1))
        result[name] = np.argsort(rank)
    return result


def evaluate(y, orders, pct):
    """Random is an analytic expectation. Other rows describe actual selections."""
    y = np.asarray(y, dtype=int)
    n, events = len(y), int(y.sum())
    if not n or not events or not np.isin(y, [0, 1]).all():
        raise ValueError("Evaluation needs binary outcomes with at least one event.")
    k = slots(n, pct)
    hits = {name: int(y[order[:k]].sum()) for name, order in orders.items()}
    hits["random"] = k * events / n
    rows = {}
    for name, found in hits.items():
        rows[name] = dict(found=found, missed=events-found, no_return=k-found,
                          precision=found/k if k else None, recall=found/events,
                          lift=found/hits["random"] if k else None)
    return dict(pct=pct, n=n, events=events, k=k, policies=rows)


def weighted_hits(y, count, k):
    """Positive stays among the first k rows in a frequency-weighted ranking."""
    if not k:
        return 0
    cumulative = np.cumsum(count)
    stop = int(np.searchsorted(cumulative, k))
    # A repeated stay can straddle the last slot in a bootstrap sample.
    return int(y[:stop+1] @ count[:stop+1] - (cumulative[stop]-k)*y[stop])


def paired_uncertainty(patient, y, orders, draws=DRAW_COUNT, seed=BOOT_SEED):
    """Resample patients, keeping their stays together. Refill both queues per draw."""
    _, group = np.unique(patient, return_inverse=True)
    n_groups = int(group.max()) + 1
    y = np.asarray(y, dtype=np.int64)
    rng = np.random.default_rng(seed)
    m, h = orders["model"], orders["history"]
    ym, yh = y[m], y[h]
    base = evaluate(y, orders, FIXED_PERCENT)["policies"]
    observed = base["model"]["recall"] - base["history"]["recall"]
    differences = []
    for _ in range(draws):
        copies = np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)
        counts = copies[group]
        positives = counts @ y
        if positives == 0:
            continue
        k = slots(int(counts.sum()), FIXED_PERCENT)
        delta = weighted_hits(ym, counts[m], k) - weighted_hits(yh, counts[h], k)
        differences.append(delta / positives)
    if not differences:
        raise ValueError("No bootstrap draw contained an early return.")
    lo, hi = np.quantile(differences, [0.025, 0.975])
    # Approximate two-sided test under zero difference by centring bootstrap errors.
    tail = np.sum(np.abs(np.asarray(differences) - observed) >= abs(observed))
    return dict(delta=float(observed), low=float(lo), high=float(hi),
                p_two_sided=float((1 + tail) / (len(differences)+1)),
                draws=len(differences), seed=seed)


def rank_split(df, probabilities, engine):
    with closing(connect(engine)) as db:
        return rankings(db, probabilities, df.number_inpatient.to_numpy())


def history_lottery(visits, outcomes, k):
    """Summarise how a random tie at the history boundary affects the baseline."""
    from scipy.stats import hypergeom
    v, y = np.asarray(visits), np.asarray(outcomes)
    if not 0 < k <= len(v):
        raise ValueError("Select between one and all discharges.")
    boundary = np.sort(v)[-k]
    above, tied = v > boundary, v == boundary
    certain, seats = int(y[above].sum()), k-int(above.sum())
    size, successes = int(tied.sum()), int(y[tied].sum())
    # Among the tied cases, choose seats without replacement.
    lo, hi = hypergeom.interval(0.95, size, successes, seats)
    return dict(prior_visits=int(boundary), available=seats, tied=size, positive=successes,
                certain=certain, expected=certain + seats*successes/size,
                low=certain+int(lo), high=certain+int(hi))


def simulate(train, oof, test, predictions, engine, name):
    dev_orders = rank_split(train, oof, engine)
    validation = [evaluate(train.early_return, dev_orders, p) for p in range(1, 101)]
    test_orders = rank_split(test, predictions, engine)
    y = test.early_return.to_numpy()
    fixed = evaluate(y, test_orders, FIXED_PERCENT)
    uncertainty = paired_uncertainty(test.patient_nbr.to_numpy(), y, test_orders)
    return dict(name=name, tie_seed=TIE_SEED, fixed=fixed, dev=validation,
                comparison=uncertainty,
                history_ties=history_lottery(test.number_inpatient, y, fixed["k"]))


def export(data):
    out = ROOT / "results"
    (out / "capacity.json").write_text(json.dumps(data, indent=2, allow_nan=False),
                                        encoding="utf-8")
    records = []
    for mode, points in (("development", data["dev"]), ("test", [data["fixed"]])):
        for pt in points:
            for key, row in pt["policies"].items():
                records.append(dict(split=mode, capacity_pct=pt["pct"], slots=pt["k"],
                                    n=pt["n"], early_returns=pt["events"], strategy=key, **row))
    pd.DataFrame(records).to_csv(out/"capacity.csv", index=False, float_format="%.8f")
