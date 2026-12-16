"""Shared chronological CV and reproducible Optuna optimization."""
import numpy as np
import pandas as pd
import optuna
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42

def scaled(model):
    return make_pipeline(StandardScaler(), model)

def optimize(X, y, build, n_trials, *, sample_limit=None, initial_params=None, seed=SEED):
    """Return a fitted best estimator and its study; never access holdout data."""
    if n_trials < 1:
        raise ValueError('n_trials must be positive')
    # Preserve the datetime index and shared calendar CV boundaries before slicing.
    boundaries = getattr(X, 'attrs', {}).get('cv_boundaries')
    times = X.index if isinstance(getattr(X, 'index', None), pd.DatetimeIndex) else None
    X = X if hasattr(X, 'iloc') else np.asarray(X)
    y = np.asarray(y).ravel()
    def rows(a, ix):
        return a.iloc[ix] if hasattr(a, 'iloc') else a[ix]
    folds = []
    if boundaries is not None:
        # Calendar cutoffs are derived once from full-day TRAINING records only.
        # Remove any training row whose target reaches the validation start.
        splits = [(np.flatnonzero(times + pd.Timedelta(minutes=15) < start),
                   np.flatnonzero((times >= start) & (times <= end)))
                  for start, end in boundaries]
    elif times is not None:
        splits = [(tr[times[tr] + pd.Timedelta(minutes=15) < times[va[0]]], va)
                  for tr, va in TimeSeriesSplit(n_splits=3).split(X)]
    else:
        # Fallback for standalone calls with no timestamp index.
        splits = list(TimeSeriesSplit(n_splits=3, gap=1).split(X))
    for k, (tr, va) in enumerate(splits):
        if not len(tr) or not len(va):
            raise ValueError(f'Empty CV fold {k+1}')
        # SVR approximation: subsample the training side only, deterministically.
        # Every validation observation is retained, with identical samples across trials.
        if sample_limit is not None and len(tr) > sample_limit:
            tr = np.sort(np.random.default_rng(seed+k).choice(tr, sample_limit, replace=False))
        folds.append((tr, va))
    def objective(trial):
        estimator = build(trial)
        scores = []
        for tr, va in folds:
            model = clone(estimator)
            model.fit(rows(X, tr), y[tr])
            scores.append(float(mean_absolute_error(y[va], model.predict(rows(X, va)))))
        trial.set_user_attr('fold_mae', scores)
        trial.set_user_attr('fold_train_counts', [len(tr) for tr, _ in folds])
        trial.set_user_attr('fold_validation_counts', [len(va) for _, va in folds])
        return float(np.mean(scores))
    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=min(20, max(1, n_trials//4))), pruner=optuna.pruners.NopPruner())
    for params in initial_params or []:
        study.enqueue_trial(params)
    study.optimize(objective, n_trials=n_trials, n_jobs=1, gc_after_trial=True)
    estimator = build(optuna.trial.FixedTrial(study.best_params))
    estimator.fit(X, y)
    print(f'Best CV MAE: {study.best_value:.6f}; parameters: {study.best_params}', flush=True)
    return estimator, study
