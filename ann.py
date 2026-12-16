import numpy as np
import pandas as pd
import optuna
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import warnings

SEED = 42
MAX_EPOCHS = 150
CHECK_EVERY = 5
PATIENCE = 4  # Stop after 20 epochs without meaningful CV improvement.
MIN_DELTA = 0.01  # kW improvement required to reset patience.
BLAS_THREADS = 1  # Avoid excessive thread overhead for these small networks.

# Use a small set of architectures rather than optimizing each layer separately.
ARCHITECTURES = {
    "32": (32,),
    "64": (64,),
    "64-32": (64, 32),
    "128-64": (128, 64),
    "128-64-32": (128, 64, 32),
}



def _params(trial):
    return dict(
        hidden_layer_sizes=ARCHITECTURES[trial.suggest_categorical('architecture', list(ARCHITECTURES))],
        activation=trial.suggest_categorical('activation', ['relu', 'tanh']),
        alpha=trial.suggest_categorical('alpha', [0.0001, 0.001, 0.01, 0.1]),
        learning_rate_init=trial.suggest_categorical('learning_rate_init', [0.0003, 0.001, 0.003]),
        batch_size=256,
        solver='adam', random_state=SEED, early_stopping=False,
        tol=0., n_iter_no_change=MAX_EPOCHS+1,
    )


def _fit_final(X, y, params, epochs):
    # Fit scalers on the entire eligible training subset only. The wrapper
    # automatically inverse-transforms predictions back into physical kW.
    model = TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), MLPRegressor(**params, max_iter=epochs)),
        transformer=StandardScaler())
    with threadpool_limits(limits=BLAS_THREADS, user_api='blas'):
        # A fixed epoch budget is intentional, not a convergence requirement.
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=ConvergenceWarning)
            model.fit(X, y)
    return model


def train_model(X_train, y_train):
    params = dict(hidden_layer_sizes=(64, 32), activation='relu', solver='adam',
                  random_state=SEED, early_stopping=False, tol=0.,
                  n_iter_no_change=MAX_EPOCHS+1, batch_size=256,
                  learning_rate_init=0.001, alpha=0.0001)
    return _fit_final(X_train, np.asarray(y_train).ravel(), params, MAX_EPOCHS)


def predict(model, X):
    return model.predict(X)


def tune_model(X_train, y_train, n_trials=15):
    if n_trials < 1:
        raise ValueError('n_trials must be positive')
    # Reproduce the existing pipeline's common calendar boundaries and purge.
    boundaries = getattr(X_train, 'attrs', {}).get('cv_boundaries')
    times = getattr(X_train, 'index', None)
    X = np.asarray(X_train, dtype=float)
    y = np.asarray(y_train, dtype=float).ravel()
    if len(X) != len(y) or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('ANN requires aligned, finite training features and targets')
    if isinstance(times, pd.DatetimeIndex):
        if not times.is_monotonic_increasing or times.has_duplicates:
            raise ValueError('Training timestamps must be sorted and unique')
        if boundaries is not None:
            splits = [(np.flatnonzero(times + pd.Timedelta(minutes=15) < start),
                       np.flatnonzero((times >= start) & (times <= end)))
                      for start, end in boundaries]
        else:
            splits = [(tr[times[tr] + pd.Timedelta(minutes=15) < times[va[0]]], va)
                      for tr, va in TimeSeriesSplit(n_splits=3).split(X)]
    else:
        if boundaries is not None:
            raise ValueError('Calendar boundaries require a DatetimeIndex')
        splits = list(TimeSeriesSplit(n_splits=3, gap=1).split(X))
    if any(not len(tr) or not len(va) for tr, va in splits):
        raise ValueError('Empty ANN CV fold')

    # Scaling is independent for every fold and can be reused across trials.
    # The validation target remains in kW, so MAE is directly comparable.
    folds = []
    for tr, va in splits:
        xs = StandardScaler().fit(X[tr])
        ys = StandardScaler().fit(y[tr, None])
        folds.append((xs.transform(X[tr]), ys.transform(y[tr, None]).ravel(),
                      xs.transform(X[va]), y[va], ys))

    def objective(trial):
        params = _params(trial)
        models = [MLPRegressor(**params, max_iter=1) for _ in folds]
        best_score = np.inf
        patience_reference = np.inf
        best_epoch = None
        best_scores = None
        stale_checks = 0
        # Advance all folds together so Optuna compares the same epoch budget
        # and the same three-fold mean MAE across trials, not different seasons.
        for epoch in range(1, MAX_EPOCHS+1):
            for model, (xt, yt, xv, yv, ys) in zip(models, folds):
                try:
                    model.partial_fit(xt, yt)  # One epoch; preserves Adam state.
                except (ValueError, FloatingPointError, OverflowError) as exc:
                    # Numerical failures may be pruned, but unrelated errors
                    # should surface rather than silently hiding coding bugs.
                    if isinstance(exc, ValueError) and not any(s in str(exc).lower() for s in ('non-finite', 'nonfinite', 'nan', 'infinity', 'overflow')):
                        raise
                    trial.set_user_attr('numerical_failure', str(exc))
                    raise optuna.TrialPruned('Numerical failure') from exc
            if epoch % CHECK_EVERY != 0 and epoch != MAX_EPOCHS:
                continue
            scores = []
            for model, (_, _, xv, yv, ys) in zip(models, folds):
                pred = ys.inverse_transform(model.predict(xv).reshape(-1, 1)).ravel()
                if not np.isfinite(pred).all():
                    raise optuna.TrialPruned('Nonfinite predictions')
                scores.append(float(mean_absolute_error(yv, pred)))
            score = float(np.mean(scores))
            if score < best_score:
                best_score, best_epoch, best_scores = score, epoch, scores
            if score < patience_reference - MIN_DELTA:
                patience_reference, stale_checks = score, 0
            else:
                stale_checks += 1
            # Report best achieved CV MAE at this resource budget. The trial's
            # selected epoch and final objective use that same metric.
            trial.report(best_score, step=epoch)
            trial.set_user_attr('best_epoch', best_epoch)
            trial.set_user_attr('hidden_layer_sizes', list(params['hidden_layer_sizes']))
            trial.set_user_attr('fold_mae', best_scores)
            trial.set_user_attr('fold_train_counts', [len(tr) for tr, _ in splits])
            trial.set_user_attr('fold_validation_counts', [len(va) for _, va in splits])
            trial.set_user_attr('epochs_run', epoch)
            print(f'ANN trial {trial.number} | epoch {epoch}/{MAX_EPOCHS} | CV MAE {score:.4f} kW | best {best_score:.4f} at {best_epoch}', flush=True)
            if trial.should_prune():
                raise optuna.TrialPruned(f'Pruned at epoch {epoch}')
            if stale_checks >= PATIENCE:
                break
        return float(best_score)

    study = optuna.create_study(direction='minimize',
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=3),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3,
            n_warmup_steps=15, interval_steps=5, n_min_trials=3))
    study.enqueue_trial(dict(architecture='64-32', activation='relu',
        alpha=0.0001, learning_rate_init=0.001))
    with threadpool_limits(limits=BLAS_THREADS, user_api='blas'):
        study.optimize(objective, n_trials=n_trials, n_jobs=1, gc_after_trial=True)
    if not any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        raise RuntimeError('No ANN trial completed; inspect the optimization logs')
    epochs = int(study.best_trial.user_attrs['best_epoch'])
    model = _fit_final(X_train, y, _params(optuna.trial.FixedTrial(study.best_params)), epochs)
    print(f'Best ANN CV MAE: {study.best_value:.6f} kW | selected epochs: {epochs} | {study.best_params}', flush=True)
    # Existing best_models.py expects this exact return type and user attributes.
    return model, study
