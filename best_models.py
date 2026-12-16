"""Tune and save A, B, C models using the shared preprocessed partitions."""
import argparse
import hashlib
import json
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import sklearn
import optuna
from sklearn.pipeline import Pipeline
import linear_regression, svr, random_forest, ann

from preprocess import BASE, FEATURES, EXPERIMENTS, HORIZON, DAY_THRESHOLD
from sklearn.model_selection import TimeSeriesSplit


def dataset_digest(datasetNo, data_dir):
    # Detect accidental evaluation of a model on a different processed dataset.
    path = Path(data_dir)/f'processed_dataset{datasetNo}.csv'
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_partition(datasetNo, daytime_trained=False, data_dir='data'):
    path = Path(data_dir)/f'processed_dataset{datasetNo}.csv'
    df = pd.read_csv(path, parse_dates=['measured_on', 'target_timestamp'])
    df = df.sort_values('measured_on').reset_index(drop=True)
    meta = json.loads((Path(data_dir)/'partition_metadata.json').read_text())
    cutoff = pd.Timestamp(meta['cutoff'])
    # Read the frozen partition labels instead of recomputing a row-based split.
    if df['measured_on'].duplicated().any() or not df['partition'].isin(['train','test']).all():
        raise ValueError(f'Invalid partition in {path}')
    if not (df['target_timestamp'] == df['measured_on'] + HORIZON).all():
        raise ValueError(f'Invalid forecast horizon in {path}')
    if not (df['daytime'] == (df[BASE[1]] > DAY_THRESHOLD)).all():
        raise ValueError(f'Invalid daytime classification in {path}')
    train = df.loc[df['partition'] == 'train'].copy()
    test = df.loc[df['partition'] == 'test'].copy()
    if train.empty or test.empty or not (train['target_timestamp'] < cutoff).all() or not (test['measured_on'] >= cutoff).all():
        raise ValueError(f'Invalid chronological cutoff in {path}')
    # For daytime training only, filter AFTER assigning calendar partitions.
    # Keep the full test subset here: evaluation decides whether to filter it.
    if daytime_trained:
        train = train.loc[train['daytime'] == 1].copy()
    if train.empty or not np.isfinite(df[[*FEATURES[datasetNo], 'target_power']].to_numpy()).all():
        raise ValueError(f'Empty training set or nonfinite measurements in {path}')
    return train, test


def common_cv_boundaries(datasetNo, data_dir):
    # Use the same expanding-window calendar boundaries for both training regimes.
    # A/B/C have identical full-day training timestamps by construction.
    full_train, _ = load_partition(datasetNo, False, data_dir)
    times = full_train['measured_on'].reset_index(drop=True)
    return [(times.iloc[va[0]], times.iloc[va[-1]])
            for _, va in TimeSeriesSplit(n_splits=3).split(times)]


def save_best_models_trained(datasetNo=1, daytime_trained=False, *, linear_trials=30, svr_trials=80, rf_trials=80, ann_trials=80, data_dir='data', output_dir='optimized_models', svr_sample_limit=20000, only=None):
    train, test = load_partition(datasetNo, daytime_trained, data_dir)
    # Preserve timestamps in the index for exact-time CV purging; never use them as features.
    X = train.set_index('measured_on')[FEATURES[datasetNo]]
    X.attrs['cv_boundaries'] = common_cv_boundaries(datasetNo, data_dir)
    y = train['target_power']
    folder = Path(output_dir)/f'saved_models{datasetNo}{"D" if daytime_trained else ""}'
    folder.mkdir(parents=True, exist_ok=True)
    metadata = dict(experiment=EXPERIMENTS[datasetNo], dataset=datasetNo, daytime_trained=daytime_trained, features=FEATURES[datasetNo], train_count=len(train), test_count=len(test), daytime_test_count=int(test['daytime'].sum()), dataset_sha256=dataset_digest(datasetNo, data_dir), cv_boundaries=[[str(a),str(b)] for a,b in X.attrs['cv_boundaries']], train_last=str(train['measured_on'].iloc[-1]), test_first=str(test['measured_on'].iloc[0]), sklearn_version=sklearn.__version__, optuna_version=optuna.__version__, svr_cv_training_sample_limit=svr_sample_limit, cv_splits=3, cv_purge="target_timestamp < validation_start", seed=42)
    (folder/'configuration.json').write_text(json.dumps(metadata, indent=2))
    def save(name, result):
        model, study = result
        # Save complete pipeline, including scaler. Predict on RAW features.
        joblib.dump(model, folder/f'{name}.pkl')
        study.trials_dataframe().to_csv(folder/f'{name}_trials.csv', index=False)
        estimator = model.steps[-1][1] if isinstance(model, Pipeline) else model
        info = dict(dataset_sha256=metadata['dataset_sha256'], cv_boundaries=metadata['cv_boundaries'], best_cv_mae=study.best_value, best_trial=study.best_trial.number, best_search_params=study.best_params, final_estimator_params=estimator.get_params(), fold_mae=study.best_trial.user_attrs['fold_mae'], fold_train_counts=study.best_trial.user_attrs['fold_train_counts'], fold_validation_counts=study.best_trial.user_attrs['fold_validation_counts'], trial_count=len(study.trials))
        (folder/f'{name}_params.json').write_text(json.dumps(info, indent=2, default=str))
        print(f'Saved {folder / (name+".pkl")}', flush=True)
    if only in (None, 'linear'):
        for name, result in linear_regression.tune_model(X,y,linear_trials).items():
            save(name.lower(),result)
    if only in (None, 'svr'):
        save('svr',svr.tune_model(X,y,svr_trials,svr_sample_limit))
    if only in (None, 'rf'):
        save('random_forest',random_forest.tune_model(X,y,rf_trials))
    if only in (None, 'ann'):
        save('ann',ann.tune_model(X,y,ann_trials))

def find_best_models(*args, **kwargs):
    return save_best_models_trained(*args, **kwargs)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['A','B','C','all'], default='all')
    parser.add_argument('--regime', choices=['full','day','both'], default='both')
    parser.add_argument('--only', choices=['linear','svr','rf','ann'])
    parser.add_argument('--linear-trials',type=int,default=30)
    parser.add_argument('--svr-trials',type=int,default=30)
    parser.add_argument('--rf-trials',type=int,default=30)
    parser.add_argument('--ann-trials',type=int,default=30)
    parser.add_argument('--svr-sample-limit',type=int,default=10000,help='0 disables CV training subsampling')
    parser.add_argument('--data-dir',default='data')
    parser.add_argument('--output-dir',default='optimized_models')
    args=parser.parse_args()
    datasets=[1,2,3] if args.dataset=='all' else [next(k for k,v in EXPERIMENTS.items() if v==args.dataset)]
    regimes=[False,True] if args.regime=='both' else [args.regime=='day']
    for d in datasets:
        for day in regimes:
            save_best_models_trained(d,day,linear_trials=args.linear_trials,svr_trials=args.svr_trials,rf_trials=args.rf_trials,ann_trials=args.ann_trials,svr_sample_limit=args.svr_sample_limit or None,data_dir=args.data_dir,output_dir=args.output_dir,only=args.only)
