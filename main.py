"""Evaluate frozen models on common test observations; export metrics and plots."""
import argparse
import json
import pickle
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Save figures unattended; no GUI windows block execution.
import matplotlib.pyplot as plt
from best_models import FEATURES, EXPERIMENTS, load_partition, dataset_digest
from evaluation.evaluation import evaluate_model
from visualization.visualization import create_heatmap, create_line_graph

MODELS = {'Ridge Regression':'ridge', 'Lasso Regression':'lasso', 'SVR':'svr',
          'Random Forest':'random_forest', 'Artificial Neural Network':'ann'}
REGIMES = [(False, False, 'full_to_full'), (False, True, 'full_to_day'), (True, True, 'day_to_day')]


def load_and_evaluate_models(datasetNo=1, daytime_trained=False, day_only=False,
                             data_dir='data', output_dir='optimized_models', return_predictions=False):
    day_only = day_only or daytime_trained
    _, test = load_partition(datasetNo, daytime_trained, data_dir)
    if day_only:
        test = test.loc[test['daytime'] == 1]
    X, y = test[FEATURES[datasetNo]], test['target_power']
    folder = Path(output_dir)/f'saved_models{datasetNo}{"D" if daytime_trained else ""}'
    digest = dataset_digest(datasetNo, data_dir)
    preds = {'Persistence Baseline': X['AC_power_kW'].to_numpy()}
    for name, file in MODELS.items():
        # Prevent stale models from silently being used with regenerated data.
        info = json.loads((folder/f'{file}_params.json').read_text())
        if info.get('dataset_sha256') != digest:
            raise ValueError(f'Dataset mismatch for {folder}/{file}.pkl; retrain first.')
        # Saved pipelines already contain the scaler; pass raw features.
        preds[name] = joblib.load(folder/f'{file}.pkl').predict(X)
    context = f'{"Daytime" if daytime_trained else "Full-day"} trained - {"Daytime" if day_only else "Full-day"} - {EXPERIMENTS[datasetNo]} dataset'
    metrics = [evaluate_model(y, pred, context=f'{name}, {context}') for name, pred in preds.items()]
    result = tuple(list(v) for v in zip(*metrics))
    if return_predictions:
        table = test[['measured_on', 'target_timestamp', 'target_power']].reset_index(drop=True)
        for name, pred in preds.items(): table[name] = pred
        return result, table
    return result


def save_existing_plot(function, path, *args, **kwargs):
    # Original visualization functions call plt.show(). On Agg this is nonblocking;
    # save the figure they create without modifying those functions.
    function(*args, **kwargs)
    plt.gcf().savefig(path, dpi=300, bbox_inches='tight')
    plt.close('all')


def evaluate_all(data_dir='data', output_dir='optimized_models', results_dir='results', plots=True):
    out = Path(results_dir); out.mkdir(parents=True, exist_ok=True)
    results = {k: [] for k in ('mae_results','rmse_results','r2_results')}
    rows = []
    names = ['Persistence Baseline', *MODELS]
    for trained, day, regime in REGIMES:
        blocks = []
        reference = None
        for d in FEATURES:
            metrics, pred = load_and_evaluate_models(d, trained, day, data_dir, output_dir, True)
            # Assert identical targets and persistence predictions across experiments.
            check = pred[['target_timestamp','target_power','Persistence Baseline']]
            if reference is None: reference = check
            else: pd.testing.assert_frame_equal(reference, check)
            blocks.append(metrics)
            pred.to_csv(out/f'predictions_{EXPERIMENTS[d]}_{regime}.csv', index=False)
            for j, name in enumerate(names):
                mae, rmse, r2 = [metric[j] for metric in metrics]
                rows.append(dict(experiment=EXPERIMENTS[d], regime=regime, model=name, n_test=len(pred),
                                 MAE=mae, RMSE=rmse, R2=r2,
                                 MAE_improvement_pct=100*(1-mae/metrics[0][0]) if metrics[0][0] else np.nan))
        for i,k in enumerate(results): results[k].append([b[i] for b in blocks])
    # Both daytime evaluations must have the same baseline for every experiment.
    for k in results:
        np.testing.assert_allclose(np.asarray(results[k][1])[:,0], np.asarray(results[k][2])[:,0])
    pd.DataFrame(rows).to_csv(out/'metrics.csv', index=False)
    with open(out/'evaluation_results_optimized.pkl','wb') as f: pickle.dump(results,f)
    if plots:
        for i, title in enumerate(['Full-day', 'Daytime (full-day trained)', 'Daytime (daytime trained)']):
            save_existing_plot(create_heatmap, out/f'heatmap_{REGIMES[i][2]}.png', title,
                               results['mae_results'][i], 'MAE', experiments=['A','B','C'])
        labels = [f'{exp} dataset\n{regime} model' for regime in ('Full-day','Daytime') for exp in ('A','B','C')]
        for key, label in [('mae_results','MAE (kW)'),('rmse_results','RMSE (kW)'),('r2_results','R²')]:
            vals = np.concatenate([np.array(results[key][1]).T, np.array(results[key][2]).T],axis=1)
            save_existing_plot(create_line_graph, out/f'daytime_{key}.png', label, vals, x_labels=labels)
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', default='data'); p.add_argument('--output-dir', default='optimized_models')
    p.add_argument('--results-dir', default='results'); p.add_argument('--no-plots', action='store_true')
    a = p.parse_args(); evaluate_all(a.data_dir,a.output_dir,a.results_dir,not a.no_plots)
