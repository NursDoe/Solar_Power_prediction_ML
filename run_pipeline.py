"""One command: preprocess, tune all 30 models, evaluate, and export figures."""
import argparse
from preprocess import preprocess, FEATURES
from best_models import save_best_models_trained
from main import evaluate_all


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-dir', default='data'); p.add_argument('--data-dir', default='data')
    p.add_argument('--output-dir', default='optimized_models'); p.add_argument('--results-dir', default='results')
    p.add_argument('--start', default='2018-12-01'); p.add_argument('--end', default='2023-12-01')
    p.add_argument('--temperature-unit', choices=['F','C'], default='F')
    p.add_argument('--wind-unit', choices=['mph','m/s','km/h'], default='mph')
    p.add_argument('--meter-unit', choices=['kW','kWh'], default='kW')
    p.add_argument('--linear-trials', type=int, default=30); p.add_argument('--svr-trials', type=int, default=50)
    p.add_argument('--rf-trials', type=int, default=30); p.add_argument('--ann-trials', type=int, default=50)
    p.add_argument('--svr-sample-limit', type=int, default=10000, help='0 disables training-fold subsampling')
    p.add_argument('--skip-preprocessing', action='store_true'); p.add_argument('--skip-training', action='store_true')
    p.add_argument('--no-plots', action='store_true')
    a = p.parse_args()
    if not a.skip_preprocessing:
        preprocess(a.raw_dir,a.data_dir,a.start,a.end,a.temperature_unit,a.wind_unit,a.meter_unit)
    if not a.skip_training:
        for d in FEATURES:
            for day in (False,True):
                save_best_models_trained(d,day,linear_trials=a.linear_trials,svr_trials=a.svr_trials,
                    rf_trials=a.rf_trials,ann_trials=a.ann_trials,data_dir=a.data_dir,output_dir=a.output_dir,
                    svr_sample_limit=a.svr_sample_limit or None)
    evaluate_all(a.data_dir,a.output_dir,a.results_dir,not a.no_plots)


if __name__ == '__main__': main()
