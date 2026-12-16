from visualization.visualization import plot_prediction_timeseries

start = "2022-02-18"    #test data starts from 70th percentile of entire dataset "2022-02-12"
end = "2022-02-18"

plot_prediction_timeseries(
    start_date=start,
    end_date=end,
    show_baseline=0,
    save=1
)