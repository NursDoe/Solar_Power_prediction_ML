"""Build exact-time datasets and a common, chronological experimental cohort."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

TIME = 'measured_on'
TARGET_TIME = 'target_timestamp'
TARGET = 'target_power'
BASE = ['AC_power_kW', 'POA_irradiance_Wm2']
WEATHER = ['Ambient_temperature_C', 'Wind_speed_m/s', 'Wind_direction_sin', 'Wind_direction_cos']
LAGS = [f'{name}_lag_{lag}' for lag in (15, 30, 45) for name in ('AC_power', 'POA')]
FEATURES = {1: BASE, 2: BASE + WEATHER, 3: BASE + LAGS}
EXPERIMENTS = {1: 'A', 2: 'B', 3: 'C'}
HORIZON = pd.Timedelta(minutes=15)
DAY_THRESHOLD = 20


def read_source(path, mapping):
    # Reject duplicate timestamps rather than silently picking a measurement.
    df = pd.read_csv(path, usecols=[TIME, *mapping]).rename(columns=mapping)
    df[TIME] = pd.to_datetime(df[TIME], errors='raise')
    if df[TIME].isna().any() or df[TIME].duplicated().any():
        raise ValueError(f'Invalid or duplicate timestamps in {path}')
    for name in mapping.values():
        df[name] = pd.to_numeric(df[name], errors='coerce').replace([np.inf, -np.inf], np.nan)
    return df.set_index(TIME).sort_index()


def describe(df):
    return dict(records=len(df), daytime=int((df[BASE[1]] > DAY_THRESHOLD).sum()),
                first=str(df.index.min()), last=str(df.index.max()),
                time_distribution_pct={f'{h:02d}:00-{h+6:02d}:00': float(100*((df.index.hour>=h)&(df.index.hour<h+6)).mean()) for h in (0,6,12,18)})


def preprocess(raw_dir='data', data_dir='data', start='2018-12-01', end='2023-12-01',
               temperature_unit='F', wind_unit='mph', meter_unit='kW'):
    if pd.Timestamp(start) >= pd.Timestamp(end):
        raise ValueError('Study start must precede end')
    if temperature_unit not in ('F','C') or wind_unit not in ('mph','m/s','km/h') or meter_unit not in ('kW','kWh'):
        raise ValueError('Unsupported source units')
    raw, out = Path(raw_dir), Path(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    power = read_source(raw/'2107_meter_15m_data.csv', {'meter_revenue_grade_ac_output_meter_149578': BASE[0]})
    poa = read_source(raw/'2107_irradiance_data.csv', {'poa_irradiance_o_149574': BASE[1]})
    env = read_source(raw/'2107_environment_data.csv', {'ambient_temperature_o_149575': WEATHER[0], 'wind_speed_o_149576': WEATHER[1], 'wind_direction_o_149577': 'direction_deg'})
    # Raw headers do not specify units. Defaults are explicit assumptions; override if metadata differs.
    if temperature_unit == 'F': env[WEATHER[0]] = (env[WEATHER[0]] - 32) * 5/9
    if wind_unit == 'mph': env[WEATHER[1]] *= 0.44704
    if wind_unit == 'km/h': env[WEATHER[1]] /= 3.6
    if meter_unit == 'kWh': power[BASE[0]] *= 4  # 15-minute interval energy -> average kW
    direction = np.deg2rad(env.pop('direction_deg'))
    env[WEATHER[2]], env[WEATHER[3]] = np.sin(direction), np.cos(direction)
    # Preserve native timestamps; never forward/backfill missing observations.
    # Join exact POA at the meter timestamp, not a future-looking average.
    base = power.join(poa, how='left')
    # Shift INDEX, not row position, to map actual future AC power to forecast time.
    target = power[BASE[0]].rename(TARGET).copy()
    target.index -= HORIZON
    base = base.join(target)
    base[TARGET_TIME] = base.index + HORIZON
    # Build lags from measured quantities, not from rows surviving target filtering.
    history = base[BASE].copy()
    c = base.copy()
    for lag in (15, 30, 45):
        past = history.rename(columns={BASE[0]: f'AC_power_lag_{lag}', BASE[1]: f'POA_lag_{lag}'}).copy()
        past.index += pd.Timedelta(minutes=lag)
        c = c.join(past)
    candidates = {1: base, 2: base.join(env), 3: c}
    native = {}
    for number, df in candidates.items():
        # Both forecast time and target must be within the declared study period.
        # Earlier measurements can provide legitimate lag context at study start.
        df = df.loc[(df.index >= pd.Timestamp(start)) & (df[TARGET_TIME] < pd.Timestamp(end))]
        native[number] = df[[TARGET_TIME, TARGET, *FEATURES[number]]].dropna()
    # Keep the independent availability counts for the appendix, but use the
    # intersection for primary training AND testing to isolate feature effects.
    common = native[1].index.intersection(native[2].index).intersection(native[3].index).sort_values()
    if len(common) < 20: raise ValueError('Insufficient common observations')
    cutoff = common[int(len(common)*.70)]
    train_idx = common[common + HORIZON < cutoff]
    test_idx = common[common >= cutoff]
    # Purge training labels reaching the test forecasting boundary.
    keep = train_idx.append(test_idx)
    stats = dict(start=start, end_exclusive=end, cutoff=str(cutoff), temperature_unit=temperature_unit,
                 wind_unit=wind_unit, meter_unit=meter_unit, daytime_threshold=DAY_THRESHOLD,
                 common_before_purge=len(common), purged=len(common)-len(keep), native={}, aligned={})
    for number, df in native.items():
        name = EXPERIMENTS[number]
        stats['native'][name] = describe(df)
        aligned = df.loc[keep].copy()
        aligned['partition'] = np.where(aligned.index < cutoff, 'train', 'test')
        aligned['daytime'] = (aligned[BASE[1]] > DAY_THRESHOLD).astype(int)
        aligned.to_csv(out/f'processed_dataset{number}.csv', index_label=TIME)
        stats['aligned'][name] = {**describe(aligned), 'train': describe(aligned.loc[train_idx]), 'test': describe(aligned.loc[test_idx])}
        print(name, stats['aligned'][name])
    (out/'partition_metadata.json').write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-dir', default='data'); p.add_argument('--data-dir', default='data')
    p.add_argument('--start', default='2018-12-01'); p.add_argument('--end', default='2023-12-01')
    p.add_argument('--temperature-unit', choices=['F','C'], default='F')
    p.add_argument('--wind-unit', choices=['mph','m/s','km/h'], default='mph')
    p.add_argument('--meter-unit', choices=['kW','kWh'], default='kW')
    a=p.parse_args(); preprocess(a.raw_dir,a.data_dir,a.start,a.end,a.temperature_unit,a.wind_unit,a.meter_unit)
