"""Person-split evaluation of a smooth output correction of the physiological ODE (Online Resource 1, S19)."""

import argparse
import json
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import torch
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn


HORIZONS = np.array([30, 60, 90, 120])
MAIN = 1
CURVE_SCALE = 100.0
WEIGHTS = np.array([1, 2, 1, 1], dtype=np.float32)
ODE_GRID = tuple(product((2 / 3, 1, 1.5), repeat=2))
NN_GRID = tuple(product((16, 32), (0.01, 0.10)))
SEEDS = (11, 23, 47)


@dataclass
class Cohort:
    x: np.ndarray
    y: np.ndarray
    mask: np.ndarray
    basis: np.ndarray
    people: np.ndarray
    anchor: np.ndarray
    ode: np.ndarray
    insulin: np.ndarray


def load_cohort(dataset, physio, key, libre=False):
    windows = dataset.load(key, sensor='libre' if libre else 'primary')
    events, event_mask = physio.meal_events(windows.meta, key, dataset.ROOT)
    assert np.all(events[..., 0][event_mask] <= 0)
    history = windows.hist_g
    lag = windows.meta.libre_delta.to_numpy(dtype=int) if libre else np.zeros(len(windows), dtype=int)
    minutes = HORIZONS[None, :] - lag[:, None]
    columns = minutes // 5 - 1
    y = np.take_along_axis(windows.tgt_g, columns, axis=1)
    mask = np.take_along_axis(windows.tgt_mask, columns, axis=1)
    assert np.all(np.isfinite(y[mask])) and np.isfinite(history).all()
    progress = (minutes / 120.0).astype(np.float32)
    basis = np.stack([3 * progress * (1 - progress) ** 2,
                      3 * progress ** 2 * (1 - progress), progress ** 3], axis=-1)
    x = np.column_stack((history, np.concatenate([events, event_mask[..., None]], axis=-1).reshape(len(windows), -1), lag))
    bank = []
    with torch.inference_mode():
        simulator = physio.PhysioSim()
        for absorption, appearance in ODE_GRID:
            values = dict(physio.DEFAULTS)
            values['kabs'] *= absorption
            values['f_ra'] *= appearance
            params = {name: torch.full((len(windows),), v) for name, v in values.items()}
            trajectory = simulator(params, torch.from_numpy(history), torch.from_numpy(np.isfinite(history)),
                                   torch.from_numpy(events), torch.from_numpy(event_mask))
            bank.append(np.take_along_axis(trajectory.numpy(), columns, axis=1))
    participants = windows.meta.get('person', windows.meta.sid).astype(str).to_numpy()
    treatment = windows.meta.get('person_insulin')
    insulin = treatment.to_numpy(dtype=bool) if treatment is not None else np.zeros(len(windows), dtype=bool)
    return Cohort(x.astype(np.float32), y, mask, basis, participants,
                  np.repeat(history[:, -1, None], len(HORIZONS), axis=1), np.stack(bank, axis=1), insulin), windows


def anchor_choice(cohort, indices):
    observed = indices[cohort.mask[indices, MAIN]]
    errors = cohort.ode[observed, :, MAIN].clip(40, 400) - cohort.y[observed, MAIN, None]
    return int(np.argmin((errors ** 2).mean(0)))


def crossfit_anchor(cohort, indices):
    people = cohort.people[indices]
    predictions = np.full((len(indices), len(HORIZONS)), np.nan, dtype=np.float32)
    selected = []
    for fit, held in GroupKFold(n_splits=4).split(indices, groups=people):
        assert set(people[fit]).isdisjoint(people[held])
        candidate = anchor_choice(cohort, indices[fit])
        selected.append(candidate)
        predictions[held] = cohort.ode[indices[held], candidate]
    assert np.isfinite(predictions).all()
    return predictions, selected


def correction_fit(cohort, fit_indices, valid_indices, fit_anchor, val_anchor, anchors, x_eval,
                   eval_basis, curvature):
    def terms(indices, values, scaler):
        arrays = (scaler.transform(cohort.x[indices]), cohort.basis[indices], values,
                  np.nan_to_num(cohort.y[indices]), cohort.mask[indices] * WEIGHTS)
        return tuple(torch.tensor(array, dtype=torch.float32) for array in arrays)

    def loss_and_output(model, x, basis, anchor, y, weights, penalty):
        controls = torch.tanh(model(x))
        residual = (basis * controls[:, None, :]).sum(-1)
        out = anchor + CURVE_SCALE * residual
        loss = (((out - y) / 30.0).square() * weights).sum() / weights.sum()
        bends = torch.stack([controls[:, 1] - 2 * controls[:, 0],
                             controls[:, 2] - 2 * controls[:, 1] + controls[:, 0]], dim=1)
        return loss + penalty * residual.square().mean() + curvature * bends.square().mean(), out

    scaler = StandardScaler().fit(cohort.x[fit_indices])
    train, valid = terms(fit_indices, fit_anchor, scaler), terms(valid_indices, val_anchor, scaler)
    valid_60 = cohort.mask[valid_indices, MAIN]
    trials = []
    for width, penalty in NN_GRID:
        torch.manual_seed(SEEDS[0])
        network = nn.Sequential(nn.Linear(train[0].shape[1], width), nn.SiLU(), nn.Linear(width, 3))
        optimizer = torch.optim.AdamW(network.parameters(), lr=0.003, weight_decay=0.02)
        best = (float('inf'), 0)
        for epoch in range(1, 181):
            optimizer.zero_grad()
            loss, _ = loss_and_output(network, *train, penalty)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                _, pred = loss_and_output(network, *valid, penalty)
                error = (((pred[valid_60, MAIN].clip(40, 400) - valid[3][valid_60, MAIN]) ** 2).mean().sqrt().item())
            if error < best[0] - 0.0001:
                best = error, epoch
            if epoch - best[1] >= 25:
                break
        trials.append({'width':width, 'magnitude_weight':penalty, 'rmse':best[0], 'epochs':best[1]})
    best = min(trials, key=lambda trial: trial['rmse'])
    full = np.concatenate([fit_indices, valid_indices])
    scaler = StandardScaler().fit(cohort.x[full])
    train = terms(full, anchors[0], scaler)
    x_eval = torch.tensor(scaler.transform(x_eval), dtype=torch.float32)
    forecasts = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        network = nn.Sequential(nn.Linear(train[0].shape[1], best['width']), nn.SiLU(), nn.Linear(best['width'], 3))
        optimizer = torch.optim.AdamW(network.parameters(), lr=0.003, weight_decay=0.02)
        for _ in range(best['epochs']):
            optimizer.zero_grad()
            loss, _ = loss_and_output(network, *train, best['magnitude_weight'])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            controls = torch.tanh(network(x_eval)).numpy()
            forecasts.append(anchors[1] + CURVE_SCALE * (eval_basis * controls[:, None, :]).sum(-1))
    return np.mean(forecasts, axis=0).clip(40, 400), {'best':best, 'trials':trials, 'curvature_weight':curvature}


def catboost_fit(cohort, fit, valid, x_eval, eval_anchor):
    forecasts, validation, log = [], [], []
    for h in range(len(HORIZONS)):
        train = fit[cohort.mask[fit, h]]
        held = valid[cohort.mask[valid, h]]
        delta = cohort.y[:, h] - cohort.anchor[:, h]
        trials = []
        for depth, rate in product((4, 6), (0.03, 0.08)):
            options = dict(depth=depth, learning_rate=rate, random_seed=0, thread_count=1,
                           verbose=False, allow_writing_files=False, loss_function='RMSE')
            model = CatBoostRegressor(iterations=500, **options)
            model.fit(cohort.x[train], delta[train], eval_set=(cohort.x[held], delta[held]), early_stopping_rounds=30)
            pred = (model.predict(cohort.x[valid]) + cohort.anchor[valid, h]).clip(40, 400)
            observed = cohort.mask[valid, h]
            rmse = np.sqrt(np.mean((pred[observed] - cohort.y[held, h]) ** 2))
            trials.append((float(rmse), model.tree_count_, options, pred))
        error, iterations, options, pred_valid = min(trials, key=lambda result: result[0])
        indices = np.concatenate([train, held])
        model = CatBoostRegressor(iterations=iterations, **options).fit(cohort.x[indices], delta[indices])
        forecasts.append((model.predict(x_eval) + eval_anchor[:, h]).clip(40, 400))
        validation.append(pred_valid)
        log.append({'horizon':int(HORIZONS[h]), 'validation_rmse':error, 'iterations':iterations,
                    'depth':options['depth'], 'rate':options['learning_rate']})
    return np.column_stack(forecasts), np.column_stack(validation), log


def make_predictions(source, dev, target, test):
    split = GroupShuffleSplit(n_splits=1, test_size=0.22, random_state=451)
    learn, hold = next(split.split(dev, groups=source.people[dev]))
    fit, valid = dev[learn], dev[hold]
    fit_ode, fit_choices = crossfit_anchor(source, fit)
    full_ode, full_choices = crossfit_anchor(source, np.concatenate([fit, valid]))
    val_id, test_id = (anchor_choice(source, indices) for indices in (fit, dev))
    val_ode = source.ode[valid, val_id]
    test_ode = target.ode[test, test_id]
    test_glucose = target.anchor[test]
    x_test, basis = target.x[test], target.basis[test]
    predictions = {'ode':test_ode.clip(40, 400), 'persistence':test_glucose.clip(40, 400)}
    model_log = {'fit_people':len(np.unique(source.people[fit])), 'validation_people':len(np.unique(source.people[valid])),
                 'anchor_oof_fit':fit_choices, 'anchor_oof_full':full_choices,
                 'ode_validation':ODE_GRID[val_id], 'ode_final':ODE_GRID[test_id]}
    for name, anchor_fit, anchor_val, anchor_full, anchor_test, curvature in (
        ('modified_ode', fit_ode, val_ode, full_ode, test_ode, 0.03),
        ('without_curvature', fit_ode, val_ode, full_ode, test_ode, 0.0),
        ('direct_network', source.anchor[fit], source.anchor[valid],
         source.anchor[np.concatenate([fit, valid])], test_glucose, 0.03),
    ):
        predictions[name], model_log[name] = correction_fit(source, fit, valid, anchor_fit, anchor_val,
                                                              (anchor_full, anchor_test), x_test, basis, curvature)
    cat, cat_val, model_log['catboost'] = catboost_fit(source, fit, valid, x_test, test_glucose)
    predictions['catboost'] = cat
    measured = source.mask[valid, MAIN]
    ode_correction = val_ode[measured, MAIN].clip(40, 400) - cat_val[measured, MAIN]
    cat_residual = source.y[valid[measured], MAIN] - cat_val[measured, MAIN]
    weight = float(np.clip(np.dot(ode_correction, cat_residual) / max(1e-12, np.dot(ode_correction, ode_correction)), 0, 1))
    predictions['blend'] = weight * predictions['ode'] + (1 - weight) * cat
    model_log['blend_ode_weight'] = weight
    assert all(np.isfinite(values).all() for values in predictions.values())
    return predictions, model_log


def summarize(cohort, predictions, subset):
    summaries = {}
    for h, minutes in enumerate(HORIZONS):
        observed = cohort.mask[:, h] & subset
        y = cohort.y[observed, h]
        people, idx = np.unique(cohort.people[observed], return_inverse=True)
        count = np.bincount(idx)
        sample = np.random.default_rng(451).integers(0, len(count), (5000, len(count)))
        errors = {key:values[observed, h] - y for key, values in predictions.items() if np.isfinite(values[observed, h]).all()}
        sums = {key:np.bincount(idx, weights=err ** 2) for key, err in errors.items()}
        rms = {key:np.sqrt(se / count) for key, se in sums.items()}
        metrics = {key:{'rmse':float(np.sqrt(np.mean(err ** 2))), 'mae':float(np.mean(np.abs(err))),
                        'person_weighted_rmse':float(rms[key].mean())} for key, err in errors.items()}
        deltas = {}
        for key, se in sums.items():
            if key == 'modified_ode':
                continue
            mod = sums['modified_ode']
            differences = np.sqrt(mod[sample].sum(1) / count[sample].sum(1)) - np.sqrt(se[sample].sum(1) / count[sample].sum(1))
            person_delta = rms['modified_ode'] - rms[key]
            deltas[key] = {'difference':metrics['modified_ode']['rmse']-metrics[key]['rmse'],
                           'ci95':np.quantile(differences, (0.025,0.975)).tolist(),
                           'person_weighted_difference':float(person_delta.mean()),
                           'person_weighted_ci95':np.quantile(person_delta[sample].mean(1), (0.025,0.975)).tolist(),
                           'people_improved':int((person_delta < 0).sum())}
        summaries[str(minutes)] = {'windows':len(y), 'people':len(people), 'metrics':metrics, 'deltas':deltas}
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('pipeline', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--previous-training', type=Path)
    parser.add_argument('--only-shanghai', action='store_true', help='Refresh Shanghai rows in an existing full result')
    args = parser.parse_args()
    sys.path.insert(0, str(args.pipeline.resolve() / 'src'))
    import dataset
    import physio
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output/'results.json'
    if args.only_shanghai:
        existing = json.loads(destination.read_text(encoding='utf-8'))
        labels = ('ShanghaiT2DM',)
        logs, results = existing['model_selection'], existing['cohorts']
    else:
        cg, cg_windows = load_cohort(dataset, physio, 'cg_temporal')
        labels = ('CGMacros', 'BIG IDEAs', 'ShanghaiT2DM')
        logs, results = {}, {}
    for label in labels:
        if label == 'CGMacros':
            source, target = cg, cg
            folds = [(str(fold), *dataset.scenario_s1(cg_windows, fold)) for fold in range(5)]
        elif label == 'BIG IDEAs':
            source, (target, _) = cg, load_cohort(dataset, physio, 'bi_temporal')
            folds = [('bi', np.arange(len(source.people)), np.arange(len(target.people)))]
        else:
            source, _ = load_cohort(dataset, physio, 'cgmacros', libre=True)
            target, target_windows = load_cohort(dataset, physio, 'shanghai', libre=True)
            folds = [('sh', np.arange(len(source.people)), np.arange(len(target.people)))]
        combined = {}
        for fold, dev, test in folds:
            if label == 'CGMacros':
                assert set(source.people[dev]).isdisjoint(target.people[test])
            values, logs[fold] = make_predictions(source, dev, target, test)
            if args.previous_training:
                record = json.loads((args.previous_training/f'{fold}_full.json').read_text(encoding='utf-8'))
                previous = np.asarray(record['forecast'])
                assert record['variant'] == 'full' and record['fold'] == fold and len(previous) == len(test)
                values['previous_hybrid'] = np.full((len(test), len(HORIZONS)), np.nan)
                values['previous_hybrid'][:, MAIN] = previous
            for key, pred in values.items():
                if key not in combined:
                    combined[key] = np.full_like(target.y, np.nan, dtype=float)
                combined[key][test] = pred
            print(f'{label} / {fold}: {len(dev)} development, {len(test)} evaluation', flush=True)
        results[label] = summarize(target, combined, np.ones(len(target.people), dtype=bool))
        if label == 'ShanghaiT2DM':
            assert target.insulin.any() and (~target.insulin).any()
            complete = target_windows.meta.macro_complete.to_numpy(dtype=bool)
            for sub, selection in [('insulin', target.insulin), ('no_insulin', ~target.insulin),
                                   ('macro_complete', complete), ('macro_complete_insulin', complete & target.insulin),
                                   ('macro_complete_no_insulin', complete & ~target.insulin)]:
                results[f'{label} {sub}'] = summarize(target, combined, selection)
        print(label, {k:round(v['rmse'], 2) for k, v in results[label]['60']['metrics'].items()}, flush=True)
    output = dict(horizons=HORIZONS.tolist(), model_selection=logs, cohorts=results)
    pending = destination.with_suffix('.tmp')
    pending.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    pending.replace(destination)


if __name__ == '__main__':
    main()
