"""Show the saved Markdown table, or reproduce it from local development artifacts."""
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE = HERE / 'BASELINES.md'
NAMES = {
    'timing': '시간 규칙', 'ridge': 'Ridge', 'random_forest': 'Random Forest',
    'extra_trees': 'Extra Trees', 'tcn': 'TCN', 'fusion': 'RunScope 제안 모델',
}


def evaluate():
    import sys
    import joblib
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(HERE.parent / 'hybrid_v1/src'))
    import evaluate_hybrid as hybrid

    sequences = np.load(hybrid.TCN_DIR / 'artifacts/development_sequences_64.npz')
    components = np.load(hybrid.EXPERIMENT / 'artifacts/development_oof_component_probabilities.npz')
    fusion = np.load(HERE / 'fusion_development_oof.npz')
    y, subjects = sequences['y'], sequences['subjects']
    assert np.array_equal(y, components['truth']) and set(subjects) == set(hybrid.SUBJECTS)
    assert all(np.array_equal(subjects, bundle['subjects']) for bundle in [components, fusion])
    assert np.array_equal(sequences['source_rows'], fusion['source_rows'])
    assert y.shape == (460, 64)
    matched = pd.read_csv(hybrid.BOUNDARY_DIR / 'artifacts/development_matched_strides.csv').iloc[sequences['source_rows']]
    assert np.array_equal(matched.subject.to_numpy(), subjects)
    cols = joblib.load(hybrid.BOUNDARY_DIR / 'artifacts/boundary_regression_v1.joblib')['feature_names']
    rows = []
    for subject in hybrid.SUBJECTS:
        mask = subjects == subject
        train, valid = matched[~mask], matched[mask]
        for name in NAMES:
            if name == 'fusion':
                pred = fusion['predicted'][mask]
            else:
                if name in ['tcn', 'ridge']:
                    probs = components['tcn' if name == 'tcn' else 'boundary'][mask]
                else:
                    if name == 'timing':
                        bounds = hybrid.br.baseline_predict(train, valid)
                    else:
                        model = hybrid.br.make_model(name).set_params(n_jobs=2)
                        model.fit(train[cols].to_numpy(), train[hybrid.br.TARGETS].to_numpy())
                        bounds = model.predict(valid[cols].to_numpy())
                    probs = hybrid.boundary_probabilities(valid, bounds, y.shape[1])
                pred = np.stack([hybrid.tcn.monotonic_decode(np.log(np.clip(p, 1e-8, 1))) for p in probs])
            rows.append(dict(model=name, **hybrid.score(y[mask], pred)))
    mean = pd.DataFrame(rows).groupby('model').mean()
    lines = ['# RunScope 4단계 F1 비교', '', 'Twente 개발 참가자 7명 · 힘판과 연결된 460보폭 · 보폭당 64개 시점 · 참가자 제외 교차검증 후 참가자 동일 가중 평균', '',
             '| 모델 | 착지 | 제동 | 추진 | 회복 | Macro F1 |',
             '|---|---:|---:|---:|---:|---:|']
    for name, label in NAMES.items():
        scores = mean.loc[name, ['landing', 'braking', 'propulsion', 'recovery', 'macro_f1']]
        lines.append('| ' + label + ' | ' + ' | '.join(f'{v:.4f}' for v in scores) + ' |')
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recompute', action='store_true', help='Recompute from local development predictions and refit tree baselines')
    args = parser.parse_args()
    print(evaluate() if args.recompute else TABLE.read_text(encoding='utf-8'), end='')
