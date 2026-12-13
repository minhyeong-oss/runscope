"""Create a label-free decision file first, then score it on matched development strides."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from refine import landing_shift

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SUBJECTS = {'Subj' + s for s in ('05', '06', '07', '08', '09', '10', '12')}
EXP = ROOT / 'experiments'
META = EXP / 'boundary_regression_v1/artifacts/development_matched_strides.csv'
FPS = 33


def decide(v2):
    sys.path.insert(0, str(v2))
    from diagnose import video_shift
    from predict import hybrid, landing_time
    seq = np.load(EXP / 'temporal_tcn_v1/artifacts/development_sequences_64.npz')
    comp = np.load(EXP / 'hybrid_v1/artifacts/development_oof_component_probabilities.npz')
    columns = ['subject', 'side', 'run', 'detected_start_source_time_s', 'detected_stride_duration_s']
    rows = pd.read_csv(META, usecols=columns).iloc[seq['source_rows']]
    assert len(rows) == 460 and rows.index.is_unique and set(rows.subject) == SUBJECTS
    for col, key in [('subject', 'subjects'), ('run', 'runs'), ('side', 'sides')]:
        assert np.array_equal(rows[col], seq[key])
    assert np.array_equal(comp['subjects'], rows.subject)
    names = list(seq['feature_names'])
    clocks, records = {}, []
    x, probs = seq['x'], comp['tcn']
    for i, r in enumerate(rows.itertuples()):
        key = (r.subject, r.run)
        if key not in clocks:
            pose = pd.read_csv(EXP / f'boundary_regression_v1/artifacts/raw_pose/{r.subject}_run{r.run}_side_10s_to_22s_mediapipe.csv',
                               usecols=['source_time_s','fps'])
            clocks[key] = pose.source_time_s.to_numpy()
            assert pose.fps.eq(FPS).all() and np.allclose(np.diff(clocks[key]), 1/FPS)
        clk = clocks[key]
        a, d = r.detected_start_source_time_s, r.detected_stride_duration_s
        grid = np.linspace(max(clk[0], a-.12), min(clk[-1], a+d), x.shape[1])
        base = landing_time(grid, d)
        old = video_shift(grid, x[i], names, probs[i,:,0], base, 1/FPS)
        labels = hybrid.tcn.monotonic_decode(np.log(np.clip(probs[i], 1e-8, 1)))
        shift, reason = landing_shift(grid, x[i], names, labels, base, FPS)
        records.append((r.Index, *key, r.side, base, old, shift, reason))
    return pd.DataFrame(records, columns=['row','subject','run','side','base_s','previous_shift','new_shift','reason'])


def score(pred):
    ref = pd.read_csv(META, usecols=['subject','run','side','detected_start_source_time_s','target_ic_offset_s']).rename_axis('row')
    d = pred.merge(ref, on=['row','subject','run','side'], validate='one_to_one')
    assert len(d) == len(pred)
    gt = d.detected_start_source_time_s + d.target_ic_offset_s
    for key, shift in [('base',0), ('previous',d.previous_shift), ('new',d.new_shift)]:
        d[key+'_error_ms'] = (d.base_s + shift/FPS - gt)*1000
        d[key+'_hit'] = d[key+'_error_ms'].abs() <= 1000/FPS+1e-9
    fixed = pd.read_csv(ROOT/'work/hybrid_v2/development.csv').set_index('subject')
    def summarize(s,g):
        constant = fixed.loc[s, ['base_brake','base_push','recovery']].sum()
        out = dict(subject=s, n=len(g))
        for m in ('base','previous','new'):
            h = g[m+'_hit']
            out[m+'_hits'] = h.sum()
            out[m+'_mae_ms'] = g[m+'_error_ms'].abs().mean()
            out[m+'_landing_f1'] = h.mean()
            out[m+'_mixed'] = (constant+h.mean())/4
            if m != 'base':
                out[m+'_gained'] = (h & ~g.base_hit).sum()
                out[m+'_lost'] = (~h & g.base_hit).sum()
                out[m+'_moved'] = g[m+'_shift'].ne(0).sum()
        assert out['base_hits'] == fixed.at[s,'base_hits'] and out['previous_hits'] == fixed.at[s,'video_hits']
        return out
    return pd.DataFrame([summarize(s,g) for s,g in d.groupby('subject')] + [summarize('pooled',d)])


def plot(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties
    font = Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
    if font.exists():
        plt.rcParams['font.family'] = FontProperties(fname=font).get_name()
    fig, (left,right) = plt.subplots(1,2,figsize=(11,4.5), layout='constrained')
    vals=summary.iloc[:-1]
    x=np.arange(len(vals))
    for name, color, offset, label in [('base','#88979f',-.23,'v2'),('previous','#4c7498',0,'직전 보정'),('new','#087970',.23,'새 보정')]:
        left.bar(x+offset,vals[name+'_landing_f1'],.23,color=color,label=label)
    left.set(xticks=x,xticklabels=vals.subject.str[-2:],ylim=(0,1),title='참가자별 착지 이벤트 F1',xlabel='개발 참가자')
    left.legend()
    right.bar(x-.18,vals.new_gained,.36,color='#087970',label='복구')
    right.bar(x+.18,vals.new_lost,.36,color='#ae6043',label='손실')
    right.set(xticks=x,xticklabels=vals.subject.str[-2:],title='새 보정의 복구·손실 (v2 대비)',xlabel='개발 참가자',ylabel='보폭 수')
    right.legend()
    fig.suptitle('원본 33 Hz · 착지 ±1프레임 · 개발 7명 460보폭')
    fig.savefig(output,dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v2-dir', type=Path, required=True, help='Frozen native v2 directory (read only)')
    args=parser.parse_args()
    decision_path=HERE/'decisions_before_scoring.csv'
    decide(args.v2_dir.resolve()).to_csv(decision_path,index=False)
    summary=score(pd.read_csv(decision_path))
    summary.to_csv(HERE/'development_results.csv',index=False)
    by_runner=summary.iloc[:-1]
    indices=np.random.default_rng(2026).integers(0,len(by_runner),(100000,len(by_runner)))
    for reference in ['base','previous']:
        delta=(by_runner.new_hits-by_runner[reference+'_hits']).to_numpy()[indices].sum(axis=1)/by_runner.n.to_numpy()[indices].sum(axis=1)
        print(reference, '95% CI for new - reference, landing F1:',np.quantile(delta,[.025,.975]))
    print(summary.round(4).to_string(index=False))
    plot(summary,HERE/'development.png')
