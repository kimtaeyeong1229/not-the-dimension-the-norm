import json, glob, math, sys, statistics as st
root = sys.argv[1]
def acc(v): return v if isinstance(v, (int, float)) else v.get('accuracy')
def ens(o):
    er = o['ensemble_results']
    ks = sorted(er, key=lambda k: int(k))
    return [acc(er[k]) for k in ks], [int(k) for k in ks]
rows = []
for f in sorted(glob.glob(f'{root}/results/main/*/results.json')):
    d = json.load(open(f)); cell = f.split('/')[-2]
    fw, kf = ens(d['fullweight_randopt'])
    arms = {c: ens(d['tinylora_randopt'][c]) for c in d['tinylora_randopt']}
    rows.append((cell, d['population_size'], fw, kf, arms))
print('cells', len(rows))
def tstat(x):
    n = len(x); m = st.mean(x); s = st.stdev(x); se = s / math.sqrt(n)
    return m, m / se, (m - 2.01 * se, m + 2.01 * se)
def sign_p(neg, pos):
    n = neg + pos; k = min(neg, pos)
    return min(1, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
labels = ['K=1 (top-1, no test selection)', 'K=1% of N (10 / 50)', 'K=4% of N (40 / 200)', 'K=5% of N (50 / 250)', 'K=10% of N (100 / 500)']
def report(a_name, b_name, excl_sat=False):
    print(f'\n## {a_name} - {b_name}' + (' (35 non-saturated cells)' if excl_sat else ''))
    for pos in list(range(5)) + ['best']:
        diffs = []
        for cell, N, fw, kf, arms in rows:
            if excl_sat and ('rocstories' in cell or 'uspto' in cell): continue
            A = arms[a_name][0]
            B = fw if b_name == 'FW' else arms[b_name][0]
            if pos == 'best': diffs.append(max(A) - max(B))
            else: diffs.append(A[pos] - B[pos])
        m, t, ci = tstat([x * 100 for x in diffs])
        neg = sum(x < 0 for x in diffs); pos_ = sum(x > 0 for x in diffs); tie = len(diffs) - neg - pos_
        lab = 'best K per arm (paper)' if pos == 'best' else labels[pos]
        print(f'{lab:34s} mean {m:+.2f} pts  t={t:+.2f}  95%CI [{ci[0]:+.2f},{ci[1]:+.2f}]  A<B {neg}  A>B {pos_}  tie {tie}  sign p={sign_p(neg,pos_):.1e}')
report('tiny', 'FW'); report('tiny', 'FW', True); report('ultra_tiny', 'large')
# K values sanity
print('\nK sets:', sorted({tuple(kf) for _, _, _, kf, _ in rows}))
