import os, json, math

split_dir = 'dataset_splits'
with open(os.path.join(split_dir, 'split_summary.json')) as f:
    summary = json.load(f)

print('--- Split Summary (Reviewer Rank Check) ---')
all_ok = True
for cat, s in summary.items():
    rank_needed = int(math.ceil(0.95 * (s['calib'] + 1)))
    ok = rank_needed <= s['calib']
    if not ok:
        all_ok = False
    status = 'PASS' if ok else 'FAIL'
    print(f"{cat:25} total={s['total']:4}  calib={s['calib']:3}  rank_needed={rank_needed:3}  [{status}]")

print()
print('All categories mathematically valid for 95% conformal?', all_ok)
