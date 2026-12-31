from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

from paths import PREDICTIONS_DIR, REPORTS_DIR, display_path  # noqa: E402

NPZ = PREDICTIONS_DIR / 'holdout_gat_eeg_ecg_s42.npz'
OUT = REPORTS_DIR / 'challenge_score_check_s42.json'
CSV = ROOT / 'results' / 'physionet' / 'scores.csv'
MAX_FPR = 0.05


def main() -> None:
    data = np.load(NPZ, allow_pickle=True)
    prob, outcome = data['prob'].astype(float), data['outcome'].astype(int)
    negatives = np.sort(prob[outcome == 0])[::-1]
    allowed = int(np.floor(MAX_FPR * negatives.size))
    if allowed >= negatives.size:
        raise SystemExit('max FPR admits every negative; rule not applicable')
    threshold = float(negatives[allowed] + 1e-12) if allowed else 1.0
    predicted = prob >= threshold
    tp = int((predicted & (outcome == 1)).sum())
    fp = int((predicted & (outcome == 0)).sum())
    score = tp / int((outcome == 1).sum())
    recorded = None
    if CSV.exists():
        for line in CSV.read_text().splitlines():
            if line.startswith('Challenge Score:'):
                recorded = float(line.split(':')[1])
    payload = {
        'predictions': display_path(NPZ),
        'rule': '>= exact threshold (strictly above the second-highest negative score); highest threshold with FPR <= 0.05',
        'max_fpr': MAX_FPR,
        'n_negative': int(negatives.size),
        'n_positive': int((outcome == 1).sum()),
        'threshold': threshold,
        'threshold_rounded_6dp': round(threshold, 6),
        'tp': tp,
        'fp': fp,
        'fpr': round(fp / negatives.size, 4),
        'challenge_score': round(score, 4),
        'recorded_scores_csv': recorded,
        'matches_recorded': recorded is not None and abs(score - recorded) < 5e-4,
    }
    assert payload['fp'] <= allowed, payload
    assert abs(score - tp / int((outcome == 1).sum())) < 1e-12, payload
    OUT.write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
