"""Sıralı karar skoru için Macro-F1'i en yükseğe çıkaran iki eşiği bulur.

Eşikler, skorun raporlanacağı veride optimize edilmemelidir. Eğitim içi
çapraz doğrulama tahminleriyle kullanım için bkz. `src/models/evaluation.py`.
"""

import numpy as np

from src import preprocessing as prep

LABELS = list(prep.CLASS_LABELS)


def optimize_thresholds(scores, y):
    order = np.argsort(scores)
    values, cuts = np.unique(scores[order], return_index=True)
    cuts = np.r_[cuts, len(scores)]
    bounds = np.r_[values, np.nextafter(values[-1], np.inf)]
    counts = (y[order, None] == np.asarray(LABELS)).cumsum(axis=0)
    prefix = np.vstack((np.zeros(3, dtype=int), counts))[cuts]
    support = prefix[-1]
    if not np.isfinite(scores).all() or np.any(support == 0):
        raise ValueError("Sonlu skorlar ve üç doğrulama sınıfı gerekli.")
    low = 2 * prefix[:, 0] / (support[0] + cuts)
    high = 2 * (support[2] - prefix[:, 2]) / (support[2] + len(y) - cuts)
    best = -1.0
    for i, start in enumerate(cuts):
        middle = 2 * (prefix[i:, 1] - prefix[i, 1]) / (support[1] + cuts[i:] - start)
        macro = (low[i] + middle + high[i:]) / 3
        left = np.nextafter(bounds[i], -np.inf)
        if i and left <= values[i - 1]:
            macro[0] = -np.inf
        j = i + int(macro.argmax())
        if macro[j - i] > best:
            best = macro[j - i]
            thresholds = [float(left if i == j else bounds[i]), float(bounds[j])]
    return thresholds
