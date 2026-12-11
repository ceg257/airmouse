"""Causal 205-D fused pair features, matched to the archived training protocol.
Raw input is ADC counts, filtered input is the existing causal notch output.
Sample times within each packet are stamp-(11-i)/500; stamp is sample-clock seconds.
No model scaling is applied here: the packaged training scaler handles the vector.
"""
import numpy as np
from scipy.signal import butter, sosfilt

TICK = .024
FRAME_TICKS = np.arange(-30, 19)
EXTRA_TICKS = 13
BANDS_HZ = ((20, 43), (60, 95), (105, 180), (185, 235))


def motif_summary(band_trace):
    """Describe a repeated multi-band, multi-channel motif across causal lags."""
    flat = band_trace.reshape(len(band_trace), -1)
    energy = band_trace[:, :3].mean(axis=(1, 2))
    level = max(float(np.quantile(energy[:31], .90)), .1)
    relative = energy / level
    unit = flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), .1)
    peak_depth = float(np.max(relative[:31]))
    similarities = []
    for lag_min, lag_max in ((3, 5), (6, 8), (9, 12), (13, 18)):
        ranked = []
        for lag in range(lag_min, lag_max + 1):
            earlier = np.arange(min(31, len(relative) - lag))
            later = earlier + lag
            valley = np.min(np.lib.stride_tricks.sliding_window_view(relative, lag + 1), axis=1)[earlier]
            same = np.sum(unit[earlier] * unit[later], axis=1)
            prominence = np.maximum(np.minimum(relative[earlier], relative[later]) - valley, 0.)
            strength = prominence * same
            best = int(np.argmax(strength))
            ranked.append((strength[best], same[best], valley[best],
                           relative[earlier[best]], relative[later[best]]))
        similarities.extend(max(ranked, key=lambda row: row[0]))
    spectral_shape = band_trace.mean(axis=1)
    spectral_bins = np.array([x.mean(axis=0) for x in np.array_split(spectral_shape, 7)])
    spectral_peaks = np.array([x.max(axis=0) for x in np.array_split(spectral_shape, 5)])
    spatial_energy = band_trace.mean(axis=2)
    spatial_bins = np.array([x.mean(axis=0) for x in np.array_split(spatial_energy, 6)])
    return np.r_[peak_depth, similarities, spectral_bins.ravel(),
                 spectral_peaks.ravel(), spatial_bins.ravel()]

def envelope_summary(sequence, strength, auxiliary, ticks):
    size = 31 + ticks
    stop = EXTRA_TICKS + size
    seq = sequence[EXTRA_TICKS:stop]
    envelope = strength[EXTRA_TICKS:stop]
    since = FRAME_TICKS[:size]
    score = auxiliary[EXTRA_TICKS:stop]
    first_peak = int(np.argmax(envelope[since <= 0]))
    peak = int(np.argmax(envelope))
    previous = np.maximum(envelope[:31], 0.)
    later = envelope[31:]
    # Compare the second rise against the first contraction after quiet scaling,
    # retaining the spatial similarity and depth of the intervening valley.
    strongest = [0., 0., 0., 0., 0.]
    best = -1.
    for end in range(max(first_peak + 5, 26), size):
        valley = first_peak + 1 + int(np.argmin(envelope[first_peak + 1:end - 1]))
        first_shape = seq[first_peak, :6]
        second_shape = seq[end, :6]
        similarity = float(first_shape @ second_shape) / max(
            float(np.linalg.norm(first_shape) * np.linalg.norm(second_shape)), .001
        )
        new_rise = (envelope[end] - envelope[valley]) / max(envelope[first_peak], .15)
        ratio = envelope[end] / max(envelope[first_peak], .15)
        depth = envelope[valley] / max(envelope[first_peak], .15)
        slope = envelope[end] - envelope[end - 2]
        rank = new_rise * similarity * max(1. - depth, 0.)
        if rank > best:
            best = rank
            strongest = [new_rise, ratio, depth, similarity, slope]
    rise = np.maximum(np.diff(envelope), 0.)
    summary = np.array([
        since[first_peak] * TICK, since[peak] * TICK,
        float(np.mean(previous[-5:])), float(np.mean(later)),
        float(np.max(later)), float(envelope[-1]),
        float(np.mean(envelope > .40)), float(np.mean(later > .40)),
        float(np.argmax(later)) / len(later), float(np.mean(rise)), float(np.max(rise)),
        *strongest,
    ])
    # Ordered sequential bins expose recovery and renewed activity without
    # passing wearer identity, absolute EMG gain or any guide-cue timestamps.
    snippets = np.array([part.mean(0) for part in np.array_split(seq, 9)]).ravel()
    aux = np.concatenate([part.mean(0) for part in np.array_split(score, 6)])
    return np.concatenate((summary, snippets, aux))


class PairFeatures:
    """Keep four seconds of causal sample/packet observations; new instance resets."""

    def __init__(self):
        self.sos = [butter(2, band, fs=500, btype="bandpass", output="sos") for band in BANDS_HZ]
        self.states = [np.zeros((len(s), 2, 9)) for s in self.sos]
        self.sample_t = np.empty(0)
        self.bands = np.empty((0, 9, 4))
        self.packet_t = np.empty(0)
        self.rms = np.empty((0, 9))
        self.filtered_tail = np.empty((0, 9))
        self.band_tail = np.empty((0, 9, 4))
        self.previous = None

    def push(self, raw, filtered, stamp):
        raw = np.asarray(raw, dtype=np.float64)
        filtered = np.asarray(filtered, dtype=np.float64)
        if raw.shape != (12, 9) or filtered.shape != (12, 9):
            raise ValueError("Expected two [12, 9] EMG packets")
        if not np.isfinite(raw).all() or not np.isfinite(filtered).all() or not np.isfinite(stamp):
            raise ValueError("Nonfinite EMG packet")
        if len(self.packet_t) and stamp <= self.packet_t[-1]:
            raise ValueError("Sample clock must increase")

        result = []
        for i, sos in enumerate(self.sos):
            y, self.states[i] = sosfilt(sos, raw, axis=0, zi=self.states[i])
            result.append(y * y)
        powers = np.stack(result, axis=-1)
        history = np.concatenate((self.band_tail, powers))
        envelopes = np.array([
            np.sqrt(history[max(0, i - 11):i + 1].mean(0))
            for i in range(len(self.band_tail), len(history))
        ])
        self.band_tail = history[-11:]
        prior = filtered[:1] if self.previous is None else self.previous[None]
        diff = np.diff(np.concatenate((prior, filtered)), axis=0)
        self.previous = filtered[-1].copy()
        energy = np.concatenate((self.filtered_tail, diff * diff))
        rms = np.sqrt(energy[-24:].mean(0))
        self.filtered_tail = energy[-23:]
        times = float(stamp) - (11 - np.arange(12)) / 500.
        self.sample_t = np.concatenate((self.sample_t, times))[-2004:]
        self.bands = np.concatenate((self.bands, envelopes))[-2004:]
        self.packet_t = np.r_[self.packet_t, stamp][-167:]
        self.rms = np.concatenate((self.rms, rms[None]))[-167:]

    def vector(self, anchor, delay_ticks, auxiliary_times, auxiliary_values):
        if delay_ticks not in (6, 8, 10, 12, 14):
            raise ValueError("Unsupported decision delay")
        pt, st = self.packet_t, self.sample_t
        end = anchor + delay_ticks * TICK
        if not len(pt) or pt[-1] + 1e-6 < end or not len(auxiliary_times):
            return None
        # Never substitute a retained first observation for missing prior context.
        baseline_range = (anchor - 1.58, anchor - .78)
        if pt[0] > baseline_range[0] or st[0] > baseline_range[0]:
            return None
        a, b = np.searchsorted(pt, baseline_range)
        quiet = self.rms[a:b]
        if len(quiet) < 6:
            return None
        context = np.arange(-43, delay_ticks + 1)
        slots = np.searchsorted(pt, anchor + context * TICK + 1e-6, side="right") - 1
        if slots[EXTRA_TICKS] < 0:
            return None
        slots = np.maximum(slots, 0)
        normal = np.maximum(self.rms[slots] / np.maximum(np.median(quiet, axis=0), 3.) - 1., 0.)
        activity = normal[(context >= -30) & (context <= 0)]
        order = np.argsort(-np.percentile(activity, 85, axis=0))
        ordered = normal[:, order]
        divisor = max(float(np.percentile(activity[:, order[:3]].mean(1), 92)), 1.)
        strength = ordered[:, :3].mean(1) / divisor
        body = np.log1p(ordered / divisor)
        contrast = ordered[:, 0] / np.maximum(ordered[:, :3].sum(1), 1.)
        seq = np.column_stack((body[:, :6], np.log1p(strength), contrast))
        at = np.asarray(auxiliary_times, dtype=np.float64)
        av = np.asarray(auxiliary_values, dtype=np.float64)
        if av.shape != (len(at), 3):
            raise ValueError("Auxiliary values must be [N,3] q_index,p_index,max_q_other")
        ix = np.searchsorted(at, pt[slots] + .00001, side="right") - 1
        auxiliary = av[np.maximum(ix, 0)] * (ix >= 0)[:, None]
        fused = envelope_summary(seq, strength, auxiliary, delay_ticks)

        qa, qb = np.searchsorted(st, baseline_range)
        ticks = np.arange(-30, delay_ticks + 1)
        query = np.searchsorted(st, anchor + ticks * TICK + 1e-6, side="right") - 1
        if query[0] < 0 or qb <= qa:
            return None
        baseline = np.maximum(np.median(self.bands[qa:qb], axis=0), 1.)
        normalized = np.log1p(np.maximum(self.bands[query] / baseline - 1., 0.))
        score = np.quantile(normalized.mean(2)[:31], .85, axis=0)
        order = np.argsort(-score)[:5]
        vector = np.r_[motif_summary(normalized[:, order]), fused].astype(np.float64)
        return vector if vector.shape == (205,) and np.isfinite(vector).all() else None

