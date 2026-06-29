import torch
import numpy as np

class PhiOscillator:
    """
    Implements Phi-Oscillators based on the Cantor set.
    Generates a spectrum of frequencies that allow the system 
    to enter resonant states.
    """
    def __init__(self, n_freqs=8, method='orbit'):
        self.n_freqs = n_freqs
        self.phi = (1 + np.sqrt(5)) / 2
        self.frequencies = self._generate_frequencies(method)

    def _generate_frequencies(self, method):
        if method == 'orbit':
            # Golden-ratio orbit on [0,1): phi-irrational rotation
            freqs = []
            omega = 0.5
            for _ in range(self.n_freqs):
                freqs.append(omega)
                omega = (self.phi * omega) % 1
            return np.array(freqs)

        if method == 'cantor':
            # FIX #4: Correct iterative Cantor midpoint construction.
            # Was: `while len(freqs) < self.n_freqs if False else self.n_freqs`
            # Python precedence made that: `while (... < n) if False else n_freqs`
            # → `while n_freqs` → `while 8` → infinite loop.
            # Correct version iteratively subdivides intervals and collects midpoints.
            freqs = [0.5]
            intervals = [(0.0, 1.0)]
            while len(freqs) < self.n_freqs:
                new_intervals = []
                for (lo, hi) in intervals:
                    third = (hi - lo) / 3.0
                    left_hi  = lo + third
                    right_lo = hi - third
                    new_intervals.append((lo, left_hi))
                    new_intervals.append((right_lo, hi))
                    mid = (left_hi + right_lo) / 2.0
                    freqs.append(mid)
                    if len(freqs) >= self.n_freqs:
                        break
                intervals = new_intervals
            return np.array(freqs[:self.n_freqs])

        # Fallback: phi-power orbit
        return np.array([(self.phi ** k * 0.5) % 1 for k in range(self.n_freqs)])

    def get_current_state(self, t, input_signal):
        """
        Returns the current resonance and the dominant frequency.
        """
        # Simplified resonance calculation: 
        # How well the input signal matches the phi-frequencies
        res_scores = []
        for omega in self.frequencies:
            res = np.abs(np.cos(2 * np.pi * omega * t + input_signal))
            res_scores.append(res)
        
        best_idx = np.argmax(res_scores)
        return self.frequencies[best_idx], res_scores[best_idx]

# Fixing a small bug in the generator to ensure it's clean
def generate_phi_frequencies(N):
    phi = (1 + np.sqrt(5)) / 2
    return np.array([(phi**k * 0.5) % 1 for k in range(N)])
