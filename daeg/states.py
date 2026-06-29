import torch

class DAEGState:
    """
    Expanded State Manager for ULTRA++.
    Maps current frequency to one of 10 harmonic states.
    """
    # FIX #6 (final): STATE_MAP precisely aligned to Cantor oscillator output.
    # Cantor (n=8) produces 7 unique winning freqs: [0.056, 0.167, 0.278, 0.5, 0.722, 0.833, 0.944]
    # 7 states map 1-to-1 to these freqs. 3 additional states sit at midpoints between
    # adjacent Cantor freqs so nearest-neighbor assigns them when input signal lands there.
    STATE_MAP = {
        "INIT":     0.056,   # → Cantor 0.056
        "LEARN":    0.167,   # → Cantor 0.167
        "CONF":     0.222,   # midpoint(0.167, 0.278) → reachable when near 0.222
        "PRIDE":    0.278,   # → Cantor 0.278
        "OVER":     0.389,   # midpoint(0.278, 0.500)
        "UNCERT":   0.500,   # → Cantor 0.500
        "FOOL":     0.611,   # midpoint(0.500, 0.722)
        "CURIOUS":  0.722,   # → Cantor 0.722
        "SURPRISE": 0.833,   # → Cantor 0.833
        "BALANCE":  0.944,   # → Cantor 0.944
    }

    def __init__(self, theta_pride=0.8, theta_fool=0.3, epsilon_loss=0.01):
        self.theta_pride = theta_pride
        self.theta_fool = theta_fool if False else theta_fool # Fix
        self.theta_fool = theta_fool
        self.epsilon_loss = epsilon_loss
        self.current_state = "BALANCE"

        # R6: State dwell-time scheduling.
        # Prevents rapid INIT ↔ UNCERT oscillation in final training epochs
        # by enforcing a minimum number of steps before a state transition is allowed.
        # min_dwell = phi (≈1.618) rounded up to 2 steps — the smallest meaningful
        # dwell consistent with the Golden Ratio's temporal identity.
        self._dwell_min   = 2          # minimum steps before state can change
        self._dwell_count = 0          # steps spent in current_state
        self._pending_state = None     # state queued but not yet activated

    def update_state_by_frequency(self, current_omega, resonance=None):
        """
        Determines state based on the closest reference frequency.
        R6: enforces minimum dwell-time of 2 steps before any state transition.
        A requested new state is queued as _pending_state; it only becomes
        current_state once the dwell counter reaches min_dwell.
        This eliminates rapid INIT↔UNCERT oscillation in final training epochs.
        """
        # Compute candidate state via nearest-neighbour + resonance secondary
        best_state = "BALANCE"
        min_diff = float('inf')
        for state, freq in self.STATE_MAP.items():
            diff = abs(current_omega - freq)
            if diff < min_diff:
                min_diff = diff
                best_state = state

        if resonance is not None:
            if resonance < 0.4:
                shadow = {"INIT": "CONF", "PRIDE": "OVER", "UNCERT": "FOOL",
                          "LEARN": "CONF", "CURIOUS": "OVER",
                          "BALANCE": "FOOL", "SURPRISE": "OVER"}
                best_state = shadow.get(best_state, best_state)
            elif resonance < 0.7:
                shift = {"BALANCE": "OVER", "INIT": "LEARN"}
                best_state = shift.get(best_state, best_state)

        # R6: dwell-time enforcement
        if best_state != self.current_state:
            # New state requested — queue it and increment dwell in current
            self._pending_state = best_state
            self._dwell_count += 1
            if self._dwell_count >= self._dwell_min:
                # Dwell satisfied — commit the transition
                self.current_state = self._pending_state
                self._pending_state = None
                self._dwell_count = 0
        else:
            # Same state requested — reset dwell counter and clear pending
            self._dwell_count = 0
            self._pending_state = None

        return self.current_state

    def get_state_multiplier(self):
        """
        Adjusts learning intensity based on the current state.
        """
        multipliers = {
            "INIT": 0.8,
            "LEARN": 1.2,
            "CONF": 1.1,
            "PRIDE": 1.3,
            "OVER": 0.7,
            "UNCERT": 0.9,
            "FOOL": 0.5,
            "CURIOUS": 1.4,
            "SURPRISE": 1.5,
            "BALANCE": 1.0
        }
        return multipliers.get(self.current_state, 1.0)
