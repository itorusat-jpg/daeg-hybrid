import numpy as np

PHI = (1 + np.sqrt(5)) / 2
PHI_INV = PHI - 1

class Proposition:
    """Represents a logical proposition with Phi-coding."""
    def __init__(self, name, index):
        self.name = name
        self.index = index
        self._negation = None
    
    def __neg__(self):
        if self._negation is None:
            self._negation = Proposition(f"not_{self.name}", self.index)
            self._negation._negation = self
        return self._negation
    
    def __repr__(self):
        return self.name

class PhiLogic:
    """
    Phi-Logic Membrane.
    Instead of True/False, it calculates a Compatibility Coefficient (0.0 to 1.0).
    """
    def __init__(self, max_depth=3):
        self.max_depth = max_depth
        self.propositions = {}
        self.knowledge_base = []
        self.epsilon = 0.01

    def prop(self, name):
        if name not in self.propositions:
            idx = len(self.propositions) + 1
            self.propositions[name] = Proposition(name, idx)
        return self.propositions[name]

    def _fib(self, n):
        # Fast Fibonacci
        a, b = 0, 1
        for _ in range(n):
            a, b = b, a + b
        return a

    def kappa(self, prop, depth=None):
        """
        Phi-coding weight for a proposition.
        Iterative (bottom-up) implementation to avoid RecursionError
        and the circular negation chain in the recursive version.

        Base case (depth=0):
            kappa(P)     = fib(2i - 1)
            kappa(not_P) = fib(2i)
        Recurrence:
            kappa(P, d) = kappa(P, d-1) + kappa(not_P, d-1) * PHI_INV
            kappa(not_P, d) = kappa(not_P, d-1) + kappa(P, d-1) * PHI_INV
        We unroll this iteratively to eliminate all recursion.
        """
        if depth is None:
            depth = self.max_depth

        i = prop.index
        is_negated = prop.name.startswith('not_')

        # Base values at depth=0
        if is_negated:
            pos_val = self._fib(2 * i)        # kappa(not_P, 0)
            neg_val = self._fib(2 * i - 1)   # kappa(P, 0)  — its "negation"
        else:
            pos_val = self._fib(2 * i - 1)   # kappa(P, 0)
            neg_val = self._fib(2 * i)        # kappa(not_P, 0)

        # Iteratively apply recurrence up to requested depth
        for _ in range(depth):
            new_pos = pos_val + neg_val * PHI_INV
            new_neg = neg_val + pos_val * PHI_INV
            pos_val, neg_val = new_pos, new_neg

        return pos_val

    def add_knowledge(self, premises, conclusions):
        """Adds a rule to the knowledge base."""
        self.knowledge_base.append({'p': premises, 'c': conclusions})

    def get_compatibility(self, query_premises, query_conclusions):
        """
        Returns a compatibility coefficient (0.0 to 1.0).
        1.0 = Perfect harmony, 0.0 = Hard contradiction.
        """
        total_p = sum(self.kappa(p) for p in query_premises)
        total_c = sum(self.kappa(c) for c in query_conclusions)
        
        # Theoretical ideal: total_p = PHI * total_c
        ideal = PHI * total_c
        diff = abs(total_p - ideal)
        
        # Compatibility = 1 / (1 + diff). 
        # If diff is 0, compat = 1.0. If diff is huge, compat -> 0.
        compatibility = 1.0 / (1.0 + diff)
        return compatibility

    def get_dynamic_compatibility(self, loss_delta, conf_delta, rhythm):
        """
        R3 FIX: Dynamic Logic Membrane.

        The original get_compatibility() always returned ~0.003 because the two
        hardcoded propositions ('current_input', 'knowledge_base') have fixed
        Fibonacci weights that never change — making compat a constant and
        permanently locking the state to UNCERT.

        This method preserves the full kappa / phi-coding machinery but feeds
        real training dynamics into the proposition indices:

          p_index = 1 + floor(|loss_delta_bin|)     ← responds to loss curvature
          q_index = 1 + floor(|conf_delta_bin|)      ← responds to confidence trend

        Binning maps continuous deltas onto small integer indices [1..4] so the
        Fibonacci weights remain bounded and meaningful. The resulting compat
        reflects whether the current training signal is harmonically compatible
        with the knowledge base — rising loss → higher index → different kappa
        weight → compat shifts, potentially crossing the 0.5 threshold and
        allowing states other than UNCERT to be reached.

        Mathematical structure (kappa formula) is unchanged — only the inputs vary.
        """
        # Map loss_delta into index [1..4]: larger loss increase → higher index
        # Bin edges chosen so normal training dynamics span the full range
        loss_abs = abs(loss_delta)
        if loss_abs < 0.01:
            p_idx = 1   # stable — small loss change
        elif loss_abs < 0.05:
            p_idx = 2   # mild change
        elif loss_abs < 0.20:
            p_idx = 3   # significant change
        else:
            p_idx = 4   # large / spike

        # Map conf_delta into index [1..4]: larger confidence swing → higher index
        conf_abs = abs(conf_delta)
        if conf_abs < 0.02:
            q_idx = 1   # stable confidence
        elif conf_abs < 0.08:
            q_idx = 2
        elif conf_abs < 0.20:
            q_idx = 3
        else:
            q_idx = 4   # large confidence swing

        # Rhythm bias: late in training (high rhythm) shifts p toward harmony
        # by reducing effective p_index slightly — models "settling" behaviour
        if rhythm > 0.7 and p_idx > 1:
            p_idx -= 1

        # Build transient propositions at the dynamic indices
        # (these are not stored in self.propositions — they are ephemeral)
        p_transient = Proposition(f"signal_{p_idx}", p_idx)
        q_transient = Proposition(f"knowledge_{q_idx}", q_idx)

        total_p = self.kappa(p_transient)
        total_q = self.kappa(q_transient)

        ideal  = PHI * total_q
        diff   = abs(total_p - ideal)
        return 1.0 / (1.0 + diff)
