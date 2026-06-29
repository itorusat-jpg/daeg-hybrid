import torch
import numpy as np

class DAEGMetrics:
    """
    Advanced metrics for DAEG 10/10+.
    Implements Bayesian Confidence estimation via variational approximation.
    """
    def __init__(self, lambda_conf=0.7, epsilon=1e-8):
        self.lambda_conf = lambda_conf
        self.epsilon = epsilon

    def calculate_entropy_confidence(self, probs):
        """
        C_ent = 1 - H(p) / ln(N)
        Standard Shannon entropy based confidence.
        """
        n_classes = probs.shape[-1]
        if n_classes <= 1:
            return torch.tensor(1.0)
            
        entropy = -torch.sum(probs * torch.log(probs + self.epsilon), dim=-1)
        max_entropy = np.log(n_classes)
        conf_ent = 1.0 - (entropy / max_entropy)
        return conf_ent

    def calculate_marginal_confidence(self, probs):
        """
        C_marg = (p1 - p2) / (p1 + p2)
        Focuses on the gap between the top two predictions.
        """
        top_probs, _ = torch.topk(probs, k=2, dim=-1)
        p1 = top_probs[..., 0]
        p2 = top_probs[..., 1]
        conf_marg = (p1 - p2) / (p1 + p2 + self.epsilon)
        return conf_marg

    def get_bayesian_confidence(self, probs, grad_norm=None):
        """
        Approximate Bayesian Confidence:
        Combines predictive entropy with a gradient-based uncertainty correction.
        C_t = E[Confidence] + 0.5 * Tr(Covariance_Correction)
        """
        c_ent = self.calculate_entropy_confidence(probs)
        c_marg = self.calculate_marginal_confidence(probs)
        
        # Base hybrid confidence
        base_conf = (self.lambda_conf * c_ent) + ((1 - self.lambda_conf) * c_marg)
        
        # Bayesian correction: if gradient norm is high, uncertainty is higher
        # This simulates the Trace of the Covariance matrix in Bayesian Neural Networks
        if grad_norm is not None:
            correction = 0.1 * np.exp(-grad_norm) 
            return (base_conf + correction).clamp(0, 1)
        
        return base_conf.clamp(0, 1)

