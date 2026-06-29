import torch
import numpy as np

class PhiEmbedding:
    """
    Implements Phi-Embeddings based on Zeckendorf representation.
    Converts integers into vectors with phi-decay, providing a fractal 
    coordinate system for data.
    """
    def __init__(self, dim=32, phi=1.61803398875):
        self.dim = dim
        self.phi = phi
        self.phi_inv = 1.0 / phi

    def zeckendorf(self, n):
        """
        Convert integer n to Zeckendorf representation.
        Returns a list of bits.
        """
        if n == 0:
            return [0]
        
        fib = [1, 2]
        while fib[-1] <= n:
            fib.append(fib[-1] + fib[-2])
        fib.pop()
        
        bits = [0] * len(fib)
        remaining = n
        for i in range(len(fib) - 1, -1, -1):
            if remaining >= fib[i]:
                bits[i] = 1
                remaining -= fib[i]
        return bits

    def embed(self, n, scale=10.0):
        """
        Convert integer n to a Phi-Embedding vector with scaling.
        """
        bits = self.zeckendorf(n)
        v = torch.zeros(self.dim, dtype=torch.float32)
        
        for k in range(min(self.dim, len(bits))):
            v[k] = bits[k] * (self.phi_inv ** (k + 1))
            
        return v * scale

    def get_distance(self, n1, n2):
        """
        Calculates the Phi-metric distance between two integers.
        """
        bits1 = self.zeckendorf(n1)
        bits2 = self.zeckendorf(n2)
        
        dist = 0.0
        for k in range(self.dim):
            b1 = bits1[k] if k < len(bits1) else 0
            b2 = bits2[k] if k < len(bits2) else 0
            dist += abs(b1 - b2) * (self.phi_inv ** (k + 1))
        return dist
