"""
Branch 3: Constrained Fractional Personalized PageRank (PPR) Filter
====================================================================
Data-invariant implementation using TensorFlow.
Operates on spatial (graph) dimension using random walk diffusion.

Input:  X ∈ R^(N × T)  where N = num_nodes, T = num_timesteps
        adj_matrix ∈ R^(N × N)  (sparse or dense, weighted)
Output: X_tilde_ppr ∈ R^(N × T)  (same dimensions, spatially diffused)

Key features:
- Random walk matrix and symmetrized spectral decomposition
- Constrained parameters: α ∈ (0,1) (sigmoid), γ₂ ∈ (0,1) (sigmoid)
- Fractional power of random walk spectrum
- Balance between local identity (α·I) and neighbor diffusion
- Configurable T (default=12)
- Data-invariant: auto-detects N from input
"""

import tensorflow as tf
import numpy as np


class PPRFilter(tf.keras.layers.Layer):
    """
    Constrained fractional PPR filter for adaptive spatial diffusion.

    Parameters:
    -----------
    num_nodes : int
        Number of sensors/nodes (N). Auto-detected from input if None.
    num_timesteps : int
        Length of time window (T). Default=12.
    init_alpha_tilde : float
        Initial raw value for α (before sigmoid). Default=0.0.
    init_gamma2_tilde : float
        Initial raw value for γ₂ (before sigmoid). Default=0.0.
    gradient_clip : float
        Gradient clipping threshold. Default=5.0.
    """

    def __init__(self, num_nodes=None, num_timesteps=12,
                 init_alpha_tilde=0.0, init_gamma2_tilde=0.0,
                 gradient_clip=5.0, **kwargs):
        super(PPRFilter, self).__init__(**kwargs)

        self.num_nodes = num_nodes
        self.T = num_timesteps
        self.init_alpha_tilde = init_alpha_tilde
        self.init_gamma2_tilde = init_gamma2_tilde
        self.gradient_clip = gradient_clip

    def build(self, input_shape):
        """Create learnable constrained parameters."""
        if self.num_nodes is None:
            self.num_nodes = int(input_shape[1])

        # Raw unconstrained parameters
        self.alpha_tilde = self.add_weight(
            name='alpha_tilde',
            shape=(),
            initializer=tf.keras.initializers.Constant(self.init_alpha_tilde),
            trainable=True
        )

        self.gamma2_tilde = self.add_weight(
            name='gamma2_tilde',
            shape=(),
            initializer=tf.keras.initializers.Constant(self.init_gamma2_tilde),
            trainable=True
        )

        super(PPRFilter, self).build(input_shape)

    def _constrain_parameters(self):
        """
        Apply constraints to raw parameters.
        α = σ(α̃) ∈ (0,1)  — teleport probability
        γ₂ = σ(γ̃₂) ∈ (0,1) — fractional power
        """
        alpha = tf.nn.sigmoid(self.alpha_tilde)
        gamma2 = tf.nn.sigmoid(self.gamma2_tilde)

        return alpha, gamma2

    def _build_random_walk(self, adj_matrix):
        """
        Build random walk matrix P = D^{-1} A.
        Also build symmetrized version P̃ = D^{-1/2} A D^{-1/2}.
        """
        N = self.num_nodes

        # Degree: D = diag(sum_j A_ij)
        degrees = tf.reduce_sum(adj_matrix, axis=1)  # (N,)
        degrees_inv = tf.pow(degrees + 1e-10, -1.0)

        # D^{-1} A
        D_inv = tf.linalg.diag(degrees_inv)
        P = tf.matmul(D_inv, adj_matrix)

        # Symmetrized: D^{-1/2} A D^{-1/2}
        degrees_inv_sqrt = tf.pow(degrees + 1e-10, -0.5)
        D_inv_sqrt = tf.linalg.diag(degrees_inv_sqrt)
        P_tilde = tf.matmul(tf.matmul(D_inv_sqrt, adj_matrix), D_inv_sqrt)

        return P, P_tilde

    def _spectral_decompose(self, matrix):
        """
        Eigendecomposition of symmetric matrix.
        Returns: eigenvalues (N,), eigenvectors (N, N)
        """
        eigenvalues, eigenvectors = tf.linalg.eigh(matrix)
        return eigenvalues, eigenvectors

    def _build_fractional_ppr(self, P_tilde, alpha, gamma2):
        """
        Build fractional PPR filter matrix:
        H_PPR = α·I + (1-α)·P^{(γ₂)}

        where P^{(γ₂)} = U · |M|^{γ₂} · U^T  (spectral definition)
        """
        N = self.num_nodes

        # Spectral decomposition of P̃
        eigenvalues, U = self._spectral_decompose(P_tilde)

        # |μ_m|^{γ₂} for each eigenvalue (take absolute value, then power)
        abs_eigenvalues = tf.abs(eigenvalues)
        powered_eigenvalues = tf.pow(abs_eigenvalues + 1e-10, gamma2)

        # Build P^{(γ₂)} = U · diag(|μ|^{γ₂}) · U^T
        Lambda_gamma = tf.linalg.diag(powered_eigenvalues)
        P_gamma = tf.matmul(tf.matmul(U, Lambda_gamma), U, transpose_b=True)

        # PPR filter: H_PPR = α·I + (1-α)·P^{(γ₂)}
        I = tf.eye(N, dtype=tf.float32)
        H_ppr = alpha * I + (1.0 - alpha) * P_gamma

        return H_ppr

    def call(self, inputs, training=None):
        """
        Forward pass: apply PPR filtering per timestep.

        inputs: tuple (X, adj_matrix)
            X: (batch_size, N, T) — spatio-temporal input
            adj_matrix: (N, N) — graph adjacency (weighted)

        Output: (batch_size, N, T)
        """
        X, adj_matrix = inputs
        batch_size = tf.shape(X)[0]
        N = self.num_nodes
        T = self.T

        # ============================================
        # Step 1: Constrain parameters
        # ============================================
        alpha, gamma2 = self._constrain_parameters()

        # ============================================
        # Step 2: Build random walk matrices
        # ============================================
        P, P_tilde = self._build_random_walk(adj_matrix)

        # ============================================
        # Step 3: Build fractional PPR filter matrix
        # ============================================
        H_ppr = self._build_fractional_ppr(P_tilde, alpha, gamma2)

        # ============================================
        # Step 4: Apply H_PPR per timestep
        # ============================================
        # X̃ = H_PPR · X  over spatial dimension
        X_tilde = tf.einsum('ij,bjt->bit', H_ppr, X)  # (batch, N, T)

        return X_tilde

    def get_config(self):
        config = super(PPRFilter, self).get_config()
        config.update({
            'num_nodes': self.num_nodes,
            'num_timesteps': self.T,
            'init_alpha_tilde': self.init_alpha_tilde,
            'init_gamma2_tilde': self.init_gamma2_tilde,
            'gradient_clip': self.gradient_clip,
        })
        return config


# =============================================================================
# USAGE EXAMPLE
# =============================================================================
if __name__ == "__main__":
    # Test parameters
    batch_size = 4
    N = 5       # 5 nodes (adjustable)
    T = 12      # 12 timesteps (configurable)

    # Random input
    X_test = tf.random.normal([batch_size, N, T])

    # Random adjacency matrix
    adj_test = tf.constant([
        [1.0, 0.5, 0.3, 0.0, 0.0],
        [0.5, 1.0, 0.4, 0.0, 0.0],
        [0.3, 0.4, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.6],
        [0.0, 0.0, 0.0, 0.6, 1.0],
    ], dtype=tf.float32)

    # Create filter
    ppr_filter = PPRFilter(num_nodes=N, num_timesteps=T)

    # Forward pass
    X_filtered = ppr_filter((X_test, adj_test))

    print("=" * 60)
    print("Branch 3: Constrained Fractional PPR Filter")
    print("=" * 60)
    print(f"Input shape:  {X_test.shape}")
    print(f"Output shape: {X_filtered.shape}")
    print(f"Parameters:   {ppr_filter.count_params()}")
    print(f"
Learnable constrained parameters:")
    alpha_val, gamma2_val = ppr_filter._constrain_parameters()
    print(f"  α (teleport prob):    {alpha_val.numpy():.4f}  (sigmoid of {ppr_filter.alpha_tilde.numpy():.4f})")
    print(f"  γ₂ (fractional power): {gamma2_val.numpy():.4f}  (sigmoid of {ppr_filter.gamma2_tilde.numpy():.4f})")
    print(f"
Interpretation:")
    print(f"  Local identity weight:   α = {alpha_val.numpy():.4f} ({alpha_val.numpy()*100:.1f}%)")
    print(f"  Neighbor diffusion weight: (1-α) = {1-alpha_val.numpy():.4f} ({(1-alpha_val.numpy())*100:.1f}%)")
    print("=" * 60)
