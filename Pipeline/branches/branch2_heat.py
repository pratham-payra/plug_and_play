"""
Branch 2: Constrained Fractional Heat Kernel Filter
====================================================
Data-invariant implementation using TensorFlow.
Operates on spatial (graph) dimension using graph Laplacian spectral filtering.

Input:  X ∈ R^(N × T)  where N = num_nodes, T = num_timesteps
        adj_matrix ∈ R^(N × N)  (sparse or dense, weighted)
Output: X_tilde_heat ∈ R^(N × T)  (same dimensions, spatially smoothed)

Key features:
- Graph Laplacian spectral decomposition
- Constrained parameters: θ > 0 (softplus), γ₁ ∈ (0,1) (sigmoid)
- Fractional power of Laplacian for adaptive smoothing
- Configurable T (default=12)
- Data-invariant: auto-detects N from input
"""

import tensorflow as tf
import numpy as np


class HeatKernelFilter(tf.keras.layers.Layer):
    """
    Constrained fractional heat kernel filter for graph spectral smoothing.

    Parameters:
    -----------
    num_nodes : int
        Number of sensors/nodes (N). Auto-detected from input if None.
    num_timesteps : int
        Length of time window (T). Default=12.
    init_theta_tilde : float
        Initial raw value for θ (before softplus). Default=0.0.
    init_gamma1_tilde : float
        Initial raw value for γ₁ (before sigmoid). Default=0.0.
    gradient_clip : float
        Gradient clipping threshold. Default=5.0.
    """

    def __init__(self, num_nodes=None, num_timesteps=12,
                 init_theta_tilde=0.0, init_gamma1_tilde=0.0,
                 gradient_clip=5.0, **kwargs):
        super(HeatKernelFilter, self).__init__(**kwargs)

        self.num_nodes = num_nodes
        self.T = num_timesteps
        self.init_theta_tilde = init_theta_tilde
        self.init_gamma1_tilde = init_gamma1_tilde
        self.gradient_clip = gradient_clip

    def build(self, input_shape):
        """Create learnable constrained parameters."""
        # input_shape: (batch, N, T)
        if self.num_nodes is None:
            self.num_nodes = int(input_shape[1])

        # Raw unconstrained parameters (learned via backprop)
        self.theta_tilde = self.add_weight(
            name='theta_tilde',
            shape=(),
            initializer=tf.keras.initializers.Constant(self.init_theta_tilde),
            trainable=True
        )

        self.gamma1_tilde = self.add_weight(
            name='gamma1_tilde',
            shape=(),
            initializer=tf.keras.initializers.Constant(self.init_gamma1_tilde),
            trainable=True
        )

        super(HeatKernelFilter, self).build(input_shape)

    def _constrain_parameters(self):
        """
        Apply constraints to raw parameters.
        θ = softplus(θ̃) > 0
        γ₁ = σ(γ̃₁) ∈ (0,1)
        """
        # θ = ln(1 + e^{θ̃}) > 0
        theta = tf.nn.softplus(self.theta_tilde)

        # γ₁ = 1 / (1 + e^{-γ̃₁}) ∈ (0,1)
        gamma1 = tf.nn.sigmoid(self.gamma1_tilde)

        return theta, gamma1

    def _build_laplacian(self, adj_matrix):
        """
        Build symmetric normalized graph Laplacian from adjacency matrix.

        adj_matrix: (N, N) — can be dense or sparse
        Returns: L_sym = I - D^{-1/2} A D^{-1/2}
        """
        N = self.num_nodes

        # Degree matrix: D = diag(sum_j A_ij)
        degrees = tf.reduce_sum(adj_matrix, axis=1)  # (N,)

        # Avoid division by zero: add small epsilon
        degrees_inv_sqrt = tf.pow(degrees + 1e-10, -0.5)

        # D^{-1/2} as diagonal matrix
        D_inv_sqrt = tf.linalg.diag(degrees_inv_sqrt)

        # Symmetric normalized Laplacian: L_sym = I - D^{-1/2} A D^{-1/2}
        I = tf.eye(N, dtype=tf.float32)
        L_sym = I - tf.matmul(tf.matmul(D_inv_sqrt, adj_matrix), D_inv_sqrt)

        return L_sym

    def _spectral_decompose(self, matrix):
        """
        Eigendecomposition of symmetric matrix.
        Returns: eigenvalues (N,), eigenvectors (N, N)
        """
        # For small N (< 500), use tf.linalg.eigh (efficient for symmetric)
        eigenvalues, eigenvectors = tf.linalg.eigh(matrix)

        # Ensure non-negative eigenvalues (numerical stability)
        eigenvalues = tf.maximum(eigenvalues, 0.0)

        return eigenvalues, eigenvectors

    def _fractional_power(self, eigenvalues, gamma1):
        """
        Compute Λ^{γ₁} = diag(λ₀^{γ₁}, λ₁^{γ₁}, ..., λ_{N-1}^{γ₁})
        """
        # λ_m^{γ₁} for each eigenvalue
        # Add small epsilon to avoid 0^γ issues
        lambda_gamma = tf.pow(eigenvalues + 1e-10, gamma1)

        return tf.linalg.diag(lambda_gamma)

    def _build_heat_kernel(self, L_sym, theta, gamma1):
        """
        Build heat kernel matrix: H = exp(-θ · L^{γ₁})
        Using spectral decomposition: H = U · exp(-θ · Λ^{γ₁}) · U^T
        """
        # Eigendecomposition of Laplacian
        eigenvalues, U = self._spectral_decompose(L_sym)

        # Fractional power: Λ^{γ₁}
        Lambda_gamma = self._fractional_power(eigenvalues, gamma1)

        # Spectral filter response: exp(-θ · Λ^{γ₁})
        # This is a diagonal matrix
        filter_response = tf.linalg.diag(
            tf.exp(-theta * tf.linalg.diag_part(Lambda_gamma))
        )

        # Reconstruct: H = U · filter_response · U^T
        H = tf.matmul(tf.matmul(U, filter_response), U, transpose_b=True)

        return H

    def call(self, inputs, training=None):
        """
        Forward pass: apply heat kernel filtering per timestep.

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
        theta, gamma1 = self._constrain_parameters()

        # ============================================
        # Step 2: Build graph Laplacian
        # ============================================
        L_sym = self._build_laplacian(adj_matrix)

        # ============================================
        # Step 3: Build heat kernel matrix H
        # ============================================
        H = self._build_heat_kernel(L_sym, theta, gamma1)

        # ============================================
        # Step 4: Apply H per timestep
        # ============================================
        # For each t ∈ {0,...,T-1}: X̃_{:,t} = H · X_{:,t}
        # Vectorized: X̃ = H · X  (matrix mult over spatial dim)
        # H is (N, N), X is (batch, N, T)
        # We need: (batch, N, T) = matmul(H, X) over N dimension

        # Expand H for batch: (1, N, N)
        H_expanded = tf.expand_dims(H, axis=0)

        # Batch matrix multiplication: (batch, N, T) = (1, N, N) @ (batch, N, T)
        # But we need to handle batch properly
        # Alternative: use einsum
        X_tilde = tf.einsum('ij,bjt->bit', H, X)  # (batch, N, T)

        return X_tilde

    def get_config(self):
        config = super(HeatKernelFilter, self).get_config()
        config.update({
            'num_nodes': self.num_nodes,
            'num_timesteps': self.T,
            'init_theta_tilde': self.init_theta_tilde,
            'init_gamma1_tilde': self.init_gamma1_tilde,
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

    # Random adjacency matrix (symmetric, weighted)
    adj_test = tf.constant([
        [1.0, 0.5, 0.3, 0.0, 0.0],
        [0.5, 1.0, 0.4, 0.0, 0.0],
        [0.3, 0.4, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.6],
        [0.0, 0.0, 0.0, 0.6, 1.0],
    ], dtype=tf.float32)

    # Create filter
    heat_filter = HeatKernelFilter(num_nodes=N, num_timesteps=T)

    # Forward pass
    X_filtered = heat_filter((X_test, adj_test))

    print("=" * 60)
    print("Branch 2: Constrained Fractional Heat Kernel Filter")
    print("=" * 60)
    print(f"Input shape:  {X_test.shape}")
    print(f"Output shape: {X_filtered.shape}")
    print(f"Parameters:   {heat_filter.count_params()}")
    print(f"
Learnable constrained parameters:")
    theta_val, gamma1_val = heat_filter._constrain_parameters()
    print(f"  θ (diffusion strength):  {theta_val.numpy():.4f}  (softplus of {heat_filter.theta_tilde.numpy():.4f})")
    print(f"  γ₁ (fractional order):   {gamma1_val.numpy():.4f}  (sigmoid of {heat_filter.gamma1_tilde.numpy():.4f})")
    print(f"
Constraints enforced:")
    print(f"  θ > 0 ?  {theta_val.numpy() > 0}")
    print(f"  γ₁ ∈ (0,1) ?  {0 < gamma1_val.numpy() < 1}")
    print("=" * 60)
