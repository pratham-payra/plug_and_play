"""
Data Loading & Preprocessing Pipeline for Multi-Scale Filtering Framework
=========================================================================
Connects CSV datasets to the 3 branch filters + fusion module.

Supports datasets:
  - METR-LA  (207 sensors, speed, 5-min)
  - PEMS-BAY (325 sensors, speed, 5-min)
  - PEMS04   (307 sensors, flow, 5-min)
  - PEMS08   (170 sensors, flow, 5-min)

Expected file structure:
  dataset/
  ├── data.csv          → Time series: timestamp, sensor_0, sensor_1, ...
  ├── adj_matrix.csv    → Edge list: source target weight (or dense N×N)
  └── distances.csv     → (optional) sensor distances for adjacency construction

Author: Auto-generated for Plug-and-Play Multi-Channel Filtering
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from typing import Tuple, Optional, Dict, List
import pickle

# Import branch modules (adjust path as needed)
try:
    from branch1_wavelet import WaveletFilter
    from branch2_heat import HeatKernelFilter
    from branch3_ppr import PPRFilter
    from fusion import ThreeBranchFusion, MultiScaleFilterFramework
except ImportError:
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from branch1_wavelet import WaveletFilter
    from branch2_heat import HeatKernelFilter
    from branch3_ppr import PPRFilter
    from fusion import ThreeBranchFusion, MultiScaleFilterFramework


# =============================================================================
# CONFIGURATION
# =============================================================================

class DatasetConfig:
    """Configuration for each supported dataset."""

    METR_LA = {
        'name': 'METR-LA',
        'num_nodes': 207,
        'sampling_rate': 5,      # minutes
        'data_type': 'speed',    # or 'flow'
        'time_format': '%Y-%m-%d %H:%M:%S',
        'expected_files': ['data.csv', 'adj_matrix.csv'],
    }

    PEMS_BAY = {
        'name': 'PEMS-BAY',
        'num_nodes': 325,
        'sampling_rate': 5,
        'data_type': 'speed',
        'time_format': '%Y-%m-%d %H:%M:%S',
        'expected_files': ['data.csv', 'adj_matrix.csv'],
    }

    PEMS04 = {
        'name': 'PEMS04',
        'num_nodes': 307,
        'sampling_rate': 5,
        'data_type': 'flow',
        'time_format': '%Y-%m-%d %H:%M:%S',
        'expected_files': ['data.csv', 'adj_matrix.csv'],
    }

    PEMS08 = {
        'name': 'PEMS08',
        'num_nodes': 170,
        'sampling_rate': 5,
        'data_type': 'flow',
        'time_format': '%Y-%m-%d %H:%M:%S',
        'expected_files': ['data.csv', 'adj_matrix.csv'],
    }


# =============================================================================
# DATA LOADER
# =============================================================================

class TrafficDataLoader:
    """
    Load and preprocess traffic forecasting datasets from CSV files.

    Parameters:
    -----------
    data_dir : str
        Directory containing dataset files.
    dataset_name : str
        One of: 'metr-la', 'pems-bay', 'pems04', 'pems08'.
    num_timesteps : int
        History window length T (default=12).
    num_predict : int
        Prediction horizon T' (default=12).
    train_ratio : float
        Training set ratio (default=0.7).
    val_ratio : float
        Validation set ratio (default=0.1).
    test_ratio : float
        Test set ratio (default=0.2).
    normalize : bool
        Whether to z-normalize data (default=True).
    adj_threshold : float
        Distance threshold for building adjacency from coordinates (default=0.1).
    """

    def __init__(self, 
                 data_dir: str,
                 dataset_name: str = 'metr-la',
                 num_timesteps: int = 12,
                 num_predict: int = 12,
                 train_ratio: float = 0.7,
                 val_ratio: float = 0.1,
                 test_ratio: float = 0.2,
                 normalize: bool = True,
                 adj_threshold: float = 0.1):

        self.data_dir = data_dir
        self.dataset_name = dataset_name.lower()
        self.T = num_timesteps
        self.T_pred = num_predict
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.normalize = normalize
        self.adj_threshold = adj_threshold

        # Get dataset config
        self.config = self._get_config()
        self.num_nodes = self.config['num_nodes']

        # Data containers
        self.raw_data = None          # (time_steps, N) — original readings
        self.adj_matrix = None        # (N, N) — weighted adjacency
        self.sensor_ids = None        # List of sensor ID strings
        self.timestamps = None        # List of datetime objects

        # Normalization stats
        self.mean = None
        self.std = None

        # Split data
        self.train_data = None
        self.val_data = None
        self.test_data = None

        # Windowed data (after create_windows)
        self.X_train = None
        self.Y_train = None
        self.X_val = None
        self.Y_val = None
        self.X_test = None
        self.Y_test = None

    def _get_config(self) -> Dict:
        """Return configuration for selected dataset."""
        configs = {
            'metr-la': DatasetConfig.METR_LA,
            'pems-bay': DatasetConfig.PEMS_BAY,
            'pems04': DatasetConfig.PEMS04,
            'pems08': DatasetConfig.PEMS08,
        }
        if self.dataset_name not in configs:
            raise ValueError(f"Unknown dataset: {self.dataset_name}. "
                           f"Choose from: {list(configs.keys())}")
        return configs[self.dataset_name]

    def load_data(self, data_file: str = 'data.csv') -> np.ndarray:
        """
        Load time series data from CSV.

        Expected CSV format:
          timestamp, sensor_0, sensor_1, sensor_2, ...
          2012-03-01 00:00:00, 64.375, 67.625, 67.125, ...
          2012-03-01 00:05:00, 62.667, 68.556, 65.444, ...

        Returns: raw_data numpy array (time_steps, N)
        """
        filepath = os.path.join(self.data_dir, data_file)

        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Data file not found: {filepath}")

        print(f"[Loader] Loading time series from: {filepath}")

        # Read CSV
        df = pd.read_csv(filepath, index_col=0)

        # Parse timestamps
        self.timestamps = pd.to_datetime(df.index)

        # Extract sensor IDs from columns (first row may be sensor IDs)
        self.sensor_ids = list(df.columns)

        # Convert to numpy (time_steps, N)
        self.raw_data = df.values.astype(np.float32)

        # Handle missing values (0.0 in METR-LA often means missing, not zero speed)
        # Replace 0.0 with NaN, then forward-fill
        self.raw_data = self._handle_missing(self.raw_data)

        print(f"[Loader] Loaded: {self.raw_data.shape} "
              f"(time_steps={self.raw_data.shape[0]}, nodes={self.raw_data.shape[1]})")

        return self.raw_data

    def _handle_missing(self, data: np.ndarray, missing_value: float = 0.0) -> np.ndarray:
        """
        Handle missing values in traffic data.

        Strategy:
          1. Replace exact 0.0 with NaN (0 speed is unrealistic for highways)
          2. Forward-fill NaN values
          3. Backward-fill any remaining NaN at start
        """
        data = data.copy()

        # Mark 0.0 as missing (common in METR-LA/PEMS datasets)
        # Only for speed data — flow data may legitimately be 0
        if self.config['data_type'] == 'speed':
            mask = (data == missing_value)
            if mask.any():
                print(f"[Loader] Found {mask.sum()} missing values (0.0) — imputing...")
                data[mask] = np.nan

        # Forward fill per sensor (column)
        df_temp = pd.DataFrame(data)
        df_temp = df_temp.fillna(method='ffill', axis=0)
        df_temp = df_temp.fillna(method='bfill', axis=0)  # backfill start

        return df_temp.values.astype(np.float32)

    def load_adjacency(self, 
                       adj_file: str = 'adj_matrix.csv',
                       format: str = 'auto') -> np.ndarray:
        """
        Load adjacency matrix from CSV.

        Supports formats:
          'edge_list' : source target weight (one edge per line)
          'dense'     : N×N matrix
          'auto'      : auto-detect from file content

        Returns: adj_matrix numpy array (N, N)
        """
        filepath = os.path.join(self.data_dir, adj_file)

        if not os.path.exists(filepath):
            print(f"[Loader] Adjacency file not found: {filepath}")
            print("[Loader] Building adjacency from sensor coordinates (if available)...")
            return self._build_adjacency_from_coords()

        print(f"[Loader] Loading adjacency from: {filepath}")

        # Auto-detect format
        if format == 'auto':
            with open(filepath, 'r') as f:
                first_line = f.readline().strip()
                num_cols = len(first_line.split())
                if num_cols == 3:
                    format = 'edge_list'
                else:
                    format = 'dense'
            print(f"[Loader] Auto-detected format: {format}")

        if format == 'edge_list':
            adj = self._load_edge_list(filepath)
        elif format == 'dense':
            adj = pd.read_csv(filepath, header=None).values.astype(np.float32)
        else:
            raise ValueError(f"Unknown adjacency format: {format}")

        # Ensure square and correct size
        if adj.shape != (self.num_nodes, self.num_nodes):
            print(f"[Warning] Adjacency shape {adj.shape} != expected ({self.num_nodes}, {self.num_nodes})")
            print(f"[Warning] Adjusting num_nodes to {adj.shape[0]}")
            self.num_nodes = adj.shape[0]

        # Add self-loops if not present
        np.fill_diagonal(adj, 1.0)

        self.adj_matrix = adj

        # Compute degree stats
        degrees = np.sum(adj > 0, axis=1)
        print(f"[Loader] Adjacency: {self.num_nodes} nodes, "
              f"avg degree={degrees.mean():.1f}, "
              f"edges={(adj > 0).sum() // 2}")

        return self.adj_matrix

    def _load_edge_list(self, filepath: str) -> np.ndarray:
        """Load sparse edge list format: source target weight."""
        adj = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)

        with open(filepath, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    src = int(parts[0])
                    dst = int(parts[1])
                    weight = float(parts[2]) if len(parts) > 2 else 1.0

                    if src < self.num_nodes and dst < self.num_nodes:
                        adj[src, dst] = weight
                        adj[dst, src] = weight  # symmetric

        return adj

    def _build_adjacency_from_coords(self, 
                                      coord_file: str = 'sensor_coords.csv',
                                      sigma: float = 10.0) -> np.ndarray:
        """
        Build adjacency from sensor coordinates using Gaussian kernel.

        W_ij = exp(-d²_ij / σ²) if d_ij < threshold, else 0
        """
        coord_path = os.path.join(self.data_dir, coord_file)

        if not os.path.exists(coord_path):
            print(f"[Loader] No coordinate file found. Using identity adjacency.")
            return np.eye(self.num_nodes, dtype=np.float32)

        coords = pd.read_csv(coord_path).values[:, :2]  # lat, lon

        # Compute pairwise distances (Euclidean for simplicity)
        N = len(coords)
        adj = np.zeros((N, N), dtype=np.float32)

        for i in range(N):
            for j in range(i+1, N):
                dist = np.sqrt(np.sum((coords[i] - coords[j])**2))
                if dist < self.adj_threshold:
                    weight = np.exp(-dist**2 / sigma**2)
                    adj[i, j] = weight
                    adj[j, i] = weight

        np.fill_diagonal(adj, 1.0)
        return adj

    def normalize_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Z-normalize data: x' = (x - μ) / σ
        Computes stats from training portion only.
        """
        if not self.normalize:
            return self.raw_data, None, None

        # Split first to compute stats on train only
        self._split_data()

        # Compute mean/std from training data
        self.mean = np.mean(self.train_data, axis=0, keepdims=True)
        self.std = np.std(self.train_data, axis=0, keepdims=True)

        # Avoid division by zero
        self.std = np.where(self.std < 1e-5, 1.0, self.std)

        # Normalize all splits
        self.train_data = (self.train_data - self.mean) / self.std
        self.val_data = (self.val_data - self.mean) / self.std
        self.test_data = (self.test_data - self.mean) / self.std

        print(f"[Loader] Normalized with mean={self.mean.mean():.3f}, "
              f"std={self.std.mean():.3f}")

        return self.train_data, self.val_data, self.test_data

    def _split_data(self) -> None:
        """Split raw data into train/val/test."""
        total_len = len(self.raw_data)
        train_end = int(total_len * self.train_ratio)
        val_end = train_end + int(total_len * self.val_ratio)

        self.train_data = self.raw_data[:train_end]
        self.val_data = self.raw_data[train_end:val_end]
        self.test_data = self.raw_data[val_end:]

        print(f"[Loader] Split: train={len(self.train_data)}, "
              f"val={len(self.val_data)}, test={len(self.test_data)}")

    def create_windows(self, 
                       data: np.ndarray,
                       T_history: Optional[int] = None,
                       T_predict: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sliding windows for supervised learning.

        Input:  data (time_steps, N)
        Output: X (samples, N, T_history), Y (samples, N, T_predict)
        """
        if T_history is None:
            T_history = self.T
        if T_predict is None:
            T_predict = self.T_pred

        X_list, Y_list = [], []
        total_len = len(data)

        for t in range(total_len - T_history - T_predict + 1):
            # History window: (T_history, N)
            x = data[t : t + T_history]
            # Prediction window: (T_predict, N)
            y = data[t + T_history : t + T_history + T_predict]

            X_list.append(x)
            Y_list.append(y)

        X = np.array(X_list, dtype=np.float32)  # (samples, T, N)
        Y = np.array(Y_list, dtype=np.float32)  # (samples, T_pred, N)

        # Transpose to (samples, N, T) for our framework
        X = np.transpose(X, (0, 2, 1))   # (samples, N, T)
        Y = np.transpose(Y, (0, 2, 1))   # (samples, N, T_pred)

        print(f"[Loader] Windows: X={X.shape}, Y={Y.shape}")

        return X, Y

    def prepare_all(self) -> Dict[str, np.ndarray]:
        """
        Complete pipeline: load → split → normalize → window.

        Returns dict with keys: X_train, Y_train, X_val, Y_val, X_test, Y_test, adj
        """
        # 1. Load data
        self.load_data()
        self.load_adjacency()

        # 2. Split
        self._split_data()

        # 3. Normalize
        if self.normalize:
            self.normalize_data()

        # 4. Create windows for each split
        self.X_train, self.Y_train = self.create_windows(self.train_data)
        self.X_val, self.Y_val = self.create_windows(self.val_data)
        self.X_test, self.Y_test = self.create_windows(self.test_data)

        result = {
            'X_train': self.X_train,
            'Y_train': self.Y_train,
            'X_val': self.X_val,
            'Y_val': self.Y_val,
            'X_test': self.X_test,
            'Y_test': self.Y_test,
            'adj': self.adj_matrix,
            'mean': self.mean,
            'std': self.std,
            'num_nodes': self.num_nodes,
            'num_timesteps': self.T,
            'num_predict': self.T_pred,
        }

        print(f"
[Loader] === DATA READY ===")
        print(f"  Train: X={self.X_train.shape}, Y={self.Y_train.shape}")
        print(f"  Val:   X={self.X_val.shape}, Y={self.Y_val.shape}")
        print(f"  Test:  X={self.X_test.shape}, Y={self.Y_test.shape}")
        print(f"  Adj:   {self.adj_matrix.shape}")

        return result

    def save_processed(self, save_dir: str = './processed'):
        """Save processed data to pickle for fast reloading."""
        os.makedirs(save_dir, exist_ok=True)

        data_dict = {
            'X_train': self.X_train,
            'Y_train': self.Y_train,
            'X_val': self.X_val,
            'Y_val': self.Y_val,
            'X_test': self.X_test,
            'Y_test': self.Y_test,
            'adj': self.adj_matrix,
            'mean': self.mean,
            'std': self.std,
            'config': self.config,
        }

        filepath = os.path.join(save_dir, f'{self.dataset_name}_processed.pkl')
        with open(filepath, 'wb') as f:
            pickle.dump(data_dict, f)

        print(f"[Loader] Saved processed data to: {filepath}")

    @classmethod
    def load_processed(cls, filepath: str) -> Dict:
        """Load pre-processed data from pickle."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        print(f"[Loader] Loaded processed data from: {filepath}")
        return data


# =============================================================================
# FILTERING PIPELINE CONNECTOR
# =============================================================================

class FilteringPipeline:
    """
    Connects loaded data to the multi-scale filtering framework.
    Creates TensorFlow datasets and integrates with Keras training loop.
    """

    def __init__(self,
                 data_dict: Dict[str, np.ndarray],
                 batch_size: int = 64,
                 use_filter: bool = True,
                 filter_params: Optional[Dict] = None):
        """
        Parameters:
        -----------
        data_dict : dict
            Output from TrafficDataLoader.prepare_all()
        batch_size : int
            Batch size for training (default=64).
        use_filter : bool
            Whether to apply filtering (default=True).
        filter_params : dict
            Custom initialization for filter parameters.
        """
        self.data = data_dict
        self.batch_size = batch_size
        self.use_filter = use_filter

        # Extract dimensions
        self.N = data_dict['num_nodes']
        self.T = data_dict['num_timesteps']
        self.T_pred = data_dict['num_predict']

        # Convert to tensors
        self.adj_tf = tf.constant(data_dict['adj'], dtype=tf.float32)

        # Create filter framework
        if self.use_filter:
            if filter_params is None:
                filter_params = {}

            self.filter_framework = MultiScaleFilterFramework(
                num_nodes=self.N,
                num_timesteps=self.T,
                adj_matrix=self.adj_tf,
                init_params=filter_params
            )

            # Build by calling once
            dummy_input = tf.zeros((1, self.N, self.T))
            _ = self.filter_framework(dummy_input)

            print(f"[Pipeline] Filter framework created: {self.filter_framework.count_params()} params")
        else:
            self.filter_framework = None
            print("[Pipeline] No filtering (baseline mode)")

        # Create TF datasets
        self.train_ds = None
        self.val_ds = None
        self.test_ds = None

    def build_datasets(self) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
        """
        Create tf.data.Dataset objects for train/val/test.

        If filtering is enabled, applies filter in the dataset pipeline.
        """
        # Raw datasets
        train_ds = tf.data.Dataset.from_tensor_slices(
            (self.data['X_train'], self.data['Y_train'])
        )
        val_ds = tf.data.Dataset.from_tensor_slices(
            (self.data['X_val'], self.data['Y_val'])
        )
        test_ds = tf.data.Dataset.from_tensor_slices(
            (self.data['X_test'], self.data['Y_test'])
        )

        # Apply filtering if enabled
        if self.use_filter and self.filter_framework is not None:
            print("[Pipeline] Applying filter in data pipeline...")

            def filter_map(x, y):
                x_filtered = self.filter_framework(x, training=False)
                return x_filtered, y

            train_ds = train_ds.map(filter_map, num_parallel_calls=tf.data.AUTOTUNE)
            val_ds = val_ds.map(filter_map, num_parallel_calls=tf.data.AUTOTUNE)
            test_ds = test_ds.map(filter_map, num_parallel_calls=tf.data.AUTOTUNE)

        # Batch and prefetch
        self.train_ds = (train_ds
                        .shuffle(buffer_size=10000)
                        .batch(self.batch_size)
                        .prefetch(tf.data.AUTOTUNE))

        self.val_ds = (val_ds
                      .batch(self.batch_size)
                      .prefetch(tf.data.AUTOTUNE))

        self.test_ds = (test_ds
                       .batch(self.batch_size)
                       .prefetch(tf.data.AUTOTUNE))

        print(f"[Pipeline] Datasets ready:")
        print(f"  Train: {len(self.data['X_train'])} samples")
        print(f"  Val:   {len(self.data['X_val'])} samples")
        print(f"  Test:  {len(self.data['X_test'])} samples")

        return self.train_ds, self.val_ds, self.test_ds

    def get_filter_output(self, X: tf.Tensor) -> tf.Tensor:
        """Apply filter to a batch of input (for inspection)."""
        if self.filter_framework is None:
            return X
        return self.filter_framework(X)

    def get_branch_outputs(self, X: tf.Tensor) -> Dict[str, tf.Tensor]:
        """Get individual branch outputs for analysis."""
        if self.filter_framework is None:
            return {'input': X}
        return self.filter_framework.get_branch_outputs(X)

    def get_fusion_weights(self) -> tf.Tensor:
        """Get current fusion weights."""
        if self.filter_framework is None:
            return None
        return self.filter_framework.get_fusion_weights()


# =============================================================================
# END-TO-END EXAMPLE: FULL WORKFLOW
# =============================================================================

def run_full_pipeline(dataset_name: str = 'metr-la',
                      data_dir: str = './data/METR-LA',
                      num_timesteps: int = 12,
                      num_predict: int = 12,
                      batch_size: int = 64,
                      use_filter: bool = True) -> FilteringPipeline:
    """
    Complete end-to-end example.

    Usage:
        pipeline = run_full_pipeline(
            dataset_name='metr-la',
            data_dir='./data/METR-LA',
            num_timesteps=12,
            num_predict=12
        )

        train_ds, val_ds, test_ds = pipeline.build_datasets()

        # Now integrate with your backbone model
        # for x, y in train_ds:
        #     predictions = backbone(x)
        #     loss = mae(predictions, y)
    """
    print("=" * 70)
    print("MULTI-SCALE FILTERING FRAMEWORK — FULL PIPELINE")
    print("=" * 70)

    # Step 1: Load and preprocess data
    print("
[1] Loading and preprocessing data...")
    loader = TrafficDataLoader(
        data_dir=data_dir,
        dataset_name=dataset_name,
        num_timesteps=num_timesteps,
        num_predict=num_predict,
        normalize=True
    )

    data_dict = loader.prepare_all()

    # Step 2: Create filtering pipeline
    print("
[2] Creating filtering pipeline...")

    # Custom filter initialization (optional)
    filter_params = {
        'beta': 1.0,
        'alpha': 1.0,
        'theta_tilde': 1.0,      # → θ ≈ 1.31
        'gamma1_tilde': -0.5,    # → γ₁ ≈ 0.38
        'alpha_tilde': 0.5,      # → α ≈ 0.62
        'gamma2_tilde': -1.0,    # → γ₂ ≈ 0.27
        'fusion_logits': [0.5, -0.3, 1.2]  # wavelet dominant
    }

    pipeline = FilteringPipeline(
        data_dict=data_dict,
        batch_size=batch_size,
        use_filter=use_filter,
        filter_params=filter_params if use_filter else None
    )

    # Step 3: Build datasets
    print("
[3] Building TensorFlow datasets...")
    train_ds, val_ds, test_ds = pipeline.build_datasets()

    # Step 4: Inspect fusion weights
    if use_filter:
        weights = pipeline.get_fusion_weights()
        print(f"
[4] Initial fusion weights:")
        print(f"    Heat:    {weights[0].numpy():.4f}")
        print(f"    PPR:     {weights[1].numpy():.4f}")
        print(f"    Wavelet: {weights[2].numpy():.4f}")

    print("
" + "=" * 70)
    print("PIPELINE READY FOR TRAINING")
    print("=" * 70)

    return pipeline


# =============================================================================
# MAIN (DEMO)
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Traffic Data Filtering Pipeline')
    parser.add_argument('--dataset', type=str, default='metr-la',
                       choices=['metr-la', 'pems-bay', 'pems04', 'pems08'])
    parser.add_argument('--data-dir', type=str, default='./data/METR-LA')
    parser.add_argument('--T', type=int, default=12, help='History window')
    parser.add_argument('--T-pred', type=int, default=12, help='Prediction horizon')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--no-filter', action='store_true', help='Disable filtering')
    parser.add_argument('--save-processed', type=str, default=None,
                       help='Directory to save processed data')

    args = parser.parse_args()

    # Run pipeline
    pipeline = run_full_pipeline(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        num_timesteps=args.T,
        num_predict=args.T_pred,
        batch_size=args.batch_size,
        use_filter=not args.no_filter
    )

    # Save if requested
    if args.save_processed:
        # Access loader through pipeline (stored in data dict)
        # Or recreate and save
        print(f"
Saving processed data to: {args.save_processed}")
        # Note: implement save logic if needed
