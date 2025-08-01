"""
Reproducibility utilities for MiniLM training.

Ensures deterministic behavior across runs and environments.
"""

import torch
import numpy as np
import random
import os
import logging
from typing import Optional


def set_seed(seed: int = 42):
    """
    Set random seeds for reproducible results.
    
    Sets seeds for:
    - Python's random module
    - NumPy
    - PyTorch (CPU and CUDA)
    - Sets deterministic algorithms where possible
    
    Args:
        seed: Random seed value
    """
    # Python random module
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # for multi-GPU setups
    
    # Make PyTorch operations deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Set environment variable for Python hash randomization
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    # Enable deterministic algorithms in PyTorch (may reduce performance)
    torch.use_deterministic_algorithms(True, warn_only=True)
    
    logging.info(f"Random seed set to {seed} for reproducibility")


def get_environment_info() -> dict:
    """
    Collect environment information for reproducibility tracking.
    
    Returns:
        Dict containing environment details
    """
    import platform
    import torch
    import transformers
    import sys
    
    env_info = {
        'python_version': sys.version,
        'platform': platform.platform(),
        'torch_version': torch.__version__,
        'transformers_version': transformers.__version__,
        'cuda_available': torch.cuda.is_available(),
        'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
        'cudnn_version': torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        'gpu_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'gpu_names': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []
    }
    
    return env_info


def log_environment_info():
    """Log environment information for reproducibility."""
    env_info = get_environment_info()
    
    logging.info("=== ENVIRONMENT INFO ===")
    for key, value in env_info.items():
        logging.info(f"{key}: {value}")
    logging.info("========================")


def ensure_reproducible_dataloader(dataloader, seed: Optional[int] = None):
    """
    Ensure DataLoader produces reproducible results.
    
    Args:
        dataloader: PyTorch DataLoader
        seed: Optional seed for worker processes
    """
    if seed is not None:
        # Set worker_init_fn for reproducible data loading
        def worker_init_fn(worker_id):
            worker_seed = seed + worker_id
            np.random.seed(worker_seed)
            random.seed(worker_seed)
        
        dataloader.worker_init_fn = worker_init_fn
    
    return dataloader


class ReproducibilityContext:
    """
    Context manager for reproducible training sessions.
    
    Example:
        with ReproducibilityContext(seed=42) as ctx:
            # All training code here will be reproducible
            model = train_model()
    """
    
    def __init__(self, seed: int = 42, log_env: bool = True):
        self.seed = seed
        self.log_env = log_env
        self.original_state = {}
    
    def __enter__(self):
        # Save original state
        self.original_state = {
            'python_random_state': random.getstate(),
            'numpy_random_state': np.random.get_state(),
            'torch_rng_state': torch.get_rng_state(),
            'cuda_rng_state': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'pythonhashseed': os.environ.get('PYTHONHASHSEED')
        }
        
        # Set reproducible state
        set_seed(self.seed)
        
        if self.log_env:
            log_environment_info()
        
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        # Restore original state if needed
        if self.original_state.get('pythonhashseed') is not None:
            os.environ['PYTHONHASHSEED'] = self.original_state['pythonhashseed']
        else:
            os.environ.pop('PYTHONHASHSEED', None)
        
        torch.backends.cudnn.deterministic = self.original_state['cudnn_deterministic']
        torch.backends.cudnn.benchmark = self.original_state['cudnn_benchmark']


def save_reproducibility_info(output_dir: str, seed: int, config: dict):
    """
    Save reproducibility information to output directory.
    
    Args:
        output_dir: Directory to save info
        seed: Random seed used
        config: Training configuration
    """
    import json
    from datetime import datetime
    
    os.makedirs(output_dir, exist_ok=True)
    
    repro_info = {
        'timestamp': datetime.now().isoformat(),
        'seed': seed,
        'environment': get_environment_info(),
        'config': config
    }
    
    with open(os.path.join(output_dir, 'reproducibility_info.json'), 'w') as f:
        json.dump(repro_info, f, indent=2)
    
    logging.info(f"Reproducibility info saved to {output_dir}/reproducibility_info.json")


def validate_reproducibility(output_dir: str, current_env: Optional[dict] = None) -> bool:
    """
    Validate that current environment matches saved reproducibility info.
    
    Args:
        output_dir: Directory containing reproducibility_info.json
        current_env: Current environment info (if None, will collect automatically)
    
    Returns:
        True if environments match, False otherwise
    """
    repro_file = os.path.join(output_dir, 'reproducibility_info.json')
    
    if not os.path.exists(repro_file):
        logging.warning(f"No reproducibility info found at {repro_file}")
        return False
    
    with open(repro_file, 'r') as f:
        saved_info = json.load(f)
    
    if current_env is None:
        current_env = get_environment_info()
    
    saved_env = saved_info.get('environment', {})
    
    # Check critical environment components
    critical_keys = ['torch_version', 'transformers_version', 'cuda_version', 'platform']
    
    mismatches = []
    for key in critical_keys:
        if saved_env.get(key) != current_env.get(key):
            mismatches.append(f"{key}: saved={saved_env.get(key)}, current={current_env.get(key)}")
    
    if mismatches:
        logging.warning("Environment mismatches detected:")
        for mismatch in mismatches:
            logging.warning(f"  {mismatch}")
        return False
    
    logging.info("Environment validation passed - reproducible setup confirmed")
    return True