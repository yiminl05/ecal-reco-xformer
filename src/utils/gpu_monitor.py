"""GPU memory monitoring utilities for PyTorch training."""

from __future__ import annotations

from typing import Dict


def gpu_memory_log_fragment(device: any) -> str:
    """Generate compact GPU memory usage string for logging.
    
    Formats current and peak GPU memory allocation/reservation statistics
    into a human-readable string suitable for log messages.
    
    Args:
        device: PyTorch device object (e.g., torch.device('cuda:0'))
    
    Returns:
        Formatted memory usage string, or ' mem=cpu' if not using CUDA
    
    Example:
        >>> device = torch.device('cuda:0')
        >>> log_msg = f"Training step complete{gpu_memory_log_fragment(device)}"
        >>> print(log_msg)
        Training step complete mem=alloc:1024.5MB resv:2048.0MB ...
    """
    import torch
    
    if device.type != "cuda" or not torch.cuda.is_available():
        return " mem=cpu"
    
    idx = device.index if device.index is not None else torch.cuda.current_device()
    allocated_mb = torch.cuda.memory_allocated(idx) / (1024.0**2)
    reserved_mb = torch.cuda.memory_reserved(idx) / (1024.0**2)
    peak_allocated_mb = torch.cuda.max_memory_allocated(idx) / (1024.0**2)
    peak_reserved_mb = torch.cuda.max_memory_reserved(idx) / (1024.0**2)
    
    return (
        " mem="
        f"alloc:{allocated_mb:.1f}MB "
        f"resv:{reserved_mb:.1f}MB "
        f"peak_alloc:{peak_allocated_mb:.1f}MB "
        f"peak_resv:{peak_reserved_mb:.1f}MB"
    )


def gpu_memory_metrics(device: any) -> Dict[str, float]:
    """Collect GPU memory metrics as dictionary for structured logging.
    
    Retrieves current and peak GPU memory statistics in megabytes.
    Useful for tracking memory usage patterns during training.
    
    Args:
        device: PyTorch device object (e.g., torch.device('cuda:0'))
    
    Returns:
        Dictionary with memory metrics in MB. Empty dict if not using CUDA.
        Keys: gpu_mem_alloc_mb, gpu_mem_reserved_mb, 
              gpu_mem_peak_alloc_mb, gpu_mem_peak_reserved_mb
    
    Example:
        >>> device = torch.device('cuda:0')
        >>> metrics = gpu_memory_metrics(device)
        >>> print(f"Allocated: {metrics['gpu_mem_alloc_mb']:.1f} MB")
    """
    import torch
    
    if device.type != "cuda" or not torch.cuda.is_available():
        return {}
    
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return {
        "gpu_mem_alloc_mb": float(torch.cuda.memory_allocated(idx) / (1024.0**2)),
        "gpu_mem_reserved_mb": float(torch.cuda.memory_reserved(idx) / (1024.0**2)),
        "gpu_mem_peak_alloc_mb": float(torch.cuda.max_memory_allocated(idx) / (1024.0**2)),
        "gpu_mem_peak_reserved_mb": float(torch.cuda.max_memory_reserved(idx) / (1024.0**2)),
    }
