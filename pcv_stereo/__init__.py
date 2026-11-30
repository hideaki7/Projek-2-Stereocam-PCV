"""
Paket Inti Sistem Visi Stereo (Pengolahan Citra Visual).
Mencakup kalibrasi papan catur metrik, estimasi kedalaman & dimensi 3D objek/mahasiswa,
pemantauan FPS real-time, serta pembanding kamera tunggal (monokular).
"""

from .config import (
    BoardSpec,
    DisparityConfig,
    MonocularPrior,
    ProjectPaths,
)

__all__ = [
    "BoardSpec",
    "DisparityConfig",
    "MonocularPrior",
    "ProjectPaths",
]
