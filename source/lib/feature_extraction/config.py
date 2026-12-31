from dataclasses import dataclass, field


@dataclass(frozen=True)
class Config:

    raw_dir: str = r"..\data\processed"


    window_seconds: int = 10


    hrv_lookback_seconds: int = 120
    hrv_interpolation_fs: float = 4.0


    min_rr_seconds: float = 0.30
    max_rr_seconds: float = 2.00


    bands: dict = field(
        default_factory=lambda: {
            "delta": (0.5, 4),
            "theta": (4, 8),
            "alpha": (8, 13),
            "beta": (13, 30),
        }
    )

    num_eeg_channels: int = 19


CONFIG = Config()