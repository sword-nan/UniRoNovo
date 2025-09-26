from dataclasses import dataclass

@dataclass
class DataConfig:
    train_path: str
    val_path: str
    test_path: str
    train_batch_size: int
    val_batch_size: int
    test_batch_size: int
    n_workers: int

@dataclass
class ExtraDataConfig:
    train_path: str
    val_path: str
    test_path: str