from dataclasses import dataclass

@dataclass
class BeamSearchConfig:
    num_beams: int=10,
    min_len: int=6,
    max_len: int=80,
    max_isotope: int=1,
    mass_tolerance: float=50.0,
    gradscaling_enabled: bool=True