from dataclasses import dataclass

@dataclass
class BeamSearch:
    beam_size: int=5
    max_length: int=80
    mass_tolerance: int=50
    max_isotope: int=1
    is_reverse: bool=False