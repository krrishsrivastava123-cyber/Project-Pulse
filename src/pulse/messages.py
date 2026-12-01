
from dataclasses import dataclass, field
from typing import Dict


MORAL_CATEGORIES = [
    "care",
    "fairness",
    "loyalty",
    "authority",
    "sanctity",
    "liberty",
]


@dataclass
class InformationMessage:

    message_id: str

    content: str

    # Position of the message:
    # -1 = strongly against
    #  0 = neutral
    # +1 = strongly in favour
    position: float

    evidence_strength: float

    source_id: str

    source_credibility: float

    emotional_intensity: float

    identity_relevance: float

    moral_cues: Dict[str, float] = field(default_factory=dict)

    def validate(self):

        if not -1 <= self.position <= 1:
            raise ValueError("Position must be between -1 and 1.")

        bounded_values = {
            "evidence_strength": self.evidence_strength,
            "source_credibility": self.source_credibility,
            "emotional_intensity": self.emotional_intensity,
            "identity_relevance": self.identity_relevance,
        }

        for name, value in bounded_values.items():
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1.")

        for category, value in self.moral_cues.items():

            if category not in MORAL_CATEGORIES:
                raise ValueError(f"Unknown moral category: {category}")

            if not 0 <= value <= 1:
                raise ValueError("Moral cues must be between 0 and 1.")
