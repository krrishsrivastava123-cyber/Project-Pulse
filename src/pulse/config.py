
from dataclasses import dataclass, field


@dataclass
class SimulationConfig:
    # Population and experiment
    population_size: int = 4000
    initial_adoption_rate: float = 0.08
    simulation_steps: int = 100
    random_seed: int = 42

    # Social network
    network_type: str = "barabasi_albert"
    attachment_edges: int = 3
    social_influence: float = 0.60

    # Information exposure
    base_exposure_probability: float = 0.01
    repeated_exposure_discount: float = 0.65

    # Cognitive processing
    base_learning_rate: float = 0.25
    evidence_strength: float = 1.0

    # Behaviour
    expression_threshold: float = 0.60
    sharing_threshold: float = 0.65

    # Decision component weights
    decision_weights: dict = field(default_factory=lambda: {
        "cognitive": 0.25,
        "moral": 0.20,
        "social": 0.20,
        "personal": 0.15,
        "identity": 0.10,
        "emotional": 0.10,
    })

    def validate(self):
        if self.population_size < 2:
            raise ValueError("Population must contain at least 2 agents.")

        if not 0 <= self.initial_adoption_rate <= 1:
            raise ValueError("Initial adoption rate must be between 0 and 1.")

        if self.simulation_steps < 1:
            raise ValueError("Simulation must run for at least 1 step.")

        if self.attachment_edges < 1:
            raise ValueError("Attachment edges must be positive.")

        if self.attachment_edges >= self.population_size:
            raise ValueError("Attachment edges must be smaller than population.")

        if not 0 <= self.social_influence <= 1:
            raise ValueError("Social influence must be between 0 and 1.")

        if not 0 <= self.base_exposure_probability <= 1:
            raise ValueError("Exposure probability must be between 0 and 1.")

        if not 0 <= self.repeated_exposure_discount <= 1:
            raise ValueError("Repeated exposure discount must be between 0 and 1.")

        if not 0 <= self.expression_threshold <= 1:
            raise ValueError("Expression threshold must be between 0 and 1.")

        if not 0 <= self.sharing_threshold <= 1:
            raise ValueError("Sharing threshold must be between 0 and 1.")

        if any(weight < 0 for weight in self.decision_weights.values()):
            raise ValueError("Decision weights cannot be negative.")

        if sum(self.decision_weights.values()) <= 0:
            raise ValueError("At least one decision weight must be positive.")
