from dataclasses import asdict
import math
import numpy as np

from .agents import create_agents, seed_adopters
from .behaviour import (
    adoption_probability, interpret_message, public_expression_probability
)
from .config import SimulationConfig
from .metrics import StepMetrics, calculate_metrics
from .network import build_scale_free_network


class TrendPropagationSimulation:
    """Synchronous multi-stage agent-based model of trend propagation."""

    def __init__(self, config: SimulationConfig):
        config.validate()
        self.config = config
        self.rng = np.random.default_rng(config.random_seed)
        self.agents = create_agents(config.population_size, self.rng)
        self.graph = build_scale_free_network(
            config.population_size, config.attachment_edges, config.random_seed
        )
        self.initial_adopters = seed_adopters(
            self.agents, config.initial_adopter_fraction, self.rng
        )
        self.history: list[StepMetrics] = [
            calculate_metrics(0, self.agents, 0)
        ]

    def step(self, time_step: int) -> StepMetrics:
        previous = self.agents
        n = len(previous)
        aware_flags = [a.aware for a in previous]
        private_flags = [a.privately_adopted for a in previous]
        attitudes = [a.private_attitude for a in previous]
        public_levels = [a.public_support for a in previous]
        intentions = [a.intention for a in previous]

        # Stage candidate updates separately: decisions all see the same snapshot.
        updates = {}
        new_adoptions = 0

        for i, agent in enumerate(previous):
            neighbours = list(self.graph.neighbors(i))
            if neighbours:
                aware_neighbours = sum(aware_flags[j] for j in neighbours) / len(neighbours)
                neighbour_private = sum(attitudes[j] for j in neighbours) / len(neighbours)
                neighbour_public = sum(public_levels[j] for j in neighbours) / len(neighbours)
            else:
                aware_neighbours = neighbour_private = neighbour_public = 0.0

            aware = agent.aware
            attitude = agent.private_attitude
            intention = agent.intention
            adopted = agent.privately_adopted
            public_support = agent.public_support

            if not aware:
                p_exposure = 1 - math.exp(
                    -self.config.baseline_exposure
                    - self.config.contact_rate * aware_neighbours
                )
                if self.rng.random() < p_exposure:
                    aware = True
                    attitude = interpret_message(agent, self.config.message, self.rng)
                    intention = 1.0 / (1.0 + math.exp(-2.0 * attitude))
            else:
                # Attitudes respond to neighbours, but individual flexibility
                # and message ambiguity limit how quickly they move.
                alignment_noise = float(self.rng.normal(0, 0.025 + 0.05 * self.config.message.ambiguity))
                social_signal = (neighbour_private - attitude)
                credibility = self.config.message.credibility * agent.trust_propensity
                learning_rate = 0.025 + 0.12 * agent.cognitive_flexibility * credibility
                attitude = float(np.clip(
                    attitude
                    + learning_rate * (0.18 * neighbour_private + 0.12 * (2*self.config.message.benefit-1)
                                       - 0.10 * (2*self.config.message.risk-1) - attitude)
                    + self.config.social_influence * 0.12 * agent.susceptibility * social_signal
                    + alignment_noise,
                    -1.0, 1.0
                ))
                p_adopt = adoption_probability(
                    agent, attitude, neighbour_private, neighbour_public,
                    self.config.message, self.config.social_influence
                )
                intention = p_adopt

                if not adopted and self.rng.random() < p_adopt:
                    adopted = True
                    new_adoptions += 1
                elif adopted:
                    # Adoption can be reconsidered; low private attitude raises exit risk.
                    exit_probability = 0.008 * (1 - attitude) * (1 - agent.reactance * 0.25)
                    if self.rng.random() < max(0.0, exit_probability):
                        adopted = False

                p_public = public_expression_probability(
                    agent, intention, neighbour_public, self.config.social_influence
                )
                public_support = p_public

            updates[i] = (aware, attitude, intention, adopted, public_support)

        for i, values in updates.items():
            (self.agents[i].aware, self.agents[i].private_attitude,
             self.agents[i].intention, self.agents[i].privately_adopted,
             self.agents[i].public_support) = values

        metrics = calculate_metrics(time_step, self.agents, new_adoptions)
        self.history.append(metrics)
        return metrics

    def run(self) -> list[StepMetrics]:
        for t in range(1, self.config.time_steps + 1):
            self.step(t)
        return self.history

    def summary(self) -> dict:
        final = self.history[-1]
        degrees = dict(self.graph.degree())
        return {
            "experiment_id": self.config.experiment_id,
            "config": asdict(self.config),
            "network": {
                "nodes": self.graph.number_of_nodes(),
                "edges": self.graph.number_of_edges(),
                "average_degree": 2 * self.graph.number_of_edges() / self.graph.number_of_nodes(),
                "maximum_degree": max(degrees.values()),
            },
            "initial_adopters": len(self.initial_adopters),
            "final_aware": final.aware,
            "final_private_adopters": final.privately_adopted,
            "final_public_supporters": final.public_supporters,
            "final_private_adoption_rate": final.private_adoption_rate,
            "final_public_support_rate": final.public_support_rate,
            "time_steps_completed": final.time_step,
            "scientific_status": "synthetic exploratory model; not empirically validated",
        }
