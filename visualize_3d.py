
import json
from pathlib import Path

import numpy as np

from src.pulse.config import SimulationConfig
from src.pulse.engine import PulseModel


def create_community_positions(
    graph,
    communities,
    seed=42,
):
    """
    Place network communities into separate 3D regions.

    Agents within a community are placed close together.
    This is a community-aware layout, not a force simulation.
    """

    rng = np.random.default_rng(seed)

    population_size = graph.number_of_nodes()

    positions = np.zeros(
        (population_size, 3),
        dtype=float
    )

    community_ids = np.full(
        population_size,
        -1,
        dtype=int
    )

    total_communities = max(1, len(communities))

    golden_angle = np.pi * (3.0 - np.sqrt(5.0))

    for community_index, members in enumerate(communities):

        angle = golden_angle * community_index

        y = 1.0 - (
            2.0 * (community_index + 0.5)
            / total_communities
        )

        radius = np.sqrt(max(0.0, 1.0 - y * y))

        center = np.array([
            np.cos(angle) * radius,
            y,
            np.sin(angle) * radius,
        ]) * 24.0

        member_ids = sorted(
            int(member) for member in members
        )

        # Larger communities receive slightly more room.
        spread = 2.4 + min(
            2.5,
            np.sqrt(len(member_ids)) * 0.035
        )

        for agent_id in member_ids:

            local_offset = rng.normal(
                0.0,
                spread,
                size=3
            )

            positions[agent_id] = center + local_offset

            community_ids[agent_id] = community_index

    # Handle any node not assigned to a community.
    for agent_id in range(population_size):

        if community_ids[agent_id] == -1:

            positions[agent_id] = rng.normal(
                0.0,
                25.0,
                size=3
            )

    return positions.tolist(), community_ids.tolist()


def get_agent_status(agent):

    if agent.performed_action:
        return 5

    if agent.shared_information:
        return 4

    if agent.publicly_expressed:
        return 3

    if agent.privately_adopted:
        return 2

    if agent.aware:
        return 1

    return 0


def capture_frame(model):

    return {
        "time_step": model.time_step,

        "statuses": [
            get_agent_status(agent)
            for agent in model.population
        ],

        "beliefs": [
            round(float(agent.belief), 5)
            for agent in model.population
        ],

        "uncertainties": [
            round(float(agent.uncertainty), 5)
            for agent in model.population
        ],

        "exposure_counts": [
            int(agent.exposure_count)
            for agent in model.population
        ],

        "intentions": [
            round(float(agent.intention), 5)
            for agent in model.population
        ],

        "metrics": model._collect_metrics(),
    }


def create_agent_profiles(model):

    profiles = []

    for agent in model.population:

        profiles.append({
            "agent_id": int(agent.agent_id),

            "traits": {
                key: round(float(value), 4)
                for key, value in agent.traits.items()
            },

            "moral_values": {
                key: round(float(value), 4)
                for key, value in agent.moral_values.items()
            },

            "adoption_threshold": round(
                float(agent.adoption_threshold), 4
            ),

            "source_trust": {
                key: round(float(value), 4)
                for key, value in agent.source_trust.items()
            },

            "memory": agent.memory,
        })

    return profiles


def main():

    config = SimulationConfig(
        population_size=4000,
        initial_adoption_rate=0.08,
        simulation_steps=100,
        random_seed=42,
        network_type="barabasi_albert",
        attachment_edges=3,
        social_influence=0.60,
        base_exposure_probability=0.01,
    )

    config.validate()

    print("Initialising Project Pulse...")

    model = PulseModel(config=config)

    print("Detecting social communities...")

    positions, community_ids = create_community_positions(
        graph=model.network.graph,
        communities=model.communities,
        seed=config.random_seed,
    )

    edges = [
        [int(u), int(v)]
        for u, v in model.network.graph.edges()
    ]

    frames = [
        capture_frame(model)
    ]

    print("Running simulation...")

    for step in range(config.simulation_steps):

        model.step()

        frames.append(
            capture_frame(model)
        )

        if (step + 1) % 10 == 0:

            metrics = frames[-1]["metrics"]

            print(
                f"Step {step + 1:3d} | "
                f"Awareness: {metrics['aware_rate']:.2%} | "
                f"Adoption: {metrics['adoption_rate']:.2%} | "
                f"Transmissions: "
                f"{metrics.get('new_transmissions_delivered', 0)}"
            )

    print("Preparing individual agent profiles...")

    profiles = create_agent_profiles(model)

    output = {
        "project": "Project Pulse v0.4",

        "population_size": config.population_size,

        "simulation_steps": config.simulation_steps,

        "positions": positions,

        "community_ids": community_ids,

        "community_count": len(model.communities),

        "edges": edges,

        "agent_profiles": profiles,

        "frames": frames,

        "transmissions": model.transmission_history,

        "final_metrics": frames[-1]["metrics"],
    }

    output_directory = Path("results")

    output_directory.mkdir(exist_ok=True)

    output_path = (
        output_directory / "pulse_3d_data.json"
    )

    print("Exporting simulation data...")

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            separators=(",", ":"),
            allow_nan=False,
        )

    print("\nPROJECT PULSE EXPORT COMPLETE")

    print("Population:", config.population_size)

    print("Network edges:", len(edges))

    print("Communities:", len(model.communities))

    print("Frames:", len(frames))

    print("Transmission events:", len(model.transmission_history))

    print("Output:", output_path)

    print("\nFinal population metrics:")

    for key, value in frames[-1]["metrics"].items():

        if isinstance(value, (int, float)):
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
