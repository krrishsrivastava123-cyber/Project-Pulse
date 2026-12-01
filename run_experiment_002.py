
"""
PROJECT PULSE
Experiment 002: Network Structure Comparison

Compares:
1. Erdős–Rényi random network
2. Watts–Strogatz small-world network
3. Barabási–Albert scale-free network

The existing Experiment 001 files and main.py remain untouched.

Corrected analysis:
- Belief assortativity replaces the previous echo_chamber_index.
- Belief standard deviation is reported as belief dispersion.
- Results remain synthetic and exploratory.
"""

from pathlib import Path
import json
import math

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from src.pulse.config import SimulationConfig
from src.pulse.engine import PulseModel
from src.pulse.analytics import detect_communities


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results" / "experiment_002"

POPULATION_SIZE = 4000
INITIAL_ADOPTION_RATE = 0.08
SIMULATION_STEPS = 100
SOCIAL_INFLUENCE = 0.60
BASE_EXPOSURE_PROBABILITY = 0.01
RANDOM_SEED = 42

NETWORKS = [
    "random",
    "small_world",
    "scale_free",
]

# All networks target approximately six connections per agent.
RANDOM_NETWORK_AVERAGE_DEGREE = 6
SMALL_WORLD_NEIGHBOURS = 6
SMALL_WORLD_REWIRING_PROBABILITY = 0.10
SCALE_FREE_ATTACHMENT_EDGES = 3

# Belief classification thresholds.
POSITIVE_BELIEF_THRESHOLD = 0.05
NEGATIVE_BELIEF_THRESHOLD = -0.05


# ============================================================
# NETWORK ADAPTER
# ============================================================

class ComparisonNetwork:
    """
    Network adapter implementing the interface expected by PulseModel.

    This allows Experiment 002 to compare network structures without
    modifying the existing network.py or engine.py files.
    """

    def __init__(self, graph):
        self.graph = graph

        for _, _, data in self.graph.edges(data=True):
            if "tie_strength" not in data:
                data["tie_strength"] = 0.5

    def get_neighbours(self, agent_id):
        return list(self.graph.neighbors(int(agent_id)))

    def get_tie_strength(self, agent_a, agent_b):
        if self.graph.has_edge(int(agent_a), int(agent_b)):
            return float(
                self.graph[int(agent_a)][int(agent_b)].get(
                    "tie_strength", 0.5
                )
            )
        return 0.0

    def get_degree(self, agent_id):
        return int(self.graph.degree(int(agent_id)))

    def get_average_degree(self):
        if self.graph.number_of_nodes() == 0:
            return 0.0

        return float(
            sum(dict(self.graph.degree()).values())
            / self.graph.number_of_nodes()
        )

    def get_average_clustering(self):
        return float(nx.average_clustering(self.graph))

    def get_network_summary(self):
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "average_degree": self.get_average_degree(),
            "average_clustering": self.get_average_clustering(),
            "density": nx.density(self.graph),
        }


# ============================================================
# NETWORK GENERATION
# ============================================================

def assign_tie_strengths(graph, seed):
    """
    Assign reproducible synthetic tie strengths to network edges.
    """

    rng = np.random.default_rng(seed)

    for _, _, data in graph.edges(data=True):
        strength = float(rng.uniform(0.25, 0.95))
        data["tie_strength"] = strength
        data["weight"] = strength

    return graph


def build_comparison_network(network_type, population_size, seed):
    """
    Construct a network with the requested topology.
    """

    if network_type == "random":

        probability = (
            RANDOM_NETWORK_AVERAGE_DEGREE
            / max(population_size - 1, 1)
        )

        graph = nx.erdos_renyi_graph(
            population_size,
            probability,
            seed=seed,
        )

    elif network_type == "small_world":

        graph = nx.watts_strogatz_graph(
            population_size,
            SMALL_WORLD_NEIGHBOURS,
            SMALL_WORLD_REWIRING_PROBABILITY,
            seed=seed,
        )

    elif network_type == "scale_free":

        graph = nx.barabasi_albert_graph(
            population_size,
            SCALE_FREE_ATTACHMENT_EDGES,
            seed=seed,
        )

    else:
        raise ValueError(
            f"Unsupported network type: {network_type}"
        )

    graph.add_nodes_from(range(population_size))
    assign_tie_strengths(graph, seed + 1000)

    return graph


# ============================================================
# CONFIGURATION
# ============================================================

def create_experiment_config(network_type, seed):
    """
    Start from the project's existing SimulationConfig defaults,
    then explicitly set the Experiment 002 parameters.
    """

    config = SimulationConfig()

    config.population_size = POPULATION_SIZE
    config.initial_adoption_rate = INITIAL_ADOPTION_RATE
    config.simulation_steps = SIMULATION_STEPS
    config.random_seed = seed
    config.network_type = network_type
    config.attachment_edges = SCALE_FREE_ATTACHMENT_EDGES
    config.social_influence = SOCIAL_INFLUENCE
    config.base_exposure_probability = BASE_EXPOSURE_PROBABILITY

    if hasattr(config, "validate"):
        config.validate()

    return config


# ============================================================
# COMMUNITY ANALYSIS
# ============================================================

def calculate_community_metrics(graph, communities, population):
    """
    Calculate community-level belief and network measures.
    """

    community_means = []

    for community in communities:
        beliefs = [
            float(population[agent_id].belief)
            for agent_id in community
            if agent_id < len(population)
        ]

        if beliefs:
            community_means.append(float(np.mean(beliefs)))

    if len(community_means) > 1:
        community_opinion_gap = float(
            np.std(community_means)
        )
    else:
        community_opinion_gap = 0.0

    if graph.number_of_edges() > 0 and communities:
        try:
            modularity = float(
                nx.community.modularity(graph, communities)
            )
        except Exception:
            modularity = 0.0
    else:
        modularity = 0.0

    return {
        "community_count": len(communities),
        "community_opinion_gap": community_opinion_gap,
        "modularity": modularity,
    }


# ============================================================
# BELIEF ASSORTATIVITY
# ============================================================

def calculate_belief_assortativity(graph, population):
    """
    Calculate categorical belief assortativity.

    Agents are classified into three groups:
    - Positive belief
    - Neutral belief
    - Negative belief

    The assortativity coefficient measures whether connected
    agents tend to belong to the same belief category.

    Interpretation:
    +1.0 = strong same-category mixing
     0.0 = approximately random mixing
    -1.0 = disassortative mixing

    This is a network homophily measure, not definitive proof
    of an echo chamber.
    """

    belief_groups = {}

    for agent in population:
        belief = float(agent.belief)

        if belief > POSITIVE_BELIEF_THRESHOLD:
            group = "positive"

        elif belief < NEGATIVE_BELIEF_THRESHOLD:
            group = "negative"

        else:
            group = "neutral"

        belief_groups[agent.agent_id] = group

    nx.set_node_attributes(
        graph,
        belief_groups,
        "belief_group",
    )

    if graph.number_of_edges() == 0:
        return 0.0

    try:
        coefficient = float(
            nx.attribute_assortativity_coefficient(
                graph,
                "belief_group",
            )
        )

        if not math.isfinite(coefficient):
            return 0.0

        return coefficient

    except (ZeroDivisionError, ValueError, nx.NetworkXError):
        return 0.0


# ============================================================
# POPULATION METRICS
# ============================================================

def calculate_population_metrics(model, network_type):
    """
    Calculate final population outcomes directly from agent states.
    """

    population = model.population
    total = len(population)

    if total == 0:
        raise ValueError(
            "Simulation returned an empty population."
        )

    def proportion(attribute):
        return float(
            sum(
                bool(getattr(agent, attribute, False))
                for agent in population
            ) / total
        )

    beliefs = np.array(
        [float(agent.belief) for agent in population],
        dtype=float,
    )

    graph = model.network.graph

    average_degree = (
        2.0 * graph.number_of_edges() / graph.number_of_nodes()
        if graph.number_of_nodes()
        else 0.0
    )

    clustering = (
        float(nx.average_clustering(graph))
        if graph.number_of_nodes()
        else 0.0
    )

    density = float(nx.density(graph))

    components = nx.number_connected_components(graph)

    # Corrected belief assortativity calculation.
    belief_assortativity = calculate_belief_assortativity(
        graph,
        population,
    )

    communities = getattr(model, "communities", [])

    community_metrics = calculate_community_metrics(
        graph,
        communities,
        population,
    )

    return {
        "network": network_type,
        "population": total,
        "simulation_steps": int(model.time_step),

        # Behavioural outcomes
        "awareness": proportion("aware"),
        "private_adoption": proportion("privately_adopted"),
        "public_expression": proportion("publicly_expressed"),
        "information_sharing": proportion("shared_information"),
        "action": proportion("performed_action"),

        # Belief outcomes
        "mean_belief": float(np.mean(beliefs)),
        "belief_dispersion": float(np.std(beliefs)),
        "belief_min": float(np.min(beliefs)),
        "belief_max": float(np.max(beliefs)),

        # Network structure
        "average_degree": float(average_degree),
        "average_clustering": clustering,
        "network_density": density,
        "connected_components": int(components),

        # Corrected social-network metric
        "belief_assortativity": float(belief_assortativity),

        # Community outcomes
        **community_metrics,
    }


# ============================================================
# RUN ONE NETWORK EXPERIMENT
# ============================================================

def run_single_experiment(network_type, seed):
    print("\n" + "=" * 65)
    print(f"RUNNING NETWORK: {network_type.upper()}")
    print("=" * 65)

    config = create_experiment_config(network_type, seed)

    # Create the normal model using the existing engine.
    model = PulseModel(config)

    # Keep the original engine-generated scale-free network for
    # the scale-free comparison.
    if network_type in ("random", "small_world"):

        graph = build_comparison_network(
            network_type,
            POPULATION_SIZE,
            seed,
        )

        model.network = ComparisonNetwork(graph)

    # Refresh community information after selecting the network.
    model.communities = detect_communities(
        model.network.graph
    )

    if hasattr(model, "community_by_agent"):
        model.community_by_agent = {
            agent_id: community_id
            for community_id, community in enumerate(
                model.communities
            )
            for agent_id in community
        }

    print(f"Population: {POPULATION_SIZE}")
    print(f"Network: {network_type}")
    print(f"Starting simulation for {SIMULATION_STEPS} steps...")

    model.run(steps=SIMULATION_STEPS)

    results = calculate_population_metrics(
        model,
        network_type,
    )

    print("\nNETWORK RESULTS")

    display_metrics = [
        "awareness",
        "private_adoption",
        "public_expression",
        "information_sharing",
        "action",
    ]

    for metric in display_metrics:
        print(
            f"{metric.replace('_', ' ').title()}: "
            f"{results[metric] * 100:.2f}%"
        )

    print(f"Mean belief: {results['mean_belief']:.4f}")
    print(
        f"Belief dispersion: "
        f"{results['belief_dispersion']:.4f}"
    )
    print(
        f"Belief assortativity: "
        f"{results['belief_assortativity']:.4f}"
    )
    print(
        f"Average degree: "
        f"{results['average_degree']:.3f}"
    )
    print(
        f"Average clustering: "
        f"{results['average_clustering']:.4f}"
    )
    print(
        f"Communities: "
        f"{results['community_count']}"
    )

    return results


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(results):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dataframe = pd.DataFrame(results)

    csv_path = (
        RESULTS_DIR / "experiment_002_comparison.csv"
    )

    json_path = (
        RESULTS_DIR / "experiment_002_comparison.json"
    )

    dataframe.to_csv(csv_path, index=False)

    report = {
        "experiment": "Experiment 002",
        "title": "Network Structure Comparison",

        "configuration": {
            "population_size": POPULATION_SIZE,
            "initial_adoption_rate": INITIAL_ADOPTION_RATE,
            "simulation_steps": SIMULATION_STEPS,
            "social_influence": SOCIAL_INFLUENCE,
            "base_exposure_probability": BASE_EXPOSURE_PROBABILITY,
            "random_seed": RANDOM_SEED,
        },

        "network_design": {
            "random": {
                "model": "Erdos-Renyi",
                "target_average_degree": (
                    RANDOM_NETWORK_AVERAGE_DEGREE
                ),
            },

            "small_world": {
                "model": "Watts-Strogatz",
                "neighbours": SMALL_WORLD_NEIGHBOURS,
                "rewiring_probability": (
                    SMALL_WORLD_REWIRING_PROBABILITY
                ),
            },

            "scale_free": {
                "model": "Barabasi-Albert",
                "attachment_edges": (
                    SCALE_FREE_ATTACHMENT_EDGES
                ),
            },
        },

        "metric_definitions": {
            "belief_dispersion": (
                "Standard deviation of individual agent beliefs."
            ),
            "belief_assortativity": (
                "Categorical assortativity of positive, neutral, "
                "and negative belief groups across network edges. "
                "This measures belief-category homophily and is "
                "not definitive proof of an echo chamber."
            ),
            "community_opinion_gap": (
                "Standard deviation of mean beliefs across "
                "detected network communities."
            ),
        },

        "results": results,

        "interpretation_note": (
            "These are synthetic simulation results, not empirical "
            "predictions of real human populations. Results from "
            "one random seed are exploratory and should not be "
            "treated as statistically conclusive."
        ),
    }

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\nSaved:")
    print(csv_path)
    print(json_path)

    return dataframe


# ============================================================
# COMPARISON VISUALIZATIONS
# ============================================================

def generate_comparison_graphs(dataframe):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    network_labels = {
        "random": "Random",
        "small_world": "Small-world",
        "scale_free": "Scale-free",
    }

    labels = [
        network_labels.get(value, value)
        for value in dataframe["network"]
    ]

    outcome_metrics = [
        "awareness",
        "private_adoption",
        "public_expression",
        "information_sharing",
        "action",
    ]

    outcome_titles = [
        "Awareness",
        "Private adoption",
        "Public expression",
        "Information sharing",
        "Action",
    ]

    # --------------------------------------------------------
    # FIGURE 1: BEHAVIOURAL OUTCOMES
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(13, 7))

    x = np.arange(len(outcome_metrics))
    width = 0.23

    for index, (_, row) in enumerate(
        dataframe.iterrows()
    ):
        values = [
            float(row[metric]) * 100
            for metric in outcome_metrics
        ]

        ax.bar(
            x + (index - 1) * width,
            values,
            width,
            label=labels[index],
        )

    ax.set_title(
        "Experiment 002: Behavioural Outcomes by Network Structure",
        fontsize=14,
    )

    ax.set_ylabel("Population (%)")
    ax.set_xlabel("Behavioural outcome")
    ax.set_xticks(x)
    ax.set_xticklabels(outcome_titles)
    ax.set_ylim(0, 105)

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    outcome_path = (
        RESULTS_DIR
        / "experiment_002_behavioural_comparison.png"
    )

    fig.savefig(outcome_path, dpi=300)
    plt.close(fig)

    # --------------------------------------------------------
    # FIGURE 2: NETWORK STRUCTURE
    # --------------------------------------------------------

    structural_metrics = [
        "average_degree",
        "average_clustering",
        "network_density",
    ]

    structural_titles = [
        "Average degree",
        "Average clustering",
        "Network density",
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5),
    )

    for index, metric in enumerate(
        structural_metrics
    ):
        axes[index].bar(
            labels,
            dataframe[metric].astype(float),
        )

        axes[index].set_title(
            structural_titles[index]
        )

        axes[index].grid(
            axis="y",
            alpha=0.25,
        )

    fig.suptitle(
        "Experiment 002: Network Structural Comparison",
        fontsize=14,
    )

    fig.tight_layout()

    structure_path = (
        RESULTS_DIR
        / "experiment_002_network_structure.png"
    )

    fig.savefig(structure_path, dpi=300)
    plt.close(fig)

    # --------------------------------------------------------
    # FIGURE 3: BELIEF AND COMMUNITY OUTCOMES
    # --------------------------------------------------------

    belief_metrics = [
        "belief_dispersion",
        "community_opinion_gap",
        "belief_assortativity",
    ]

    belief_titles = [
        "Belief dispersion",
        "Community opinion gap",
        "Belief assortativity",
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5),
    )

    for index, metric in enumerate(
        belief_metrics
    ):
        axes[index].bar(
            labels,
            dataframe[metric].astype(float),
        )

        axes[index].set_title(
            belief_titles[index]
        )

        axes[index].grid(
            axis="y",
            alpha=0.25,
        )

    axes[2].set_ylabel(
        "Assortativity coefficient"
    )

    fig.suptitle(
        "Experiment 002: Belief and Community Comparison",
        fontsize=14,
    )

    fig.tight_layout()

    belief_path = (
        RESULTS_DIR
        / "experiment_002_belief_community.png"
    )

    fig.savefig(belief_path, dpi=300)
    plt.close(fig)

    print("\nComparison graphs generated successfully.")
    print(outcome_path)
    print(structure_path)
    print(belief_path)


# ============================================================
# FINAL COMPARISON REPORT
# ============================================================

def print_final_report(dataframe):
    print("\n")
    print("=" * 75)
    print("PROJECT PULSE — EXPERIMENT 002 FINAL RESULTS")
    print("=" * 75)

    columns = [
        "network",
        "awareness",
        "private_adoption",
        "public_expression",
        "information_sharing",
        "action",
        "belief_dispersion",
        "average_clustering",
        "belief_assortativity",
    ]

    display = dataframe[columns].copy()

    percentage_columns = [
        "awareness",
        "private_adoption",
        "public_expression",
        "information_sharing",
        "action",
    ]

    for column in percentage_columns:
        display[column] = display[column] * 100

    print(
        display.to_string(
            index=False,
            formatters={
                column: "{:.2f}%".format
                for column in percentage_columns
            },
        )
    )

    print("\n")
    print("TOP NETWORK BY OUTCOME")

    for metric in [
        "awareness",
        "private_adoption",
        "public_expression",
        "information_sharing",
        "action",
    ]:
        best_index = (
            dataframe[metric].astype(float).idxmax()
        )

        best_network = dataframe.loc[
            best_index,
            "network",
        ]

        best_value = float(
            dataframe.loc[best_index, metric]
        )

        print(
            f"{metric.replace('_', ' ').title()}: "
            f"{best_network} ({best_value * 100:.2f}%)"
        )

    print("\nBELIEF ASSORTATIVITY")

    for _, row in dataframe.iterrows():
        print(
            f"{row['network']}: "
            f"{float(row['belief_assortativity']):.4f}"
        )

    print("\n" + "=" * 75)
    print("EXPERIMENT 002 COMPLETED")
    print(f"All outputs saved in: {RESULTS_DIR}")
    print("=" * 75)


# ============================================================
# MAIN
# ============================================================

def main():
    print("\n")
    print("=" * 75)
    print("PROJECT PULSE")
    print("EXPERIMENT 002 — NETWORK STRUCTURE COMPARISON")
    print("=" * 75)

    print(f"Population: {POPULATION_SIZE}")
    print(
        f"Initial adoption: "
        f"{INITIAL_ADOPTION_RATE * 100:.1f}%"
    )
    print(f"Simulation steps: {SIMULATION_STEPS}")
    print(f"Social influence: {SOCIAL_INFLUENCE}")
    print(f"Base exposure: {BASE_EXPOSURE_PROBABILITY}")
    print(f"Random seed: {RANDOM_SEED}")

    results = []

    for network_type in NETWORKS:
        result = run_single_experiment(
            network_type,
            RANDOM_SEED,
        )

        results.append(result)

    dataframe = save_results(results)

    generate_comparison_graphs(dataframe)

    print_final_report(dataframe)


if __name__ == "__main__":
    main()
