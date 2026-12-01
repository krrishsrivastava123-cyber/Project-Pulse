
import numpy as np


def calculate_metrics(
    population,
    time_step: int,
    events=None,
    network_summary=None
):
    total = len(population)

    if total == 0:
        raise ValueError("Cannot calculate metrics for an empty population.")

    aware = sum(agent.aware for agent in population)

    adopted = sum(
        agent.privately_adopted
        for agent in population
    )

    expressed = sum(
        agent.publicly_expressed
        for agent in population
    )

    shared = sum(
        agent.shared_information
        for agent in population
    )

    acted = sum(
        agent.performed_action
        for agent in population
    )

    beliefs = np.array(
        [agent.belief for agent in population],
        dtype=float
    )

    uncertainties = np.array(
        [agent.uncertainty for agent in population],
        dtype=float
    )

    intentions = np.array(
        [agent.intention for agent in population],
        dtype=float
    )

    metrics = {
        "time_step": time_step,

        "population": total,

        "aware_count": aware,
        "aware_rate": aware / total,

        "adopted_count": adopted,
        "adoption_rate": adopted / total,

        "expressed_count": expressed,
        "expression_rate": expressed / total,

        "shared_count": shared,
        "sharing_rate": shared / total,

        "action_count": acted,
        "action_rate": acted / total,

        "mean_belief": float(np.mean(beliefs)),
        "belief_std": float(np.std(beliefs)),

        "mean_uncertainty": float(np.mean(uncertainties)),
        "mean_intention": float(np.mean(intentions)),
    }

    if events is not None:
        metrics.update(events)

    if network_summary is not None:
        metrics["network_average_degree"] = (
            network_summary["average_degree"]
        )

        metrics["network_average_clustering"] = (
            network_summary["average_clustering"]
        )

    return metrics
