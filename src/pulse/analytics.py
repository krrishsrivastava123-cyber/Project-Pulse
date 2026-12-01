
import numpy as np
import networkx as nx


def detect_communities(graph):
    """
    Detect structural communities using greedy modularity.

    The community assignments depend on network structure,
    not on the agents' beliefs.
    """

    if graph.number_of_nodes() == 0:
        return []

    if graph.number_of_edges() == 0:
        return [{node} for node in graph.nodes()]

    if graph.number_of_nodes() < 3:
        return [set(graph.nodes())]

    communities = list(
        nx.community.greedy_modularity_communities(graph)
    )

    return communities


def calculate_population_analytics(
    population,
    graph,
    communities=None,
):
    """
    Calculate opinion dispersion, echo-chamber tendency,
    and community-level belief differences.
    """

    if not population:
        return {
            "belief_polarization": 0.0,
            "opinion_extremity": 0.0,
            "echo_chamber_index": 0.0,
            "community_count": 0,
            "community_opinion_gap": 0.0,
            "modularity": 0.0,
            "community_opinions": [],
        }

    beliefs = np.array(
        [float(agent.belief) for agent in population],
        dtype=float,
    )

    # Overall dispersion of beliefs.
    polarization = float(np.std(beliefs))

    # Average absolute belief strength.
    extremity = float(np.mean(np.abs(beliefs)))

    # Measure whether connected agents tend to hold
    # beliefs on the same side of zero.
    same_side = 0
    eligible_edges = 0

    for u, v in graph.edges():

        belief_u = float(population[u].belief)
        belief_v = float(population[v].belief)

        if belief_u == 0 or belief_v == 0:
            continue

        eligible_edges += 1

        if (belief_u > 0) == (belief_v > 0):
            same_side += 1

    echo_chamber = (
        same_side / eligible_edges
        if eligible_edges else 0.0
    )

    if communities is None:
        communities = detect_communities(graph)

    community_opinions = []
    community_means = []

    for community_id, members in enumerate(communities):

        member_ids = [
            int(agent_id)
            for agent_id in members
            if 0 <= int(agent_id) < len(population)
        ]

        if not member_ids:
            continue

        member_beliefs = np.array(
            [population[i].belief for i in member_ids],
            dtype=float,
        )

        mean_belief = float(np.mean(member_beliefs))

        mean_adoption = float(
            np.mean([
                population[i].privately_adopted
                for i in member_ids
            ])
        )

        community_means.append(mean_belief)

        community_opinions.append({
            "community_id": int(community_id),
            "size": len(member_ids),
            "mean_belief": round(mean_belief, 5),
            "adoption_rate": round(mean_adoption, 5),
        })

    community_gap = (
        float(np.std(community_means))
        if community_means else 0.0
    )

    try:
        modularity = (
            float(nx.community.modularity(graph, communities))
            if graph.number_of_edges() else 0.0
        )
    except (ZeroDivisionError, ValueError):
        modularity = 0.0

    return {
        "belief_polarization": polarization,
        "opinion_extremity": extremity,
        "echo_chamber_index": float(echo_chamber),
        "community_count": len(community_opinions),
        "community_opinion_gap": community_gap,
        "modularity": modularity,
        "community_opinions": community_opinions,
    }
