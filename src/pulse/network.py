
import networkx as nx
import numpy as np


class SocialNetwork:

    def __init__(
        self,
        population_size: int,
        attachment_edges: int = 3,
        seed: int = 42
    ):
        if population_size < 2:
            raise ValueError("Network requires at least 2 agents.")

        if attachment_edges < 1:
            raise ValueError("Attachment edges must be positive.")

        if attachment_edges >= population_size:
            raise ValueError("Attachment edges must be smaller than population.")

        self.population_size = population_size
        self.rng = np.random.default_rng(seed)

        self.graph = nx.barabasi_albert_graph(
            n=population_size,
            m=attachment_edges,
            seed=seed
        )

        # Assign an individual relationship strength to every edge.
        for u, v in self.graph.edges():
            self.graph[u][v]["strength"] = float(
                self.rng.beta(2.0, 2.0)
            )

    def get_neighbours(self, agent_id: int):
        return list(self.graph.neighbors(agent_id))

    def get_tie_strength(self, agent_a: int, agent_b: int):
        if not self.graph.has_edge(agent_a, agent_b):
            return 0.0

        return self.graph[agent_a][agent_b]["strength"]

    def get_average_degree(self):
        return float(
            np.mean([degree for _, degree in self.graph.degree()])
        )

    def get_degree(self, agent_id: int):
        return self.graph.degree(agent_id)

    def get_average_clustering(self):
        return float(nx.average_clustering(self.graph))

    def get_network_summary(self):
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "average_degree": self.get_average_degree(),
            "average_clustering": self.get_average_clustering(),
        }
