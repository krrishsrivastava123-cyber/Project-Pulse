"""Generate and inspect a synthetic Project Pulse population."""
import argparse
import numpy as np
from pulse.agents import create_agents, export_agent_profiles


def main():
    parser = argparse.ArgumentParser(description="Generate unique synthetic agent profiles")
    parser.add_argument("--population", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs/agent_profiles.csv")
    parser.add_argument("--show", type=int, default=5)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    agents = create_agents(args.population, rng)
    export_agent_profiles(agents, args.output)
    print(f"Generated {len(agents)} agents using seed {args.seed}.")
    print(f"Saved all profiles to: {args.output}\n")
    for agent in agents[:max(0, args.show)]:
        print(f"Agent {agent.agent_id}")
        print("  Traits:", {name: round(getattr(agent, name), 3) for name in (
            "susceptibility", "trust_propensity", "conformity", "reactance",
            "cognitive_flexibility", "risk_tolerance", "empathy",
            "analytical_thinking", "openness", "patience", "impulsivity",
            "identity_strength")})
        print("  Moral values:", {k: round(v, 3) for k, v in agent.values.items()}, "\n")
    vectors = np.vstack([agent.profile_vector() for agent in agents])
    print(f"Unique complete profiles: {len(np.unique(vectors.round(8), axis=0))}/{len(agents)}")
    if len(agents) > 1:
        pairs = set()
        target = min(10000, len(agents) * (len(agents) - 1) // 2)
        while len(pairs) < target:
            a, b = rng.integers(0, len(agents), size=2)
            if a != b:
                pairs.add((min(int(a), int(b)), max(int(a), int(b))))
        distances = [np.linalg.norm(vectors[a] - vectors[b]) for a, b in pairs]
        print(f"Mean sampled profile distance: {np.mean(distances):.3f}")
        print(f"Minimum sampled profile distance: {np.min(distances):.3f}")


if __name__ == "__main__":
    main()
