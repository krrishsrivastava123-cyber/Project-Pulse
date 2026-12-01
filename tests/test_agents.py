
from src.pulse.agents import (
    generate_population,
    TRAIT_NAMES,
    MORAL_VALUES,
)


def test_population_size():
    population = generate_population(100, seed=42)
    assert len(population) == 100


def test_agent_ids_are_unique():
    population = generate_population(100, seed=42)

    ids = [agent.agent_id for agent in population]

    assert len(ids) == len(set(ids))


def test_trait_values_are_valid():
    population = generate_population(100, seed=42)

    for agent in population:
        for trait in TRAIT_NAMES:
            assert 0 <= agent.traits[trait] <= 1


def test_moral_values_are_valid():
    population = generate_population(100, seed=42)

    for agent in population:
        for value in MORAL_VALUES:
            assert 0 <= agent.moral_values[value] <= 1


def test_agents_have_different_profiles():
    population = generate_population(100, seed=42)

    profiles = [
        tuple(agent.traits.values())
        + tuple(agent.moral_values.values())
        for agent in population
    ]

    assert len(profiles) == len(set(profiles))


def test_seed_reproduces_population():
    population_a = generate_population(10, seed=42)
    population_b = generate_population(10, seed=42)

    assert population_a[0].traits == population_b[0].traits
    assert population_a[0].moral_values == population_b[0].moral_values
