
from dataclasses import replace, asdict
from pathlib import Path
import json

import pandas as pd

from src.pulse.engine import PulseModel


def run_single_experiment(config, output_dir="results", name="experiment_001"):
    """
    Run one simulation and save its results.
    """

    model = PulseModel(config=config)

    history = model.run()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------
    # SAVE TIME SERIES
    # -----------------------------------------

    timeseries = pd.DataFrame(history)

    timeseries_path = (
        output_path / f"{name}_timeseries.csv"
    )

    timeseries.to_csv(
        timeseries_path,
        index=False
    )

    # -----------------------------------------
    # SAVE FINAL AGENT PROFILES
    # -----------------------------------------

    agent_records = []

    for agent in model.population:

        record = {
            "agent_id": agent.agent_id,

            "belief": agent.belief,
            "uncertainty": agent.uncertainty,
            "evidence_strength": agent.evidence_strength,

            "aware": agent.aware,
            "exposure_count": agent.exposure_count,

            "privately_adopted": agent.privately_adopted,
            "intention": agent.intention,

            "publicly_expressed": agent.publicly_expressed,
            "shared_information": agent.shared_information,
            "performed_action": agent.performed_action,

            "adoption_threshold": agent.adoption_threshold,
        }

        for trait, value in agent.traits.items():
            record[f"trait_{trait}"] = value

        for moral_value, value in agent.moral_values.items():
            record[f"moral_{moral_value}"] = value

        for source, trust in agent.source_trust.items():
            record[f"trust_{source}"] = trust

        agent_records.append(record)

    agents_dataframe = pd.DataFrame(agent_records)

    agents_path = (
        output_path / f"{name}_agents_final.csv"
    )

    agents_dataframe.to_csv(
        agents_path,
        index=False
    )

    # -----------------------------------------
    # SAVE SUMMARY
    # -----------------------------------------

    final_metrics = history[-1]

    summary = {
        "experiment_name": name,
        "configuration": asdict(config),
        "initial_metrics": history[0],
        "final_metrics": final_metrics,
        "total_time_steps": config.simulation_steps,
        "population_size": config.population_size,
        "network": model.network.get_network_summary(),
    }

    summary_path = (
        output_path / f"{name}_summary.json"
    )

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=4
        )

    return {
        "model": model,
        "history": history,
        "timeseries": timeseries,
        "agents": agents_dataframe,
        "summary": summary,
        "files": {
            "timeseries": str(timeseries_path),
            "agents": str(agents_path),
            "summary": str(summary_path),
        }
    }


def run_replicates(
    config,
    number_of_runs=5,
    output_dir="results"
):
    """
    Repeat the same experiment with different random seeds.

    This helps measure how much outcomes vary because
    of stochastic simulation behaviour.
    """

    if number_of_runs < 1:
        raise ValueError(
            "Number of runs must be at least 1."
        )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    replicate_results = []

    for run_number in range(number_of_runs):

        run_seed = config.random_seed + run_number

        run_config = replace(
            config,
            random_seed=run_seed
        )

        model = PulseModel(config=run_config)

        history = model.run()

        final_metrics = history[-1]

        replicate_record = {
            "run": run_number + 1,
            "seed": run_seed,
            "final_aware_rate": final_metrics["aware_rate"],
            "final_adoption_rate": final_metrics["adoption_rate"],
            "final_expression_rate": final_metrics["expression_rate"],
            "final_sharing_rate": final_metrics["sharing_rate"],
            "final_action_rate": final_metrics["action_rate"],
            "final_mean_belief": final_metrics["mean_belief"],
            "final_belief_std": final_metrics["belief_std"],
        }

        replicate_results.append(replicate_record)

    dataframe = pd.DataFrame(replicate_results)

    csv_path = output_path / "replicate_results.csv"

    dataframe.to_csv(
        csv_path,
        index=False
    )

    numeric_columns = [
        column
        for column in dataframe.columns
        if column not in ["run", "seed"]
    ]

    statistics = {}

    for column in numeric_columns:

        statistics[column] = {
            "mean": float(dataframe[column].mean()),
            "standard_deviation": float(
                dataframe[column].std(ddof=1)
            ) if number_of_runs > 1 else 0.0,
            "minimum": float(dataframe[column].min()),
            "maximum": float(dataframe[column].max()),
        }

    summary = {
        "number_of_runs": number_of_runs,
        "base_seed": config.random_seed,
        "statistics": statistics,
    }

    json_path = output_path / "replicate_summary.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=4
        )

    return dataframe, summary


def run_sensitivity_analysis(
    config,
    social_influence_values,
    output_dir="results"
):
    """
    Compare outcomes under different social influence settings.

    Each setting uses the same random seed. This provides
    a controlled comparison, although stochastic pathways
    can still diverge as the parameter changes.
    """

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    results = []

    for influence in social_influence_values:

        if not 0 <= influence <= 1:
            raise ValueError(
                "Social influence values must be between 0 and 1."
            )

        experiment_config = replace(
            config,
            social_influence=influence
        )

        model = PulseModel(
            config=experiment_config
        )

        history = model.run()

        final = history[-1]

        results.append({
            "social_influence": influence,
            "aware_rate": final["aware_rate"],
            "adoption_rate": final["adoption_rate"],
            "expression_rate": final["expression_rate"],
            "sharing_rate": final["sharing_rate"],
            "action_rate": final["action_rate"],
            "mean_belief": final["mean_belief"],
            "belief_std": final["belief_std"],
        })

    dataframe = pd.DataFrame(results)

    csv_path = (
        output_path / "sensitivity_analysis.csv"
    )

    dataframe.to_csv(
        csv_path,
        index=False
    )

    return dataframe
