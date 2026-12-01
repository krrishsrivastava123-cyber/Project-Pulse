
import argparse

from src.pulse.config import SimulationConfig

from src.pulse.experiments import (
    run_single_experiment,
    run_replicates,
    run_sensitivity_analysis,
)

from src.pulse.visualization import (
    plot_simulation_results,
)


def main():

    parser = argparse.ArgumentParser(
        description="Project Pulse - Human Information Processing Simulation"
    )

    parser.add_argument(
        "--replicates",
        type=int,
        default=0,
        help="Number of additional runs with different random seeds."
    )

    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="Run social influence sensitivity analysis."
    )

    args = parser.parse_args()

    # -----------------------------------------
    # EXPERIMENT 001 CONFIGURATION
    # -----------------------------------------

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

    print("=" * 55)
    print("PROJECT PULSE")
    print("Human Information Processing Simulation")
    print("=" * 55)

    print("\nExperiment 001")
    print(f"Population: {config.population_size}")
    print(f"Initial adoption: {config.initial_adoption_rate:.0%}")
    print(f"Simulation steps: {config.simulation_steps}")
    print(f"Social influence: {config.social_influence}")
    print(f"Random seed: {config.random_seed}")

    # -----------------------------------------
    # RUN BASELINE EXPERIMENT
    # -----------------------------------------

    print("\nRunning baseline experiment...")

    result = run_single_experiment(
        config=config,
        output_dir="results",
        name="experiment_001"
    )

    # -----------------------------------------
    # GENERATE GRAPHS
    # -----------------------------------------

    print("\nGenerating graphs...")

    plot_simulation_results(
        timeseries=result["timeseries"],
        agents=result["agents"],
        output_dir="results"
    )

    # -----------------------------------------
    # DISPLAY FINAL RESULTS
    # -----------------------------------------

    final = result["summary"]["final_metrics"]

    print("\n" + "=" * 55)
    print("EXPERIMENT 001 RESULTS")
    print("=" * 55)

    print(f"Awareness: {final['aware_rate']:.2%}")
    print(f"Private adoption: {final['adoption_rate']:.2%}")
    print(f"Public expression: {final['expression_rate']:.2%}")
    print(f"Information sharing: {final['sharing_rate']:.2%}")
    print(f"Action: {final['action_rate']:.2%}")

    print(f"Mean belief: {final['mean_belief']:.4f}")
    print(f"Belief standard deviation: {final['belief_std']:.4f}")

    # -----------------------------------------
    # OPTIONAL: REPEATED EXPERIMENTS
    # -----------------------------------------

    if args.replicates > 0:

        print("\nRunning repeated experiments...")

        replicate_data, replicate_summary = run_replicates(
            config=config,
            number_of_runs=args.replicates,
            output_dir="results"
        )

        print("\nReplicate results:")
        print(replicate_data.to_string(index=False))

        print("\nReplicate statistics:")
        print(replicate_summary)

    # -----------------------------------------
    # OPTIONAL: SENSITIVITY ANALYSIS
    # -----------------------------------------

    if args.sensitivity:

        print("\nRunning sensitivity analysis...")

        sensitivity_data = run_sensitivity_analysis(
            config=config,
            social_influence_values=[
                0.0,
                0.2,
                0.4,
                0.6,
                0.8,
                1.0
            ],
            output_dir="results"
        )

        print("\nSensitivity results:")
        print(sensitivity_data.to_string(index=False))

    print("\n" + "=" * 55)
    print("PROJECT PULSE COMPLETED")
    print("Check the results folder for output files.")
    print("=" * 55)


if __name__ == "__main__":
    main()
