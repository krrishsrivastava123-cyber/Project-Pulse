
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_simulation_results(
    timeseries,
    agents,
    output_dir="results"
):

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------
    # GRAPH 1: AWARENESS
    # -----------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        timeseries["time_step"],
        timeseries["aware_rate"],
        label="Awareness"
    )

    plt.xlabel("Time step")
    plt.ylabel("Population proportion")
    plt.title("Information Awareness Over Time")

    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True)

    plt.savefig(
        output_path / "awareness.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -----------------------------------------
    # GRAPH 2: PRIVATE ADOPTION
    # -----------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        timeseries["time_step"],
        timeseries["adoption_rate"],
        label="Private adoption"
    )

    plt.xlabel("Time step")
    plt.ylabel("Population proportion")
    plt.title("Private Adoption Over Time")

    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True)

    plt.savefig(
        output_path / "adoption.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -----------------------------------------
    # GRAPH 3: PUBLIC BEHAVIOUR
    # -----------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        timeseries["time_step"],
        timeseries["expression_rate"],
        label="Public expression"
    )

    plt.plot(
        timeseries["time_step"],
        timeseries["sharing_rate"],
        label="Information sharing"
    )

    plt.plot(
        timeseries["time_step"],
        timeseries["action_rate"],
        label="Action"
    )

    plt.xlabel("Time step")
    plt.ylabel("Population proportion")
    plt.title("Observable Behaviour Over Time")

    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True)

    plt.savefig(
        output_path / "behaviour.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -----------------------------------------
    # GRAPH 4: FINAL BELIEF DISTRIBUTION
    # -----------------------------------------

    plt.figure(figsize=(10, 6))

    plt.hist(
        agents["belief"],
        bins=30,
        edgecolor="black"
    )

    plt.xlabel("Belief position (-1 to +1)")
    plt.ylabel("Number of agents")
    plt.title("Final Population Belief Distribution")

    plt.grid(True)

    plt.savefig(
        output_path / "belief_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Graphs saved successfully.")
