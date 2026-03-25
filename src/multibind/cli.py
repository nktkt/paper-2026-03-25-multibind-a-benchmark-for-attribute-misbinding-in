"""
CLI for MultiBind benchmark.

Commands:
  multibind evaluate   - Run full evaluation on instances
  multibind build      - Build instances from images
  multibind report     - Generate reports from results
  multibind info       - Show configuration and version info
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from multibind import __version__
from multibind.config import MultibindConfig


console = Console()


@click.group()
@click.version_option(version=__version__, prog_name="multibind")
def main() -> None:
    """MultiBind: A Benchmark for Attribute Misbinding in T2I Generation."""
    pass


@main.command()
@click.option("--instances-dir", "-i", required=True, help="Directory with instance JSON files.")
@click.option("--output", "-o", default="./multibind_results/results.json", help="Output JSON path.")
@click.option("--config", "-c", default=None, help="Config JSON path (optional).")
@click.option("--device", "-d", default="cpu", help="Device for inference.")
@click.option("--fallback/--no-fallback", default=True, help="Use fallback specialists.")
def evaluate(instances_dir: str, output: str, config: str | None, device: str, fallback: bool) -> None:
    """Run full MultiBind evaluation on a set of instances."""
    from multibind.config import AttributeDimension, EvaluationConfig, SpecialistConfig
    from multibind.data.dataset import MultibindDataset
    from multibind.evaluation.benchmark import MultibindBenchmark

    console.print(f"[bold blue]MultiBind Evaluation v{__version__}[/bold blue]")
    console.print(f"Instances: {instances_dir}")
    console.print(f"Output:    {output}")

    # Load config
    if config:
        with open(config) as f:
            cfg_data = json.load(f)
        mb_config = MultibindConfig(**cfg_data)
    else:
        mb_config = MultibindConfig()

    # Override device and fallback
    for dim in mb_config.evaluation.specialists:
        mb_config.evaluation.specialists[dim].device = device
        mb_config.evaluation.specialists[dim].use_fallback = fallback

    # Load dataset
    dataset = MultibindDataset(root=instances_dir, load_images=False)
    console.print(f"Loaded {len(dataset)} instances")

    if len(dataset) == 0:
        console.print("[red]No instances found. Exiting.[/red]")
        sys.exit(1)

    # Run benchmark
    benchmark = MultibindBenchmark(mb_config)
    instances = [dataset[i]["instance"] for i in range(len(dataset))]
    result = benchmark.evaluate_batch(instances)

    # Save results
    result.save(output)
    console.print(f"[green]Results saved to {output}[/green]")

    # Print summary
    _print_summary(result.aggregate)


@main.command()
@click.option("--image-dir", "-i", required=True, help="Directory with source images.")
@click.option("--output-dir", "-o", default="./multibind_instances", help="Output directory.")
@click.option("--num-subjects", "-n", default=2, type=int, help="Expected subjects per image.")
def build(image_dir: str, output_dir: str, num_subjects: int) -> None:
    """Build MultiBind instances from source images."""
    from multibind.data.instance_builder import InstanceBuilder

    console.print(f"[bold blue]MultiBind Instance Builder[/bold blue]")

    builder = InstanceBuilder(output_dir=output_dir)
    image_dir_path = Path(image_dir)

    if not image_dir_path.exists():
        console.print(f"[red]Image directory not found: {image_dir}[/red]")
        sys.exit(1)

    image_files = sorted(
        p for p in image_dir_path.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    console.print(f"Found {len(image_files)} images")

    instances = []
    for img_path in image_files:
        try:
            instance = builder.build_synthetic(num_subjects=num_subjects)
            instances.append(instance)
            console.print(f"  Built: {instance.instance_id}")
        except Exception as e:
            console.print(f"  [red]Failed: {img_path.name} - {e}[/red]")

    # Save instances as JSON
    from multibind.data.dataset import MultibindDataset

    ds = MultibindDataset(root=output_dir, instances=instances)
    ds.save_instances()
    console.print(f"[green]Saved {len(instances)} instances to {output_dir}[/green]")


@main.command()
@click.option("--results", "-r", required=True, help="Path to results JSON.")
def report(results: str) -> None:
    """Generate a human-readable report from benchmark results."""
    with open(results) as f:
        data = json.load(f)

    console.print(f"[bold blue]MultiBind Benchmark Report[/bold blue]")
    console.print(f"Instances: {data.get('num_instances', 'N/A')}")
    console.print()

    if "aggregate" in data and "per_dimension" in data["aggregate"]:
        _print_summary(data["aggregate"])


@main.command()
def info() -> None:
    """Show MultiBind configuration and version info."""
    console.print(f"[bold blue]MultiBind v{__version__}[/bold blue]")
    console.print()

    config = MultibindConfig()
    table = Table(title="Default Configuration")
    table.add_column("Parameter", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Output directory", config.output_dir)
    table.add_row("Seed", str(config.seed))
    table.add_row("Num workers", str(config.num_workers))
    table.add_row("IoU threshold", str(config.evaluation.iou_match_threshold))

    for dim, spec in config.evaluation.specialists.items():
        table.add_row(f"Specialist: {dim.value}", spec.model_name)

    console.print(table)

    console.print()
    dims_table = Table(title="Attribute Dimensions")
    dims_table.add_column("Dimension", style="cyan")
    dims_table.add_column("Type", style="green")
    dims_table.add_column("thresh_cons", style="yellow")
    dims_table.add_column("thresh_conf", style="yellow")

    dim_types = {
        "face_identity": "preserve",
        "appearance": "preserve",
        "pose": "edit",
        "expression": "edit",
    }

    for dim, thresh in config.evaluation.thresholds.items():
        dims_table.add_row(
            dim.value,
            dim_types.get(dim.value, "unknown"),
            str(thresh.thresh_cons),
            str(thresh.thresh_conf),
        )

    console.print(dims_table)


def _print_summary(aggregate: dict) -> None:
    """Print a summary table of aggregate results."""
    if "per_dimension" not in aggregate:
        console.print("[yellow]No per-dimension results to display.[/yellow]")
        return

    table = Table(title="Aggregate Results by Dimension")
    table.add_column("Dimension", style="cyan", no_wrap=True)
    table.add_column("Success Rate", style="green", justify="right")
    table.add_column("Confusion Rate", style="red", justify="right")
    table.add_column("Drift Rate", style="yellow", justify="right")
    table.add_column("JS Shift", style="blue", justify="right")

    for dim, stats in aggregate["per_dimension"].items():
        table.add_row(
            dim,
            f"{stats['mean_success_rate']:.4f}",
            f"{stats['mean_confusion_rate']:.4f}",
            f"{stats['mean_drift_rate']:.4f}",
            f"{stats['mean_js_shift']:.6f}",
        )

    console.print(table)

    # Pattern distribution
    console.print()
    for dim, stats in aggregate["per_dimension"].items():
        if "pattern_distribution" in stats:
            console.print(f"[bold]{dim}[/bold] pattern distribution: {stats['pattern_distribution']}")


if __name__ == "__main__":
    main()
