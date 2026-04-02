"""
Command-line interface for the Addoha AI Investment Agent.
"""
import json
from pathlib import Path

import click
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box
from rich.prompt import FloatPrompt, IntPrompt, Prompt

from addoha.config import REGIONS

console = Console()

DEFAULT_DATA_PATH  = Path("data/raw/training.csv")
DEFAULT_MODELS_DIR = Path("models/saved")


@click.group()
def main():
    """Addoha AI Investment Decision Agent."""
    pass


@main.command("generate-data")
@click.option("--samples", default=8000, show_default=True)
@click.option("--output",  default=str(DEFAULT_DATA_PATH), show_default=True)
@click.option("--seed",    default=42, show_default=True)
def generate_data(samples, output, seed):
    """Generate synthetic training data with stochastic lifecycle simulation."""
    from addoha.data.generator import SyntheticDataGenerator
    console.print(f"[cyan]Generating {samples} projects with lifecycle simulation...[/cyan]")
    gen = SyntheticDataGenerator()
    df  = gen.generate(n_samples=samples, seed=seed)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    console.print(f"[green]Saved {len(df)} samples to {out}[/green]")


@main.command("train")
@click.option("--data",        default=str(DEFAULT_DATA_PATH), show_default=True)
@click.option("--models-dir",  default=str(DEFAULT_MODELS_DIR), show_default=True)
@click.option("--cv-folds",    default=5, show_default=True)
@click.option("--search-iter", default=30, show_default=True, help="RandomizedSearchCV iterations")
def train(data, models_dir, cv_folds, search_iter):
    """Train all models with hyperparameter search and model comparison."""
    from addoha.models.trainer import AddohaTrainer
    trainer = AddohaTrainer(models_dir=Path(models_dir))
    trainer.train_all(
        data_path=Path(data), cv_folds=cv_folds, n_search_iter=search_iter,
    )


@main.command("predict")
@click.option("--models-dir",  default=str(DEFAULT_MODELS_DIR), show_default=True)
@click.option("--input",       default=None, help="JSON file with project data")
@click.option("--interactive", "interactive_mode", is_flag=True, default=False)
def predict(models_dir, input, interactive_mode):
    """Predict investment viability for a single project."""
    from addoha.inference.predictor import AddohaPredictor
    predictor = AddohaPredictor(models_dir=Path(models_dir))

    if input:
        with open(input) as f:
            project_data = json.load(f)
    elif interactive_mode:
        project_data = _interactive_input()
    else:
        console.print("[yellow]Use --input <file.json> or --interactive[/yellow]")
        return

    result = predictor.predict(project_data)
    _print_result(result)


def _interactive_input() -> dict:
    console.print(Panel("[bold]Addoha Investment Agent — Project Input[/bold]", style="cyan"))
    name   = Prompt.ask("Project name", default="New Project")
    regions = list(REGIONS.keys())
    console.print(f"Regions: {', '.join(regions)}")
    region = Prompt.ask("Region", choices=regions)
    rdata  = REGIONS[region]
    console.print(
        f"[dim]{region}: Land {rdata['land_price_range'][0]:,}–{rdata['land_price_range'][1]:,}, "
        f"Sell {rdata['selling_price_range'][0]:,}–{rdata['selling_price_range'][1]:,} MAD/m²[/dim]"
    )
    ptype      = Prompt.ask("Type", choices=["social", "mid_range", "premium"])
    land       = FloatPrompt.ask("Land price (MAD/m²)")
    const      = FloatPrompt.ask("Construction cost (MAD/m²)")
    sell       = FloatPrompt.ask("Selling price (MAD/m²)")
    units      = IntPrompt.ask("Units")
    area       = FloatPrompt.ask("Total area (m²)")
    demo       = FloatPrompt.ask("Demographic score (1–10)")
    infra      = FloatPrompt.ask("Infrastructure score (1–10)")
    demand     = FloatPrompt.ask("Demand score (1–10)")
    velocity   = FloatPrompt.ask("Sales velocity (1–10)")
    rate       = FloatPrompt.ask("Financing rate (e.g. 0.065)")
    dur        = IntPrompt.ask("Duration (months)")
    return {
        "project_name": name, "region": region, "project_type": ptype,
        "land_price_per_m2": land, "construction_cost_per_m2": const,
        "expected_selling_price_per_m2": sell, "num_units": units,
        "total_area_m2": area, "demographic_score": demo,
        "infrastructure_score": infra, "market_demand_score": demand,
        "sales_velocity_score": velocity, "financing_rate": rate,
        "project_duration_months": dur,
    }


def _print_result(r) -> None:
    rc = {"Pursue": "green", "Adjust": "yellow", "Reject": "red"}
    rk = {"Low": "green", "Medium": "yellow", "High": "red"}
    console.print(Panel(
        f"[bold]Project:[/bold] {r.project_name}\n"
        f"[bold]Recommendation:[/bold] [{rc[r.recommendation]}]{r.recommendation}[/{rc[r.recommendation]}] "
        f"({r.confidence:.0%} confidence)\n"
        f"[bold]Predicted ROI:[/bold] {r.predicted_roi_pct:.1f}%  |  "
        f"[bold]Projected ROI:[/bold] {r.projected_roi_pct:.1f}%  |  "
        f"[bold]Gap:[/bold] {r.roi_gap:+.1f}pp\n"
        f"[bold]Risk:[/bold] [{rk[r.predicted_risk_level]}]{r.predicted_risk_level}[/{rk[r.predicted_risk_level]}]  |  "
        f"[bold]TTP:[/bold] {r.predicted_ttp_months} months",
        title="[bold cyan]Investment Decision[/bold cyan]",
        border_style="cyan",
    ))
    t = Table(box=box.SIMPLE)
    t.add_column("Metric"); t.add_column("Value", justify="right")
    t.add_row("Total Investment", f"{r.total_investment_mad:,.0f} MAD")
    t.add_row("Estimated Revenue", f"{r.estimated_revenue_mad:,.0f} MAD")
    t.add_row("Break-even Price", f"{r.break_even_price_per_m2:,.0f} MAD/m²")
    t.add_row("Safety Margin", f"{r.safety_margin_pct:.1f}%")
    if r.benchmark_roi:
        t.add_row("Benchmark ROI", f"{r.benchmark_roi:.0f}%")
        t.add_row("vs Benchmark", f"{r.benchmark_gap:+.1f}pp")
    console.print(t)

    expl = r.explanation
    console.print(f"\n[bold]{expl.get('summary', '')}[/bold]")
    ra = expl.get("roi_analysis", {})
    if ra:
        console.print(f"\n[dim]{ra.get('assessment', '')}[/dim]")
    for w in expl.get("warnings", []):
        console.print(f"  [red]⚠ {w}[/red]")
    for s in expl.get("suggestions", []):
        console.print(f"  [yellow]→ {s}[/yellow]")


@main.command("batch-predict")
@click.option("--input",      required=True)
@click.option("--output",     required=True)
@click.option("--models-dir", default=str(DEFAULT_MODELS_DIR), show_default=True)
def batch_predict(input, output, models_dir):
    """Run predictions for all projects in a CSV."""
    from addoha.inference.predictor import AddohaPredictor
    predictor = AddohaPredictor(models_dir=Path(models_dir))
    df = pd.read_csv(input)
    console.print(f"[cyan]Processing {len(df)} projects...[/cyan]")
    results = []
    for _, row in df.iterrows():
        try:
            r = predictor.predict(row.to_dict())
            results.append({
                "project_name": r.project_name,
                "recommendation": r.recommendation,
                "confidence": r.confidence,
                "predicted_roi_pct": r.predicted_roi_pct,
                "projected_roi_pct": r.projected_roi_pct,
                "roi_gap": r.roi_gap,
                "risk_level": r.predicted_risk_level,
                "ttp_months": r.predicted_ttp_months,
                "safety_margin_pct": r.safety_margin_pct,
                "total_investment_mad": r.total_investment_mad,
            })
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
    pd.DataFrame(results).to_csv(output, index=False)
    console.print(f"[green]Saved {len(results)} results to {output}[/green]")


@main.command("evaluate")
@click.option("--models-dir", default=str(DEFAULT_MODELS_DIR), show_default=True)
def evaluate(models_dir):
    """Print model performance metrics and report file locations."""
    from addoha.evaluation.metrics import print_metrics_report
    print_metrics_report(Path(models_dir))


@main.command("serve")
@click.option("--port", default=8501, show_default=True)
def serve(port):
    """Launch the Streamlit web application."""
    import subprocess, sys
    app_path = Path(__file__).parent / "web_app.py"
    console.print(f"[cyan]Launching web app on http://localhost:{port}[/cyan]")
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", str(app_path),
        "--server.port", str(port),
    ])


if __name__ == "__main__":
    main()
