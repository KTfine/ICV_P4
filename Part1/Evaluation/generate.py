"""Generate the four separate Part 1 publication outputs from saved records."""
from pathlib import Path

def generate(source,output):
    source,output=Path(source),Path(output)
    from Part1.Evaluation import main_table, render_comparison, convergence, flowchart
    for module in (main_table,render_comparison,convergence,flowchart):module.generate(source,output)
