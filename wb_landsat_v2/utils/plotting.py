"""Plotting utilities for publication-quality figures and PDF output."""

import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path


def setup_pdf_style():
    """Configure matplotlib for publication-quality PDF output."""
    mpl.rcParams['figure.dpi'] = 300
    mpl.rcParams['savefig.dpi'] = 300
    mpl.rcParams['pdf.fonttype'] = 42  # TrueType fonts for editable text in Illustrator
    mpl.rcParams['ps.fonttype'] = 42   # TrueType fonts for PS output as well
    mpl.rcParams['font.size'] = 11
    mpl.rcParams['font.family'] = 'sans-serif'
    mpl.rcParams['axes.labelsize'] = 12
    mpl.rcParams['axes.titlesize'] = 14
    mpl.rcParams['xtick.labelsize'] = 10
    mpl.rcParams['ytick.labelsize'] = 10
    mpl.rcParams['legend.fontsize'] = 10
    mpl.rcParams['lines.linewidth'] = 1.5
    mpl.rcParams['patch.linewidth'] = 0.5
    mpl.rcParams['axes.linewidth'] = 1.0
    mpl.rcParams['grid.linewidth'] = 0.8
    mpl.rcParams['xtick.major.width'] = 1.0
    mpl.rcParams['ytick.major.width'] = 1.0


def ensure_output_dir(output_dir):
    """Create output directory if it doesn't exist.
    
    Parameters
    ----------
    output_dir : str or Path
        Path to output directory
    
    Returns
    -------
    Path
        Path object pointing to the directory
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def save_figure_pdf(fig, output_path, filename, bbox_inches='tight', pad_inches=0.1):
    """Save matplotlib figure as PDF with standard settings.
    
    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save
    output_path : str or Path
        Output directory path
    filename : str
        Filename (with or without .pdf extension)
    bbox_inches : str, optional
        Bounding box setting for savefig, by default 'tight'
    pad_inches : float, optional
        Padding around figure in inches, by default 0.1
    
    Returns
    -------
    Path
        Full path to saved PDF file
    """
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Ensure .pdf extension
    if not filename.endswith('.pdf'):
        filename = filename + '.pdf'
    
    filepath = output_path / filename
    fig.savefig(filepath, format='pdf', bbox_inches=bbox_inches, pad_inches=pad_inches)
    print(f"Saved: {filepath}")
    
    return filepath


def close_figure(fig):
    """Close a figure to free memory.
    
    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to close
    """
    plt.close(fig)
