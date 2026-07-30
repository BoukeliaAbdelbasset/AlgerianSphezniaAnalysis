"""
SphezniaAnalysis: Pharmaco-Metabolic Phenotyping in Schizophrenia
==================================================================

A publication-grade computational framework for unsupervised biological stratification,
Antipsychotic Metabolic Burden Index (AMBI) computation, non-parametric statistical inference,
and predictive machine learning of treatment side-effect burden in schizophrenia.
"""

from .data_loader import DataLoader
from .clustering import PhenotypeClustering
from .stats import StatisticalEngine
from .ambi import AMBICalculator
from .modeling import PredictiveModeler
from .visualization import PublicationVisualizer

__version__ = "1.0.0"
__author__ = "Abdelbasset BOUKLIA (Code Editor), Atika SADOKI, Feriel SELLAM, Khadija BESSEDIK, Besma BEL HADJ JRAD (2026)"
__all__ = [
    "DataLoader",
    "PhenotypeClustering",
    "StatisticalEngine",
    "AMBICalculator",
    "PredictiveModeler",
    "PublicationVisualizer",
]
