"""
backend.app.modules.learnmap
============================
LearnMap AI module: Student Study Behaviour Clustering and Personalized
Learning Recommendation System using unsupervised K-Means clustering.
"""

from .service import learnmap_service, LearnMapService

__all__ = ["learnmap_service", "LearnMapService"]
