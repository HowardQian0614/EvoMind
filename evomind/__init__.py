"""EvoMind — 可训练、知道自己不知道什么的人工智能助手。"""

from .engine import Engine
from .model import Ranker

__version__ = "1.0.0"
__all__ = ["Engine", "Ranker", "__version__"]
