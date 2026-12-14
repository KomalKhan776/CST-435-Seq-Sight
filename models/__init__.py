from models.attention import AttentionClassifier
from models.lstm import LSTMClassifier

REGISTRY = {"lstm": LSTMClassifier, "attention": AttentionClassifier}
