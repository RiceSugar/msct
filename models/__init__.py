from .lstm import LSTMModel
from .transformer import TransformerModel
from .msct import MSCTModel

MODEL_REGISTRY = {
    "lstm": LSTMModel,
    "transformer": TransformerModel,
    "msct": MSCTModel,
}

