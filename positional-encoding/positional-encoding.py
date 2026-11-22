
import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:

    array = np.zeros((seq_len, d_model))

    for pos in range(seq_len):
        for i in range((d_model + 1) // 2):

            angle = pos / (base ** (2 * i / d_model))

            array[pos, 2 * i] = np.sin(angle)

            if 2 * i + 1 < d_model:
                array[pos, 2 * i + 1] = np.cos(angle)

    return array
