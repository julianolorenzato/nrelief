from pathlib import Path

import numpy as np
import slangpy as spy

SHADERS_DIR = Path(__file__).resolve().parents[2] / "shaders"

device = spy.create_device(include_paths=[SHADERS_DIR])

module = spy.Module.load_from_file(device, "gettingstarted.slang")


# Create a couple of buffers containing 1,000,000 random floats
a = np.random.rand(128, 128).astype(np.float32)
b = np.random.rand(128, 128).astype(np.float32)

result = module.add(a, b, _result='texture')

# Print the first 5x5 values
print(result.to_numpy()[:5, :5])


# Display the result using tev
spy.tev.show(result, name='add random')
