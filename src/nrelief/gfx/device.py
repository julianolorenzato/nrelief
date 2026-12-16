import slangpy as spy

from ..config import CACHE_DIR, SHADERS_DIR


def create_device(**kwargs) -> spy.Device:
    """A device that can compile the project's shaders: neuralshading.slang imports SlangPy's
    `slangpy` module, so its shader path is on the include path.

    Compiled Slang modules and shaders are cached on disk in CACHE_DIR, so a later run with the
    same shaders and options reuses them instead of compiling again (the network is unrolled
    into the shader, which takes minutes to compile). A changed shader is compiled again."""
    return spy.Device(
        compiler_options={"include_paths": [spy.SHADER_PATH, SHADERS_DIR]},
        module_cache_path=CACHE_DIR / "modules",
        shader_cache_path=CACHE_DIR / "shaders",
        **kwargs,
    )
