"""Worker model ports. Importing the package loads no GPU libraries.

Pure configuration plans may be inspected on the CPU. Runtime registration is performed by
the engine worker through ``worker.register_models`` with its checkpoint/cache runtime factory.
The HTTP process must never register or instantiate these ports.
"""
