"""InnoConnect photo/video -> 3D floor plan pipeline.

Modules imported by the `app` env must not import torch. The two model stages
(`recon_mapanything`, the `__main__` part of `layout_spatiallm`) run as
subprocesses inside their own envs and only use the standard library + numpy
from this package.
"""
