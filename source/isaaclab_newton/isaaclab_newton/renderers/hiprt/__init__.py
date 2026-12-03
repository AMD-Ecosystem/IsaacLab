# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""HIPRT ray tracing of a Newton model on AMD GPUs.

``scene`` turns a :class:`newton.Model` into a HIPRT scene and traces it; ``core`` builds and loads
the PyTorch extension that owns the HIPRT context. Both need a ROCm build of PyTorch and an
installed HIPRT (see ``build_hiprt.sh``), so nothing is imported here.
"""
