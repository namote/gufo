# BF16 attention and diffusion steps preserve intermediate rounding.
gufo_ieee_sources(gufo_minimax_h3 src/models/minimax_h3/attention.hip
  src/models/minimax_h3/sampling.hip)
