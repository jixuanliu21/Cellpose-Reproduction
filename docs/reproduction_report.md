# Cellpose3 reproduction

**PARTIAL_REPRODUCTION**. Figure 5b paper AP@0.5 is **77.10%**. The accepted corrected-channel evaluation used all 68 public PNG pairs, with mean per-image **AP@0.5 = 74.279362%** and a descriptive difference of **−2.82 pp**. Exact equivalence of the paper's TIFF/flow input and preprocessing to the public PNG archives remains unconfirmed. The strict reproduction error is unavailable.

The accepted evaluation preserves native uint16 PNG inputs and instance-mask IDs. The green plane is used as the primary channel and the red plane as the secondary channel, expressed as `[2, 1]` in Cellpose 3.1.1.1. The analysis aggregates per-image AP@0.5 rather than pooling detections.

[Accepted full-precision summary](../results/fig5b_v3111_corrected_channels/aggregate_summary.json) · [Aggregated metrics](../results/reproduction_comparison.csv) · [Comparison figure](../results/paper_vs_local.png) · [Accepted configuration](../results/fig5b_v3111_corrected_channels/config.portable.json)
