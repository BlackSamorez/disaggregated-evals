# Disaggregated evaluation tools

- [Pagoda](evals/pagoda/) runs a serial, screenshot-guided Pi coding evaluation against a local llama.cpp backend.
- [Terminal-Bench 2.1 and latency benchmarks](evals/terminal2.1/) contains the Harbor connector, paired reporting, batching and TTFT clients, and earlier B200 and RTX 5090 measurements.

Keep server builds and model weights outside Git. Store private run metadata, transcripts, logs, images and model outputs under `.cache/` or `runs/`. The project uses the ODP fork of llama.cpp. The backend is built separately.
