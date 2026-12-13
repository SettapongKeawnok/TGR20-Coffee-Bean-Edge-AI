# AI-assisted development workflow

This project was built with AI coding assistants. I set up and ran the workflow; the assistants wrote most of the code.

## Roles

| Role | Responsibility |
|---|---|
| **Me** | Problem framing, system design, choosing approaches, running training and experiments on a GPU laptop and a Raspberry Pi 5, checking results against the competition rules, and every submission decision |
| Gemini | Owner of the requirements spec (`.ai/01_SPEC.md`) |
| Claude | Owner of the design doc (`.ai/02_DESIGN.md`), experiment planning (`.ai/03_MODEL_PLAN.md`) |
| Antigravity | Wrote and ran most of the code |

## Rules the agents followed

These are in [`AGENTS.md`](AGENTS.md), in Thai:

- **Spec → design → code.** Code that needs to change the design has to update the design first.
- **Shared handoff log.** Every agent records what it did and what is still open before stopping, so work moves between tools without losing context.
- **Real numbers only.** An accuracy figure has to come from an actual run and name the dataset it was measured on.
- **Same preprocessing everywhere.** Inference must use exactly the same preprocessing functions as training.
- **Fixed class IDs.** The 7 class IDs are fixed and must never be reordered.

## What I learned from working this way

- **Pin down the spec early.** The competition documents disagreed with each other in places (CSV file names, scoring rules), and those conflicts had to be resolved before any code was written.
- **Test on data you didn't train on.** A check showed that some test sets contained training images, so the numbers were too optimistic. Keeping a held-out set became mandatory.
- **Measure on the real device.** Speed on a laptop says little about a Raspberry Pi. Benchmarking on the Pi 5 led to moving inference from Ultralytics/PyTorch to ONNX Runtime and to choosing the input size.
