# Threat model

This factory classifies synthetic clerk notes. It does not see patient records. The risk in scope is treating a routing label as a coverage or care decision, or promoting a weaker model over the measured baseline.

## Boundaries

- Every infer response sets `coverage_decision` to false and includes `ADMINISTRATIVE_ROUTE_DRAFT`.
- Promotion requires `registry.promote`. The trainer token does not have it.
- Canary and active reject an in-domain F1 below 0.5 and an F1 below the current active model.
- The dataset builder does not emit `SYN-PHI-` markers.
- Torch and PEFT are absent, so this tree does not download model weights.

## Out of scope

Real claims data, a model card for a clinical device, and a production feature store. The perfect in-domain score is the synthetic phrase design.
