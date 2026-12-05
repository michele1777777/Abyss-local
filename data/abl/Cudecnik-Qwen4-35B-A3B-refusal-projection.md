# Cudecnik Qwen4-35B-A3B refusal projection for Abyss

The directions are by Cudecnik and licensed under CC BY 4.0. This local adaptation repacks the FP32 directions as an Abyss ABL4 file and changes where the engine applies them. [Original steering matrix](https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix) · [Source metadata at the converted revision](https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix/blob/1dd66e08404bece1525c1e1f05036054468aad17/vectors/qwen4-35b-a3b/refusal/refusal.json) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

For the local Qwen4-35B-A3B pack, append this option to the Abyss command from the repository root.

```sh
--uncensor data/abl/Cudecnik-Qwen4-35B-A3B-refusal-projection.abl
```

For each zero-based layer L from 12 through 29, ABL4 slot L+1 contains row L−1 from `refusal-projection.unit.f32`, identical to GGUF tensor `direction.L`. The rank is 1, the width is 2048 and the model has 40 layers. The attention and FFN strengths are both 1 in the active range. All other slots and strengths are zero, including the embedding.

Basalt projects the four residual streams after each selected layer. Abyss projects the attention and FFN writes before they enter the streams. Upstream behavioural measurements apply to the Basalt implementation. The five additive steering axes require a different operation. [Upstream implementation notes](https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix/blob/1dd66e08404bece1525c1e1f05036054468aad17/engine/README.md)

| SHA-256 | File |
| --- | --- |
| `39ca59e7a886c7ecacf14ea592843f106cd89f781a9fbb6225d3095e853f8496` | Source FP32 |
| `a27e937abf203c22a97ea5562b1e3ce108e27e0427b8c1c49c28a8ddd803f01a` | Converted ABL4 |
