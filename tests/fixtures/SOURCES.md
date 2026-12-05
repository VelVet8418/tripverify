# Adapter fixtures — provenance

Retrieved **2026-12-05**. Two of the four files are verbatim upstream data; two
are hand-written minimal inputs and are labelled as such.

| File | Nature | Source |
|---|---|---|
| `ct_sample.json` | **Real data**, byte-for-byte copy of the upstream file | ChinaTravel |
| `tp_sample.json` | **Real data**, record `idx=1` extracted verbatim from the upstream JSONL (re-indented only) | TravelPlanner |
| `ct_lossless_min.json` | **Constructed sample, not real data** — minimal hand-written input exercising the lossless path | — |
| `tp_lossless_min.json` | **Constructed sample, not real data** — minimal hand-written input exercising the lossless path | — |

## ct_sample.json

- Upstream URL: `https://raw.githubusercontent.com/LAMDA-NeSy/ChinaTravel/main/chinatravel/agent/nesy_agent/example.json`
- Repository: <https://github.com/LAMDA-NeSy/ChinaTravel>
- Commit of `main` at retrieval: `f445e0011f42594fcc29b8c752ece06ded9a8218`
- Retrieved: 2026-12-05
- Licence: MIT (repository `LICENSE`, SPDX `MIT`). The ChinaTravel *dataset*
  is additionally published under CC BY 4.0; this file is a code-repository
  example plan produced by the NeSy agent, redistributed under MIT with
  attribution to LAMDA-NeSy.
- Modifications: none (copied byte-for-byte).

## tp_sample.json

- Upstream URL: `https://raw.githubusercontent.com/OSU-NLP-Group/TravelPlanner/main/postprocess/example_evaluation.jsonl`
- Repository: <https://github.com/OSU-NLP-Group/TravelPlanner>
- Commit of `main` at retrieval: `98f73a461676cec96ee24eaf28476e6a0e5bf91e`
- Retrieved: 2026-12-05
- Licence: MIT (repository `LICENSE`, SPDX `MIT`), attribution to
  OSU-NLP-Group.
- Modifications: the upstream file is a 180-record JSONL (337 KB); only the
  first record (`idx` 1) is kept here and re-serialised with 2-space
  indentation. No key or value was altered.

## ct_lossless_min.json / tp_lossless_min.json

**Constructed samples, not real data.** Written by hand for
`tests/test_adapters.py::test_lossless_conversion_reports_empty_list`: they
contain only keys that the canonical model can carry, so `to_canonical` must
return an empty lost-field list. Their key names and value shapes follow the
real samples above.
