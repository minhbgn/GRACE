# Completed matrix audit bundle

Start with audit.json, comparison.json, protocol.json and gate.json (if referenced).
Each configuration includes completion, job, runtime, validated, exit and per-question telemetry.
Continuation bundles also include quality_review.json and video_cpu_preparation.json; inspect these before expanding runs.
JSON is curated: prompts, output token IDs, predictions and free text are omitted.
All completion-listed raw files were hashed on the export machine; their bytes stay there.
manifest.json separates original-file receipts from curated bundle hashes.
Local verification checks bundle integrity, not the absent raw artifacts, assets or scoring.
Model/data identities are recorded run metadata, not freshly rehashed weights/data.
Missing metric fields and nonpositive packed-call evidence remain visible in audit.json.
Review confidentiality/redistribution before staging; a size limit is not a privacy check.
