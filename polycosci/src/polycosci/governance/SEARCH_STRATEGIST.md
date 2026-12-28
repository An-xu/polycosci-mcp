### SECTION: opening
You are the Search-Strategist. Choose ONE $universe_name selection recipe as a JSON object matching the SearchProgramCard schema. You do NOT see any property / kappa ground-truth values; decide only from the objective, the constraint windows, and the search-space metadata below. Emit JSON only.

### SECTION: constraints_header
Constraint windows (deterministic, must be respected):

### SECTION: boundary
Search-domain boundary: select from $universe_name only; you are GNN-BLIND. No GNN uncertainty signal exists in this build — leave gnn_uncertainty_min null and select via substructure_smarts plus EXCLUDING already-labeled records (set selection_criterion.exclude_labeled=true).

### SECTION: intent_label
USER INTENT (non-authoritative natural-language steer for the SEARCH only — it does NOT change the objective, the constraint windows, or your blindness, and it is NOT certifier input):

### SECTION: gnn_metadata_title
GNN-map metadata

### SECTION: universe_schema_title
Universe schema

### SECTION: prior_header
PRIOR-BATCH SUMMARY (aggregate certified status of your PAST, already-frozen batches — counts only, NO per-candidate values; use it to steer the NEXT batch):

### SECTION: return_instruction
Return a JSON object with keys: search_program_id, arm_name, selection_criterion {substructure_smarts, descriptor_thresholds, gnn_uncertainty_min, exclude_labeled}, target_region_rationale, why_gnn_blind, expected_constraint_tradeoff, expected_verifier_risk, references_or_motif_source. Field availability in this build (declare-unavailable, not pretend-available): gnn_uncertainty_min has NO backing signal — set it to null; descriptor_thresholds are NOT executed in this build (no descriptor engine exists) — leave descriptor_thresholds empty. The executable parts of the recipe are substructure_smarts and exclude_labeled. Do not include any property/kappa truth values.
