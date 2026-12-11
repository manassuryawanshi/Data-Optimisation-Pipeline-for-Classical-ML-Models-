export interface ColumnSchemaInfo {
  name: string;
  inferred_type: "numerical" | "categorical" | "boolean" | "datetime" | "text";
  pandas_dtype: string;
  non_null_count: number;
  null_count: number;
  sample_values: string[];
}

export interface DatasetSummary {
  id: string;
  name: string;
  original_filename: string;
  file_size_bytes: number;
  row_count: number;
  column_count: number;
  memory_usage_bytes: number;
  target_column: string | null;
  description: string | null;
  detected_format?: string | null;
  import_metadata?: Record<string, unknown> | null;
  created_at: string;
}

export interface HeaderSuggestion {
  original_label: string;
  suggested_name: string;
  confidence: "high" | "medium" | "low";
  evidence: string;
  source: string;
  sample_values: string[];
}

export interface ImportInspectResponse {
  staging_id: string;
  original_filename: string;
  file_size_bytes: number;
  detected_format: string;
  detection_method: string;
  needs_confirmation: boolean;
  available_sheets: string[];
  selected_sheet: string | null;
  available_zip_entries: string[];
  selected_zip_entry: string | null;
  delimiter: string | null;
  has_header: boolean;
  header_source?: string;
  header_suggestions?: HeaderSuggestion[];
  encoding: string | null;
  missing_markers_detected: string[];
  generated_column_names: boolean;
  warnings: string[];
  row_count: number;
  column_count: number;
  columns: string[];
  schema_info: ColumnSchemaInfo[];
  preview_rows: Record<string, unknown>[];
}

export interface ConfirmImportRequest {
  staging_id: string;
  sheet_name?: string | null;
  zip_entry?: string | null;
  delimiter?: string | null;
  has_header?: boolean | null;
  encoding?: string | null;
  custom_columns?: string[] | null;
  target_column?: string | null;
  description?: string | null;
}

export interface DatasetDetail extends DatasetSummary {
  schema_info: ColumnSchemaInfo[];
}

export interface DatasetPreviewResponse {
  dataset_id: string;
  total_rows: number;
  total_columns: number;
  offset: number;
  limit: number;
  columns: string[];
  rows: Record<string, unknown>[];
}

export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  ollama_enabled: boolean;
  ollama_available: boolean;
  ollama_model: string;
  ollama_model_ready: boolean;
  ollama_base_url: string;
}

export type PageId =
  | "dashboard"
  | "upload"
  | "overview"
  | "quality"
  | "relationships"
  | "semantic"
  | "recommendations"
  | "optimisation"
  | "validation";

export interface ColumnProfile {
  name: string;
  inferred_type: string;
  pandas_dtype: string;
  non_null_count: number;
  missing_count: number;
  missing_pct: number;
  unique_count: number;
  cardinality_ratio: number;
  top_values: { value: string; count: number; pct: number }[];
  mean: number | null;
  median: number | null;
  std: number | null;
  min: number | null;
  max: number | null;
  q25: number | null;
  q75: number | null;
  iqr: number | null;
  skewness: number | null;
  kurtosis: number | null;
  distribution_hint: string | null;
  is_constant: boolean;
  is_near_constant: boolean;
  is_potential_identifier: boolean;
}

export interface DatasetProfileResponse {
  dataset_id: string;
  row_count: number;
  column_count: number;
  memory_usage_bytes: number;
  duplicate_row_count: number;
  duplicate_row_pct: number;
  total_missing_cells: number;
  total_missing_pct: number;
  type_counts: Record<string, number>;
  columns: ColumnProfile[];
}

export interface QualityFinding {
  id: string;
  column_name: string;
  issue_type: string;
  severity: "low" | "medium" | "high";
  description: string;
  supporting_statistics: Record<string, unknown>;
  recommended_action: string;
  confidence: number;
}

export interface DataQualityResponse {
  dataset_id: string;
  total_findings: number;
  high_severity_count: number;
  medium_severity_count: number;
  low_severity_count: number;
  findings: QualityFinding[];
}

export interface StatisticalPair {
  source: string;
  target: string;
  pearson: number | null;
  spearman: number | null;
  mutual_information: number | null;
  relationship_strength: number;
  relationship_type: string;
}

export interface VIFEntry {
  feature: string;
  vif: number | null;
  is_infinite: boolean;
  multicollinearity_risk: "low" | "moderate" | "high";
}

export interface RedundancyCluster {
  cluster_id: string;
  features: string[];
  reason: string;
  evidence: Record<string, unknown>;
}

export interface GraphNodeData {
  id: string;
  label: string;
  inferred_type: string;
  missing_pct: number;
  vif: number | null;
  degree: number;
  is_target: boolean;
}

export interface GraphEdgeData {
  id: string;
  source: string;
  target: string;
  weight: number;
  relationship_type: string;
  metrics: {
    pearson?: number | null;
    spearman?: number | null;
    mutual_information?: number | null;
  };
}

export interface RelationshipAnalysisResponse {
  dataset_id: string;
  numerical_columns: string[];
  pearson_matrix: Record<string, Record<string, number | null>>;
  spearman_matrix: Record<string, Record<string, number | null>>;
  mutual_info_pairs: StatisticalPair[];
  vif_scores: VIFEntry[];
  redundancy_clusters: RedundancyCluster[];
  graph_nodes: GraphNodeData[];
  graph_edges: GraphEdgeData[];
  target_associations: {
    feature: string;
    inferred_type: string;
    mutual_information: number;
    pearson_with_target: number | null;
  }[];
}

export interface ColumnSemanticInterpretation {
  column_name: string;
  observed_evidence: string;
  semantic_meaning: string;
  feature_role: string;
  llm_confidence: number;
  confidence_rationale: string;
  uncertainty_note: string | null;
}

export interface SemanticRelationshipHypothesis {
  source_feature: string;
  related_feature: string;
  relationship_type: string;
  explanation: string;
  supporting_context: string;
  llm_confidence: number;
  suggested_verification_method: string;
}

export interface VerifiedHypothesis {
  hypothesis: SemanticRelationshipHypothesis;
  verification_status: string;
  distinction_category: string;
  verification_metrics: Record<string, unknown>;
  verification_summary: string;
}

export interface SemanticAnalysisResponse {
  dataset_id: string;
  status: string;
  model_used: string;
  ollama_available: boolean;
  error_message: string | null;
  overall_domain_summary: string | null;
  column_interpretations: ColumnSemanticInterpretation[];
  verified_hypotheses: VerifiedHypothesis[];
}

export interface RecommendationOut {
  id: string;
  dataset_id: string;
  feature_name: string;
  decision_category: "KEEP" | "REMOVE" | "TRANSFORM" | "COMBINE" | "REVIEW";
  explanation: string;
  statistical_evidence: Record<string, unknown>;
  semantic_evidence: Record<string, unknown> | null;
  risk_level: "low" | "medium" | "high";
  confidence_score: number;
  confidence_band: "high" | "medium" | "low";
  expected_impact: string;
  suggested_action: Record<string, unknown>;
  status: "pending" | "approved" | "rejected" | "modified";
  execution_status: "not_applied" | "applied" | "failed";
  user_modified_action: Record<string, unknown> | null;
  created_at: string;
  updated_at: string;
}

export interface DatasetVersionOut {
  id: string;
  dataset_id: string;
  version_number: number;
  is_original: boolean;
  row_count: number;
  column_count: number;
  memory_usage_bytes: number;
  created_at: string;
}

export interface TransformationLogOut {
  id: string;
  dataset_id: string;
  source_version_id: string;
  target_version_id: string;
  transformation_type: string;
  affected_columns: string[];
  parameters: Record<string, unknown>;
  affected_rows: number;
  approval_status: string;
  execution_status: string;
  created_at: string;
}

export interface OptimiseResponse {
  dataset_id: string;
  version: DatasetVersionOut;
  applied_transformations: TransformationLogOut[];
  rows_before: number;
  rows_after: number;
  columns_before: number;
  columns_after: number;
}

export interface DatasetComparison {
  original_rows: number;
  optimised_rows: number;
  original_columns: number;
  optimised_columns: number;
  original_missing_cells: number;
  optimised_missing_cells: number;
  missing_reduction_pct: number;
  original_duplicate_rows: number;
  optimised_duplicate_rows: number;
  duplicate_reduction_pct: number;
  original_memory_bytes: number;
  optimised_memory_bytes: number;
  memory_reduction_pct: number;
  removed_columns: string[];
  retained_columns: string[];
  dtype_changes: { column: string; original_dtype: string; optimised_dtype: string }[];
  transformation_count: number;
}

export interface ModelMetrics {
  accuracy?: number | null;
  precision?: number | null;
  recall?: number | null;
  f1_score?: number | null;
  roc_auc?: number | null;
  pr_auc?: number | null;
  mae?: number | null;
  rmse?: number | null;
  r2?: number | null;
}

export interface DownstreamEvaluationResult {
  available: boolean;
  task_type?: string | null;
  model_name?: string | null;
  train_rows: number;
  test_rows: number;
  class_distribution?: Record<string, number> | null;
  excluded_modelling_columns?: string[];
  original_metrics?: ModelMetrics | null;
  optimised_metrics?: ModelMetrics | null;
  note: string;
}

export interface ValidationResponse {
  dataset_id: string;
  original_version_number?: number;
  optimised_version_number: number;
  has_optimised_version?: boolean;
  comparison: DatasetComparison;
  downstream_evaluation: DownstreamEvaluationResult;
  report_markdown?: string | null;
}
