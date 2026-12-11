import React, { useState } from "react";
import { Check, RefreshCw, RotateCcw, X } from "lucide-react";
import type { RecommendationOut } from "../types/api";

interface RecommendationsPageProps {
  recommendations: RecommendationOut[];
  loading: boolean;
  hasActiveDataset: boolean;
  onGenerate: () => Promise<void>;
  onDecision: (
    recId: string,
    status: "approved" | "rejected" | "modified" | "pending",
    modifiedAction?: Record<string, unknown>
  ) => Promise<void>;
}

const CAT_BADGE: Record<string, string> = {
  KEEP: "bg-emerald-50 text-emerald-700 border-emerald-200",
  REMOVE: "bg-rose-50 text-rose-700 border-rose-200",
  TRANSFORM: "bg-blue-50 text-blue-700 border-blue-200",
  COMBINE: "bg-purple-50 text-purple-700 border-purple-200",
  REVIEW: "bg-amber-50 text-amber-700 border-amber-200",
};

const STATUS_BADGE: Record<string, string> = {
  pending: "bg-slate-100 text-slate-700",
  approved: "bg-emerald-100 text-emerald-800",
  rejected: "bg-rose-100 text-rose-800",
  modified: "bg-indigo-100 text-indigo-800",
};

const EXEC_BADGE: Record<string, string> = {
  not_applied: "bg-slate-100 text-slate-600",
  applied: "bg-emerald-50 text-emerald-700 border border-emerald-200",
  failed: "bg-rose-50 text-rose-700 border border-rose-200",
};

function formatActionReadable(actionObj: Record<string, unknown>): string {
  const action = String(actionObj.action ?? "unknown");
  const col = actionObj.column ? `'${String(actionObj.column)}'` : "";
  switch (action) {
    case "drop_duplicate_rows":
      return "Remove exact duplicate rows";
    case "drop_column":
      return `Permanently remove column ${col}`;
    case "exclude_from_modelling":
      return `Exclude ${col} from ML training (preserve in exported CSV)`;
    case "impute_median":
      return `Impute missing values in ${col} using median`;
    case "impute_mean":
      return `Impute missing values in ${col} using mean`;
    case "impute_mode":
      return `Impute missing values in ${col} using mode`;
    case "winsorize_iqr":
      return `Cap extreme outliers in ${col} at 1.5×IQR bounds`;
    case "scale_standard":
      return `Standardize ${col} (zero mean, unit variance)`;
    case "keep_column":
      return `Retain ${col} unchanged`;
    case "review_collinearity":
      return `Review correlated feature cluster: ${Array.isArray(actionObj.cluster) ? actionObj.cluster.join(", ") : ""}`;
    default:
      return action.replace(/_/g, " ");
  }
}

export const RecommendationsPage: React.FC<RecommendationsPageProps> = ({
  recommendations,
  loading,
  hasActiveDataset,
  onGenerate,
  onDecision,
}) => {
  const [catFilter, setCatFilter] = useState<string>("ALL");

  if (!hasActiveDataset) {
    return (
      <div className="max-w-3xl mx-auto bg-white border border-slate-200 rounded-lg p-8 text-center">
        <h2 className="text-lg font-semibold text-slate-900">Recommendation Review</h2>
        <p className="text-sm text-slate-600 mt-2">
          Select or upload a dataset first to generate evidence-based recommendations.
        </p>
      </div>
    );
  }

  const filtered =
    catFilter === "ALL"
      ? recommendations
      : recommendations.filter((r) => r.decision_category === catFilter);

  const approvedPendingExec = recommendations.filter(
    (r) => (r.status === "approved" || r.status === "modified") && r.execution_status === "not_applied"
  ).length;
  const appliedCount = recommendations.filter((r) => r.execution_status === "applied").length;

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Recommendation Review
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Human-in-the-loop approval required before execution. ({approvedPendingExec} approved &amp; ready to apply · {appliedCount} applied)
          </p>
        </div>

        <button
          type="button"
          disabled={loading}
          onClick={() => void onGenerate()}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-md bg-slate-900 text-white text-sm font-medium hover:bg-slate-800 disabled:opacity-50 self-start"
        >
          <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} />
          {loading
            ? "Generating..."
            : recommendations.length > 0
            ? "Regenerate Recommendations"
            : "Generate Recommendations"}
        </button>
      </div>

      {recommendations.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {(["ALL", "KEEP", "REMOVE", "TRANSFORM", "COMBINE", "REVIEW"] as const).map((cat) => (
            <button
              key={cat}
              type="button"
              onClick={() => setCatFilter(cat)}
              className={`px-3 py-1.5 rounded-md text-xs font-medium border ${
                catFilter === cat
                  ? "bg-slate-900 text-white border-slate-900"
                  : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
              }`}
            >
              {cat}
            </button>
          ))}
        </div>
      )}

      <div className="space-y-3">
        {filtered.map((rec) => {
          const effectiveAction = rec.user_modified_action ?? rec.suggested_action;
          const isPending = rec.status === "pending";
          const isApplied = rec.execution_status === "applied";

          return (
            <div
              key={rec.id}
              className="bg-white border border-slate-200 rounded-lg p-5 space-y-3"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`px-2.5 py-0.5 rounded-full border text-[11px] font-semibold ${
                      CAT_BADGE[rec.decision_category] ?? CAT_BADGE.REVIEW
                    }`}
                  >
                    {rec.decision_category}
                  </span>
                  <span className="font-mono text-sm font-semibold text-slate-900">
                    {rec.feature_name}
                  </span>
                  <span
                    className={`px-2 py-0.5 rounded text-[11px] font-medium capitalize ${
                      STATUS_BADGE[rec.status] ?? STATUS_BADGE.pending
                    }`}
                  >
                    Approval: {rec.status}
                  </span>
                  <span
                    className={`px-2 py-0.5 rounded text-[11px] font-medium ${
                      EXEC_BADGE[rec.execution_status] ?? EXEC_BADGE.not_applied
                    }`}
                  >
                    Execution: {rec.execution_status.replace("_", " ")}
                  </span>
                </div>

                <div className="flex items-center gap-3 text-xs text-slate-500 font-mono">
                  <span>Risk: {rec.risk_level}</span>
                  <span>
                    Score: {Math.round(rec.confidence_score * 100)}% ({rec.confidence_band})
                  </span>
                </div>
              </div>

              <p className="text-sm text-slate-800">{rec.explanation}</p>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                <div className="bg-slate-50 border border-slate-200 rounded p-2.5">
                  <span className="font-semibold text-slate-700">Proposed Action: </span>
                  <span className="text-slate-800">{formatActionReadable(effectiveAction)}</span>
                </div>
                <div className="bg-slate-50 border border-slate-200 rounded p-2.5">
                  <span className="font-semibold text-slate-700">Expected Impact: </span>
                  <span className="text-slate-600">{rec.expected_impact}</span>
                </div>
              </div>

              <details className="text-xs text-slate-500">
                <summary className="cursor-pointer font-medium text-slate-600 hover:text-slate-900">
                  Technical Evidence Details
                </summary>
                <div className="mt-2 space-y-1 font-mono text-[11px] bg-slate-50 p-2.5 rounded border border-slate-200">
                  <div>Action Payload: {JSON.stringify(effectiveAction)}</div>
                  <div>Statistical Evidence: {JSON.stringify(rec.statistical_evidence)}</div>
                  {rec.semantic_evidence && (
                    <div className="text-indigo-700">
                      Semantic Evidence: {JSON.stringify(rec.semantic_evidence)}
                    </div>
                  )}
                </div>
              </details>

              <div className="flex items-center gap-2 pt-1">
                {isPending ? (
                  <>
                    <button
                      type="button"
                      onClick={() => void onDecision(rec.id, "approved")}
                      className="inline-flex items-center gap-1 px-3 py-1.5 rounded text-xs font-medium border bg-white text-emerald-700 border-emerald-300 hover:bg-emerald-50"
                    >
                      <Check className="h-3.5 w-3.5" />
                      Approve
                    </button>
                    <button
                      type="button"
                      onClick={() => void onDecision(rec.id, "rejected")}
                      className="inline-flex items-center gap-1 px-3 py-1.5 rounded text-xs font-medium border bg-white text-rose-700 border-rose-300 hover:bg-rose-50"
                    >
                      <X className="h-3.5 w-3.5" />
                      Reject
                    </button>
                  </>
                ) : !isApplied ? (
                  <button
                    type="button"
                    onClick={() => void onDecision(rec.id, "pending")}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded text-xs font-medium text-slate-600 border border-slate-200 hover:bg-slate-50"
                  >
                    <RotateCcw className="h-3 w-3" />
                    Reset to Pending
                  </button>
                ) : (
                  <span className="text-xs text-emerald-700 font-medium">
                    Executed &amp; locked in transformation lineage
                  </span>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
