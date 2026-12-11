import React from "react";
import { AlertTriangle, CheckCircle2, Cpu, HelpCircle, Sparkles } from "lucide-react";
import type { SemanticAnalysisResponse } from "../types/api";

interface SemanticPageProps {
  semantic: SemanticAnalysisResponse | null;
  loading: boolean;
  hasActiveDataset: boolean;
  onRunSemantic: () => Promise<void>;
}

const VERIFICATION_BADGE: Record<string, string> = {
  verified: "bg-emerald-50 text-emerald-700 border-emerald-200",
  partially_supported: "bg-amber-50 text-amber-700 border-amber-200",
  not_supported: "bg-rose-50 text-rose-700 border-rose-200",
  unverifiable: "bg-slate-100 text-slate-600 border-slate-200",
};

export const SemanticPage: React.FC<SemanticPageProps> = ({
  semantic,
  loading,
  hasActiveDataset,
  onRunSemantic,
}) => {
  if (!hasActiveDataset) {
    return (
      <div className="max-w-3xl mx-auto bg-white border border-slate-200 rounded-lg p-8 text-center">
        <h2 className="text-lg font-semibold text-slate-900">Semantic Analysis</h2>
        <p className="text-sm text-slate-600 mt-2">
          Select or upload a dataset first to run local Qwen3 semantic reasoning.
        </p>
      </div>
    );
  }

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Semantic Intelligence (Local Ollama)
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Column meaning, feature roles, and derived-relationship hypotheses proposed by local Qwen3 and verified in Python.
          </p>
        </div>

        <button
          type="button"
          disabled={loading}
          onClick={() => void onRunSemantic()}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-md bg-slate-900 text-white text-sm font-medium hover:bg-slate-800 disabled:opacity-50 self-start"
        >
          <Sparkles className={`h-4 w-4 ${loading ? "animate-pulse" : ""}`} />
          {loading ? "Running Local Qwen3..." : semantic ? "Re-run Semantic Analysis" : "Run Semantic Analysis"}
        </button>
      </div>

      {!semantic && (
        <div className="bg-white border border-slate-200 rounded-lg p-8 text-center space-y-2">
          <Cpu className="h-8 w-8 text-slate-400 mx-auto" />
          <div className="text-sm font-medium text-slate-900">
            Compact metadata only — raw rows stay local
          </div>
          <p className="text-xs text-slate-600 max-w-lg mx-auto">
            Click &ldquo;Run Semantic Analysis&rdquo; to send column metadata and summary statistics to your local Ollama instance (`qwen3:4b`). Every relationship hypothesis will be independently tested in Python.
          </p>
        </div>
      )}

      {semantic && !semantic.ollama_available && (
        <div className="bg-amber-50 border border-amber-200 rounded-lg p-4 flex items-start gap-3">
          <AlertTriangle className="h-5 w-5 text-amber-600 shrink-0 mt-0.5" />
          <div className="text-sm text-amber-900">
            <div className="font-semibold">Local Ollama Service Unavailable</div>
            <p className="text-xs mt-1">
              {semantic.error_message || "Ollama is offline. Statistical analysis remains fully functional."}
            </p>
          </div>
        </div>
      )}

      {semantic && semantic.status === "error" && (
        <div className="bg-rose-50 border border-rose-200 rounded-lg p-4 text-sm text-rose-800">
          Semantic analysis error: {semantic.error_message}
        </div>
      )}

      {semantic && semantic.status === "completed" && (
        <>
          {semantic.overall_domain_summary && (
            <div className="bg-white border border-slate-200 rounded-lg p-5">
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-1">
                Domain Summary ({semantic.model_used})
              </div>
              <p className="text-sm text-slate-800">{semantic.overall_domain_summary}</p>
            </div>
          )}

          {/* Column Interpretations */}
          <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-5 py-3.5 border-b border-slate-200">
              <h2 className="text-sm font-semibold text-slate-900">
                Column Semantic Interpretations ({semantic.column_interpretations.length})
              </h2>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-500 uppercase border-b border-slate-200">
                  <tr>
                    <th className="px-4 py-2.5 font-medium">Column</th>
                    <th className="px-4 py-2.5 font-medium">Role</th>
                    <th className="px-4 py-2.5 font-medium">Observed Evidence</th>
                    <th className="px-4 py-2.5 font-medium">Inferred Meaning</th>
                    <th className="px-4 py-2.5 font-medium">LLM Confidence</th>
                    <th className="px-4 py-2.5 font-medium">Uncertainty Note</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {semantic.column_interpretations.map((col) => (
                    <tr key={col.column_name} className="hover:bg-slate-50">
                      <td className="px-4 py-2.5 font-mono font-medium text-slate-900">
                        {col.column_name}
                      </td>
                      <td className="px-4 py-2.5">
                        <span className="px-2 py-0.5 rounded bg-slate-100 text-slate-700 font-mono">
                          {col.feature_role}
                        </span>
                      </td>
                      <td className="px-4 py-2.5 text-slate-600 max-w-xs">{col.observed_evidence}</td>
                      <td className="px-4 py-2.5 text-slate-800">{col.semantic_meaning}</td>
                      <td className="px-4 py-2.5 font-mono text-slate-700" title={col.confidence_rationale}>
                        <div>{Math.round(col.llm_confidence * 100)}%</div>
                        <div className="text-[10px] font-sans text-slate-500 max-w-[160px] truncate">
                          {col.confidence_rationale}
                        </div>
                      </td>
                      <td className="px-4 py-2.5 text-slate-500">
                        {col.uncertainty_note || "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Verified Semantic Hypotheses */}
          <div className="space-y-3">
            <h2 className="text-sm font-semibold text-slate-900">
              Semantic Relationship Hypotheses &amp; Statistical Verification (
              {semantic.verified_hypotheses.length})
            </h2>

            {semantic.verified_hypotheses.length === 0 ? (
              <div className="bg-white border border-slate-200 rounded-lg p-6 text-xs text-slate-500 flex items-center gap-2">
                <HelpCircle className="h-4 w-4" />
                No inter-column semantic relationships were hypothesized for this dataset.
              </div>
            ) : (
              semantic.verified_hypotheses.map((item, idx) => (
                <div
                  key={idx}
                  className="bg-white border border-slate-200 rounded-lg p-4 space-y-2.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs font-semibold text-slate-900">
                        {item.hypothesis.source_feature} ↔ {item.hypothesis.related_feature}
                      </span>
                      <span className="px-2 py-0.5 rounded bg-indigo-50 text-indigo-700 text-[11px] font-mono">
                        {item.hypothesis.relationship_type}
                      </span>
                      <span
                        className={`px-2 py-0.5 rounded-full border text-[11px] font-semibold uppercase ${
                          VERIFICATION_BADGE[item.verification_status] ??
                          VERIFICATION_BADGE.unverifiable
                        }`}
                      >
                        {item.verification_status.replace("_", " ")}
                      </span>
                      <span className="px-2 py-0.5 rounded bg-slate-100 text-slate-700 text-[11px] font-mono">
                        {item.distinction_category}
                      </span>
                    </div>
                    <span className="text-xs text-slate-500 font-mono">
                      LLM Self-Reported: {Math.round(item.hypothesis.llm_confidence * 100)}%
                    </span>
                  </div>

                  <p className="text-sm text-slate-800">{item.hypothesis.explanation}</p>

                  <div className="flex items-start gap-2 bg-slate-50 border border-slate-200 rounded p-2.5 text-xs text-slate-700">
                    <CheckCircle2 className="h-4 w-4 text-slate-500 shrink-0 mt-0.5" />
                    <div>
                      <span className="font-semibold">Python Verification: </span>
                      {item.verification_summary}
                    </div>
                  </div>
                </div>
              ))
            )}
          </div>
        </>
      )}
    </div>
  );
};
