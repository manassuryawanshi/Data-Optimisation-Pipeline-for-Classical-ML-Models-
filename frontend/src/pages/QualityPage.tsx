import React, { useState } from "react";
import { AlertTriangle, CheckCircle2, Info, ShieldAlert } from "lucide-react";
import type { DataQualityResponse } from "../types/api";

interface QualityPageProps {
  quality: DataQualityResponse | null;
}

const SEVERITY_STYLES: Record<string, string> = {
  high: "bg-rose-50 text-rose-700 border-rose-200",
  medium: "bg-amber-50 text-amber-700 border-amber-200",
  low: "bg-sky-50 text-sky-700 border-sky-200",
};

export const QualityPage: React.FC<QualityPageProps> = ({ quality }) => {
  const [severityFilter, setSeverityFilter] = useState<string>("all");

  if (!quality) {
    return (
      <div className="max-w-3xl mx-auto bg-white border border-slate-200 rounded-lg p-8 text-center">
        <h2 className="text-lg font-semibold text-slate-900">Data Quality Analysis</h2>
        <p className="text-sm text-slate-600 mt-2">
          Run statistical profiling from Dataset Overview to inspect missing values, duplicates, outliers, and low-information features.
        </p>
      </div>
    );
  }

  const filtered =
    severityFilter === "all"
      ? quality.findings
      : quality.findings.filter((f) => f.severity === severityFilter);

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
          Data Quality Analysis
        </h1>
        <p className="text-sm text-slate-600 mt-1">
          Evidence-backed detection of missingness, duplicates, outliers, invalid formats, and identifier columns.
        </p>
      </div>

      {/* Severity Summary */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs text-slate-500 font-medium">Total Findings</div>
          <div className="mt-1 text-2xl font-semibold text-slate-900">{quality.total_findings}</div>
        </div>
        <div className="bg-white border border-rose-200 rounded-lg p-4">
          <div className="text-xs text-rose-600 font-medium flex items-center gap-1">
            <ShieldAlert className="h-3.5 w-3.5" /> High Severity
          </div>
          <div className="mt-1 text-2xl font-semibold text-rose-700">
            {quality.high_severity_count}
          </div>
        </div>
        <div className="bg-white border border-amber-200 rounded-lg p-4">
          <div className="text-xs text-amber-600 font-medium flex items-center gap-1">
            <AlertTriangle className="h-3.5 w-3.5" /> Medium Severity
          </div>
          <div className="mt-1 text-2xl font-semibold text-amber-700">
            {quality.medium_severity_count}
          </div>
        </div>
        <div className="bg-white border border-sky-200 rounded-lg p-4">
          <div className="text-xs text-sky-600 font-medium flex items-center gap-1">
            <Info className="h-3.5 w-3.5" /> Low Severity
          </div>
          <div className="mt-1 text-2xl font-semibold text-sky-700">
            {quality.low_severity_count}
          </div>
        </div>
      </div>

      {/* Filter */}
      <div className="flex items-center gap-2">
        {(["all", "high", "medium", "low"] as const).map((lvl) => (
          <button
            key={lvl}
            type="button"
            onClick={() => setSeverityFilter(lvl)}
            className={`px-3 py-1.5 rounded-md text-xs font-medium capitalize border ${
              severityFilter === lvl
                ? "bg-slate-900 text-white border-slate-900"
                : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
            }`}
          >
            {lvl}
          </button>
        ))}
      </div>

      {/* Findings List */}
      {filtered.length === 0 ? (
        <div className="bg-white border border-slate-200 rounded-lg p-8 text-center flex flex-col items-center gap-2">
          <CheckCircle2 className="h-6 w-6 text-emerald-600" />
          <div className="text-sm font-medium text-slate-900">
            No data-quality issues in this filter.
          </div>
        </div>
      ) : (
        <div className="space-y-3">
          {filtered.map((f) => (
            <div
              key={f.id}
              className="bg-white border border-slate-200 rounded-lg p-4 space-y-2.5"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span
                    className={`px-2 py-0.5 rounded-full border text-[11px] font-semibold uppercase ${
                      SEVERITY_STYLES[f.severity] ?? SEVERITY_STYLES.low
                    }`}
                  >
                    {f.severity}
                  </span>
                  <span className="font-mono text-xs font-semibold text-slate-900">
                    {f.column_name}
                  </span>
                  <span className="text-xs px-2 py-0.5 rounded bg-slate-100 text-slate-600 font-mono">
                    {f.issue_type}
                  </span>
                </div>
                <span className="text-xs text-slate-500 font-mono">
                  Confidence: {Math.round(f.confidence * 100)}%
                </span>
              </div>

              <p className="text-sm text-slate-800">{f.description}</p>

              <div className="text-xs text-slate-600 bg-slate-50 rounded p-2.5 border border-slate-200">
                <span className="font-semibold text-slate-800">Recommended Action: </span>
                {f.recommended_action}
              </div>

              <div className="text-[11px] font-mono text-slate-500">
                Evidence: {JSON.stringify(f.supporting_statistics)}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
