import React from "react";
import { Download, FileText, Play } from "lucide-react";
import { api } from "../api/client";
import type { ValidationResponse } from "../types/api";

interface ValidationPageProps {
  datasetId: string | null;
  validation: ValidationResponse | null;
  loading: boolean;
  onRunValidation: () => Promise<void>;
}

export const ValidationPage: React.FC<ValidationPageProps> = ({
  datasetId,
  validation,
  loading,
  onRunValidation,
}) => {
  if (!datasetId) {
    return (
      <div className="max-w-3xl mx-auto bg-white border border-slate-200 rounded-lg p-8 text-center">
        <h2 className="text-lg font-semibold text-slate-900">Validation &amp; Reports</h2>
        <p className="text-sm text-slate-600 mt-2">
          Select or upload a dataset first to compare original vs optimised versions and export reports.
        </p>
      </div>
    );
  }

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Validation &amp; Reports
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Compare original and optimised dataset quality, optional downstream ML metrics, and download reports.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 self-start">
          <button
            type="button"
            disabled={loading}
            onClick={() => void onRunValidation()}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-md bg-slate-900 text-white text-sm font-medium hover:bg-slate-800 disabled:opacity-50"
          >
            <Play className="h-4 w-4" />
            {loading ? "Validating..." : "Run Validation & Comparison"}
          </button>
          <a
            href={api.getExportCsvUrl(datasetId)}
            download
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-md border border-slate-300 bg-white text-slate-700 text-sm font-medium hover:bg-slate-50"
          >
            <Download className="h-4 w-4" />
            Optimised CSV
          </a>
          <a
            href={api.getReportUrl(datasetId)}
            download
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-md border border-slate-300 bg-white text-slate-700 text-sm font-medium hover:bg-slate-50"
          >
            <FileText className="h-4 w-4" />
            Audit Report (.md)
          </a>
          <a
            href={api.getPdfReportUrl(datasetId)}
            download
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-md border border-slate-300 bg-white text-slate-700 text-sm font-medium hover:bg-slate-50"
          >
            <FileText className="h-4 w-4" />
            Audit Report (.pdf)
          </a>
          <a
            href={api.getJsonReportUrl(datasetId)}
            download
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-md border border-slate-300 bg-white text-slate-700 text-sm font-medium hover:bg-slate-50"
          >
            <FileText className="h-4 w-4" />
            Audit Data (.json)
          </a>
        </div>
      </div>

      {validation && (
        <>
          {validation.has_optimised_version === false && (
            <div className="bg-amber-50 border border-amber-200 rounded-lg p-4 text-sm text-amber-900">
              No optimised version has been created yet (only <code>v0</code> exists). Approve recommendations and apply transformations in <strong>Optimisation</strong> first to compare <code>v0</code> vs <code>v1</code>.
            </div>
          )}

          {/* Quality Comparison Table */}
          <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-5 py-3.5 border-b border-slate-200">
              <h2 className="text-sm font-semibold text-slate-900">
                Original (v{validation.original_version_number ?? 0}) vs{" "}
                {validation.has_optimised_version === false ? "Current" : "Optimised"} (v
                {validation.optimised_version_number})
              </h2>
            </div>
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-500 uppercase border-b border-slate-200">
                <tr>
                  <th className="px-5 py-2.5 font-medium">Metric</th>
                  <th className="px-5 py-2.5 font-medium">Original</th>
                  <th className="px-5 py-2.5 font-medium">Optimised</th>
                  <th className="px-5 py-2.5 font-medium">Change</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 font-mono">
                <tr>
                  <td className="px-5 py-2.5 font-sans font-medium text-slate-900">Rows</td>
                  <td className="px-5 py-2.5">{validation.comparison.original_rows.toLocaleString()}</td>
                  <td className="px-5 py-2.5">{validation.comparison.optimised_rows.toLocaleString()}</td>
                  <td className="px-5 py-2.5">
                    {validation.comparison.optimised_rows - validation.comparison.original_rows}
                  </td>
                </tr>
                <tr>
                  <td className="px-5 py-2.5 font-sans font-medium text-slate-900">Columns</td>
                  <td className="px-5 py-2.5">{validation.comparison.original_columns}</td>
                  <td className="px-5 py-2.5">{validation.comparison.optimised_columns}</td>
                  <td className="px-5 py-2.5">
                    {validation.comparison.optimised_columns - validation.comparison.original_columns}
                  </td>
                </tr>
                <tr>
                  <td className="px-5 py-2.5 font-sans font-medium text-slate-900">Missing Cells</td>
                  <td className="px-5 py-2.5">{validation.comparison.original_missing_cells}</td>
                  <td className="px-5 py-2.5">{validation.comparison.optimised_missing_cells}</td>
                  <td className="px-5 py-2.5 text-emerald-700">
                    -{validation.comparison.missing_reduction_pct}%
                  </td>
                </tr>
                <tr>
                  <td className="px-5 py-2.5 font-sans font-medium text-slate-900">Duplicate Rows</td>
                  <td className="px-5 py-2.5">{validation.comparison.original_duplicate_rows}</td>
                  <td className="px-5 py-2.5">{validation.comparison.optimised_duplicate_rows}</td>
                  <td className="px-5 py-2.5 text-emerald-700">
                    -{validation.comparison.duplicate_reduction_pct}%
                  </td>
                </tr>
                <tr>
                  <td className="px-5 py-2.5 font-sans font-medium text-slate-900">Memory</td>
                  <td className="px-5 py-2.5">
                    {(validation.comparison.original_memory_bytes / 1024).toFixed(1)} KB
                  </td>
                  <td className="px-5 py-2.5">
                    {(validation.comparison.optimised_memory_bytes / 1024).toFixed(1)} KB
                  </td>
                  <td className="px-5 py-2.5">
                    -{validation.comparison.memory_reduction_pct}%
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          {/* Downstream Model Evaluation */}
          <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
            <h2 className="text-sm font-semibold text-slate-900">
              Downstream Model Evaluation
            </h2>
            {!validation.downstream_evaluation.available ? (
              <p className="text-xs text-slate-600">{validation.downstream_evaluation.note}</p>
            ) : (
              <>
                <div className="text-xs text-slate-600 font-mono space-y-1">
                  <div>
                    Task: {validation.downstream_evaluation.task_type} (
                    {validation.downstream_evaluation.model_name}) ·{" "}
                    {validation.downstream_evaluation.train_rows} train /{" "}
                    {validation.downstream_evaluation.test_rows} test rows
                  </div>
                  {validation.downstream_evaluation.class_distribution && (
                    <div>
                      Class distribution: {JSON.stringify(validation.downstream_evaluation.class_distribution)}
                    </div>
                  )}
                  {validation.downstream_evaluation.excluded_modelling_columns &&
                    validation.downstream_evaluation.excluded_modelling_columns.length > 0 && (
                      <div>
                        Excluded from ML training (preserved in CSV):{" "}
                        {validation.downstream_evaluation.excluded_modelling_columns.join(", ")}
                      </div>
                    )}
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
                  <div className="p-3 rounded bg-slate-50 border border-slate-200">
                    <div className="font-semibold text-slate-700 mb-1">Original Baseline</div>
                    <pre className="font-mono text-slate-800">
                      {JSON.stringify(validation.downstream_evaluation.original_metrics, null, 2)}
                    </pre>
                  </div>
                  <div className="p-3 rounded bg-slate-50 border border-slate-200">
                    <div className="font-semibold text-slate-700 mb-1">Optimised Dataset</div>
                    <pre className="font-mono text-slate-800">
                      {JSON.stringify(validation.downstream_evaluation.optimised_metrics, null, 2)}
                    </pre>
                  </div>
                </div>
                <p className="text-xs text-slate-500">{validation.downstream_evaluation.note}</p>
              </>
            )}
          </div>
        </>
      )}
    </div>
  );
};
