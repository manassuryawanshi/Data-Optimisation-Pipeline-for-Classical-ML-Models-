import React from "react";
import { Download, Play, Wrench } from "lucide-react";
import { api } from "../api/client";
import type { DatasetVersionOut, OptimiseResponse, TransformationLogOut } from "../types/api";

interface OptimisationPageProps {
  datasetId: string | null;
  optimiseResult: OptimiseResponse | null;
  versions: DatasetVersionOut[];
  transformations: TransformationLogOut[];
  loading: boolean;
  error: string | null;
  onApplyOptimisations: () => Promise<void>;
}

export const OptimisationPage: React.FC<OptimisationPageProps> = ({
  datasetId,
  optimiseResult,
  versions,
  transformations,
  loading,
  error,
  onApplyOptimisations,
}) => {
  if (!datasetId) {
    return (
      <div className="max-w-3xl mx-auto bg-white border border-slate-200 rounded-lg p-8 text-center">
        <h2 className="text-lg font-semibold text-slate-900">Optimisation Summary</h2>
        <p className="text-sm text-slate-600 mt-2">
          Select or upload a dataset and approve recommendations first.
        </p>
      </div>
    );
  }

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Dataset Optimisation
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Applies only approved recommendations to create a new versioned dataset while keeping the original intact.
          </p>
        </div>

        <div className="flex items-center gap-2 self-start">
          <button
            type="button"
            disabled={loading}
            onClick={() => void onApplyOptimisations()}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-md bg-slate-900 text-white text-sm font-medium hover:bg-slate-800 disabled:opacity-50"
          >
            <Play className="h-4 w-4" />
            {loading ? "Applying..." : "Apply Approved Transformations"}
          </button>
          <a
            href={api.getExportCsvUrl(datasetId)}
            download
            className="inline-flex items-center gap-2 px-4 py-2 rounded-md border border-slate-300 bg-white text-slate-700 text-sm font-medium hover:bg-slate-50"
          >
            <Download className="h-4 w-4" />
            Download CSV
          </a>
        </div>
      </div>

      {error && (
        <div className="bg-rose-50 border border-rose-200 rounded-lg p-4 text-sm text-rose-800">
          {error}
        </div>
      )}

      {optimiseResult && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
          <div className="bg-white border border-slate-200 rounded-lg p-4">
            <div className="text-xs text-slate-500">Rows (Before → After)</div>
            <div className="mt-1 text-lg font-semibold font-mono text-slate-900">
              {optimiseResult.rows_before} → {optimiseResult.rows_after}
            </div>
          </div>
          <div className="bg-white border border-slate-200 rounded-lg p-4">
            <div className="text-xs text-slate-500">Columns (Before → After)</div>
            <div className="mt-1 text-lg font-semibold font-mono text-slate-900">
              {optimiseResult.columns_before} → {optimiseResult.columns_after}
            </div>
          </div>
          <div className="bg-white border border-slate-200 rounded-lg p-4">
            <div className="text-xs text-slate-500">New Version</div>
            <div className="mt-1 text-lg font-semibold font-mono text-slate-900">
              v{optimiseResult.version.version_number}
            </div>
          </div>
          <div className="bg-white border border-slate-200 rounded-lg p-4">
            <div className="text-xs text-slate-500">Transformations Applied</div>
            <div className="mt-1 text-lg font-semibold font-mono text-slate-900">
              {optimiseResult.applied_transformations.length}
            </div>
          </div>
        </div>
      )}

      {/* Dataset Versions */}
      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200">
          <h2 className="text-sm font-semibold text-slate-900">Dataset Versions</h2>
        </div>
        {versions.length === 0 ? (
          <div className="p-6 text-xs text-slate-500">No versions recorded yet.</div>
        ) : (
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-500 uppercase border-b border-slate-200">
              <tr>
                <th className="px-4 py-2.5 font-medium">Version</th>
                <th className="px-4 py-2.5 font-medium">Role</th>
                <th className="px-4 py-2.5 font-medium">Rows</th>
                <th className="px-4 py-2.5 font-medium">Columns</th>
                <th className="px-4 py-2.5 font-medium">Memory</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {versions.map((v) => (
                <tr key={v.id}>
                  <td className="px-4 py-2.5 font-mono font-semibold text-slate-900">
                    v{v.version_number}
                  </td>
                  <td className="px-4 py-2.5">
                    <span
                      className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${
                        v.is_original
                          ? "bg-slate-100 text-slate-700"
                          : "bg-emerald-50 text-emerald-700"
                      }`}
                    >
                      {v.is_original ? "Original (Immutable)" : "Optimised"}
                    </span>
                  </td>
                  <td className="px-4 py-2.5 font-mono">{v.row_count.toLocaleString()}</td>
                  <td className="px-4 py-2.5 font-mono">{v.column_count}</td>
                  <td className="px-4 py-2.5 font-mono">
                    {(v.memory_usage_bytes / 1024).toFixed(1)} KB
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {/* Transformation Audit Log */}
      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 flex items-center gap-2">
          <Wrench className="h-4 w-4 text-slate-400" />
          <h2 className="text-sm font-semibold text-slate-900">
            Transformation Lineage &amp; Audit Log ({transformations.length})
          </h2>
        </div>
        {transformations.length === 0 ? (
          <div className="p-6 text-xs text-slate-500">
            No transformations applied yet. Approve recommendations and click &ldquo;Apply Approved Transformations&rdquo;.
          </div>
        ) : (
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-500 uppercase border-b border-slate-200">
              <tr>
                <th className="px-4 py-2.5 font-medium">Transformation</th>
                <th className="px-4 py-2.5 font-medium">Affected Columns</th>
                <th className="px-4 py-2.5 font-medium">Affected Rows</th>
                <th className="px-4 py-2.5 font-medium">Parameters</th>
                <th className="px-4 py-2.5 font-medium">Approval</th>
                <th className="px-4 py-2.5 font-medium">Execution</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {transformations.map((t) => (
                <tr key={t.id}>
                  <td className="px-4 py-2.5 font-mono font-medium text-slate-900">
                    {t.transformation_type}
                  </td>
                  <td className="px-4 py-2.5 font-mono text-slate-700">
                    {t.affected_columns.join(", ")}
                  </td>
                  <td className="px-4 py-2.5 font-mono text-slate-700">
                    {t.affected_rows.toLocaleString()}
                  </td>
                  <td className="px-4 py-2.5 font-mono text-slate-500">
                    {JSON.stringify(t.parameters)}
                  </td>
                  <td className="px-4 py-2.5 capitalize text-emerald-700 font-medium">
                    {t.approval_status}
                  </td>
                  <td className="px-4 py-2.5 capitalize text-slate-700 font-mono">
                    {t.execution_status}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
};
