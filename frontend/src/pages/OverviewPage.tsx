import React, { useState } from "react";
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { RefreshCw } from "lucide-react";
import type { ColumnProfile, DatasetProfileResponse } from "../types/api";

interface OverviewPageProps {
  profile: DatasetProfileResponse | null;
  loading: boolean;
  onRunAnalysis: () => Promise<void>;
}

export const OverviewPage: React.FC<OverviewPageProps> = ({
  profile,
  loading,
  onRunAnalysis,
}) => {
  const [selectedCol, setSelectedCol] = useState<ColumnProfile | null>(null);

  if (!profile) {
    return (
      <div className="max-w-3xl mx-auto bg-white border border-slate-200 rounded-lg p-8 text-center space-y-4">
        <h2 className="text-lg font-semibold text-slate-900">Dataset Overview</h2>
        <p className="text-sm text-slate-600">
          Select or upload a dataset, then run statistical profiling to inspect column distributions, missingness, and cardinality.
        </p>
        <button
          type="button"
          disabled={loading}
          onClick={() => void onRunAnalysis()}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-md bg-slate-900 text-white text-sm font-medium hover:bg-slate-800 disabled:opacity-50"
        >
          <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} />
          {loading ? "Profiling Dataset..." : "Run Statistical Profiling"}
        </button>
      </div>
    );
  }

  const typeData = Object.entries(profile.type_counts).map(([name, count]) => ({
    name,
    count,
  }));

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Dataset Overview
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Comprehensive column-level statistics, distributions, and structural indicators.
          </p>
        </div>
        <button
          type="button"
          disabled={loading}
          onClick={() => void onRunAnalysis()}
          className="inline-flex items-center gap-2 px-3.5 py-2 rounded-md border border-slate-300 bg-white text-slate-700 text-xs font-medium hover:bg-slate-50 disabled:opacity-50 self-start"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Re-run Analysis
        </button>
      </div>

      {/* Summary metrics */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs text-slate-500 font-medium">Rows / Columns</div>
          <div className="mt-1 text-xl font-semibold text-slate-900 font-mono">
            {profile.row_count.toLocaleString()} × {profile.column_count}
          </div>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs text-slate-500 font-medium">Missing Cells</div>
          <div className="mt-1 text-xl font-semibold text-slate-900 font-mono">
            {profile.total_missing_cells.toLocaleString()} ({profile.total_missing_pct}%)
          </div>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs text-slate-500 font-medium">Duplicate Rows</div>
          <div className="mt-1 text-xl font-semibold text-slate-900 font-mono">
            {profile.duplicate_row_count.toLocaleString()} ({profile.duplicate_row_pct}%)
          </div>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs text-slate-500 font-medium">Memory Usage</div>
          <div className="mt-1 text-xl font-semibold text-slate-900 font-mono">
            {(profile.memory_usage_bytes / 1024).toFixed(1)} KB
          </div>
        </div>
      </div>

      {/* Type distribution chart */}
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <h2 className="text-sm font-semibold text-slate-900 mb-3">
          Inferred Feature Types
        </h2>
        <div className="h-44">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={typeData}>
              <XAxis dataKey="name" tick={{ fontSize: 12 }} />
              <YAxis allowDecimals={false} tick={{ fontSize: 12 }} />
              <Tooltip />
              <Bar dataKey="count" fill="#0f172a" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Column Profiles Table */}
      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-900">
            Column Profiles (click a row for quartiles &amp; top values)
          </h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-500 uppercase border-b border-slate-200">
              <tr>
                <th className="px-4 py-2.5 font-medium">Column</th>
                <th className="px-4 py-2.5 font-medium">Type</th>
                <th className="px-4 py-2.5 font-medium">Missing %</th>
                <th className="px-4 py-2.5 font-medium">Unique</th>
                <th className="px-4 py-2.5 font-medium">Mean / Median</th>
                <th className="px-4 py-2.5 font-medium">Std</th>
                <th className="px-4 py-2.5 font-medium">Distribution / Flags</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {profile.columns.map((col) => (
                <tr
                  key={col.name}
                  onClick={() => setSelectedCol(col)}
                  className={`cursor-pointer ${
                    selectedCol?.name === col.name ? "bg-indigo-50/50" : "hover:bg-slate-50"
                  }`}
                >
                  <td className="px-4 py-2.5 font-medium text-slate-900">{col.name}</td>
                  <td className="px-4 py-2.5 font-mono text-slate-600">{col.inferred_type}</td>
                  <td className="px-4 py-2.5 font-mono text-slate-700">{col.missing_pct}%</td>
                  <td className="px-4 py-2.5 font-mono text-slate-700">
                    {col.unique_count} ({Math.round(col.cardinality_ratio * 100)}%)
                  </td>
                  <td className="px-4 py-2.5 font-mono text-slate-700">
                    {col.mean !== null ? `${col.mean} / ${col.median}` : "—"}
                  </td>
                  <td className="px-4 py-2.5 font-mono text-slate-700">
                    {col.std !== null ? col.std : "—"}
                  </td>
                  <td className="px-4 py-2.5 space-x-1">
                    {col.distribution_hint && (
                      <span className="inline-block px-1.5 py-0.5 rounded bg-slate-100 text-slate-700 text-[11px]">
                        {col.distribution_hint}
                      </span>
                    )}
                    {col.is_constant && (
                      <span className="inline-block px-1.5 py-0.5 rounded bg-rose-50 text-rose-700 border border-rose-200 text-[11px]">
                        constant
                      </span>
                    )}
                    {col.is_near_constant && (
                      <span className="inline-block px-1.5 py-0.5 rounded bg-amber-50 text-amber-700 border border-amber-200 text-[11px]">
                        near-constant
                      </span>
                    )}
                    {col.is_potential_identifier && (
                      <span className="inline-block px-1.5 py-0.5 rounded bg-indigo-50 text-indigo-700 border border-indigo-200 text-[11px]">
                        identifier
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Selected Column Detail */}
      {selectedCol && (
        <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">
              Column Detail: <span className="font-mono">{selectedCol.name}</span>
            </h3>
            <button
              type="button"
              onClick={() => setSelectedCol(null)}
              className="text-xs text-slate-500 hover:text-slate-800"
            >
              Close
            </button>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            <div className="p-3 rounded bg-slate-50">
              <div className="text-slate-500">Min / Max</div>
              <div className="font-mono font-medium mt-1">
                {selectedCol.min !== null ? `${selectedCol.min} / ${selectedCol.max}` : "—"}
              </div>
            </div>
            <div className="p-3 rounded bg-slate-50">
              <div className="text-slate-500">Q25 / Q75 (IQR)</div>
              <div className="font-mono font-medium mt-1">
                {selectedCol.q25 !== null
                  ? `${selectedCol.q25} / ${selectedCol.q75} (${selectedCol.iqr})`
                  : "—"}
              </div>
            </div>
            <div className="p-3 rounded bg-slate-50">
              <div className="text-slate-500">Skewness / Kurtosis</div>
              <div className="font-mono font-medium mt-1">
                {selectedCol.skewness !== null
                  ? `${selectedCol.skewness} / ${selectedCol.kurtosis ?? "—"}`
                  : "—"}
              </div>
            </div>
            <div className="p-3 rounded bg-slate-50">
              <div className="text-slate-500">Pandas Dtype</div>
              <div className="font-mono font-medium mt-1">{selectedCol.pandas_dtype}</div>
            </div>
          </div>

          {selectedCol.top_values.length > 0 && (
            <div>
              <div className="text-xs font-medium text-slate-700 mb-2">Top Frequent Values</div>
              <div className="flex flex-wrap gap-2">
                {selectedCol.top_values.map((tv, i) => (
                  <span
                    key={i}
                    className="px-2.5 py-1 rounded border border-slate-200 bg-slate-50 text-xs font-mono"
                  >
                    {tv.value}: {tv.count} ({tv.pct}%)
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
