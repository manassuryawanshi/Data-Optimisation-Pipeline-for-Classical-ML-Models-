import React from "react";
import { ArrowRight, Database, FileSpreadsheet, HardDrive, Trash2, Upload } from "lucide-react";
import type { DatasetSummary, PageId } from "../types/api";

interface DashboardPageProps {
  datasets: DatasetSummary[];
  activeDatasetId: string | null;
  onSelectDataset: (id: string) => void;
  onDeleteDataset: (id: string) => void;
  onNavigate: (page: PageId) => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export const DashboardPage: React.FC<DashboardPageProps> = ({
  datasets,
  activeDatasetId,
  onSelectDataset,
  onDeleteDataset,
  onNavigate,
}) => {
  const totalRows = datasets.reduce((sum, d) => sum + d.row_count, 0);
  const totalMemory = datasets.reduce((sum, d) => sum + d.memory_usage_bytes, 0);

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Dashboard
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Local-first statistical profiling, semantic reasoning, and reproducible dataset optimisation.
          </p>
        </div>
        <button
          type="button"
          onClick={() => onNavigate("upload")}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-md bg-slate-900 text-white text-sm font-medium hover:bg-slate-800 transition-colors self-start"
        >
          <Upload className="h-4 w-4" />
          Upload New CSV
        </button>
      </div>

      {/* Summary Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>Uploaded Datasets</span>
            <Database className="h-4 w-4 text-slate-400" />
          </div>
          <div className="mt-2 text-2xl font-semibold text-slate-900">
            {datasets.length}
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>Total Rows Ingested</span>
            <FileSpreadsheet className="h-4 w-4 text-slate-400" />
          </div>
          <div className="mt-2 text-2xl font-semibold text-slate-900">
            {totalRows.toLocaleString()}
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>In-Memory Footprint</span>
            <HardDrive className="h-4 w-4 text-slate-400" />
          </div>
          <div className="mt-2 text-2xl font-semibold text-slate-900">
            {formatBytes(totalMemory)}
          </div>
        </div>
      </div>

      {/* Recent Datasets Table */}
      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-900">Recent Datasets</h2>
          <span className="text-xs text-slate-500">
            Original files are preserved unmodified
          </span>
        </div>

        {datasets.length === 0 ? (
          <div className="p-10 text-center space-y-3">
            <p className="text-sm text-slate-600">
              No datasets uploaded yet. Upload a CSV file to begin profiling and analysis.
            </p>
            <button
              type="button"
              onClick={() => onNavigate("upload")}
              className="inline-flex items-center gap-1.5 text-sm font-medium text-indigo-600 hover:text-indigo-700"
            >
              Go to Dataset Upload
              <ArrowRight className="h-4 w-4" />
            </button>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-slate-50 text-xs uppercase text-slate-500 border-b border-slate-200">
                <tr>
                  <th className="px-5 py-3 font-medium">Dataset</th>
                  <th className="px-5 py-3 font-medium">Rows</th>
                  <th className="px-5 py-3 font-medium">Columns</th>
                  <th className="px-5 py-3 font-medium">Target</th>
                  <th className="px-5 py-3 font-medium">Memory</th>
                  <th className="px-5 py-3 font-medium text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {datasets.map((d) => {
                  const isSelected = d.id === activeDatasetId;
                  return (
                    <tr
                      key={d.id}
                      className={isSelected ? "bg-indigo-50/40" : "hover:bg-slate-50"}
                    >
                      <td className="px-5 py-3">
                        <div className="font-medium text-slate-900">
                          {d.original_filename}
                        </div>
                        {d.description && (
                          <div className="text-xs text-slate-500 truncate max-w-xs">
                            {d.description}
                          </div>
                        )}
                      </td>
                      <td className="px-5 py-3 font-mono text-xs text-slate-700">
                        {d.row_count.toLocaleString()}
                      </td>
                      <td className="px-5 py-3 font-mono text-xs text-slate-700">
                        {d.column_count}
                      </td>
                      <td className="px-5 py-3 text-xs">
                        {d.target_column ? (
                          <span className="px-2 py-0.5 rounded-full bg-indigo-50 text-indigo-700 border border-indigo-200 font-medium">
                            {d.target_column}
                          </span>
                        ) : (
                          <span className="text-slate-400">None</span>
                        )}
                      </td>
                      <td className="px-5 py-3 font-mono text-xs text-slate-700">
                        {formatBytes(d.memory_usage_bytes)}
                      </td>
                      <td className="px-5 py-3 text-right space-x-2">
                        <button
                          type="button"
                          onClick={() => {
                            onSelectDataset(d.id);
                            onNavigate("upload");
                          }}
                          className="px-2.5 py-1 rounded border border-slate-300 text-xs font-medium text-slate-700 hover:bg-slate-100"
                        >
                          {isSelected ? "Inspect" : "Select"}
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            if (window.confirm(`Delete '${d.original_filename}' and all its versions and analysis runs?`)) {
                              onDeleteDataset(d.id);
                            }
                          }}
                          aria-label={`Delete ${d.original_filename}`}
                          className="p-1.5 rounded text-slate-400 hover:text-rose-600 hover:bg-rose-50 inline-flex items-center"
                        >
                          <Trash2 className="h-4 w-4" />
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
