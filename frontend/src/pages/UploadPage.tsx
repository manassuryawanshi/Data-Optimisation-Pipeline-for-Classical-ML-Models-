import React, { useRef, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  FileSpreadsheet,
  UploadCloud,
} from "lucide-react";
import { api } from "../api/client";
import type {
  DatasetDetail,
  DatasetPreviewResponse,
  ImportInspectResponse,
} from "../types/api";

interface UploadPageProps {
  activeDataset: DatasetDetail | null;
  preview: DatasetPreviewResponse | null;
  onDatasetUploaded: (dataset: DatasetDetail) => Promise<void>;
  onTargetUpdated: (dataset: DatasetDetail) => void;
  onPageChange: (offset: number) => Promise<void>;
}

const TYPE_BADGE: Record<string, string> = {
  numerical: "bg-blue-50 text-blue-700 border-blue-200",
  categorical: "bg-amber-50 text-amber-700 border-amber-200",
  boolean: "bg-emerald-50 text-emerald-700 border-emerald-200",
  datetime: "bg-purple-50 text-purple-700 border-purple-200",
  text: "bg-slate-100 text-slate-700 border-slate-200",
};

const ACCEPTED_EXTENSIONS =
  ".csv,.xlsx,.xls,.json,.tsv,.txt,.data,.arff,.parquet,.zip,.dta,.sav,.sas7bdat";

export const UploadPage: React.FC<UploadPageProps> = ({
  activeDataset,
  preview,
  onDatasetUploaded,
  onTargetUpdated,
  onPageChange,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [description, setDescription] = useState("");
  const [uploading, setUploading] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [savingTarget, setSavingTarget] = useState(false);

  // Staged universal inspection state
  const [staged, setStaged] = useState<ImportInspectResponse | null>(null);
  const [selectedSheet, setSelectedSheet] = useState<string>("");
  const [selectedZipEntry, setSelectedZipEntry] = useState<string>("");
  const [delimiter, setDelimiter] = useState<string>(",");
  const [hasHeader, setHasHeader] = useState<boolean>(true);
  const [customColsText, setCustomColsText] = useState<string>("");
  const [editedHeaders, setEditedHeaders] = useState<string[]>([]);

  const syncFromInspection = (res: ImportInspectResponse) => {
    setStaged(res);
    setSelectedSheet(res.selected_sheet ?? "");
    setSelectedZipEntry(res.selected_zip_entry ?? "");
    setDelimiter(res.delimiter ?? ",");
    setHasHeader(res.has_header);
    if (res.header_suggestions && res.header_suggestions.length > 0) {
      setEditedHeaders(res.header_suggestions.map((h) => h.suggested_name));
    } else {
      setEditedHeaders([]);
    }
  };

  const handleFile = async (file: File) => {
    setError(null);
    if (file.size === 0) {
      setError("The selected file is empty.");
      return;
    }

    setUploading(true);
    try {
      const inspected = await api.inspectUpload(file);
      setCustomColsText("");
      syncFromInspection(inspected);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to inspect uploaded file.");
    } finally {
      setUploading(false);
    }
  };

  const handleReinspect = async (overrides?: {
    sheet?: string;
    zipEntry?: string;
    delim?: string;
    header?: boolean;
    colsText?: string;
  }) => {
    if (!staged) return;
    setError(null);
    setUploading(true);
    try {
      const colsStr = overrides?.colsText ?? customColsText;
      const customColumns = colsStr.trim()
        ? colsStr
            .split(/[\n,]+/)
            .map((s) => s.trim())
            .filter(Boolean)
        : null;

      const updated = await api.reinspectStaged(staged.staging_id, {
        staging_id: staged.staging_id,
        sheet_name: (overrides?.sheet ?? selectedSheet) || null,
        zip_entry: (overrides?.zipEntry ?? selectedZipEntry) || null,
        delimiter: (overrides?.delim ?? delimiter) || null,
        has_header: overrides?.header ?? hasHeader,
        custom_columns: customColumns,
      });
      syncFromInspection(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to re-inspect staged file.");
    } finally {
      setUploading(false);
    }
  };

  const handleConfirmImport = async () => {
    if (!staged) return;
    setError(null);
    setConfirming(true);
    try {
      const customColumns = customColsText.trim()
        ? customColsText
            .split(/[\n,]+/)
            .map((s) => s.trim())
            .filter(Boolean)
        : editedHeaders.length > 0
        ? editedHeaders.map((s) => s.trim()).filter(Boolean)
        : null;

      const imported = await api.confirmImport({
        staging_id: staged.staging_id,
        sheet_name: selectedSheet || null,
        zip_entry: selectedZipEntry || null,
        delimiter: staged.delimiter !== null ? delimiter : null,
        has_header: hasHeader,
        encoding: staged.encoding,
        custom_columns: customColumns,
        description: description.trim() || null,
      });
      setStaged(null);
      setCustomColsText("");
      setDescription("");
      await onDatasetUploaded(imported);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to confirm import.");
    } finally {
      setConfirming(false);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void handleFile(file);
    }
  };

  const handleTargetChange = async (value: string) => {
    if (!activeDataset) return;
    setSavingTarget(true);
    setError(null);
    try {
      const updated = await api.updateTarget(activeDataset.id, value || null);
      onTargetUpdated(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update target column.");
    } finally {
      setSavingTarget(false);
    }
  };

  const isTextBased =
    staged &&
    ["csv", "tsv", "delimited_text"].includes(staged.detected_format);

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
          Dataset Upload &amp; Preview
        </h1>
        <p className="text-sm text-slate-600 mt-1">
          Supports CSV, Excel (.xlsx/.xls), JSON, TSV, delimited text (.txt/.data), ARFF, Parquet, ZIP, Stata (.dta), SPSS (.sav), and SAS (.sas7bdat).
        </p>
      </div>

      {/* Upload Dropzone */}
      <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
        <div>
          <label
            htmlFor="dataset-description"
            className="block text-xs font-medium text-slate-700 mb-1"
          >
            Optional Dataset Context (helps local AI interpret domain columns later)
          </label>
          <input
            id="dataset-description"
            type="text"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder="e.g., Customer churn records or Adult Census demographic records"
            className="w-full rounded-md border border-slate-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-slate-900"
          />
        </div>

        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              fileInputRef.current?.click();
            }
          }}
          className={`border-2 border-dashed rounded-lg p-10 text-center cursor-pointer transition-colors ${
            isDragging
              ? "border-slate-900 bg-slate-50"
              : "border-slate-300 hover:border-slate-400 hover:bg-slate-50/60"
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept={ACCEPTED_EXTENSIONS}
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void handleFile(file);
              e.target.value = "";
            }}
          />
          <UploadCloud className="h-8 w-8 text-slate-400 mx-auto mb-3" />
          <div className="text-sm font-medium text-slate-900">
            {uploading
              ? "Inspecting format, encoding, and schema..."
              : "Drag and drop any supported dataset file here, or click to browse"}
          </div>
          <div className="text-xs text-slate-500 mt-1">
            Original file is preserved unmodified as immutable v0.
          </div>
        </div>

        {error && (
          <div className="flex items-center gap-2 p-3 rounded-md bg-rose-50 border border-rose-200 text-sm text-rose-700">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </div>

      {/* Staged Import Configuration & Pre-Import Preview */}
      {staged && (
        <div className="bg-white border border-indigo-200 rounded-lg p-6 space-y-5">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 border-b border-slate-200 pb-4">
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-base font-semibold text-slate-900">
                  Review &amp; Confirm Import: {staged.original_filename}
                </h2>
                <span className="px-2 py-0.5 rounded-full bg-indigo-50 text-indigo-700 border border-indigo-200 text-xs font-mono">
                  {staged.detected_format}
                </span>
              </div>
              <div className="text-xs text-slate-500 mt-1 font-mono">
                Detection: {staged.detection_method} · {staged.row_count.toLocaleString()} rows × {staged.column_count} cols
                {staged.encoding ? ` · Encoding: ${staged.encoding}` : ""}
                {staged.missing_markers_detected.length > 0
                  ? ` · Missing markers: ${staged.missing_markers_detected.join(", ")}`
                  : ""}
              </div>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setStaged(null)}
                className="px-3 py-1.5 rounded-md border border-slate-300 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={confirming || uploading}
                onClick={() => void handleConfirmImport()}
                className="px-4 py-1.5 rounded-md bg-slate-900 text-white text-xs font-medium hover:bg-slate-800 disabled:opacity-50"
              >
                {confirming ? "Importing..." : "Confirm Import"}
              </button>
            </div>
          </div>

          {staged.warnings.length > 0 && (
            <div className="bg-amber-50 border border-amber-200 rounded-md p-3 space-y-1">
              {staged.warnings.map((w, i) => (
                <div key={i} className="flex items-start gap-2 text-xs text-amber-900">
                  <AlertTriangle className="h-4 w-4 text-amber-600 shrink-0 mt-0.5" />
                  <span>{w}</span>
                </div>
              ))}
            </div>
          )}

          {/* Format-Specific Options */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
            {staged.available_zip_entries.length > 0 && (
              <div>
                <label className="block font-medium text-slate-700 mb-1">
                  ZIP Archive Entry
                </label>
                <select
                  value={selectedZipEntry}
                  onChange={(e) => {
                    setSelectedZipEntry(e.target.value);
                    void handleReinspect({ zipEntry: e.target.value });
                  }}
                  className="w-full rounded border border-slate-300 px-2.5 py-1.5 bg-white"
                >
                  {staged.available_zip_entries.map((entry) => (
                    <option key={entry} value={entry}>
                      {entry}
                    </option>
                  ))}
                </select>
              </div>
            )}

            {staged.available_sheets.length > 0 && (
              <div>
                <label className="block font-medium text-slate-700 mb-1">
                  Excel Worksheet
                </label>
                <select
                  value={selectedSheet}
                  onChange={(e) => {
                    setSelectedSheet(e.target.value);
                    void handleReinspect({ sheet: e.target.value });
                  }}
                  className="w-full rounded border border-slate-300 px-2.5 py-1.5 bg-white"
                >
                  {staged.available_sheets.map((sh) => (
                    <option key={sh} value={sh}>
                      {sh}
                    </option>
                  ))}
                </select>
              </div>
            )}

            {isTextBased && (
              <>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">
                    Delimiter
                  </label>
                  <select
                    value={delimiter}
                    onChange={(e) => {
                      setDelimiter(e.target.value);
                      void handleReinspect({ delim: e.target.value });
                    }}
                    className="w-full rounded border border-slate-300 px-2.5 py-1.5 bg-white"
                  >
                    <option value=",">Comma (,)</option>
                    <option value={"\t"}>Tab (\t)</option>
                    <option value=";">Semicolon (;)</option>
                    <option value="|">Pipe (|)</option>
                    <option value="\s+">Whitespace (\s+)</option>
                  </select>
                </div>

                <div className="flex items-end pb-1.5">
                  <label className="inline-flex items-center gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={hasHeader}
                      onChange={(e) => {
                        setHasHeader(e.target.checked);
                        void handleReinspect({ header: e.target.checked });
                      }}
                      className="rounded border-slate-300"
                    />
                    <span className="font-medium text-slate-700">
                      First row is column header
                    </span>
                  </label>
                </div>
              </>
            )}
          </div>

          {/* Custom / Inferred column names for headerless files */}
          {(!hasHeader || staged.generated_column_names) && (
            <div className="space-y-3 bg-slate-50 p-4 rounded border border-slate-200 text-xs">
              <div className="font-semibold text-slate-800">
                Headerless File Detected — Review &amp; Edit Suggested Column Names ({staged.column_count} columns)
              </div>

              {staged.header_suggestions && staged.header_suggestions.length > 0 && (
                <div className="overflow-x-auto max-h-60 border border-slate-200 rounded bg-white">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-50 text-slate-500 uppercase border-b border-slate-200 sticky top-0">
                      <tr>
                        <th className="px-3 py-2 font-medium">Original</th>
                        <th className="px-3 py-2 font-medium">Suggested Header (Editable)</th>
                        <th className="px-3 py-2 font-medium">Confidence</th>
                        <th className="px-3 py-2 font-medium">Samples</th>
                        <th className="px-3 py-2 font-medium">Evidence</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200">
                      {staged.header_suggestions.map((hs, idx) => (
                        <tr key={hs.original_label}>
                          <td className="px-3 py-2 font-mono text-slate-500">{hs.original_label}</td>
                          <td className="px-3 py-2">
                            <input
                              type="text"
                              value={editedHeaders[idx] ?? hs.suggested_name}
                              onChange={(e) => {
                                const next = [...editedHeaders];
                                next[idx] = e.target.value;
                                setEditedHeaders(next);
                              }}
                              className="w-40 rounded border border-slate-300 px-2 py-1 font-mono text-slate-900"
                            />
                          </td>
                          <td className="px-3 py-2">
                            <span
                              className={`px-2 py-0.5 rounded-full text-[10px] font-semibold uppercase ${
                                hs.confidence === "high"
                                  ? "bg-emerald-50 text-emerald-700"
                                  : hs.confidence === "medium"
                                  ? "bg-amber-50 text-amber-700"
                                  : "bg-slate-100 text-slate-600"
                              }`}
                            >
                              {hs.confidence}
                            </span>
                          </td>
                          <td className="px-3 py-2 font-mono text-slate-500 truncate max-w-[140px]">
                            {hs.sample_values.join(", ") || "—"}
                          </td>
                          <td className="px-3 py-2 text-slate-600">{hs.evidence}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              <div className="flex gap-2 items-center">
                <input
                  type="text"
                  value={customColsText}
                  onChange={(e) => setCustomColsText(e.target.value)}
                  placeholder={`Or paste all ${staged.column_count} comma-separated names here...`}
                  className="flex-1 rounded border border-slate-300 px-2.5 py-1.5 bg-white font-mono"
                />
                <button
                  type="button"
                  onClick={() => void handleReinspect()}
                  className="px-3 py-1.5 rounded border border-slate-300 bg-white font-medium hover:bg-slate-100"
                >
                  Apply Pasted Names
                </button>
              </div>
            </div>
          )}

          {/* Pre-import preview table */}
          <div className="overflow-x-auto max-h-64 border border-slate-200 rounded">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-600 border-b border-slate-200 sticky top-0">
                <tr>
                  {staged.columns.map((c) => (
                    <th key={c} className="px-3 py-2 font-medium whitespace-nowrap">
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {staged.preview_rows.map((row, idx) => (
                  <tr key={idx}>
                    {staged.columns.map((c) => {
                      const val = row[c];
                      return (
                        <td key={c} className="px-3 py-1.5 font-mono whitespace-nowrap">
                          {val === null || val === undefined ? (
                            <span className="text-slate-400 italic">null</span>
                          ) : (
                            String(val)
                          )}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Active Dataset Schema & Target Selection */}
      {activeDataset && (
        <>
          <div className="bg-white border border-slate-200 rounded-lg p-5 flex flex-col md:flex-row md:items-center md:justify-between gap-4">
            <div className="flex items-start gap-3">
              <div className="p-2 rounded-md bg-emerald-50 text-emerald-700">
                <CheckCircle2 className="h-5 w-5" />
              </div>
              <div>
                <div className="text-sm font-semibold text-slate-900 flex items-center gap-2">
                  <FileSpreadsheet className="h-4 w-4 text-slate-400" />
                  {activeDataset.original_filename}
                  {activeDataset.detected_format && (
                    <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-100 text-slate-600">
                      {activeDataset.detected_format}
                    </span>
                  )}
                </div>
                <div className="text-xs text-slate-600 mt-1 font-mono">
                  {activeDataset.row_count.toLocaleString()} rows ·{" "}
                  {activeDataset.column_count} columns ·{" "}
                  {(activeDataset.memory_usage_bytes / 1024).toFixed(1)} KB in memory
                </div>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <label
                htmlFor="target-column-select"
                className="text-xs font-medium text-slate-700 whitespace-nowrap"
              >
                Target Column (optional):
              </label>
              <select
                id="target-column-select"
                disabled={savingTarget}
                value={activeDataset.target_column ?? ""}
                onChange={(e) => void handleTargetChange(e.target.value)}
                className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900"
              >
                <option value="">No target (unsupervised)</option>
                {activeDataset.schema_info.map((col) => (
                  <option key={col.name} value={col.name}>
                    {col.name} ({col.inferred_type})
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Inferred Schema Table */}
          <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-5 py-3.5 border-b border-slate-200">
              <h2 className="text-sm font-semibold text-slate-900">
                Inferred Schema ({activeDataset.schema_info.length} columns)
              </h2>
            </div>
            <div className="overflow-x-auto max-h-72">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-500 uppercase border-b border-slate-200 sticky top-0">
                  <tr>
                    <th className="px-4 py-2.5 font-medium">Column</th>
                    <th className="px-4 py-2.5 font-medium">Inferred Type</th>
                    <th className="px-4 py-2.5 font-medium">Pandas Dtype</th>
                    <th className="px-4 py-2.5 font-medium">Non-Null</th>
                    <th className="px-4 py-2.5 font-medium">Missing</th>
                    <th className="px-4 py-2.5 font-medium">Sample Values</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {activeDataset.schema_info.map((col) => (
                    <tr key={col.name} className="hover:bg-slate-50">
                      <td className="px-4 py-2 font-medium text-slate-900">
                        {col.name}
                      </td>
                      <td className="px-4 py-2">
                        <span
                          className={`inline-block px-2 py-0.5 rounded-full border text-[11px] font-medium ${
                            TYPE_BADGE[col.inferred_type] ?? TYPE_BADGE.text
                          }`}
                        >
                          {col.inferred_type}
                        </span>
                      </td>
                      <td className="px-4 py-2 font-mono text-slate-600">
                        {col.pandas_dtype}
                      </td>
                      <td className="px-4 py-2 font-mono text-slate-700">
                        {col.non_null_count.toLocaleString()}
                      </td>
                      <td className="px-4 py-2 font-mono text-slate-700">
                        {col.null_count.toLocaleString()}
                      </td>
                      <td className="px-4 py-2 text-slate-500 truncate max-w-xs">
                        {col.sample_values.join(", ") || "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Paginated Data Preview */}
          {preview && (
            <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
                <h2 className="text-sm font-semibold text-slate-900">
                  Dataset Preview (Rows {preview.offset + 1}–
                  {Math.min(preview.offset + preview.limit, preview.total_rows)} of{" "}
                  {preview.total_rows.toLocaleString()})
                </h2>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={preview.offset === 0}
                    onClick={() =>
                      void onPageChange(Math.max(0, preview.offset - preview.limit))
                    }
                    className="px-2.5 py-1 rounded border border-slate-300 text-xs font-medium disabled:opacity-40 hover:bg-slate-50"
                  >
                    Previous
                  </button>
                  <button
                    type="button"
                    disabled={preview.offset + preview.limit >= preview.total_rows}
                    onClick={() => void onPageChange(preview.offset + preview.limit)}
                    className="px-2.5 py-1 rounded border border-slate-300 text-xs font-medium disabled:opacity-40 hover:bg-slate-50"
                  >
                    Next
                  </button>
                </div>
              </div>
              <div className="overflow-x-auto max-h-96">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-slate-600 border-b border-slate-200 sticky top-0">
                    <tr>
                      {preview.columns.map((col) => (
                        <th key={col} className="px-4 py-2.5 font-medium whitespace-nowrap">
                          {col}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {preview.rows.map((row, idx) => (
                      <tr key={idx} className="hover:bg-slate-50">
                        {preview.columns.map((col) => {
                          const val = row[col];
                          return (
                            <td
                              key={col}
                              className="px-4 py-2 whitespace-nowrap font-mono text-slate-700"
                            >
                              {val === null || val === undefined ? (
                                <span className="text-slate-400 italic">null</span>
                              ) : (
                                String(val)
                              )}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
};
