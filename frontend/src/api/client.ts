import type {
  ConfirmImportRequest,
  DataQualityResponse,
  DatasetDetail,
  DatasetPreviewResponse,
  DatasetProfileResponse,
  DatasetSummary,
  DatasetVersionOut,
  HealthResponse,
  ImportInspectResponse,
  OptimiseResponse,
  RecommendationOut,
  RelationshipAnalysisResponse,
  SemanticAnalysisResponse,
  TransformationLogOut,
  ValidationResponse,
} from "../types/api";

const API_BASE = "/api";

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) {
        message = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
      }
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(message);
  }
  if (res.status === 204) {
    return undefined as T;
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHealth: (): Promise<HealthResponse> =>
    fetch(`${API_BASE}/health`).then((r) => handleResponse<HealthResponse>(r)),

  listDatasets: (): Promise<DatasetSummary[]> =>
    fetch(`${API_BASE}/datasets`).then((r) => handleResponse<DatasetSummary[]>(r)),

  getDataset: (id: string): Promise<DatasetDetail> =>
    fetch(`${API_BASE}/datasets/${id}`).then((r) => handleResponse<DatasetDetail>(r)),

  uploadDataset: (
    file: File,
    description?: string,
    targetColumn?: string
  ): Promise<DatasetDetail> => {
    const form = new FormData();
    form.append("file", file);
    if (description) form.append("description", description);
    if (targetColumn) form.append("target_column", targetColumn);
    return fetch(`${API_BASE}/datasets/upload`, {
      method: "POST",
      body: form,
    }).then((r) => handleResponse<DatasetDetail>(r));
  },

  inspectUpload: (file: File): Promise<ImportInspectResponse> => {
    const form = new FormData();
    form.append("file", file);
    return fetch(`${API_BASE}/datasets/inspect`, {
      method: "POST",
      body: form,
    }).then((r) => handleResponse<ImportInspectResponse>(r));
  },

  reinspectStaged: (
    stagingId: string,
    payload: ConfirmImportRequest
  ): Promise<ImportInspectResponse> =>
    fetch(`${API_BASE}/datasets/inspect/${stagingId}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((r) => handleResponse<ImportInspectResponse>(r)),

  confirmImport: (payload: ConfirmImportRequest): Promise<DatasetDetail> =>
    fetch(`${API_BASE}/datasets/confirm-import`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((r) => handleResponse<DatasetDetail>(r)),

  getPreview: (id: string, offset = 0, limit = 50): Promise<DatasetPreviewResponse> =>
    fetch(`${API_BASE}/datasets/${id}/preview?offset=${offset}&limit=${limit}`).then((r) =>
      handleResponse<DatasetPreviewResponse>(r)
    ),

  updateTarget: (id: string, targetColumn: string | null): Promise<DatasetDetail> =>
    fetch(`${API_BASE}/datasets/${id}/target`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target_column: targetColumn }),
    }).then((r) => handleResponse<DatasetDetail>(r)),

  deleteDataset: (id: string): Promise<void> =>
    fetch(`${API_BASE}/datasets/${id}`, { method: "DELETE" }).then((r) =>
      handleResponse<void>(r)
    ),

  runStatisticalAnalysis: (id: string): Promise<Record<string, unknown>> =>
    fetch(`${API_BASE}/datasets/${id}/analyze/statistical`, { method: "POST" }).then((r) =>
      handleResponse<Record<string, unknown>>(r)
    ),

  getProfile: (id: string): Promise<DatasetProfileResponse> =>
    fetch(`${API_BASE}/datasets/${id}/profile`).then((r) =>
      handleResponse<DatasetProfileResponse>(r)
    ),

  getQuality: (id: string): Promise<DataQualityResponse> =>
    fetch(`${API_BASE}/datasets/${id}/quality`).then((r) =>
      handleResponse<DataQualityResponse>(r)
    ),

  getRelationships: (id: string): Promise<RelationshipAnalysisResponse> =>
    fetch(`${API_BASE}/datasets/${id}/relationships`).then((r) =>
      handleResponse<RelationshipAnalysisResponse>(r)
    ),

  runSemanticAnalysis: (id: string): Promise<SemanticAnalysisResponse> =>
    fetch(`${API_BASE}/datasets/${id}/analyze/semantic`, { method: "POST" }).then((r) =>
      handleResponse<SemanticAnalysisResponse>(r)
    ),

  getSemanticAnalysis: (id: string): Promise<SemanticAnalysisResponse> =>
    fetch(`${API_BASE}/datasets/${id}/semantic`).then((r) =>
      handleResponse<SemanticAnalysisResponse>(r)
    ),

  generateRecommendations: (id: string): Promise<RecommendationOut[]> =>
    fetch(`${API_BASE}/datasets/${id}/recommendations/generate`, { method: "POST" }).then((r) =>
      handleResponse<RecommendationOut[]>(r)
    ),

  listRecommendations: (id: string): Promise<RecommendationOut[]> =>
    fetch(`${API_BASE}/datasets/${id}/recommendations`).then((r) =>
      handleResponse<RecommendationOut[]>(r)
    ),

  updateRecommendation: (
    datasetId: string,
    recId: string,
    status: "approved" | "rejected" | "modified" | "pending",
    userModifiedAction?: Record<string, unknown>
  ): Promise<RecommendationOut> =>
    fetch(`${API_BASE}/datasets/${datasetId}/recommendations/${recId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        status,
        user_modified_action: userModifiedAction ?? null,
      }),
    }).then((r) => handleResponse<RecommendationOut>(r)),

  optimiseDataset: (id: string): Promise<OptimiseResponse> =>
    fetch(`${API_BASE}/datasets/${id}/optimise`, { method: "POST" }).then((r) =>
      handleResponse<OptimiseResponse>(r)
    ),

  listVersions: (id: string): Promise<DatasetVersionOut[]> =>
    fetch(`${API_BASE}/datasets/${id}/versions`).then((r) =>
      handleResponse<DatasetVersionOut[]>(r)
    ),

  listTransformations: (id: string): Promise<TransformationLogOut[]> =>
    fetch(`${API_BASE}/datasets/${id}/transformations`).then((r) =>
      handleResponse<TransformationLogOut[]>(r)
    ),

  validateDataset: (id: string): Promise<ValidationResponse> =>
    fetch(`${API_BASE}/datasets/${id}/validate`, { method: "POST" }).then((r) =>
      handleResponse<ValidationResponse>(r)
    ),

  getExportCsvUrl: (id: string): string => `${API_BASE}/datasets/${id}/export`,

  getReportUrl: (id: string): string => `${API_BASE}/datasets/${id}/report`,

  getPdfReportUrl: (id: string): string => `${API_BASE}/datasets/${id}/report/pdf`,

  getJsonReportUrl: (id: string): string => `${API_BASE}/datasets/${id}/report/json`,
};
