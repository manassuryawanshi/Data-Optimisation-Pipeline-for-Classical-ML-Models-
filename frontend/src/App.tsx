import { useCallback, useEffect, useState } from "react";
import { api } from "./api/client";
import { Layout } from "./components/Layout";
import { DashboardPage } from "./pages/DashboardPage";
import { OptimisationPage } from "./pages/OptimisationPage";
import { OverviewPage } from "./pages/OverviewPage";
import { QualityPage } from "./pages/QualityPage";
import { RecommendationsPage } from "./pages/RecommendationsPage";
import { RelationshipsPage } from "./pages/RelationshipsPage";
import { SemanticPage } from "./pages/SemanticPage";
import { UploadPage } from "./pages/UploadPage";
import { ValidationPage } from "./pages/ValidationPage";
import type {
  DataQualityResponse,
  DatasetDetail,
  DatasetPreviewResponse,
  DatasetProfileResponse,
  DatasetSummary,
  DatasetVersionOut,
  HealthResponse,
  OptimiseResponse,
  PageId,
  RecommendationOut,
  RelationshipAnalysisResponse,
  SemanticAnalysisResponse,
  TransformationLogOut,
  ValidationResponse,
} from "./types/api";

const PHASE_NAMES: Record<PageId, string> = {
  dashboard: "Phase 1 — Foundation",
  upload: "Phase 1 — Foundation",
  overview: "Phase 2 — Statistical Intelligence",
  quality: "Phase 2 — Statistical Intelligence",
  relationships: "Phase 2 — Statistical Intelligence",
  semantic: "Phase 3 — Semantic Intelligence",
  recommendations: "Phase 4 — Decision Intelligence",
  optimisation: "Phase 5 — Optimisation",
  validation: "Phase 6 — Validation & Reporting",
};

export function App() {
  const [activePage, setActivePage] = useState<PageId>("dashboard");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [activeDataset, setActiveDataset] = useState<DatasetDetail | null>(null);
  const [preview, setPreview] = useState<DatasetPreviewResponse | null>(null);
  const [profile, setProfile] = useState<DatasetProfileResponse | null>(null);
  const [quality, setQuality] = useState<DataQualityResponse | null>(null);
  const [relationships, setRelationships] = useState<RelationshipAnalysisResponse | null>(null);
  const [semantic, setSemantic] = useState<SemanticAnalysisResponse | null>(null);
  const [recommendations, setRecommendations] = useState<RecommendationOut[]>([]);
  const [optimiseResult, setOptimiseResult] = useState<OptimiseResponse | null>(null);
  const [versions, setVersions] = useState<DatasetVersionOut[]>([]);
  const [transformations, setTransformations] = useState<TransformationLogOut[]>([]);
  const [validation, setValidation] = useState<ValidationResponse | null>(null);
  const [analyzingStats, setAnalyzingStats] = useState(false);
  const [analyzingSemantic, setAnalyzingSemantic] = useState(false);
  const [generatingRecs, setGeneratingRecs] = useState(false);
  const [optimising, setOptimising] = useState(false);
  const [optimiseError, setOptimiseError] = useState<string | null>(null);
  const [validating, setValidating] = useState(false);

  const loadInitialData = useCallback(async () => {
    try {
      const [healthRes, listRes] = await Promise.all([
        api.getHealth().catch(() => null),
        api.listDatasets().catch(() => []),
      ]);
      setHealth(healthRes);
      setDatasets(listRes);
    } catch {
      // handled gracefully in UI
    }
  }, []);

  useEffect(() => {
    void loadInitialData();
  }, [loadInitialData]);

  const selectDataset = useCallback(async (id: string) => {
    const [detail, prev, prof, qual, rels, sem, recs, vers, logs] = await Promise.all([
      api.getDataset(id),
      api.getPreview(id, 0, 50),
      api.getProfile(id).catch(() => null),
      api.getQuality(id).catch(() => null),
      api.getRelationships(id).catch(() => null),
      api.getSemanticAnalysis(id).catch(() => null),
      api.listRecommendations(id).catch(() => []),
      api.listVersions(id).catch(() => []),
      api.listTransformations(id).catch(() => []),
    ]);
    setActiveDataset(detail);
    setPreview(prev);
    setProfile(prof);
    setQuality(qual);
    setRelationships(rels);
    setSemantic(sem);
    setRecommendations(recs);
    setVersions(vers);
    setTransformations(logs);
    setOptimiseResult(null);
    setValidation(null);
  }, []);

  const applyOptimisations = useCallback(async () => {
    if (!activeDataset) return;
    setOptimising(true);
    setOptimiseError(null);
    try {
      const res = await api.optimiseDataset(activeDataset.id);
      setOptimiseResult(res);
      const [vers, logs, recs] = await Promise.all([
        api.listVersions(activeDataset.id),
        api.listTransformations(activeDataset.id),
        api.listRecommendations(activeDataset.id),
      ]);
      setVersions(vers);
      setTransformations(logs);
      setRecommendations(recs);
    } catch (err) {
      setOptimiseError(err instanceof Error ? err.message : "Failed to apply transformations.");
    } finally {
      setOptimising(false);
    }
  }, [activeDataset]);

  const runValidation = useCallback(async () => {
    if (!activeDataset) return;
    setValidating(true);
    try {
      const res = await api.validateDataset(activeDataset.id);
      setValidation(res);
    } finally {
      setValidating(false);
    }
  }, [activeDataset]);

  const generateRecommendations = useCallback(async () => {
    if (!activeDataset) return;
    setGeneratingRecs(true);
    try {
      const res = await api.generateRecommendations(activeDataset.id);
      setRecommendations(res);
    } finally {
      setGeneratingRecs(false);
    }
  }, [activeDataset]);

  const handleRecommendationDecision = useCallback(
    async (
      recId: string,
      status: "approved" | "rejected" | "modified" | "pending",
      modifiedAction?: Record<string, unknown>
    ) => {
      if (!activeDataset) return;
      const updated = await api.updateRecommendation(
        activeDataset.id,
        recId,
        status,
        modifiedAction
      );
      setRecommendations((prev) => prev.map((r) => (r.id === recId ? updated : r)));
    },
    [activeDataset]
  );

  const runSemanticAnalysis = useCallback(async () => {
    if (!activeDataset) return;
    setAnalyzingSemantic(true);
    try {
      const res = await api.runSemanticAnalysis(activeDataset.id);
      setSemantic(res);
    } finally {
      setAnalyzingSemantic(false);
    }
  }, [activeDataset]);

  const runStatisticalAnalysis = useCallback(async () => {
    if (!activeDataset) return;
    setAnalyzingStats(true);
    try {
      await api.runStatisticalAnalysis(activeDataset.id);
      const [prof, qual, rels] = await Promise.all([
        api.getProfile(activeDataset.id),
        api.getQuality(activeDataset.id),
        api.getRelationships(activeDataset.id),
      ]);
      setProfile(prof);
      setQuality(qual);
      setRelationships(rels);
    } finally {
      setAnalyzingStats(false);
    }
  }, [activeDataset]);

  const handleDatasetUploaded = useCallback(async (uploaded: DatasetDetail) => {
    setActiveDataset(uploaded);
    setProfile(null);
    setQuality(null);
    setRelationships(null);
    const [prev, list] = await Promise.all([
      api.getPreview(uploaded.id, 0, 50),
      api.listDatasets(),
    ]);
    setPreview(prev);
    setDatasets(list);
  }, []);

  const handleTargetUpdated = useCallback((updated: DatasetDetail) => {
    setActiveDataset(updated);
    setDatasets((prev) =>
      prev.map((d) =>
        d.id === updated.id ? { ...d, target_column: updated.target_column } : d
      )
    );
  }, []);

  const handleDeleteDataset = useCallback(
    async (id: string) => {
      await api.deleteDataset(id);
      if (activeDataset?.id === id) {
        setActiveDataset(null);
        setPreview(null);
      }
      const list = await api.listDatasets();
      setDatasets(list);
    },
    [activeDataset]
  );

  const handlePreviewPage = useCallback(
    async (offset: number) => {
      if (!activeDataset) return;
      const prev = await api.getPreview(activeDataset.id, offset, 50);
      setPreview(prev);
    },
    [activeDataset]
  );

  const renderPage = () => {
    if (activePage === "dashboard") {
      return (
        <DashboardPage
          datasets={datasets}
          activeDatasetId={activeDataset?.id ?? null}
          onSelectDataset={(id) => void selectDataset(id)}
          onDeleteDataset={(id) => void handleDeleteDataset(id)}
          onNavigate={setActivePage}
        />
      );
    }
    if (activePage === "upload") {
      return (
        <UploadPage
          activeDataset={activeDataset}
          preview={preview}
          onDatasetUploaded={handleDatasetUploaded}
          onTargetUpdated={handleTargetUpdated}
          onPageChange={handlePreviewPage}
        />
      );
    }
    if (activePage === "overview") {
      return (
        <OverviewPage
          profile={profile}
          loading={analyzingStats}
          onRunAnalysis={runStatisticalAnalysis}
        />
      );
    }
    if (activePage === "quality") {
      return <QualityPage quality={quality} />;
    }
    if (activePage === "relationships") {
      return <RelationshipsPage relationships={relationships} />;
    }
    if (activePage === "semantic") {
      return (
        <SemanticPage
          semantic={semantic}
          loading={analyzingSemantic}
          hasActiveDataset={Boolean(activeDataset)}
          onRunSemantic={runSemanticAnalysis}
        />
      );
    }
    if (activePage === "recommendations") {
      return (
        <RecommendationsPage
          recommendations={recommendations}
          loading={generatingRecs}
          hasActiveDataset={Boolean(activeDataset)}
          onGenerate={generateRecommendations}
          onDecision={handleRecommendationDecision}
        />
      );
    }
    if (activePage === "optimisation") {
      return (
        <OptimisationPage
          datasetId={activeDataset?.id ?? null}
          optimiseResult={optimiseResult}
          versions={versions}
          transformations={transformations}
          loading={optimising}
          error={optimiseError}
          onApplyOptimisations={applyOptimisations}
        />
      );
    }
    return (
      <ValidationPage
        datasetId={activeDataset?.id ?? null}
        validation={validation}
        loading={validating}
        onRunValidation={runValidation}
      />
    );
    return (
      <div className="max-w-3xl mx-auto bg-white border border-slate-200 rounded-lg p-8 text-center space-y-2">
        <div className="text-xs font-mono uppercase tracking-wider text-indigo-600">
          {PHASE_NAMES[activePage]}
        </div>
        <h2 className="text-lg font-semibold text-slate-900 capitalize">
          {activePage.replace("_", " ")} Module
        </h2>
        <p className="text-sm text-slate-600">
          This module will be implemented in the upcoming phase after Phase 1 verification.
        </p>
      </div>
    );
  };

  return (
    <Layout
      activePage={activePage}
      onNavigate={setActivePage}
      activeDataset={activeDataset}
      health={health}
    >
      {renderPage()}
    </Layout>
  );
}

export default App;
