import React from "react";
import {
  Activity,
  BarChart3,
  CheckCircle2,
  Database,
  FileCheck2,
  GitBranch,
  LayoutDashboard,
  ShieldAlert,
  Sparkles,
  Upload,
  Wrench,
} from "lucide-react";
import type { DatasetDetail, HealthResponse, PageId } from "../types/api";

interface LayoutProps {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  activeDataset: DatasetDetail | null;
  health: HealthResponse | null;
  children: React.ReactNode;
}

const NAV_ITEMS: { id: PageId; label: string; icon: React.ComponentType<{ className?: string }>; phase: number }[] = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard, phase: 1 },
  { id: "upload", label: "Dataset Upload", icon: Upload, phase: 1 },
  { id: "overview", label: "Dataset Overview", icon: Database, phase: 2 },
  { id: "quality", label: "Data Quality", icon: ShieldAlert, phase: 2 },
  { id: "relationships", label: "Relationship Explorer", icon: GitBranch, phase: 2 },
  { id: "semantic", label: "Semantic Analysis", icon: Sparkles, phase: 3 },
  { id: "recommendations", label: "Recommendations", icon: CheckCircle2, phase: 4 },
  { id: "optimisation", label: "Optimisation", icon: Wrench, phase: 5 },
  { id: "validation", label: "Validation & Reports", icon: FileCheck2, phase: 6 },
];

export const Layout: React.FC<LayoutProps> = ({
  activePage,
  onNavigate,
  activeDataset,
  health,
  children,
}) => {
  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900">
      {/* Sidebar */}
      <aside className="w-64 bg-white border-r border-slate-200 flex flex-col shrink-0">
        <div className="px-5 py-4 border-b border-slate-200">
          <div className="flex items-center gap-2.5">
            <div className="h-8 w-8 rounded-lg bg-slate-900 text-white flex items-center justify-center">
              <BarChart3 className="h-4 w-4" />
            </div>
            <div>
              <div className="text-sm font-semibold tracking-tight text-slate-900">
                TabularOptima
              </div>
              <div className="text-[11px] text-slate-500">
                Dataset Analysis &amp; AI
              </div>
            </div>
          </div>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activePage === item.id;
            const isPhaseReady = item.phase <= 6;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onNavigate(item.id)}
                className={`w-full flex items-center justify-between px-3 py-2 rounded-md text-sm font-medium transition-colors ${
                  isActive
                    ? "bg-slate-900 text-white"
                    : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon className="h-4 w-4 shrink-0" />
                  <span>{item.label}</span>
                </span>
                {!isPhaseReady && (
                  <span
                    className={`text-[10px] px-1.5 py-0.5 rounded font-mono ${
                      isActive
                        ? "bg-slate-700 text-slate-200"
                        : "bg-slate-100 text-slate-500"
                    }`}
                  >
                    P{item.phase}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Local AI Status Footer */}
        <div className="p-4 border-t border-slate-200 bg-slate-50/70 space-y-2">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
            Local Environment
          </div>
          <div className="flex items-center justify-between text-xs">
            <span className="text-slate-600 flex items-center gap-1.5">
              <Activity className="h-3.5 w-3.5 text-slate-400" />
              Backend API
            </span>
            <span
              className={`font-medium ${
                health?.status === "ok" ? "text-emerald-600" : "text-rose-600"
              }`}
            >
              {health?.status === "ok" ? "Online" : "Offline"}
            </span>
          </div>
          <div className="flex items-center justify-between text-xs">
            <span className="text-slate-600">Ollama ({health?.ollama_model ?? "qwen3:4b"})</span>
            <span
              className={`font-medium ${
                health?.ollama_available && health?.ollama_model_ready
                  ? "text-emerald-600"
                  : "text-amber-600"
              }`}
            >
              {health?.ollama_available
                ? health.ollama_model_ready
                  ? "Ready"
                  : "No Model"
                : "Unavailable"}
            </span>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-14 bg-white border-b border-slate-200 px-6 flex items-center justify-between shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <span className="text-xs font-medium uppercase tracking-wider text-slate-400">
              Active Dataset
            </span>
            {activeDataset ? (
              <div className="flex items-center gap-2 text-sm truncate">
                <span className="font-semibold text-slate-900 truncate">
                  {activeDataset.original_filename}
                </span>
                <span className="text-xs text-slate-500 font-mono">
                  {activeDataset.row_count.toLocaleString()} rows × {activeDataset.column_count} cols
                </span>
                {activeDataset.target_column && (
                  <span className="text-xs bg-indigo-50 text-indigo-700 border border-indigo-200 px-2 py-0.5 rounded-full font-medium">
                    Target: {activeDataset.target_column}
                  </span>
                )}
              </div>
            ) : (
              <span className="text-sm text-slate-500">No dataset selected</span>
            )}
          </div>

          <button
            type="button"
            onClick={() => onNavigate("upload")}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-slate-900 text-white text-xs font-medium hover:bg-slate-800 transition-colors"
          >
            <Upload className="h-3.5 w-3.5" />
            Upload CSV
          </button>
        </header>

        <main className="flex-1 p-6 overflow-y-auto">{children}</main>
      </div>
    </div>
  );
};
