import React, { useMemo, useState } from "react";
import {
  Background,
  Controls,
  MiniMap,
  ReactFlow,
  type Edge,
  type Node,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import type {
  GraphEdgeData,
  GraphNodeData,
  RelationshipAnalysisResponse,
} from "../types/api";

interface RelationshipsPageProps {
  relationships: RelationshipAnalysisResponse | null;
}

export const RelationshipsPage: React.FC<RelationshipsPageProps> = ({
  relationships,
}) => {
  const [corrMethod, setCorrMethod] = useState<"pearson" | "spearman">("pearson");
  const [selectedNode, setSelectedNode] = useState<GraphNodeData | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<GraphEdgeData | null>(null);

  const { flowNodes, flowEdges } = useMemo(() => {
    if (!relationships) return { flowNodes: [], flowEdges: [] };

    const count = relationships.graph_nodes.length;
    const radius = Math.max(180, count * 24);
    const nodes: Node[] = relationships.graph_nodes.map((n, idx) => {
      const angle = (2 * Math.PI * idx) / Math.max(count, 1);
      return {
        id: n.id,
        position: {
          x: 320 + radius * Math.cos(angle),
          y: 260 + radius * Math.sin(angle),
        },
        data: { label: n.is_target ? `${n.label} (Target)` : n.label },
        style: {
          background: n.is_target ? "#eef2ff" : "#ffffff",
          border: n.is_target ? "2px solid #4f46e5" : "1px solid #cbd5e1",
          borderRadius: 8,
          padding: "6px 12px",
          fontSize: 12,
          fontWeight: 600,
        },
      };
    });

    const edges: Edge[] = relationships.graph_edges.map((e) => ({
      id: e.id,
      source: e.source,
      target: e.target,
      label: `${e.weight.toFixed(2)}`,
      animated: e.weight >= 0.85,
      style: {
        stroke: e.weight >= 0.85 ? "#dc2626" : e.weight >= 0.5 ? "#2563eb" : "#94a3b8",
        strokeWidth: Math.max(1, e.weight * 3),
      },
    }));

    return { flowNodes: nodes, flowEdges: edges };
  }, [relationships]);

  if (!relationships) {
    return (
      <div className="max-w-3xl mx-auto bg-white border border-slate-200 rounded-lg p-8 text-center">
        <h2 className="text-lg font-semibold text-slate-900">Relationship Explorer</h2>
        <p className="text-sm text-slate-600 mt-2">
          Run statistical profiling from Dataset Overview to view Pearson/Spearman correlations, VIF multicollinearity, redundancy clusters, and the feature relationship graph.
        </p>
      </div>
    );
  }

  const matrix =
    corrMethod === "pearson"
      ? relationships.pearson_matrix
      : relationships.spearman_matrix;
  const numCols = relationships.numerical_columns.slice(0, 15);

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
          Statistical Relationship Explorer
        </h1>
        <p className="text-sm text-slate-600 mt-1">
          Note: Statistical correlation does not automatically imply redundancy or justify feature removal.
        </p>
      </div>

      {/* Interactive Feature Relationship Graph (React Flow) */}
      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-900">
            Feature Relationship Graph (Click nodes or edges to inspect)
          </h2>
          <span className="text-xs text-slate-500 font-mono">
            {relationships.graph_nodes.length} nodes · {relationships.graph_edges.length} edges
          </span>
        </div>
        <div className="h-[460px] w-full bg-slate-50">
          <ReactFlow
            nodes={flowNodes}
            edges={flowEdges}
            fitView
            onNodeClick={(_, node) => {
              setSelectedEdge(null);
              const found = relationships.graph_nodes.find((n) => n.id === node.id) ?? null;
              setSelectedNode(found);
            }}
            onEdgeClick={(_, edge) => {
              setSelectedNode(null);
              const found = relationships.graph_edges.find((e) => e.id === edge.id) ?? null;
              setSelectedEdge(found);
            }}
          >
            <Background />
            <Controls />
            <MiniMap />
          </ReactFlow>
        </div>

        {(selectedNode || selectedEdge) && (
          <div className="px-5 py-3 border-t border-slate-200 bg-slate-50 text-xs flex flex-wrap items-center justify-between gap-4">
            {selectedNode && (
              <div className="space-x-4">
                <span className="font-semibold text-slate-900">Node: {selectedNode.label}</span>
                <span>Type: {selectedNode.inferred_type}</span>
                <span>Missing: {selectedNode.missing_pct}%</span>
                <span>VIF: {selectedNode.vif ?? "N/A"}</span>
                <span>Degree: {selectedNode.degree}</span>
              </div>
            )}
            {selectedEdge && (
              <div className="space-x-4">
                <span className="font-semibold text-slate-900">
                  Edge: {selectedEdge.source} ↔ {selectedEdge.target}
                </span>
                <span>Type: {selectedEdge.relationship_type}</span>
                <span>Pearson: {selectedEdge.metrics.pearson ?? "—"}</span>
                <span>Spearman: {selectedEdge.metrics.spearman ?? "—"}</span>
                <span>MI: {selectedEdge.metrics.mutual_information ?? "—"}</span>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Redundancy Clusters & VIF */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-200">
            <h2 className="text-sm font-semibold text-slate-900">
              Multicollinearity (VIF)
            </h2>
          </div>
          {relationships.vif_scores.length === 0 ? (
            <div className="p-5 text-xs text-slate-500">
              At least two non-constant numerical features are required for VIF.
            </div>
          ) : (
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-500 uppercase border-b border-slate-200">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Feature</th>
                  <th className="px-4 py-2.5 font-medium">VIF</th>
                  <th className="px-4 py-2.5 font-medium">Risk</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {relationships.vif_scores.map((v) => (
                  <tr key={v.feature}>
                    <td className="px-4 py-2 font-medium text-slate-900">{v.feature}</td>
                    <td className="px-4 py-2 font-mono text-slate-700">
                      {v.is_infinite ? "∞ (Collinear)" : v.vif}
                    </td>
                    <td className="px-4 py-2">
                      <span
                        className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${
                          v.multicollinearity_risk === "high"
                            ? "bg-rose-50 text-rose-700"
                            : v.multicollinearity_risk === "moderate"
                            ? "bg-amber-50 text-amber-700"
                            : "bg-emerald-50 text-emerald-700"
                        }`}
                      >
                        {v.multicollinearity_risk}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>

        <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-200">
            <h2 className="text-sm font-semibold text-slate-900">
              Redundancy Clusters ({relationships.redundancy_clusters.length})
            </h2>
          </div>
          {relationships.redundancy_clusters.length === 0 ? (
            <div className="p-5 text-xs text-slate-500">
              No high-redundancy clusters detected (|r| &ge; 0.85 or exact duplicate).
            </div>
          ) : (
            <div className="divide-y divide-slate-200">
              {relationships.redundancy_clusters.map((c) => (
                <div key={c.cluster_id} className="p-4 space-y-1">
                  <div className="text-xs font-semibold text-slate-900">
                    {c.features.join(" • ")}
                  </div>
                  <div className="text-xs text-slate-600 font-mono">Reason: {c.reason}</div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Correlation Matrix */}
      {numCols.length >= 2 && (
        <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">
              Correlation Matrix ({numCols.length} numerical features shown)
            </h2>
            <div className="flex gap-1">
              {(["pearson", "spearman"] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setCorrMethod(m)}
                  className={`px-2.5 py-1 rounded text-xs font-medium capitalize ${
                    corrMethod === m
                      ? "bg-slate-900 text-white"
                      : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                  }`}
                >
                  {m}
                </button>
              ))}
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-center">
              <thead className="bg-slate-50 border-b border-slate-200">
                <tr>
                  <th className="px-3 py-2 text-left font-medium text-slate-600">Feature</th>
                  {numCols.map((c) => (
                    <th key={c} className="px-3 py-2 font-medium text-slate-600 whitespace-nowrap">
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {numCols.map((rowCol) => (
                  <tr key={rowCol}>
                    <td className="px-3 py-2 text-left font-medium text-slate-900 whitespace-nowrap">
                      {rowCol}
                    </td>
                    {numCols.map((col) => {
                      const val = matrix[rowCol]?.[col];
                      const absV = val !== null && val !== undefined ? Math.abs(val) : 0;
                      const bg =
                        rowCol === col
                          ? "bg-slate-100"
                          : absV >= 0.85
                          ? "bg-rose-100 text-rose-900 font-semibold"
                          : absV >= 0.5
                          ? "bg-blue-50 text-blue-900"
                          : "";
                      return (
                        <td key={col} className={`px-3 py-2 font-mono ${bg}`}>
                          {val !== null && val !== undefined ? val.toFixed(2) : "—"}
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
    </div>
  );
};
