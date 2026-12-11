import uuid
from typing import Any

import networkx as nx
import pandas as pd

from app.config import settings
from app.schemas.analysis import (
    DatasetProfileResponse,
    GraphEdge,
    GraphNode,
    RedundancyCluster,
    RelationshipAnalysisResponse,
)
from app.statistical_analysis.correlations import (
    check_distribution_similarity,
    compute_correlation_matrices,
    compute_mutual_information_pairs,
    compute_target_associations,
    compute_vif,
)


def build_relationship_analysis(
    dataset_id: str,
    df: pd.DataFrame,
    profile: DatasetProfileResponse,
    target_column: str | None = None,
) -> RelationshipAnalysisResponse:
    """Compute correlations, MI, VIF, redundancy clusters, and NetworkX feature graph."""
    numerical_cols = [
        c.name
        for c in profile.columns
        if c.inferred_type == "numerical"
        and not c.is_constant
        and not c.is_potential_identifier
        and c.name != target_column
    ]

    pearson_matrix, spearman_matrix = compute_correlation_matrices(df, numerical_cols)
    vif_scores = compute_vif(df, numerical_cols)
    mi_pairs = compute_mutual_information_pairs(df, profile, pearson_matrix, spearman_matrix)
    target_associations = compute_target_associations(df, profile, target_column)

    # Build NetworkX Graph
    G = nx.Graph()
    vif_map = {v.feature: v.vif for v in vif_scores}

    for col in profile.columns:
        G.add_node(
            col.name,
            inferred_type=col.inferred_type,
            missing_pct=col.missing_pct,
            vif=vif_map.get(col.name),
            is_target=(col.name == target_column),
        )

    for pair in mi_pairs:
        G.add_edge(
            pair.source,
            pair.target,
            weight=pair.relationship_strength,
            relationship_type=pair.relationship_type,
            pearson=pair.pearson,
            spearman=pair.spearman,
            mutual_information=pair.mutual_information,
        )

    # Redundancy cluster detection using fast column hashing + thresholded correlation lookup
    redundancy_graph = nx.Graph()
    cluster_reasons: dict[tuple[str, str], dict[str, Any]] = {}

    cols = [c.name for c in profile.columns]
    # O(N_cols) exact duplicate column detection via tuple hashing
    sig_groups: dict[int, list[str]] = {}
    for c in cols:
        sig = int(pd.util.hash_pandas_object(df[c], index=False).sum())
        sig_groups.setdefault(sig, []).append(c)
    for group in sig_groups.values():
        if len(group) >= 2:
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    c1, c2 = group[i], group[j]
                    if df[c1].equals(df[c2]):
                        redundancy_graph.add_edge(c1, c2)
                        cluster_reasons[(c1, c2)] = {"reason": "exact_duplicate", "match_ratio": 1.0}

    # Check only numerical pairs that exceed the high correlation threshold
    for i in range(len(numerical_cols)):
        c1 = numerical_cols[i]
        p_row = pearson_matrix.get(c1, {})
        s_row = spearman_matrix.get(c1, {})
        for j in range(i + 1, len(numerical_cols)):
            c2 = numerical_cols[j]
            if (c1, c2) in cluster_reasons:
                continue
            p_val = p_row.get(c2)
            s_val = s_row.get(c2)
            max_corr = max(abs(p_val or 0.0), abs(s_val or 0.0))
            if max_corr >= settings.high_correlation_threshold:
                ks_p = check_distribution_similarity(df[c1], df[c2])
                redundancy_graph.add_edge(c1, c2)
                cluster_reasons[(c1, c2)] = {
                    "reason": "high_correlation_and_similar_distribution"
                    if (ks_p is not None and ks_p >= 0.05)
                    else "high_correlation",
                    "pearson": p_val,
                    "spearman": s_val,
                    "ks_p_value": ks_p,
                }

    clusters: list[RedundancyCluster] = []
    for comp in nx.connected_components(redundancy_graph):
        members = sorted(comp)
        if len(members) < 2:
            continue
        evidence_list = []
        reason_label = "high_correlation"
        for idx_a in range(len(members)):
            for idx_b in range(idx_a + 1, len(members)):
                key = (members[idx_a], members[idx_b])
                rev_key = (members[idx_b], members[idx_a])
                info = cluster_reasons.get(key) or cluster_reasons.get(rev_key)
                if info:
                    if info.get("reason") == "exact_duplicate":
                        reason_label = "exact_duplicate"
                    elif info.get("reason") == "high_correlation_and_similar_distribution" and reason_label != "exact_duplicate":
                        reason_label = "high_correlation_and_similar_distribution"
                    evidence_list.append({"pair": list(key), **info})

        clusters.append(
            RedundancyCluster(
                cluster_id=str(uuid.uuid4())[:8],
                features=members,
                reason=reason_label,
                evidence={"pairs": evidence_list},
            )
        )

    graph_nodes = [
        GraphNode(
            id=str(node),
            label=str(node),
            inferred_type=attrs.get("inferred_type", "text"),
            missing_pct=float(attrs.get("missing_pct", 0.0)),
            vif=attrs.get("vif"),
            degree=int(G.degree(node)),
            is_target=bool(attrs.get("is_target", False)),
        )
        for node, attrs in G.nodes(data=True)
    ]

    graph_edges = [
        GraphEdge(
            id=f"{u}__{v}",
            source=str(u),
            target=str(v),
            weight=float(attrs.get("weight", 0.0)),
            relationship_type=str(attrs.get("relationship_type", "association")),
            metrics={
                "pearson": attrs.get("pearson"),
                "spearman": attrs.get("spearman"),
                "mutual_information": attrs.get("mutual_information"),
            },
        )
        for u, v, attrs in G.edges(data=True)
    ]

    return RelationshipAnalysisResponse(
        dataset_id=dataset_id,
        numerical_columns=numerical_cols,
        pearson_matrix=pearson_matrix,
        spearman_matrix=spearman_matrix,
        mutual_info_pairs=mi_pairs,
        vif_scores=vif_scores,
        redundancy_clusters=clusters,
        graph_nodes=graph_nodes,
        graph_edges=graph_edges,
        target_associations=target_associations,
    )
