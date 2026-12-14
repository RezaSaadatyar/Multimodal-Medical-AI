# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Typed evidence graphs, scoped traversal, RDF and contextual tools."""

from __future__ import annotations

from urllib.parse import quote

import networkx as nx
import numpy as np
import pandas as pd

from rag_corpus import eligible
from rag_extraction import vocabulary
from rag_retrieval import (
    RANK_COLUMNS,
    reciprocal_rank_fusion,
    rank_indices,
    tokens,
    validate_rankings,
)

EDGE_COLUMNS = (
    "edge_id",
    "subject",
    "predicate",
    "object",
    "assertion",
    "temporal",
    "experiencer",
    "chunk_id",
    "source_url",
    "revision",
    "start",
    "end",
    "evidence",
    "available_at",
    "patient_id",
    "encounter_id",
    "status",
)
NODE_COLUMNS = ("node_id", "node_type", "label")
GRAPH_RAG_METHODS = ("hybrid_rrf", "graph", "text_graph_rrf")
PATH_COLUMNS = ("query_id", "anchor", "depth", "path", "edge_ids", "chunk_id")


# ============================ 01. evidence graph =============================
def evidence_graph(chunks, entities, relations):
    """Construct a property graph from source-linked extraction candidates.

    No inferred edge is treated as a verified biomedical fact. The source
    text is retained exactly and edge offsets are document-relative.
    """
    lookup = chunks.set_index("chunk_id", drop=False)
    if not set(entities.doc_id) <= set(lookup.index) or not set(relations.doc_id) <= set(
        lookup.index
    ):
        raise ValueError("Extraction references an unknown chunk")
    nodes, edges = {}, []
    for ent in entities.to_dict("records"):
        src = lookup.loc[ent["doc_id"]]
        if not 0 <= int(ent["start"]) < int(ent["end"]) <= len(src.text):
            raise ValueError("Entity outside evidence")
        if src.text[int(ent["start"]) : int(ent["end"])] != ent["surface"]:
            raise ValueError("Entity surface does not match source")
        cid = ent["concept_id"]
        if cid:
            nodes[cid] = dict(node_id=cid, node_type=ent["entity_type"], label=cid)
    for i, row in enumerate(relations.to_dict("records"), 1):
        src = lookup.loc[row["doc_id"]]
        if row["subject"] not in nodes or row["object"] not in nodes:
            raise ValueError("Relation endpoint absent from entity registry")
        start, end = int(row["start"]), int(row["end"])
        if not 0 <= start < end <= len(src.text) or src.text[start:end] != row["evidence"]:
            raise ValueError("Relation evidence span invalid")
        edges.append(
            dict(
                edge_id=f"X{i:04d}",
                subject=row["subject"],
                predicate=row["predicate"],
                object=row["object"],
                assertion=row["assertion"],
                temporal=row["temporal"],
                experiencer=row["experiencer"],
                chunk_id=src.chunk_id,
                source_url=src.source_url,
                revision=src.revision,
                start=int(src.start) + start,
                end=int(src.start) + end,
                evidence=row["evidence"],
                available_at=src.available_at,
                patient_id=src.patient_id,
                encounter_id=src.encounter_id,
                status="extracted_assertion",
            )
        )
    nodes = pd.DataFrame(nodes.values(), columns=NODE_COLUMNS)
    edges = pd.DataFrame(edges, columns=EDGE_COLUMNS)
    validate_graph(nodes, edges, chunks)
    return nodes, edges


# ============================ 02. validate graph =============================
def validate_graph(nodes, edges, chunks):
    if nodes.node_id.duplicated().any() or edges.edge_id.duplicated().any():
        raise ValueError("Nonunique graph identity")
    if not (set(edges.subject) | set(edges.object)) <= set(nodes.node_id):
        raise ValueError("Unknown graph endpoint")
    if not set(edges.assertion) <= {"affirmed", "negated", "speculative"}:
        raise ValueError("Invalid assertion qualifier")
    if set(edges.status) - {"extracted_assertion", "source_assertion"}:
        raise ValueError("Predicted links cannot enter the evidence graph")
    by_id = chunks.set_index("chunk_id")
    for row in edges.to_dict("records"):
        if row["chunk_id"] not in by_id.index:
            raise ValueError("Missing evidence")
        source = by_id.loc[row["chunk_id"]]
        for key in ("source_url", "revision", "available_at", "patient_id", "encounter_id"):
            if str(row[key]) != str(source[key]):
                raise ValueError(f"Source mismatch: {key}")
        start = int(row["start"]) - int(source.start)
        end = int(row["end"]) - int(source.start)
        if (
            not 0 <= start < end <= len(source.text)
            or source.text[start:end] != row["evidence"]
        ):
            raise ValueError("Graph evidence offset mismatch")
    return True


# ============================ 03. property graph =============================
def property_graph(nodes, edges):
    graph = nx.MultiDiGraph()
    for row in nodes.to_dict("records"):
        graph.add_node(row["node_id"], **row)
    for row in edges.to_dict("records"):
        graph.add_edge(row["subject"], row["object"], key=row["edge_id"], **row)
    return graph


# ============================= 04. graph quality =============================
def graph_quality(edges):
    """Conflicting qualified assertions are retained, not silently merged."""
    keys = ["subject", "predicate", "object", "patient_id", "encounter_id"]
    if edges.empty:
        return pd.DataFrame(columns=keys + ["assertions", "edges", "conflict"])
    result = (
        edges.groupby(keys, dropna=False)
        .agg(
            assertions=("assertion", lambda s: "|".join(sorted(set(s)))),
            edges=("edge_id", "size"),
        )
        .reset_index()
    )
    result["conflict"] = result.assertions.map(
        lambda s: {"affirmed", "negated"} <= set(s.split("|"))
    )
    return result


# ============================ 05. rdf assertions =============================
def rdf_assertions(nodes, edges):
    """Reify each assertion, keeping qualifiers rather than asserting all links."""
    from rdflib import Graph, Literal, Namespace, RDF, RDFS, URIRef, OWL

    ns = Namespace("https://example.org/mmai09/synthetic/")
    graph = Graph()
    graph.bind("mm", ns)

    def uri(identifier):
        return URIRef(str(ns) + quote(str(identifier), safe=""))

    for kind in nodes.node_type.unique():
        graph.add((ns[str(kind)], RDF.type, OWL.Class))
    for row in nodes.to_dict("records"):
        graph.add((uri(row["node_id"]), RDF.type, ns[row["node_type"]]))
        graph.add((uri(row["node_id"]), RDFS.label, Literal(row["label"])))
    for row in edges.to_dict("records"):
        assertion = uri(row["edge_id"])
        graph.add((assertion, RDF.type, RDF.Statement))
        graph.add((assertion, RDF.subject, uri(row["subject"])))
        graph.add((assertion, RDF.predicate, ns[row["predicate"]]))
        graph.add((assertion, RDF.object, uri(row["object"])))
        for field in (
            "assertion",
            "temporal",
            "experiencer",
            "chunk_id",
            "source_url",
            "revision",
            "available_at",
            "patient_id",
            "encounter_id",
            "status",
            "start",
            "end",
            "evidence",
        ):
            value = (
                pd.to_datetime(row[field], utc=True).to_pydatetime()
                if field == "available_at"
                else row[field]
            )
            graph.add((assertion, ns[field], Literal(value)))
    return graph


# =============================== 06. rdf query ===============================
def rdf_query(graph, concept, index_time=None):
    """Query public assertions and optionally bind an as-of timestamp."""
    from rdflib import Literal, URIRef

    query = """
    PREFIX mm: <https://example.org/mmai09/synthetic/>
    PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
    SELECT ?statement ?object ?polarity ?source WHERE {
      ?statement rdf:subject ?concept ; rdf:object ?object ;
                 mm:assertion ?polarity ; mm:chunk_id ?source ;
                 mm:patient_id "" ; mm:encounter_id "" ;
                 mm:available_at ?available .
      FILTER (!BOUND(?cutoff) || ?available <= ?cutoff)
    } ORDER BY ?statement
    """
    bindings = {
        "concept": URIRef("https://example.org/mmai09/synthetic/" + quote(concept, safe=""))
    }
    if index_time is not None:
        cutoff = pd.to_datetime(index_time, utc=True)
        if pd.isna(cutoff):
            raise ValueError("A valid as-of timestamp is required.")
        bindings["cutoff"] = Literal(cutoff.to_pydatetime())
    return pd.DataFrame(
        [tuple(map(str, r)) for r in graph.query(query, initBindings=bindings)],
        columns=["statement", "object", "polarity", "source"],
    )


# Parameterised read-only equivalent for an authorised Neo4j property graph.
# No server, credentials or write privileges are required for the teaching run.
CYPHER_READ_ONLY = """
MATCH (n:Concept {id: $concept})-[r:ASSERTION]->(m:Concept)
WHERE r.patient_id = '' AND r.encounter_id = ''
  AND r.available_at <= $index_time
RETURN n.id AS subject, r.predicate AS predicate, m.id AS object,
       r.assertion AS polarity, r.chunk_id AS source
ORDER BY source
"""


# ============================= 07. scoped edges ==============================
def scoped_edges(edges, chunks, query):
    valid = set(chunks.loc[eligible(chunks, query), "chunk_id"])
    return edges[edges.chunk_id.isin(valid)].copy()


# ============================ 08. graph retrieval ============================
def graph_retrieval(chunks, queries, nodes, edges, text_rankings, top_k=5):
    """Retrieve evidence-bearing paths, then fuse rankings on identical queries.

    Traverse only affirmed, time-eligible extraction candidates for path
    expansion; negative and speculative edges remain inspectable in the
    original graph. A graph path is not a validated clinical assertion.
    """
    import time

    validate_graph(nodes, edges, chunks)
    validate_rankings(text_rankings, chunks, queries, method="hybrid_rrf")
    ids = chunks.chunk_id.tolist()
    position = {cid: i for i, cid in enumerate(ids)}
    vocab = vocabulary()
    rows, paths = [], []
    for q in queries.to_dict("records"):
        start_time = time.perf_counter()
        allowed = scoped_edges(edges, chunks, q)
        allowed = allowed[
            (allowed.assertion == "affirmed")
            & (allowed.temporal == "current")
            & (allowed.experiencer != "relative")
        ]
        graph = property_graph(nodes, allowed)
        anchors = sorted({vocab[t][1] for t in tokens(q["question"]) if t in vocab})
        scores = np.zeros(len(ids))
        for anchor in anchors:
            if anchor not in graph:
                continue
            queue = [(anchor, [anchor], [])]
            while queue:
                node, visited, traversed = queue.pop(0)
                if len(traversed) == 2:
                    continue
                for _, target, _, edge in graph.out_edges(node, keys=True, data=True):
                    if target in visited:
                        continue
                    current = traversed + [edge["edge_id"]]
                    route = visited + [target]
                    depth = len(current)
                    cid = edge["chunk_id"]
                    scores[position[cid]] = max(scores[position[cid]], 1 / depth)
                    paths.append(
                        dict(
                            query_id=q["query_id"],
                            anchor=anchor,
                            depth=depth,
                            path=" | ".join(route),
                            edge_ids=" | ".join(current),
                            chunk_id=cid,
                        )
                    )
                    queue.append((target, route, current))
        mask = eligible(chunks, q).to_numpy()
        graph_rank = rank_indices(scores, mask & (scores > 0), ids, top_k)
        graph_ms = (time.perf_counter() - start_time) * 1000
        text_part = text_rankings[
            (text_rankings.query_id == q["query_id"]) & (text_rankings.method == "hybrid_rrf")
        ].sort_values("rank")
        text_rank = [position[cid] for cid in text_part.chunk_id if mask[position[cid]]][
            :top_k
        ]
        start_time = time.perf_counter()
        fusion = reciprocal_rank_fusion([text_rank, graph_rank], len(ids))
        hybrid_rank = rank_indices(fusion, mask & (fusion > 0), ids, top_k)
        fusion_ms = (time.perf_counter() - start_time) * 1000
        for name, ranking, values, duration in [
            ("graph", graph_rank, scores, graph_ms),
            ("text_graph_rrf", hybrid_rank, fusion, graph_ms + fusion_ms),
        ]:
            for rank, idx in enumerate(ranking, 1):
                rows.append(
                    dict(
                        query_id=q["query_id"],
                        chunk_id=ids[idx],
                        rank=rank,
                        score=float(values[idx]),
                        method=name,
                        split=q["split"],
                        latency_ms=duration,
                    )
                )
    return pd.DataFrame(rows, columns=RANK_COLUMNS), pd.DataFrame(paths, columns=PATH_COLUMNS)


# ======================= 09. synthetic patient events ========================
def synthetic_patient_events():
    """Separate explicitly fictional clinical event table, not linked to literature."""
    rows = [
        ("P01", "V01", "2025-01-01", "toy:condition:asthma", "affirmed"),
        ("P01", "V01", "2025-02-01", "toy:condition:migraine", "speculative"),
        ("P01", "V02", "2025-03-01", "toy:condition:eczema", "negated"),
        ("P02", "V03", "2025-01-01", "toy:condition:anaemia", "affirmed"),
    ]
    frame = pd.DataFrame(
        rows,
        columns=["patient_id", "encounter_id", "available_at", "concept_id", "assertion"],
    )
    frame["event_id"] = [f"PE{i + 1:03d}" for i in range(len(frame))]
    frame["source_url"] = "synthetic:mmai09:patient-events"
    frame["revision"] = "fictional-v1"
    frame["source_kind"] = "synthetic"
    return frame


# ============================= 10. patient graph =============================
def patient_graph(events):
    graph = nx.MultiDiGraph()
    for row in events.to_dict("records"):
        patient = "patient:" + row["patient_id"]
        encounter = "encounter:" + row["patient_id"] + ":" + row["encounter_id"]
        event = "event:" + row["event_id"]
        graph.add_node(patient, node_type="Patient")
        graph.add_node(encounter, node_type="Encounter")
        graph.add_node(event, node_type="Event", **row)
        graph.add_node(row["concept_id"], node_type="Concept")
        graph.add_edge(patient, encounter, predicate="has_encounter")
        graph.add_edge(encounter, event, predicate="has_event")
        graph.add_edge(event, row["concept_id"], predicate="maps_to")
    return graph


# ============================= 11. patient query =============================
def patient_query(graph, patient_id, encounter_id, index_time):
    """Start from the exact patient and encounter; return qualified events only."""
    parent = f"patient:{patient_id}"
    encounter = f"encounter:{patient_id}:{encounter_id}"
    if not graph.has_edge(parent, encounter):
        return []
    cutoff = pd.to_datetime(index_time, utc=True)
    rows = []
    for node in graph.successors(encounter):
        event = graph.nodes[node]
        if (
            event.get("node_type") == "Event"
            and pd.to_datetime(event["available_at"], utc=True) <= cutoff
        ):
            rows.append(dict(event))
    return rows


# ========================= 12. context tool examples =========================
def context_tool_examples():
    """Separate toy surgical phase and molecular evidence tool contracts."""
    surgical = pd.DataFrame(
        [
            (
                "SIM-CASE",
                "preparation",
                "2025-01-01T10:00:00Z",
                "SP1",
                "Synthetic preparation observation",
            ),
            (
                "SIM-CASE",
                "dissection",
                "2025-01-01T10:10:00Z",
                "SP2",
                "Synthetic dissection observation",
            ),
            (
                "SIM-CASE",
                "dissection",
                "2025-01-01T10:30:00Z",
                "SP3",
                "Synthetic future observation",
            ),
            (
                "OTHER-CASE",
                "dissection",
                "2025-01-01T10:05:00Z",
                "SP4",
                "Other fictional case",
            ),
        ],
        columns=["case_id", "phase", "available_at", "evidence_id", "text"],
    )
    molecular = pd.DataFrame(
        [
            ("SIM-SPECIMEN", "GENE-X", "RNA", 1.2, "arbitrary_unit", "measured", "MO1"),
            ("SIM-SPECIMEN", "GENE-X", "protein", 0.8, "arbitrary_unit", "estimated", "MO2"),
            ("OTHER-SPECIMEN", "GENE-X", "RNA", 3.1, "arbitrary_unit", "measured", "MO3"),
        ],
        columns=[
            "specimen_id",
            "target",
            "modality",
            "value",
            "unit",
            "observation_status",
            "evidence_id",
        ],
    )
    return surgical, molecular


# ============================ 13. surgical lookup ============================
def surgical_lookup(table, case_id, phase, index_time):
    mask = (
        (table.case_id == case_id)
        & (table.phase == phase)
        & (
            pd.to_datetime(table.available_at, utc=True)
            <= pd.to_datetime(index_time, utc=True)
        )
    )
    return table.loc[mask].copy()


# =========================== 14. molecular lookup ============================
def molecular_lookup(table, specimen_id, target, modality, include_estimated=False):
    mask = (
        (table.specimen_id == specimen_id)
        & (table.target == target)
        & (table.modality == modality)
    )
    if not include_estimated:
        mask &= table.observation_status == "measured"
    return table.loc[mask].copy()
