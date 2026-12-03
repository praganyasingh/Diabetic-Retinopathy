"""
Referral network - the social-network-analysis layer of this project.

This is deliberately a separate layer from the image classifier, not part of
it: the classifier answers "is this patient referable", and this module
answers "given that, who should they see and how do they get there".

TWO DATA MODES
  1. REAL (preferred): if data/referral/facilities.csv and
     data/referral/villages.csv exist, the graph is built from them - real
     facility and village names and coordinates (e.g. rural areas near
     Bangalore, fetched with scripts/fetch_osm_facilities.py). Edge
     distances are estimated road km (straight-line distance x ROAD_FACTOR),
     not measured routes.
  2. SYNTHETIC (fallback): invented names and distances, so the app still
     runs with no data files.

What is and is not real in REAL mode: facility/village names and locations
are real. The edges are DERIVED from the standard referral hierarchy
(village -> nearest PHC -> nearest higher facility -> eye hospital), not
observed patient flows. Real patient-level referral data is not public and
needs ethics approval; do not describe the edges as measured referral
patterns.

Concepts demonstrated:
  - Shortest-path routing (Dijkstra): which hospital, via which PHC.
  - Betweenness centrality: which primary facility sits on the most paths.
  - Community detection: which villages cluster into a shared catchment.
"""

import csv
import math
import os
import random
import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities

from src.config import PROJECT_ROOT

random.seed(42)

REFERRAL_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "referral")
FACILITIES_CSV = os.path.join(REFERRAL_DATA_DIR, "facilities.csv")
VILLAGES_CSV = os.path.join(REFERRAL_DATA_DIR, "villages.csv")

ROAD_FACTOR = 1.3          # straight-line km -> approx road km in rural Karnataka
MAX_VILLAGE_TO_PHC_KM = 25  # villages farther than this from any PHC are dropped

HOSPITAL_GENERAL = "District Eye Hospital"
HOSPITAL_SPECIALIST = "Regional Retina Institute"
PHCS = ["PHC Alpha", "PHC Beta", "PHC Gamma", "PHC Delta", "PHC Epsilon"]
VILLAGES_BY_PHC = {
    "PHC Alpha": ["Village A1", "Village A2", "Village A3", "Village A4"],
    "PHC Beta": ["Village B1", "Village B2", "Village B3"],
    "PHC Gamma": ["Village G1", "Village G2", "Village G3", "Village G4", "Village G5", "Village G6"],
    "PHC Delta": ["Village D1", "Village D2", "Village D3"],
    "PHC Epsilon": ["Village E1", "Village E2"],
}

# The classifier is binary (referable / not referable), so routing does not
# pick a hospital tier by severity: every referable patient goes to the
# NEAREST hospital of either tier. The specialist centre stays reachable
# from general hospitals (escalation edge) after a clinician's exam.

DATA_MODE = "synthetic"


def _haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _road_km(a, b):
    return round(_haversine_km(a["lat"], a["lon"], b["lat"], b["lon"]) * ROAD_FACTOR, 1)


def _read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["name"] = r["name"].strip()
        r["lat"], r["lon"] = float(r["lat"]), float(r["lon"])
        for k in ("type", "tier", "phc"):
            if k in r and r[k] is not None:
                r[k] = r[k].strip().lower() if k != "phc" else r[k].strip()
    return rows


def _build_real_graph():
    """facilities.csv columns: name,type,tier,lat,lon
         type: phc | chc | hospital   (chc = CHC / taluk hospital, treated as a primary-level node)
         tier: general | specialist   (hospitals only; specialist = eye/retina centre)
       villages.csv columns: name,lat,lon[,phc]   (phc optional = pin the village to a named PHC)
    """
    facilities = _read_csv(FACILITIES_CSV)
    villages = _read_csv(VILLAGES_CSV)
    primary = [f for f in facilities if f["type"] in ("phc", "chc")]
    hospitals = [f for f in facilities if f["type"] == "hospital"]
    if not primary or not hospitals:
        raise ValueError("facilities.csv needs at least one phc/chc and one hospital row")
    by_name = {f["name"]: f for f in facilities}

    g = nx.Graph()
    for h in hospitals:
        g.add_node(h["name"], type="hospital", tier=h.get("tier") or "general", lat=h["lat"], lon=h["lon"])
    for p in primary:
        g.add_node(p["name"], type="phc", level=p["type"], lat=p["lat"], lon=p["lon"])

    # primary facility -> nearest hospital
    for p in primary:
        h = min(hospitals, key=lambda x: _road_km(p, x))
        g.add_edge(p["name"], h["name"], weight=_road_km(p, h))
    # hospitals -> nearest specialist centre (escalation); connects the graph
    specialists = [h for h in hospitals if h.get("tier") == "specialist"] or hospitals
    for h in hospitals:
        if h in specialists:
            continue
        s = min(specialists, key=lambda x: _road_km(h, x))
        g.add_edge(h["name"], s["name"], weight=_road_km(h, s))
    for i, a in enumerate(specialists):  # specialist centres linked in a chain
        if i:
            g.add_edge(specialists[i - 1]["name"], a["name"], weight=_road_km(specialists[i - 1], a))

    dropped = []
    for v in villages:
        pinned = by_name.get(v.get("phc", ""))
        phc = pinned if pinned in primary else min(primary, key=lambda x: _road_km(v, x))
        d = _road_km(v, phc)
        if d > MAX_VILLAGE_TO_PHC_KM and pinned is None:
            dropped.append(v["name"])
            continue
        g.add_node(v["name"], type="village", lat=v["lat"], lon=v["lon"])
        g.add_edge(v["name"], phc["name"], weight=d)
    if dropped:
        print(f"[referral_network] dropped {len(dropped)} villages > {MAX_VILLAGE_TO_PHC_KM} km from any PHC")
    if not nx.is_connected(g):
        # keep the biggest component so shortest paths always exist
        g = g.subgraph(max(nx.connected_components(g), key=len)).copy()
    return g


def _build_synthetic_graph() -> nx.Graph:
    g = nx.Graph()
    g.add_node(HOSPITAL_GENERAL, type="hospital", tier="general")
    g.add_node(HOSPITAL_SPECIALIST, type="hospital", tier="specialist")
    g.add_edge(HOSPITAL_GENERAL, HOSPITAL_SPECIALIST, weight=55)
    for phc in PHCS:
        g.add_node(phc, type="phc")
        g.add_edge(phc, HOSPITAL_GENERAL, weight=random.randint(15, 38))
    for phc, villages in VILLAGES_BY_PHC.items():
        for v in villages:
            g.add_node(v, type="village")
            g.add_edge(v, phc, weight=random.randint(2, 12))
    return g


def _layout(g):
    """Real mode: place nodes by longitude/latitude so the drawing is a map.
    Synthetic mode: spring layout."""
    if all("lat" in d for _, d in g.nodes(data=True)):
        lats = [d["lat"] for _, d in g.nodes(data=True)]
        lons = [d["lon"] for _, d in g.nodes(data=True)]
        lat_span = (max(lats) - min(lats)) or 1e-6
        lon_span = (max(lons) - min(lons)) or 1e-6
        return {n: (2 * (d["lon"] - min(lons)) / lon_span - 1,
                    2 * (d["lat"] - min(lats)) / lat_span - 1)
                for n, d in g.nodes(data=True)}
    return nx.spring_layout(g, seed=42, weight="weight", k=0.6)


if os.path.exists(FACILITIES_CSV) and os.path.exists(VILLAGES_CSV):
    _GRAPH = _build_real_graph()
    DATA_MODE = "real"
else:
    _GRAPH = _build_synthetic_graph()
_LAYOUT = _layout(_GRAPH)


def _primary_nodes():
    return sorted(n for n, d in _GRAPH.nodes(data=True) if d["type"] == "phc")


def _villages_served(phc):
    return sum(1 for nb in _GRAPH.neighbors(phc) if _GRAPH.nodes[nb]["type"] == "village")


def _hospital_names():
    return [n for n, d in _GRAPH.nodes(data=True) if d["type"] == "hospital"]


def list_villages() -> list:
    return sorted([n for n, d in _GRAPH.nodes(data=True) if d["type"] == "village"])


def get_referral_recommendation(village: str, severity: str = None) -> dict:
    """Shortest path from a village to the nearest hospital (either tier).

    `severity` is accepted for API compatibility and shown in the response,
    but doesn't change the routing decision — see the module docstring for
    why a binary referable/not-referable model can't safely pick between
    the two hospital tiers on its own.
    """
    if village not in _GRAPH:
        return {"error": f"Unknown village: {village}"}

    dists = nx.single_source_dijkstra_path_length(_GRAPH, village, weight="weight")
    target = min(_hospital_names(), key=lambda h: dists.get(h, float("inf")))
    path = nx.shortest_path(_GRAPH, village, target, weight="weight")
    distance = round(dists[target], 1)

    return {
        "village": village,
        "recommended_facility": target,
        "route": path,
        "total_distance_km": distance,
        "reason": (
            "Routed to the nearest facility. A binary referable/not-referable model can't "
            "tell how severe the case is within the referable range, so the choice between "
            "general and specialist care is left to the ophthalmologist's exam, not this routing."
        ),
    }


def compute_phc_centrality() -> list:
    """Betweenness centrality restricted to PHC nodes — which PHC sits on the
    most village-to-hospital referral paths, i.e. which one is the biggest
    single point of failure if it's under-resourced or closed."""
    centrality = nx.betweenness_centrality(_GRAPH, weight="weight")
    phc_scores = [
        {
            "phc": phc,
            "betweenness_centrality": round(centrality[phc], 4),
            "villages_served": _villages_served(phc),
        }
        for phc in _primary_nodes()
    ]
    return sorted(phc_scores, key=lambda x: -x["betweenness_centrality"])


def detect_catchment_communities() -> list:
    """Groups nodes into communities (Clauset-Newman-Moore greedy modularity
    maximization — no extra dependency needed beyond networkx). In this
    star-like graph the communities will roughly follow the PHC groupings,
    but on a real, denser referral network (with cross-links, shared roads,
    overlapping camps) this can reveal non-obvious catchment boundaries."""
    # Edge weights are distances (small = close), but modularity treats weight
    # as tie STRENGTH, so use the inverse: closer facilities = stronger tie.
    strength = _GRAPH.copy()
    for _, _, d in strength.edges(data=True):
        d["strength"] = 1.0 / max(d["weight"], 0.1)
    communities = greedy_modularity_communities(strength, weight="strength")
    return [
        {
            "community_id": i,
            "members": sorted(list(c)),
            "size": len(c),
        }
        for i, c in enumerate(communities)
    ]


def get_network_graph() -> dict:
    """Full graph as nodes + edges with precomputed 2D layout positions, for
    drawing in the frontend without needing a mapping/geo library."""
    nodes = [
        {
            "id": n,
            "type": d["type"],
            "lat": d.get("lat"),
            "lon": d.get("lon"),
            "x": round(float(_LAYOUT[n][0]), 4),
            "y": round(float(_LAYOUT[n][1]), 4),
        }
        for n, d in _GRAPH.nodes(data=True)
    ]
    edges = [
        {"source": u, "target": v, "weight": d["weight"]}
        for u, v, d in _GRAPH.edges(data=True)
    ]
    return {"nodes": nodes, "edges": edges}


def get_network_summary() -> dict:
    return {
        "graph": get_network_graph(),
        "phc_centrality": compute_phc_centrality(),
        "catchment_communities": detect_catchment_communities(),
        "villages": list_villages(),
        "data_mode": DATA_MODE,
    }
