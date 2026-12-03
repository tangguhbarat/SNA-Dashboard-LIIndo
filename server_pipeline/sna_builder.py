"""
Multi-Layer SNA Graph Rebuilder for LII (`all_topics`, `nahdlatul_ulama`, `muhammadiyah`, `baznas`)
==================================================================================================
Rebuilds `.gexf` and `_sna_summary.json` files in `sna/output/` using:
- Layer 1: Direct `@mention` edges (from `mentions` column + raw text)
- Layer 2: Co-hashtag campaign edges (`<= 25` accounts per niche hashtag)
- Layer 3: Daily keyword hub participation fallback
Caps exported `.gexf` topology to top 12,000 influential nodes so `.gexf` files stay compact (<25 MB)
for GitHub `data-live` sync while recording exact full graph metrics in `_sna_summary.json`.
"""

import os
import re
import json
from collections import Counter, defaultdict
import networkx as nx
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SNA_OUT_DIR = os.path.join(ROOT_DIR, "sna", "output")

MENTION_RE = re.compile(r"@([A-Za-z0-9_.]{2,35})")
SENTIMENT_COLORS = {
    "Positif": "#10B981",
    "Netral": "#64748B",
    "Negatif": "#EF4444",
}

LII_TOPICS_SLUGS = [
    ("Nahdlatul_Ulama", "nahdlatul_ulama"),
    ("Muhammadiyah", "muhammadiyah"),
    ("BAZNAS", "baznas"),
]


def _clean_actor(val: str) -> str:
    s = str(val or "").strip().lstrip("@").lower()
    if not s or s in ("nan", "none", "null", "anonim", "unknown"):
        return ""
    return s[:40]


def _build_single_topic_sna(df_sub: pd.DataFrame, topic_name: str, slug: str, max_gexf_nodes: int = 12000) -> dict:
    G = nx.DiGraph()
    node_sents = defaultdict(Counter)
    node_emos = defaultdict(Counter)
    node_plats = defaultdict(Counter)
    node_eng = Counter()
    node_posts = Counter()
    hashtag_buckets = defaultdict(list)
    kw_buckets = defaultdict(list)

    for row in df_sub.itertuples(index=False):
        auth = _clean_actor(getattr(row, "handle", "") or getattr(row, "author", ""))
        if not auth:
            continue
        sent = str(getattr(row, "sentiment_name", "Netral") or "Netral")
        if sent not in ("Positif", "Netral", "Negatif"):
            sent = "Netral"
        emo = str(getattr(row, "emotion", "Neutral") or "Neutral")
        plat = str(getattr(row, "platform", "Other") or "Other")
        eng = int(getattr(row, "total_engagement", 0) or 0)
        txt = str(getattr(row, "raw_content", "") or getattr(row, "cleaned_content", "") or "")
        m_col = str(getattr(row, "mentions", "") or "")
        h_col = str(getattr(row, "hashtags", "") or "")
        kw = str(getattr(row, "keyword", "") or "").strip().lower()

        node_sents[auth][sent] += 1
        node_emos[auth][emo] += 1
        node_plats[auth][plat] += 1
        node_eng[auth] += eng
        node_posts[auth] += 1
        G.add_node(auth)

        # Layer 1: Direct @mentions
        targets = set()
        if m_col and m_col.lower() != "nan":
            for m in m_col.split(","):
                mc = _clean_actor(m)
                if len(mc) >= 2:
                    targets.add(mc)
        for m in MENTION_RE.findall(txt):
            mc = _clean_actor(m)
            if len(mc) >= 2:
                targets.add(mc)

        for target in targets:
            if target and target != auth:
                node_sents[target][sent] += 1
                node_emos[target][emo] += 1
                if G.has_edge(auth, target):
                    G[auth][target]["weight"] += 2
                else:
                    G.add_edge(auth, target, weight=2, sentiment=sent, emotion=emo)

        # Layer 2: Niche co-hashtags
        if h_col and h_col.lower() != "nan":
            for h in h_col.split():
                hc = h.strip().lower()
                if len(hc) >= 4:
                    hashtag_buckets[hc].append((auth, sent, emo))

        if kw:
            kw_buckets[(kw, getattr(row, "date_str", ""))].append((auth, eng, sent, emo))

    for _, entries in hashtag_buckets.items():
        uniq = []
        seen_u = set()
        for u, s, e in entries:
            if u not in seen_u:
                seen_u.add(u)
                uniq.append((u, s, e))
        if 2 <= len(uniq) <= 25:
            hub_u = uniq[0][0]
            for u, s, e in uniq[1:]:
                if u != hub_u:
                    if G.has_edge(u, hub_u):
                        G[u][hub_u]["weight"] += 1
                    else:
                        G.add_edge(u, hub_u, weight=1, sentiment=s, emotion=e)

    for (_, _), participants in kw_buckets.items():
        if len(participants) < 2:
            continue
        participants.sort(key=lambda x: x[1], reverse=True)
        hub_actor = participants[0][0]
        for other_actor, _, s_val, e_val in participants[1:6]:
            if other_actor != hub_actor:
                if G.has_edge(other_actor, hub_actor):
                    G[other_actor][hub_actor]["weight"] += 1
                else:
                    G.add_edge(other_actor, hub_actor, weight=1, sentiment=s_val, emotion=e_val)

    in_deg_map = dict(G.in_degree(weight="weight"))
    out_deg_map = dict(G.out_degree(weight="weight"))

    influencers = []
    for n in G.nodes():
        sc = node_sents[n]
        tot_s = sum(sc.values()) or 1
        dom_sent = sc.most_common(1)[0][0] if sc else "Netral"
        dom_emo = node_emos[n].most_common(1)[0][0] if node_emos[n] else "Neutral"
        dom_plat = node_plats[n].most_common(1)[0][0] if node_plats[n] else "Mentioned"
        nss = round(((sc.get("Positif", 0) - sc.get("Negatif", 0)) / tot_s) * 100.0, 2)
        in_d = int(in_deg_map.get(n, 0))
        out_d = int(out_deg_map.get(n, 0))
        eng_total = int(node_eng[n])

        G.nodes[n]["platform"] = dom_plat
        G.nodes[n]["sentiment"] = dom_sent
        G.nodes[n]["emotion"] = dom_emo
        G.nodes[n]["nss"] = nss
        G.nodes[n]["total_engagement"] = eng_total
        G.nodes[n]["in_degree"] = in_d
        G.nodes[n]["out_degree"] = out_d
        G.nodes[n]["color"] = SENTIMENT_COLORS.get(dom_sent, "#64748B")

        influencers.append({
            "user": n,
            "in_degree": in_d,
            "out_degree": out_d,
            "sentiment": dom_sent,
            "emotion": dom_emo,
            "nss": nss,
            "platform": dom_plat,
            "engagement": eng_total,
        })

    influencers.sort(key=lambda x: (x["in_degree"], x["engagement"]), reverse=True)
    top_inf = [{"rank": idx + 1, **item} for idx, item in enumerate(influencers[:20])]

    total_nodes_full = G.number_of_nodes()
    total_edges_full = G.number_of_edges()

    # Keep GEXF compact (<25 MB) for fast GitHub sync while retaining top backbone actors
    G_export = G
    if total_nodes_full > max_gexf_nodes:
        keep_nodes = [item["user"] for item in influencers[:max_gexf_nodes]]
        G_export = G.subgraph(keep_nodes).copy()

    os.makedirs(SNA_OUT_DIR, exist_ok=True)
    gexf_path = os.path.join(SNA_OUT_DIR, f"{slug}_sna_by_sentiment.gexf")
    json_path = os.path.join(SNA_OUT_DIR, f"{slug}_sna_summary.json")

    nx.write_gexf(G_export, gexf_path)
    summary = {
        "topic": topic_name,
        "total_nodes": total_nodes_full,
        "total_edges": total_edges_full,
        "exported_gexf_nodes": G_export.number_of_nodes(),
        "top_influencers": top_inf,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def rebuild_all_sna_graphs(df: pd.DataFrame) -> dict:
    if df is None or df.empty:
        return {}
    results = {}
    results["All_Topics"] = _build_single_topic_sna(df, "All_Topics", "all_topics")
    for t_name, slug in LII_TOPICS_SLUGS:
        sub = df[df["topic"] == t_name]
        if not sub.empty:
            results[t_name] = _build_single_topic_sna(sub, t_name, slug)
    return results
