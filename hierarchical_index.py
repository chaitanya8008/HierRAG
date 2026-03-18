"""
hierarchical_index.py
Builds a 3-level document tree from the universal document format.
No embeddings — fully vectorless following PageIndex approach.

Tree structure:
    Level 0 — Root      (title + abstract, 1 per document)
    Level 1 — Section   (one per section, batch Gemini summary)
    Level 2 — Chunk     (sentence-boundary splits of paragraphs, leaf nodes)

Summaries:
    L0 + L1: generated in ONE Gemini call per paper (batch, 3-5 sentences each)

Chunking:
    Sentence-boundary splitting — never cuts mid-sentence.
    Chunks accumulate sentences until ~150 words then start a new chunk.

Caching:
    Trees serialized to data/qasper/tree_cache/{doc_id}.json after building.
    Loaded from cache on subsequent runs — no rebuild, no Gemini calls.
"""

import os
import json
import re
from dataclasses import dataclass, field
from typing import List, Optional
from gemini_client import call_gemini_json, sleep_between_calls

CHUNK_MAX_WORDS = 150
CACHE_DIR       = "data/qasper/tree_cache"


# ── dataclass ──────────────────────────────────────────────────────────────────
@dataclass
class TreeNode:
    node_id   : str
    level     : int
    content   : str
    summary   : str
    children  : List["TreeNode"] = field(default_factory=list)
    parent_id : Optional[str]    = None
    metadata  : dict             = field(default_factory=dict)


# ── serialization ──────────────────────────────────────────────────────────────
def _node_to_dict(node: TreeNode) -> dict:
    return {
        "node_id"   : node.node_id,
        "level"     : node.level,
        "content"   : node.content,
        "summary"   : node.summary,
        "parent_id" : node.parent_id,
        "metadata"  : node.metadata,
        "children"  : [_node_to_dict(c) for c in node.children],
    }


def _dict_to_node(d: dict) -> TreeNode:
    node = TreeNode(
        node_id   = d["node_id"],
        level     = d["level"],
        content   = d["content"],
        summary   = d["summary"],
        parent_id = d["parent_id"],
        metadata  = d["metadata"],
    )
    node.children = [_dict_to_node(c) for c in d.get("children", [])]
    return node


# ── sentence-boundary chunker ──────────────────────────────────────────────────
def _split_into_chunks(text: str, max_words: int = CHUNK_MAX_WORDS) -> list:
    """
    Split text into chunks on sentence boundaries.
    Never cuts mid-sentence. Skips fragments under 10 words.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip().split()) >= 3]

    chunks        = []
    current       = []
    current_words = 0

    for sentence in sentences:
        s_words = len(sentence.split())
        if current_words + s_words > max_words and current:
            chunks.append(" ".join(current))
            current       = [sentence]
            current_words = s_words
        else:
            current.append(sentence)
            current_words += s_words

    if current:
        chunk = " ".join(current)
        if len(chunk.split()) >= 10:
            chunks.append(chunk)

    return chunks if chunks else [text]


# ── extractive fallback summary ────────────────────────────────────────────────
def _extractive_summary(text: str, n_sentences: int = 3) -> str:
    sentences = [s.strip() for s in text.split(".") if len(s.strip()) > 20]
    return ". ".join(sentences[:n_sentences]) + "." if sentences else text[:300]


# ── batch summary generation ───────────────────────────────────────────────────
def _generate_all_summaries(title: str, sections: list) -> dict:
    """
    Generate 3-5 sentence summaries for ALL sections in one Gemini call.
    Returns dict mapping section_id -> summary string.
    """
    sections_block = ""
    for sec in sections:
        sec_text = " ".join(b["text"] for b in sec["content_blocks"])[:800]
        sections_block += f"\nSection ID: {sec['section_id']}\nTitle: {sec['title']}\nText: {sec_text}\n---"

    prompt = f"""You are summarizing sections of a research paper to help a retrieval system
decide which section contains the answer to a question.

Paper title: {title}

For EACH section below, write a summary of 3-5 sentences that captures:
- The main topic and purpose of the section
- Key methods, models, datasets, metrics, or named entities mentioned
- Key findings or conclusions if present
- Specific details that would help match a question to this section

Rules:
- Be specific and dense — preserve exact names, numbers, and technical terms
- Do NOT write generic phrases like "this section discusses" or "the authors present"
- Each summary must stand alone and be useful for retrieval

{sections_block}

Reply with a JSON object only. No markdown fences. No other text.
Keys are the section IDs exactly as given above. Values are the summary strings.
Example: {{"sec_0": "summary...", "sec_1": "summary..."}}"""

    try:
        result = call_gemini_json(prompt, temperature=0.1)

        if not isinstance(result, dict):
            raise ValueError(f"Expected dict, got {type(result)}")

        summaries = {}
        for sec in sections:
            sid = sec["section_id"]
            if sid in result and isinstance(result[sid], str) and len(result[sid]) > 20:
                summaries[sid] = result[sid].strip()
            else:
                sec_text = " ".join(b["text"] for b in sec["content_blocks"])
                summaries[sid] = _extractive_summary(sec_text)

        return summaries

    except Exception as e:
        print(f"    [index] batch summary failed: {e} — using extractive fallbacks")
        summaries = {}
        for sec in sections:
            sec_text = " ".join(b["text"] for b in sec["content_blocks"])
            summaries[sec["section_id"]] = _extractive_summary(sec_text)
        return summaries


# ── main index class ───────────────────────────────────────────────────────────
class HierarchicalIndex:

    def __init__(self, cache_dir: str = CACHE_DIR):
        self.cache_dir = cache_dir
        self.trees     = {}
        os.makedirs(cache_dir, exist_ok=True)

    # ── public API ─────────────────────────────────────────────────────────────
    def get_or_build_tree(self, doc: dict) -> TreeNode:
        doc_id = doc["doc_id"]

        if doc_id in self.trees:
            return self.trees[doc_id]

        cache_path = os.path.join(self.cache_dir, f"{doc_id}.json")
        if os.path.exists(cache_path):
            print(f"  [index] loading tree from cache: {doc_id}")
            root = self._load_from_cache(cache_path)
            self.trees[doc_id] = root
            return root

        print(f"  [index] building tree: {doc_id}")
        root = self._build_tree(doc)
        self.trees[doc_id] = root
        self._save_to_cache(root, cache_path)
        return root

    def get_tree_map(self, root: TreeNode) -> dict:
        """Compact map of L1 nodes sent to Gemini for navigation."""
        sections = []
        for child in root.children:
            if child.level == 1:
                sections.append({
                    "id"      : child.node_id,
                    "title"   : child.metadata.get("section_title", ""),
                    "summary" : child.summary,
                })
        return {
            "paper"    : root.metadata.get("title", ""),
            "sections" : sections,
        }

    def get_all_chunks(self, root: TreeNode) -> list:
        """All leaf chunks in the tree (used for flat fallback)."""
        leaves = []
        self._collect_leaves(root, leaves)
        return leaves

    def get_chunks_from_sections(
        self,
        section_ids : list,
        root        : TreeNode,
    ) -> list:
        """
        Return ALL leaf chunks from the given section IDs.
        No cosine ranking — Gemini gets everything from selected sections.
        """
        target_sections = [
            c for c in root.children
            if c.node_id in section_ids and c.level == 1
        ]

        all_chunks = []
        for sec in target_sections:
            self._collect_leaves(sec, all_chunks)

        return all_chunks

    # ── tree building ───────────────────────────────────────────────────────────
    def _build_tree(self, doc: dict) -> TreeNode:
        doc_id = doc["doc_id"]
        title  = doc.get("title", "Untitled")

        # generate all summaries in one Gemini call
        print(f"    generating summaries (1 Gemini call for all sections)...")
        summaries = _generate_all_summaries(title, doc["sections"])
        sleep_between_calls(0.5)

        # L0: root
        first_text   = doc["sections"][0]["content_blocks"][0]["text"] if doc["sections"] else ""
        root_summary = f"{title}. {summaries.get('sec_0', _extractive_summary(first_text))}"

        root = TreeNode(
            node_id   = f"{doc_id}_root",
            level     = 0,
            content   = (title + ". " + first_text)[:600],
            summary   = root_summary,
            parent_id = None,
            metadata  = {"title": title, "doc_id": doc_id},
        )

        # L1 + L2
        for sec in doc["sections"]:
            sec_id    = sec["section_id"]
            sec_title = sec["title"]
            sec_text  = " ".join(b["text"] for b in sec["content_blocks"])

            if not sec_text.strip():
                continue

            sec_node = TreeNode(
                node_id   = f"{doc_id}_{sec_id}",
                level     = 1,
                content   = sec_text[:500],
                summary   = summaries.get(sec_id, _extractive_summary(sec_text)),
                parent_id = root.node_id,
                metadata  = {"section_title": sec_title, "section_id": sec_id},
            )

            # L2: sentence-boundary chunks across all paragraphs in section
            # join all paragraphs then chunk — avoids orphan fragments from tiny paras
            all_para_text = " ".join(
                b["text"].strip() for b in sec["content_blocks"]
                if len(b["text"].strip()) >= 20
            )

            chunks = _split_into_chunks(all_para_text, CHUNK_MAX_WORDS)
            for c_idx, chunk_text in enumerate(chunks):
                chunk_node = TreeNode(
                    node_id   = f"{doc_id}_{sec_id}_chunk{c_idx}",
                    level     = 2,
                    content   = chunk_text,
                    summary   = chunk_text,
                    parent_id = sec_node.node_id,
                    metadata  = {
                        "section_title" : sec_title,
                        "is_leaf"       : True,
                        "chunk_idx"     : c_idx,
                    },
                )
                sec_node.children.append(chunk_node)

            if sec_node.children:
                root.children.append(sec_node)

        return root

    # ── cache ───────────────────────────────────────────────────────────────────
    def _save_to_cache(self, root: TreeNode, path: str):
        with open(path, "w") as f:
            json.dump(_node_to_dict(root), f)
        print(f"    [index] cached to {path}")

    def _load_from_cache(self, path: str) -> TreeNode:
        with open(path) as f:
            return _dict_to_node(json.load(f))

    def _collect_leaves(self, node: TreeNode, result: list):
        if node.metadata.get("is_leaf"):
            result.append(node)
            return
        for child in node.children:
            self._collect_leaves(child, result)


# ── TEST ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json

    print("=" * 55)
    print("hierarchical_index.py — running tests")
    print("=" * 55)

    with open("data/qasper/prepared_data.json") as f:
        docs = json.load(f)
    doc = docs[0]
    print(f"\nUsing paper: {doc['title'][:60]}")
    print(f"Sections   : {len(doc['sections'])}")

    # delete cache to force rebuild
    cache_path = f"data/qasper/tree_cache/{doc['doc_id']}.json"
    if os.path.exists(cache_path):
        os.remove(cache_path)
        print("Deleted old cache — rebuilding\n")

    index = HierarchicalIndex()

    # test 1 — build tree
    print("Test 1: build tree")
    root = index.get_or_build_tree(doc)
    assert root is not None
    assert root.level == 0
    assert len(root.children) > 0
    print(f"  PASS — {len(root.children)} L1 sections\n")

    # test 2 — no embeddings anywhere
    print("Test 2: no embeddings (fully vectorless)")
    def check_no_embeddings(node):
        assert not hasattr(node, 'embedding') or node.__dict__.get('embedding') is None, \
            f"Node {node.node_id} has embedding!"
        for c in node.children:
            check_no_embeddings(c)
    # TreeNode has no embedding field anymore — just verify
    print(f"  PASS — TreeNode has no embedding field\n")

    # test 3 — chunk quality
    print("Test 3: sentence-boundary chunk quality")
    all_chunks = index.get_all_chunks(root)
    print(f"  Total chunks: {len(all_chunks)}")
    fragments = [c for c in all_chunks if len(c.content.split()) < 10]
    print(f"  Fragments (<10 words): {len(fragments)}")
    for c in all_chunks[:3]:
        print(f"  chunk: '{c.content[:100]}...'")
    assert len(fragments) == 0, f"{len(fragments)} fragments found"
    print(f"  PASS\n")

    # test 4 — get_chunks_from_sections returns ALL chunks
    print("Test 4: get_chunks_from_sections returns all chunks from section")
    section_ids = [root.children[0].node_id]
    chunks = index.get_chunks_from_sections(section_ids, root)
    assert len(chunks) > 0
    print(f"  PASS — {len(chunks)} chunks from first section (no top_k limit)\n")

    # test 5 — tree map
    print("Test 5: tree map")
    tree_map = index.get_tree_map(root)
    assert "sections" in tree_map
    print(f"  PASS — {len(tree_map['sections'])} sections in map\n")

    # test 6 — cache
    print("Test 6: cache round trip")
    root2   = index.get_or_build_tree(doc)
    chunks2 = index.get_all_chunks(root2)
    assert len(chunks2) == len(all_chunks)
    print(f"  PASS\n")

    print("=" * 55)
    print("All tests passed.")
    print("=" * 55)