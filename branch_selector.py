"""
branch_selector.py
LLM-guided tree navigation for HierRAG. Fully vectorless.

Gemini sees the tree map (section IDs + summaries) and picks which
sections to retrieve from. No cosine similarity anywhere.

Returns:
    primary_chunks  — all leaf chunks from Gemini-selected primary sections
    fallback_chunks — all leaf chunks from Gemini-selected fallback section
    flat_chunks     — all leaf chunks in the entire tree (tier 3 fallback)
"""

import json
from hierarchical_index import HierarchicalIndex, TreeNode
from gemini_client import call_gemini_json, sleep_between_calls


_NAV_PROMPT = """You are navigating a research paper to find the answer to a question.
You are given a map of the paper's sections — each with an ID and a summary.

Your job: identify which sections most likely contain the answer.

Question: {query}

Paper map:
{tree_map}

Reply in this exact JSON format with no other text and no markdown fences:
{{
    "thinking": "one or two sentences explaining your reasoning",
    "primary": ["section_id_1"],
    "fallback": ["section_id_2"]
}}

Rules:
- primary: 1-2 section IDs most likely to contain the answer
- fallback: exactly 1 section ID to try if primary does not work
- primary and fallback must not overlap
- use only IDs that appear in the paper map above
- reply with JSON only, nothing else"""


class BranchSelector:

    def __init__(self, index: HierarchicalIndex):
        self.index = index

    def select_chunks(self, query: str, root: TreeNode) -> dict:
        """
        Run Gemini navigation and return primary + fallback chunks.

        Returns:
            {
                primary_chunks  : [TreeNode, ...]  all chunks from primary sections
                fallback_chunks : [TreeNode, ...]  all chunks from fallback section
                primary_ids     : [str, ...]
                fallback_ids    : [str, ...]
                thinking        : str
                nav_response    : dict
            }
        """
        tree_map   = self.index.get_tree_map(root)
        nav_result = self._call_gemini_navigation(query, tree_map)
        sleep_between_calls(0.5)

        primary_ids  = nav_result.get("primary",  [])
        fallback_ids = nav_result.get("fallback", [])

        primary_chunks  = self.index.get_chunks_from_sections(primary_ids, root)
        fallback_chunks = self.index.get_chunks_from_sections(fallback_ids, root)

        return {
            "primary_chunks"  : primary_chunks,
            "fallback_chunks" : fallback_chunks,
            "primary_ids"     : primary_ids,
            "fallback_ids"    : fallback_ids,
            "thinking"        : nav_result.get("thinking", ""),
            "nav_response"    : nav_result,
        }

    def flat_chunks(self, root: TreeNode) -> list:
        """All leaf chunks in the tree — tier 3 fallback. No navigation."""
        return self.index.get_all_chunks(root)

    def _call_gemini_navigation(self, query: str, tree_map: dict) -> dict:
        """Call Gemini with nav prompt, validate returned IDs, fallback gracefully."""
        prompt = _NAV_PROMPT.format(
            query    = query,
            tree_map = json.dumps(tree_map, indent=2),
        )

        try:
            result    = call_gemini_json(prompt, temperature=0.0)
            valid_ids = {s["id"] for s in tree_map["sections"]}

            result["primary"]  = [i for i in result.get("primary",  []) if i in valid_ids]
            result["fallback"] = [i for i in result.get("fallback", []) if i in valid_ids]

            # ensure no overlap
            result["fallback"] = [i for i in result["fallback"] if i not in result["primary"]]

            # fill empties with first available sections
            secs = tree_map.get("sections", [])
            if not result["primary"] and secs:
                result["primary"] = [secs[0]["id"]]
            if not result["fallback"]:
                for sec in secs:
                    if sec["id"] not in result["primary"]:
                        result["fallback"] = [sec["id"]]
                        break

            return result

        except Exception as e:
            print(f"  [selector] navigation failed: {e} — using first sections")
            secs = tree_map.get("sections", [])
            return {
                "thinking" : "Navigation failed, using first sections",
                "primary"  : [secs[0]["id"]] if len(secs) > 0 else [],
                "fallback" : [secs[1]["id"]] if len(secs) > 1 else [],
            }


# ── TEST ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json

    print("=" * 55)
    print("branch_selector.py — running tests")
    print("=" * 55)

    with open("data/qasper/prepared_data.json") as f:
        docs = json.load(f)
    doc = docs[0]
    print(f"\nUsing: {doc['title'][:60]}\n")

    index    = HierarchicalIndex()
    root     = index.get_or_build_tree(doc)
    selector = BranchSelector(index)

    # test 1 — navigation
    print("Test 1: Gemini navigation")
    query  = doc["qa_pairs"][0]["question"]
    result = selector.select_chunks(query, root)

    assert "primary_chunks"  in result
    assert "fallback_chunks" in result
    assert "thinking"        in result

    print(f"  Query    : {query}")
    print(f"  Thinking : {result['thinking'][:100]}")
    print(f"  Primary  : {result['primary_ids']} → {len(result['primary_chunks'])} chunks")
    print(f"  Fallback : {result['fallback_ids']} → {len(result['fallback_chunks'])} chunks")
    print(f"  PASS\n")

    # test 2 — chunks are leaves with real content
    print("Test 2: chunk content quality")
    for i, chunk in enumerate(result["primary_chunks"][:3]):
        assert chunk.metadata.get("is_leaf")
        assert len(chunk.content.split()) >= 10, f"Fragment chunk: {chunk.content}"
        print(f"  chunk {i}: '{chunk.content[:80]}...'")
    print(f"  PASS\n")

    # test 3 — flat fallback
    print("Test 3: flat fallback")
    flat = selector.flat_chunks(root)
    assert len(flat) > 0
    print(f"  PASS — {len(flat)} total chunks in tree\n")

    # test 4 — all QA pairs
    print("Test 4: all QA pairs")
    for qa in doc["qa_pairs"]:
        r = selector.select_chunks(qa["question"], root)
        assert len(r["primary_chunks"]) > 0
        sleep_between_calls(0.5)
        print(f"  Q: {qa['question'][:60]}")
        print(f"     primary={r['primary_ids']} chunks={len(r['primary_chunks'])}")
    print(f"  PASS\n")

    print("=" * 55)
    print("All tests passed.")
    print("=" * 55)