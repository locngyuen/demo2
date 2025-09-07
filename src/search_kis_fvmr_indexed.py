"""Fast Video Frame Search with Persistent Index System.
This creates a FAISS-like experience without FAISS dependency.

Usage:
1. Build index once: python -m src.search_kis_fvmr_indexed --build-index
2. Search fast: python -m src.search_kis_fvmr_indexed --query "your query"
3. Interactive mode: python -m src.search_kis_fvmr_indexed --interactive

The index is stored in indexes/ directory and persists across sessions.
"""
from __future__ import annotations

import os
import pickle
import json
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List
import time
import re

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    from .config import CLIP_FEAT_DIR, MAP_CSV_DIR, INDEX_DIR, DATA_DIR
    from .embedding import encode_text
    from .llm_utils_ollama import translate_to_en
except ImportError:
    # Fallback for direct script execution
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent))
    from config import CLIP_FEAT_DIR, MAP_CSV_DIR, INDEX_DIR, DATA_DIR
    from embedding import encode_text
    from llm_utils_ollama import translate_to_en

SUBSAMPLE = int(os.getenv("SEARCH_SUBSAMPLE", "0"))  # 0 = no subsample

# Index files
FVMR_INDEX_FILE = INDEX_DIR / "fvmr_features.npy"
FVMR_META_FILE = INDEX_DIR / "fvmr_metadata.pkl"
FVMR_INFO_FILE = INDEX_DIR / "fvmr_info.json"


class FVMRIndexBuilder:
    """Builds and saves persistent index similar to FAISS."""
    
    def __init__(self):
        self.features: Optional[np.ndarray] = None
        self.metadata: Optional[pd.DataFrame] = None
        self.info: Dict[str, Any] = {}
    
    def build_index(self, force_rebuild: bool = False) -> None:
        """Build index from scratch and save to disk."""
        if not force_rebuild and self._index_exists() and self._is_index_current():
            print("[FVMR] Index is up-to-date, skipping rebuild")
            return
        
        print("[FVMR] Building persistent index...")
        start_time = time.time()
        
        feat_list: list[np.ndarray] = []
        meta_rows: list[tuple[str, int]] = []
        
        npy_paths = sorted(CLIP_FEAT_DIR.glob("*.npy"))
        if not npy_paths:
            raise FileNotFoundError(f"No .npy feature files in {CLIP_FEAT_DIR}")
        
        # Process each video
        for npy in tqdm(npy_paths, desc="Processing videos"):
            video_id = npy.stem
            feats = np.load(npy)  # [T,512]
            
            if feats.dtype != np.float32:
                feats = feats.astype(np.float32)
            
            # Normalize features
            norms = np.linalg.norm(feats, axis=1, keepdims=True)
            feats = feats / np.clip(norms, 1e-6, None)
            
            # Subsample if requested
            if SUBSAMPLE > 0:
                idx = np.random.choice(feats.shape[0], size=min(SUBSAMPLE, feats.shape[0]), replace=False)
                feats = feats[idx]
            
            # Load frame mapping
            csv_path = MAP_CSV_DIR / f"{video_id}.csv"
            if not csv_path.exists():
                raise FileNotFoundError(csv_path)
            
            df_map = pd.read_csv(csv_path)
            frame_idxs = df_map["frame_idx"].values
            
            if SUBSAMPLE > 0:
                frame_idxs = frame_idxs[idx]
            
            if len(frame_idxs) != feats.shape[0]:
                raise ValueError(f"Mismatch feats–csv for {video_id}")
            
            feat_list.append(feats)
            meta_rows.extend([(video_id, int(fidx)) for fidx in frame_idxs])
        
        # Combine all features
        all_feats = np.vstack(feat_list).astype(np.float32)
        meta_df = pd.DataFrame(meta_rows, columns=["video_id", "frame_idx"])
        
        # Save index to disk
        self._save_index(all_feats, meta_df)
        
        build_time = time.time() - start_time
        print(f"[FVMR] Index built successfully in {build_time:.2f}s")
        print(f"[FVMR] Total features: {all_feats.shape[0]:,}")
        print(f"[FVMR] Feature dimension: {all_feats.shape[1]}")
    
    def _index_exists(self) -> bool:
        """Check if index files exist."""
        return (FVMR_INDEX_FILE.exists() and 
                FVMR_META_FILE.exists() and 
                FVMR_INFO_FILE.exists())
    
    def _is_index_current(self) -> bool:
        """Check if index is current (no source files changed)."""
        if not self._index_exists():
            return False
        
        try:
            with open(FVMR_INFO_FILE, 'r') as f:
                saved_info = json.load(f)
            
            # Check if any source files are newer than index
            index_time = FVMR_INDEX_FILE.stat().st_mtime
            
            npy_paths = sorted(CLIP_FEAT_DIR.glob("*.npy"))
            for npy in npy_paths:
                if npy.stat().st_mtime > index_time:
                    return False
            
            # Check subsample setting
            if saved_info.get('subsample', 0) != SUBSAMPLE:
                return False
            
            return True
        except Exception:
            return False
    
    def _save_index(self, features: np.ndarray, metadata: pd.DataFrame) -> None:
        """Save index components to disk."""
        INDEX_DIR.mkdir(exist_ok=True)
        
        # Save features as numpy array
        np.save(FVMR_INDEX_FILE, features)
        
        # Save metadata as pickle (no extra dependencies needed)
        metadata.to_pickle(FVMR_META_FILE)
        
        # Save info
        info = {
            'total_features': int(features.shape[0]),
            'feature_dim': int(features.shape[1]),
            'subsample': SUBSAMPLE,
            'created_at': time.time(),
            'version': '1.0'
        }
        
        with open(FVMR_INFO_FILE, 'w') as f:
            json.dump(info, f, indent=2)
        
        print(f"[FVMR] Index saved to {INDEX_DIR}")


class FVMRSearcher:
    """Fast searcher using persistent index."""
    
    def __init__(self, auto_build: bool = True):
        self.features: Optional[np.ndarray] = None
        self.metadata: Optional[pd.DataFrame] = None
        self.info: Dict[str, Any] = {}
        
        if auto_build:
            self._ensure_index_exists()
        
        self._load_index()
    
    def _ensure_index_exists(self) -> None:
        """Ensure index exists, build if necessary."""
        builder = FVMRIndexBuilder()
        if not builder._index_exists() or not builder._is_index_current():
            print("[FVMR] Index not found or outdated, building...")
            builder.build_index()
    
    def _load_index(self) -> None:
        """Load index from disk."""
        if not FVMR_INDEX_FILE.exists():
            raise FileNotFoundError(f"Index not found at {FVMR_INDEX_FILE}. Run with --build-index first.")
        
        print("[FVMR] Loading index from disk...")
        start_time = time.time()
        
        # Load features
        self.features = np.load(FVMR_INDEX_FILE)
        
        # Load metadata
        self.metadata = pd.read_pickle(FVMR_META_FILE)
        
        # Load info
        with open(FVMR_INFO_FILE, 'r') as f:
            self.info = json.load(f)
        
        load_time = time.time() - start_time
        print(f"[FVMR] Index loaded in {load_time:.2f}s")
        print(f"[FVMR] Ready! {self.info['total_features']:,} features available")
    
    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """Search for similar frames."""
        if self.features is None:
            raise RuntimeError("Index not loaded")
        
        # Encode query
        query_vec = encode_text([query])[0]  # [512]
        
        # Compute similarities
        similarities = np.dot(self.features, query_vec)  # [N]
        
        # Get top results
        top_indices = np.argpartition(-similarities, top_k)[:top_k]
        top_scores = similarities[top_indices]
        
        # Sort by score
        sorted_idx = np.argsort(-top_scores)
        top_indices = top_indices[sorted_idx]
        top_scores = top_scores[sorted_idx]
        
        # Build results
        results = []
        for rank, (idx, score) in enumerate(zip(top_indices, top_scores), 1):
            row = self.metadata.iloc[idx]
            results.append({
                "rank": rank,
                "video_id": row["video_id"],
                "frame_idx": int(row["frame_idx"]),
                "score": float(score),
            })
        
        return results
    
    def search_multi(self, queries: list[str], top_k: int = 10) -> list[dict]:
        """Search with multiple queries."""
        if self.features is None:
            raise RuntimeError("Index not loaded")
        
        # Encode all queries
        query_vecs = encode_text(queries)  # [Q,512]
        
        # Compute similarities for all queries
        similarities = np.dot(self.features, query_vecs.T)  # [N,Q]
        max_similarities = similarities.max(axis=1)  # [N]
        
        # Get top results
        top_indices = np.argpartition(-max_similarities, top_k)[:top_k]
        top_scores = max_similarities[top_indices]
        
        # Sort by score
        sorted_idx = np.argsort(-top_scores)
        top_indices = top_indices[sorted_idx]
        top_scores = top_scores[sorted_idx]
        
        # Build results
        results = []
        for rank, (idx, score) in enumerate(zip(top_indices, top_scores), 1):
            row = self.metadata.iloc[idx]
            results.append({
                "rank": rank,
                "video_id": row["video_id"],
                "frame_idx": int(row["frame_idx"]),
                "score": float(score),
            })
        
        return results
    
    def _parse_number_and_terms(self, query: str) -> Tuple[Optional[int], List[str]]:
        """Parse an approximate number constraint and noun-like terms from the query.
        Supports simple EN and VI numerals.
        """
        q = (query or "").lower()
        # Map common number words (EN + VI)
        num_words = {
            "zero": 0, "0": 0,
            "one": 1, "a": 1, "an": 1, "1": 1, "một": 1, "mot": 1,
            "two": 2, "2": 2, "hai": 2,
            "three": 3, "3": 3, "ba": 3,
            "four": 4, "4": 4, "bốn": 4, "bon": 4,
            "five": 5, "5": 5, "năm": 5, "nam": 5,
            "six": 6, "6": 6, "sáu": 6, "sau": 6,
            "seven": 7, "7": 7, "bảy": 7, "bay": 7,
            "eight": 8, "8": 8, "tám": 8, "tam": 8,
            "nine": 9, "9": 9, "chín": 9, "chin": 9,
            "ten": 10, "10": 10, "mười": 10, "muoi": 10,
        }
        tokens = re.findall(r"[\w\d]+", q)
        req_num: Optional[int] = None
        for t in tokens:
            if t in num_words:
                req_num = num_words[t]
                break
        # Extract noun-like terms (basic): remove number tokens
        number_keys = set(k for k in num_words.keys())
        terms = [t for t in tokens if t not in number_keys and not t.isdigit()]
        return req_num, terms

    def rerank_with_object_prior(
        self,
        query: str,
        results: List[Dict[str, Any]],
        weight: float = 0.2,
        object_map_path: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Blend CLIP scores with object detection prior using detected objects per candidate frame.

        - Parses the query for an optional number constraint and noun terms.
        - If object_map_path is provided, maps noun terms -> target OpenImages MIDs.
        - Maps each (video_id, frame_idx) to keyframe n via CSV in MAP_CSV_DIR.
        - Loads detections from DATA_DIR/objects/<video>/<n>.json and computes an object score.
        - Min-max normalizes both CLIP scores and object scores across the candidate set, then blends.
        """
        if not results:
            return results

        w = max(0.0, min(1.0, float(weight)))
        if w == 0.0:
            return results

        # Parse query
        req_num, terms = self._parse_number_and_terms(query)

        # Load object noun -> MIDs map if provided
        noun_to_mids: Dict[str, List[str]] = {}
        if object_map_path:
            try:
                with open(object_map_path, "r", encoding="utf-8") as f:
                    noun_to_mids = json.load(f)
            except Exception:
                noun_to_mids = {}
        noun_to_mids = {str(k).lower(): v for k, v in noun_to_mids.items() if isinstance(v, list)}

        # Determine target MIDs from terms
        target_mids: set[str] = set()
        for t in terms:
            mids = noun_to_mids.get(t)
            if mids:
                target_mids.update(str(m) for m in mids)

        # Build per-video frame_idx -> keyframe n mapping (exact match if possible)
        per_video_map: Dict[str, Dict[int, int]] = {}
        def get_keyframe_n(video_id: str, frame_idx: int) -> Optional[int]:
            if video_id not in per_video_map:
                csv_path = MAP_CSV_DIR / f"{video_id}.csv"
                if not csv_path.exists():
                    return None
                try:
                    df = pd.read_csv(csv_path)
                    # Expect columns: at least 'frame_idx' and 'n' or 'keyframe' like
                    cols = [c.lower() for c in df.columns]
                    # Try to locate the keyframe index column
                    if "n" in cols:
                        n_col = df.columns[cols.index("n")]
                    elif "keyframe" in cols:
                        n_col = df.columns[cols.index("keyframe")]
                    else:
                        # If no explicit n, assume row index + 1 as keyframe number
                        df = df.reset_index().rename(columns={"index": "n"})
                        n_col = "n"
                    f_col = df.columns[cols.index("frame_idx")] if "frame_idx" in cols else None
                    if f_col is None:
                        return None
                    fmap = {}
                    for _, row in df.iterrows():
                        try:
                            fmap[int(row[f_col])] = int(row[n_col])
                        except Exception:
                            continue
                    per_video_map[video_id] = fmap
                except Exception:
                    per_video_map[video_id] = {}
            fmap = per_video_map.get(video_id, {})
            if frame_idx in fmap:
                return fmap[frame_idx]
            # Fallback: choose nearest keyframe by minimal absolute difference
            if fmap:
                closest = min(fmap.items(), key=lambda kv: abs(kv[0] - frame_idx))
                return closest[1]
            return None

        # Collect raw CLIP scores
        clip_scores = np.array([r.get("score", 0.0) for r in results], dtype=np.float32)
        cmin, cmax = float(clip_scores.min()), float(clip_scores.max())
        if cmax > cmin:
            clip_norm = (clip_scores - cmin) / (cmax - cmin)
        else:
            clip_norm = np.ones_like(clip_scores) * 0.5

        # Compute object counts per candidate
        obj_counts: List[float] = []
        for r in results:
            vid = r.get("video_id")
            fidx = int(r.get("frame_idx", -1))
            n = get_keyframe_n(str(vid), fidx)
            count = 0
            if n is not None:
                # zero-padded, based on sample like 001.json
                obj_path = DATA_DIR / "objects" / str(vid) / f"{int(n):03d}.json"
                if obj_path.exists():
                    try:
                        with open(obj_path, "r", encoding="utf-8") as jf:
                            j = json.load(jf)
                        names = j.get("detection_class_names") or j.get("class_names") or []
                        if not isinstance(names, list):
                            names = []
                        names = [str(x) for x in names]
                        if target_mids:
                            # Count only target MIDs
                            count = sum(1 for x in names if x in target_mids)
                        else:
                            # Prior yếu: tổng số detections
                            count = len(names)
                    except Exception:
                        count = 0
            obj_counts.append(float(count))

        obj_counts_arr = np.array(obj_counts, dtype=np.float32)
        # If a required number exists, cap/scale by it for comparability
        if req_num and req_num > 0:
            obj_norm = np.clip(obj_counts_arr / float(req_num), 0.0, 1.0)
        else:
            omin, omax = float(obj_counts_arr.min()), float(obj_counts_arr.max())
            if omax > omin:
                obj_norm = (obj_counts_arr - omin) / (omax - omin)
            else:
                obj_norm = np.zeros_like(obj_counts_arr)

        final = (1.0 - w) * clip_norm + w * obj_norm

        # Apply new ordering
        order = np.argsort(-final)
        new_results: List[Dict[str, Any]] = []
        for rank, i in enumerate(order, 1):
            item = dict(results[int(i)])
            item["score"] = float(final[int(i)])
            item["rank"] = rank
            new_results.append(item)
        return new_results

    def get_stats(self) -> dict:
        """Get index statistics."""
        return {
            'total_features': self.info.get('total_features', 0),
            'feature_dim': self.info.get('feature_dim', 0),
            'index_size_mb': FVMR_INDEX_FILE.stat().st_size / (1024*1024) if FVMR_INDEX_FILE.exists() else 0,
            'created_at': self.info.get('created_at', 0),
        }


# CLI interface
if __name__ == "__main__":
    import argparse
    import sys
    
    parser = argparse.ArgumentParser(description="Fast Video Frame Search with Persistent Index")
    parser.add_argument("--build-index", action="store_true", help="Build index from features")
    parser.add_argument("--force-rebuild", action="store_true", help="Force rebuild even if current")
    parser.add_argument("--query", help="Search query")
    parser.add_argument("--top", type=int, default=5, help="Number of results")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive search mode")
    parser.add_argument("--stats", action="store_true", help="Show index statistics")
    parser.add_argument("--auto-translate", action="store_true", help="Use Ollama to translate VI→EN and search both variants")
    # Object-aware reranker options
    parser.add_argument("--object-prior", action="store_true", help="Enable object-aware reranking (blend with detection prior)")
    parser.add_argument("--object-weight", type=float, default=0.2, help="Weight for object prior in [0,1]")
    parser.add_argument("--object-map", type=str, default=None, help="Path to noun->OpenImages MID JSON map (optional)")
    # Output formatting
    parser.add_argument("--plain-ids", action="store_true", help="Output only 'video_id,frame_idx' per line with no headers")
    
    args = parser.parse_args()
    
    if args.build_index:
        builder = FVMRIndexBuilder()
        builder.build_index(force_rebuild=args.force_rebuild)
        print("[FVMR] Index build completed!")
        sys.exit(0)
    
    if args.stats:
        try:
            searcher = FVMRSearcher(auto_build=False)
            stats = searcher.get_stats()
            print(f"Index Statistics:")
            print(f"  Total features: {stats['total_features']:,}")
            print(f"  Feature dimension: {stats['feature_dim']}")
            print(f"  Index size: {stats['index_size_mb']:.1f} MB")
            if stats['created_at']:
                import datetime
                created = datetime.datetime.fromtimestamp(stats['created_at'])
                print(f"  Created: {created.strftime('%Y-%m-%d %H:%M:%S')}")
        except Exception as e:
            print(f"Error: {e}")
        sys.exit(0)
    
    if not args.query and not args.interactive:
        parser.print_help()
        sys.exit(1)
    
    # Initialize searcher
    searcher = FVMRSearcher()
    
    if args.interactive:
        print("\n=== Interactive Video Search ===")
        print("Type your queries (empty line to exit):")
        print(f"Index loaded: {searcher.get_stats()['total_features']:,} features ready\n")
        
        while True:
            try:
                query = input("🔍 Query: ").strip()
                if not query:
                    break
                
                start_time = time.time()
                if args.auto_translate:
                    try:
                        q_en = translate_to_en(query)
                        queries = [query]
                        if q_en and q_en.strip():
                            queries.append(q_en.strip())
                        results = searcher.search_multi(queries, args.top)
                    except Exception:
                        results = searcher.search(query, args.top)
                else:
                    results = searcher.search(query, args.top)
                # Optional object-aware reranking on the current candidate set
                if args.object_prior:
                    results = searcher.rerank_with_object_prior(query, results, weight=max(0.0, min(1.0, args.object_weight)), object_map_path=args.object_map)
                search_time = (time.time() - start_time) * 1000
                
                if args.plain_ids:
                    for r in results:
                        print(f"{r['video_id']},{r['frame_idx']}")
                else:
                    print(f"\n📊 Found {len(results)} results in {search_time:.1f}ms:")
                    for r in results:
                        print(f"  {r['rank']}. 🎬 {r['video_id']} frame {r['frame_idx']} (score: {r['score']:.4f})")
                    print()
                
            except KeyboardInterrupt:
                break
        
        print("👋 Goodbye!")
    
    elif args.query:
        # Single query mode
        start_time = time.time()
        if args.auto_translate:
            try:
                q_en = translate_to_en(args.query)
                queries = [args.query]
                if q_en and q_en.strip():
                    queries.append(q_en.strip())
                results = searcher.search_multi(queries, args.top)
            except Exception:
                results = searcher.search(args.query, args.top)
        else:
            results = searcher.search(args.query, args.top)
        if args.object_prior:
            # Use the original textual query (not translated list) for constraint extraction
            results = searcher.rerank_with_object_prior(args.query, results, weight=max(0.0, min(1.0, args.object_weight)), object_map_path=args.object_map)
        search_time = (time.time() - start_time) * 1000
        
        if args.plain_ids:
            for r in results:
                print(f"{r['video_id']},{r['frame_idx']}")
        else:
            print(f"Search completed in {search_time:.1f}ms")
            df = pd.DataFrame(results)
            df.to_csv(sys.stdout, index=False)
