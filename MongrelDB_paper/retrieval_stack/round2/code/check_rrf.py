"""Check RRF constants against the installed clients without opening any databases."""
from math import isclose
from unittest.mock import patch

import pyarrow as pa
from lancedb.rerankers import RRFReranker
from qdrant_client import models
from qdrant_client.hybrid.fusion import reciprocal_rank_fusion

import sys2


def check():
    dense, sparse = [1, 2, 3], [4, 2, 5]
    for n in (1, 5, 60):
        expected = {1: 1/(n+1), 2: 2/(n+2), 3: 1/(n+3), 4: 1/(n+1), 5: 1/(n+3)}
        rows = sys2.rrf_merge([(i,) for i in dense], [(i,) for i in sparse], 3, n)
        assert rows == [[2, "ds"], [1, "d"], [4, "s"]]
        lance = RRFReranker(K=n, return_score="all").rerank_hybrid(
            "", pa.table({"_rowid": dense, "_distance": [0., 1., 2.]}),
            pa.table({"_rowid": sparse, "_score": [3., 2., 1.]}))
        assert lance["_rowid"][0].as_py() == 2
        for row in lance.to_pylist():
            assert isclose(row["_relevance_score"], expected[row["_rowid"]], rel_tol=1e-6)
        lists = [[models.ScoredPoint(id=i, version=1, score=1.) for i in leg] for leg in (dense, sparse)]
        points = reciprocal_rank_fusion(lists, limit=3, ranking_constant_k=n+1)
        assert [p.id for p in points] == [2, 1, 4]
        assert all(isclose(p.score, expected[p.id]) for p in points)
    with patch.dict(sys2.CLS, {base: lambda *args, **cfg: cfg for base in sys2.CLS}):
        for base in sys2.CLS:
            assert sys2.make(base+"_rrf1", "", "")["rrf"] == 1
            assert "rrf" not in sys2.make(base, "", "")
        assert sys2.make("sqlitevec_partrrf1", "", "") == {"part": True, "rrf": 1}
        for profile in ("stack", "stackrr", "lex"):
            assert sys2.make("mongreldb_"+profile, "", "")["profile"] == profile


if __name__ == "__main__":
    check()
