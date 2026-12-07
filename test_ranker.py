import unittest
from ranker import rank, graph_edges, walk, walk_payload
from run import metrics


class RankingChecks(unittest.TestCase):
    def test_dangling_and_direction(self):
        docs=[{"id":"a","title":"A","openalex_id":"W1","referenced_works":["https://openalex.org/W2"]},
              {"id":"b","title":"B","openalex_id":"W2","referenced_works":[]}]
        edges=graph_edges(docs,False)
        self.assertEqual([(i,j) for i,row in enumerate(edges) for j,*_ in row],[(0,1)])
        pi,_,_,_=walk([.5,.5],edges)
        self.assertAlmostEqual(pi[0],1/2.75,places=9)
        self.assertAlmostEqual(sum(pi),1)
    def test_no_edges_equal_fusion(self):
        d=[{"id":str(i),"title":t} for i,t in enumerate(["unrelated","pagerank","graph pagerank"])]
        r=rank("graph pagerank",d)
        self.assertEqual(r["ranks"]["graph"],r["ranks"]["fusion"])
        self.assertEqual(r["details"]["graph"]["connected"],[])
    def test_shared_references_and_isolate(self):
        ds=[{"id":str(i),"openalex_id":"W"+str(i),"title":"A",
             "referenced_works":v} for i,v in enumerate([["W81","W82"],[],["W81","W82","W83"]])]
        r=rank("ZZZ",ds)
        self.assertEqual(r["details"]["direct"]["unique_pairs"],0)
        self.assertEqual(r["details"]["graph"]["unique_pairs"],1)
        self.assertEqual(r["ranks"]["fusion"].index(1),r["ranks"]["graph"].index(1))
        self.assertEqual(r["details"]["graph"]["incoming"][0][0]["shared"],2)
    def test_duplicates_rejected(self):
        with self.assertRaises(ValueError):rank("",[{"id":"a"},{"id":"a"}])

    def test_walk_payload_reconstructs_the_stationary_distribution(self):
        docs = [
            {"id": "a", "openalex_id": "W1", "title": "A", "referenced_works": ["W2", "W90", "W91"]},
            {"id": "b", "openalex_id": "W2", "title": "B", "referenced_works": ["W90"]},
            {"id": "c", "openalex_id": "W3", "title": "C", "referenced_works": ["W90", "W91"]},
            {"id": "d", "openalex_id": "W4", "title": "D", "referenced_works": []},
        ]
        payload = walk_payload("paper", docs, 3)
        nodes, edges = payload["nodes"], payload["edges"]
        evaluation = rank("paper", docs)
        native = rank("paper", docs, include_baselines=False)
        self.assertEqual(native["ranks"], {
            key: evaluation["ranks"][key] for key in ("source", "text", "fusion", "graph")
        })
        self.assertEqual(native["details"], {"graph": evaluation["details"]["graph"]})
        self.assertEqual(native["seed"], evaluation["seed"])
        self.assertEqual([n["id"] for n in sorted(nodes, key=lambda n: n["final_rank"])],
                         [docs[i]["id"] for i in native["ranks"]["graph"]])
        self.assertEqual(payload["selected_count"], 3)
        direct = next(e for e in edges if e["i"] == 0 and e["j"] == 1)
        self.assertEqual((direct["direct"], direct["shared"], direct["weight"]), (True, 1, 1))
        active = {e["i"] for e in edges}
        for i in active:
            self.assertAlmostEqual(sum(e["probability"] for e in edges if e["i"] == i), 1)
        dangling = sum(n["stationary"] for i, n in enumerate(nodes) if i not in active)
        for i, node in enumerate(nodes):
            incoming = sum(nodes[e["i"]]["stationary"] * e["probability"] for e in edges if e["j"] == i)
            expected = node["prior"] * (payload["restart_probability"] + payload["walk_probability"] * dangling)
            self.assertAlmostEqual(expected + payload["walk_probability"] * incoming, node["stationary"], places=9)
        self.assertEqual(walk_payload("none", [], 5)["status"], "empty")
    def test_metrics(self):
        self.assertEqual(metrics(list(range(5)),[3,2,1,0,0]),{"hits5":2,"p5":.4,"ndcg5":1.})
        self.assertEqual(metrics(list(range(5)),[0]*5),{"hits5":0,"p5":0.,"ndcg5":0.})


if __name__=="__main__":unittest.main()
