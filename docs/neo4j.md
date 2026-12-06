# Explore the graph in Neo4j

Open Neo4j Browser at <http://localhost:7475> after the [quick start](../README.md#quick-start).
Run the corresponding [experiment steps](reproduce.md) before querying their
stored explanations. See the [schema](methods.md#neo4j-property-graph) for labels
and relationships.

## Find and visualize explanations

List ten explanations with their target IDs, sizes, and recorded metrics.

```cypher
MATCH (e:Explanation)-[:EXPLAINS]->(target:Transaction)
RETURN e.id, target.tx_id, COUNT { (e)-[:INCLUDES]->() } AS size, e.metrics_json
LIMIT 10;
```

Replace `EXPLANATION_ID` with an ID from the results to see the target and
the transfers cited by the explanation.

```cypher
MATCH (e:Explanation {id: 'EXPLANATION_ID'})-[:EXPLAINS|INCLUDES]->(t:Transaction)
MATCH (u:Account)-[s:SENT]->(t)-[r:TO]->(v:Account)
RETURN e, t, u, s, r, v;
```

## Inspect laundering patterns and paths

Display a laundering cycle and its transactions.

```cypher
MATCH (p:Pattern {type: 'CYCLE'})<-[:IN_PATTERN]-(t:Transaction)
WITH p LIMIT 1
MATCH (p)<-[i:IN_PATTERN]-(t:Transaction), (u:Account)-[s:SENT]->(t)-[r:TO]->(v:Account)
RETURN p, i, t, u, s, r, v;
```

Find a `CYCLE` transaction that closes a cycle of earlier transfers in
chronological order. This illustrates the `cycles_len*` descriptors in
[descriptors.py](../src/xai_aml/descriptors.py).

```cypher
MATCH (:Pattern {type: 'CYCLE'})<-[:IN_PATTERN]-(t:Transaction)
MATCH (u:Account)-[s:SENT]->(t)-[r:TO]->(v:Account)
MATCH c = (v) ((:Account)-[:SENT]->(x:Transaction WHERE x.timestamp < t.timestamp)
               -[:TO]->(:Account)){2,3} (u)
WHERE all(i IN range(0, size(x) - 2) WHERE x[i].timestamp <= x[i + 1].timestamp)
RETURN u, s, t, r, v, c LIMIT 1;
```

## Compare baseline explanations with ground truth

Show an E1 recent-neighbor explanation of M1 for a `FAN-OUT` transaction.

```cypher
MATCH (e:Explanation {run: 'iter4', model: 'M1', strategy: 'E1'})-[:EXPLAINS]->(t:Transaction)
      -[:IN_PATTERN]->(p:Pattern {type: 'FAN-OUT'})
WITH e, t, p ORDER BY t.tx_id LIMIT 1
MATCH (u:Account)-[s0:SENT]->(t)-[r0:TO]->(v:Account)
MATCH (e)-[i:INCLUDES]->(x:Transaction), (a:Account)-[s:SENT]->(x)-[r:TO]->(b:Account)
RETURN e, t, u, s0, r0, v, p, i, x, a, s, r, b;
```

Show an E2 time-ordered path explanation of M2 that recovers part of a
laundering cycle.

```cypher
MATCH (e:Explanation {run: 'iter4', model: 'M2', strategy: 'E2'})-[:EXPLAINS]->(t:Transaction)
      -[:IN_PATTERN]->(p:Pattern {type: 'CYCLE'})
WHERE EXISTS { (e)-[:INCLUDES]->(:Transaction)-[:IN_PATTERN]->(p) }
WITH e, t, p ORDER BY t.tx_id LIMIT 1
MATCH (u:Account)-[s0:SENT]->(t)-[r0:TO]->(v:Account)
MATCH (e)-[i:INCLUDES]->(x:Transaction), (a:Account)-[s:SENT]->(x)-[r:TO]->(b:Account)
RETURN e, t, u, s0, r0, v, p, i, x, a, s, r, b;
```

Calculate the share of selected transactions that belong to a target's
pattern. The full `CORRECTNESS_QUERY` in
[neo4j_store.py](../src/xai_aml/neo4j_store.py) evaluates overlap with the
earlier, visible part of the pattern.

```cypher
MATCH (e:Explanation {run: 'iter4'})-[:EXPLAINS]->(t:Transaction)
WHERE EXISTS { (t)-[:IN_PATTERN]->() } AND e.strategy <> 'E5'
WITH e, COUNT { (e)-[:INCLUDES]->() } AS size,
     COUNT { MATCH (e)-[:INCLUDES]->(x:Transaction)
             WHERE EXISTS { (t)-[:IN_PATTERN]->(:Pattern)<-[:IN_PATTERN]-(x) }
             RETURN DISTINCT x } AS hits
WHERE size > 0
RETURN e.model AS model, e.strategy AS strategy, count(*) AS n,
       round(avg(toFloat(hits) / size), 2) AS precision
ORDER BY model, strategy;
```

## Inspect guided explanations

Find a G* explanation that combines a feature, an absence, and a named
transaction group. Features and absences are properties on the explanation node.

```cypher
MATCH (e:Explanation {run: 'iter5', strategy: 'G*'})-[:EXPLAINS]->(t:Transaction)
WHERE e.attributes IS NOT NULL AND e.absences IS NOT NULL AND EXISTS { (e)-[:INCLUDES]->() }
WITH e, t ORDER BY t.tx_id LIMIT 1
MATCH (u:Account)-[s0:SENT]->(t)-[r0:TO]->(v:Account)
MATCH (e)-[i:INCLUDES]->(x:Transaction), (a:Account)-[s:SENT]->(x)-[r:TO]->(b:Account)
RETURN e.units AS units, e.attributes AS attributes, e.absences AS absences,
       e, t, u, s0, r0, v, i, x, a, s, r, b;
```

Measure the share of G* explanations that cite the payment format.

```cypher
MATCH (e:Explanation {run: 'iter5', strategy: 'G*'})
RETURN e.model AS model, count(*) AS n,
       round(avg(size(coalesce(e.units, []))), 1) AS selected_units,
       round(avg(CASE WHEN 'format' IN coalesce(e.attributes, []) THEN 1.0 ELSE 0.0 END), 2)
         AS cites_format
ORDER BY model;
```

## Inspect decoys and compare windows

Find a G-structure explanation that cites a decoy in the 100% path-decoy
condition.

```cypher
MATCH (e:Explanation {run: 'iter6b-chemins-100', strategy: 'G-structure'})
      -[:INCLUDES]->(:Decoy)
WITH DISTINCT e LIMIT 1
MATCH (e)-[:EXPLAINS]->(t:Transaction), (u:Account)-[s0:SENT]->(t)-[r0:TO]->(v:Account)
MATCH (e)-[i:INCLUDES]->(x:Transaction), (a:Account)-[s:SENT]->(x)-[r:TO]->(b:Account)
RETURN e.model AS model, labels(x) AS labels, e, t, u, s0, r0, v, i, x, a, s, r, b;
```

Measure decoy citation rates by kind, level, and explanation strategy.

```cypher
MATCH (e:Explanation)
WHERE e.run STARTS WITH 'iter6b-' AND e.strategy IN ['E1', 'E2', 'E3', 'G-structure']
RETURN e.decoy_kind AS kind, e.decoy_level AS level, e.strategy AS strategy,
       round(avg(CASE WHEN EXISTS { (e)-[:INCLUDES]->(:Decoy) } THEN 1.0 ELSE 0.0 END), 2)
         AS cites_decoy
ORDER BY kind, level, strategy;
```

Compare the two windows from iteration 6a.

```cypher
MATCH (d:Dataset) WHERE d.id IN ['ccc478f125007695', '829eb4632a0644aa']
RETURN d.id AS window,
       COUNT { (t:Transaction {dataset_id: d.id}) } AS transactions,
       COUNT { (a:Account {dataset_id: d.id}) } AS accounts,
       COUNT { (p:Pattern {dataset_id: d.id}) } AS attempts;
```
