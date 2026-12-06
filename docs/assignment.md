# Course assignment

English translation of Topic 5 and the general NoSQL Database Systems project
instructions for the IASD master's program.

## Topic 5. Can a graph explain a prediction?

### Context and research question

AI methods can make predictions from complex data. In many applications,
users need to understand why a model predicted that someone might like a
product, that two users might be related, or that an object belongs to a
category. A graph can supply evidence for such an explanation.

```text
Alice -LIKES-> Film A
Bob   -LIKES-> Film A
Alice -FOLLOWS-> Bob
```

If a system predicts a relationship or an interest for Alice, shared
neighbors, paths, relationships, and properties could all contribute to the
explanation. The project asks **which parts of a graph can yield a faithful,
concise explanation of a prediction**. The prediction is a starting point for
studying explanation quality. The research goal is to understand when graph
structure helps.

### 1. Choose a prediction problem

Choose a dataset and a task whose output can be explained. Examples include
predicting a relationship between users, a user's interest in an item, a node
class, or whether an event will occur. Describe the data, entities,
relationships, properties, prediction target, and experimental split.

### 2. Build the property graph

Build the graph in Neo4j. Define node types, relationship types, properties,
identifiers, and structures that support the queries and experiments.
Identify exactly what information is available at prediction time to
exclude information from after the event.

### 3. Build or choose a predictor

Possible approaches include neighborhood statistics, similarity measures,
machine learning, and graph embeddings. Measure prediction quality so the
explanation study uses predictions the method actually makes. A competitive
predictive model is useful, while the central research question concerns
explanations.

### 4. Build an explanation method

Implement at least one method for extracting explanations from the graph.
Candidate evidence includes immediate neighbors, paths, particular
relationships, local subgraphs, node properties, and combinations of these.
You may compare several strategies.

### 5. Define explanation quality

Choose evaluation criteria such as fidelity to the prediction, compactness,
stability under small changes to the data, and ease of interpretation. One
possible test removes the elements cited by an explanation and measures
how the prediction changes.

### 6. Run an initial experiment

For a set of predictions, measure prediction quality, explanation fidelity
and size, computation cost, and stability under small data changes.
Look for trade-offs. A larger explanation can preserve more of the model's
reasoning and be harder to interpret. A short one can be easy to read and
omit important evidence.

### 7. Vary graph structure

Repeat the experiments on graphs of different sizes, densities, community
structures, numbers of alternative paths, noise levels, or local neighborhood
complexity. Measure how the changes affect explanations. Evidence from a
small number of paths may be clear, and become less informative if many
similar paths appear.

### 8. Investigate how to guide explanation construction

Use the preceding results to identify which graph characteristics enable or
impede useful explanations. Consider when short paths or immediate neighbors
suffice, when a subgraph is too large, how noise affects fidelity, and how
fidelity, compactness, and readability interact. You can propose a rule or
method to select evidence automatically and evaluate it experimentally.

### Questions to answer

- Which graph information is most useful for explaining a prediction?
- Under what conditions is a faithful explanation comprehensible?
- How does graph structure affect explanation quality?
- What trade-off can be made among fidelity, compactness, and computation cost?
- Can a method automatically guide explanation construction?

## General project instructions

Study a NoSQL database problem and propose an approach. You may develop a
new method or adapt an existing one. Evaluate it experimentally to show
what it contributes, when it works, and where its limits lie.

### Expected workflow

1. Define the problem and formulate a research question.
2. Review related work to understand the existing approaches and their limits.
3. Design a solution or adapt and improve a suitable method.
4. Define an experimental protocol.
5. Implement the approach and the components needed to evaluate it.
6. Compare against one or more relevant baselines where possible.
7. Analyze the observations and explain the study's limitations.

### Related work and proposed approach

Keep the review proportional to the project. Explain the principles,
assumptions, advantages, and limitations of relevant existing methods.
Describe how the proposed approach works, how it addresses the problem,
and what changes it introduces. For an adaptation, explain what you retain,
adapt, or improve, and why.

### Experimental protocol and analysis

Describe and justify the protocol before presenting results. Include the
data and how to obtain it, the queries or workloads or scenarios, the
variables and controls, the metrics and baselines, and the execution
conditions and repetitions where relevant. If direct comparison is
impossible, explain why and define a suitable evaluation.

Interpret the results. Explain when the approach works or fails, which
parameters affect the observations, how the results bear on the original
hypothesis, and what the study cannot establish. A carefully evaluated
approach can make a contribution even when it falls short of a baseline.

### Use of AI tools

Generative AI tools are allowed, including as components of the proposed
approach. Declare their use in the report.

- Identify the tools and their roles, such as ideation, design, programming,
  explanation, correction, and generation.
- Say which AI-produced elements were retained, modified, or rejected.
- If AI is part of the solution, describe the pipeline, including its stages,
  inputs and outputs, instructions, checks, and acceptance criteria.
- A one-shot request alone is insufficient as a developed approach.
- Be prepared to explain and justify how every part of the approach works,
  including AI components.

### Deliverables

Each group must submit one email by December 18 containing:

1. A two-column research article of at least six pages covering the problem,
   related work, approach, protocol, results, analysis, and limitations.
2. The source code for the developed or adapted approach.
3. Experiment code, including scripts to run, measure, and analyze the results.
4. The data, or exact instructions for obtaining it, and everything needed
   to reproduce the experiments.

### Assessment

The main criteria are the suitability of the approach and the quality of
its experimental evaluation. The assessment considers the precision of the
problem statement, the review and justification of the approach, the clarity
of the design, reproducibility, interpretation and limitations, and
transparency about AI use. The central question is what the approach adds,
under what conditions it succeeds or fails, and why.
