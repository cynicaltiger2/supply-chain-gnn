# Supply Chain GNN Resilience Simulation

A real-time interactive simulation of a 4-tier supply chain graph where a Graph Neural Network (GNN) runs message passing to predict network resilience.

---

## What it does

- Models a supply chain as a directed graph: Suppliers → Manufacturers → Distributors → Retailers (12 nodes, 16 edges)
- Runs GNN message passing each animation frame to propagate health signals across the graph
- Classifies the network as **Resilient** or **Not Resilient** using a linear classifier over 6 graph-level features
- Lets you disrupt nodes, watch cascading failures, and observe real-time recovery

---

## Graph structure

| Tier | Nodes | Count |
|------|-------|-------|
| Suppliers | Raw A, Raw B, Raw C | 3 |
| Manufacturers | Factory 1, Factory 2 | 2 |
| Distributors | Hub N, Hub S, Hub E | 3 |
| Retailers | Store A, Store B, Store C, Store D | 4 |

---

## Mathematics

### GNN message passing

    m(u→v) = h_u * (1 − 0.92 * d_u)     forward signal, gated by disruption
    m(v→u) = 0.25 * h_v                  backward demand signal

    agg_v  = mean of all incoming messages

    e_v(t+1) = 0.6 * e_v(t) + 0.4 * ReLU(agg_v)

### Health dynamics

    Disrupted:  h_v(t+1) = max(0.04, h_v(t) − 0.018)
    Healthy:    h_v(t+1) = min(1.0,  h_v(t) + 0.006 + e_v(t) * 0.003)

### Edge flow

    f_e = min(h_src, h_dst)
    active if f_e > 0.08

### Resilience classifier features

The classifier extracts 6 scalar features from the graph after each GNN step:

**f1 — avgHealth** (mean pooling over all nodes)

    f1 = (1 / |V|) * Σ h_v for all v in V

Average health across all 12 nodes. Gives a global picture of network state.
Weight 0.30 — highest weight because it captures the broadest signal.

**f2 — activeRatio** (edge activation fraction)

    f2 = |{ e : f_e > 0.08 }| / |E|

Fraction of the 16 edges still carrying meaningful flow.
Weight 0.20 — edges going dark is an early warning sign of cascading failure.

**f3 — critHealth** (mean pooling over critical tier only)

    f3 = (1 / |V_c|) * Σ h_v for all v in V_c
    V_c = manufacturers + distributors (5 nodes)

Average health of the middle tiers only. These nodes are structural bottlenecks
— if they fail, both upstream and downstream are cut off simultaneously.
Weight 0.25 — second highest because mid-tier failure is the most dangerous failure mode.

**f4 — bottleneck** (min pooling over critical tier)

    f4 = min(h_v) for all v in V_c

The single weakest node among manufacturers and distributors.
Min pooling captures the worst-case constraint — a chain is only as strong
as its weakest critical link.
Weight 0.15 — lower than critHealth because it is more volatile (one bad node
dominates), but still important for catching single points of failure.

**f5 — avgEmb** (mean pooling over all embeddings)

    f5 = (1 / |V|) * Σ e_v for all v in V

Average GNN embedding across all nodes. Embeddings encode how much
neighbourhood information is intact — a node with high embedding is well
connected to healthy neighbours. When embeddings collapse, the graph has
lost its structural coherence even if raw health scores look okay.
Weight 0.10 — lowest positive weight, acts as a leading indicator
before health scores visibly degrade.

**f6 — disruptRatio** (disruption prevalence)

    f6 = |{ v : d_v = 1 }| / |V|

Fraction of nodes currently in a disrupted state.
This is the only negatively weighted feature — more disruptions directly
subtract from the score.
Weight −0.40 — strongest single weight in the model because disruptions
are the direct cause of failure, not just a symptom.

### Final classifier score

    score = 0.30*f1 + 0.20*f2 + 0.25*f3 + 0.15*f4 + 0.10*f5 − 0.40*f6

    score >= 0.55 → RESILIENT
    score <  0.55 → NOT RESILIENT

    confidence = clamp(|score − 0.5| * 2 + 0.5, 0.50, 0.99)

Confidence maps the margin from the decision boundary (0.5) to a percentage.
Margin of 0 → 50% confidence. Margin of 0.25 or more → 99% confidence.

### Bézier particle motion

    P(t) = (1−t)²·P0 + 2(1−t)t·P1 + t²·P2
    t = animFrame * 0.006 * (flow + 0.2) mod 1

---

## Epistemology

### Distributed epistemology
Knowledge is not held by any single node — it is a property of the network. A factory node does not know it is failing; the graph knows, through message passing. This mirrors Leibniz's relational ontology: the identity of a thing is constituted by its relations, not its intrinsic properties alone.

### Coherentism
The embedding update is coherentist in structure. A node's state is justified not by checking against external ground truth, but by achieving consistency with its neighbours. The risk is that the system can be globally wrong but internally consistent — a fragile network can appear healthy if all nodes are uniformly degraded together.

### Model-based reasoning
The simulation sits three levels removed from reality: the real supply chain → the graph abstraction → the GNN inference → the classifier verdict. The epistemological danger is mistaking the model for the world, which is precisely how real supply chain risk models failed during COVID-19.

### Inductivism vs structural realism
The classifier weights are inductivist — encoding observed correlations fixed by domain knowledge. The GNN message passing is structurally realist — claiming the graph topology captures something genuinely true about how supply chains fail. These two commitments sit in tension throughout.

### Performativity
The resilience verdict is a performative speech act. If a supply chain manager sees "Not Resilient" and diversifies suppliers in response, the prediction is falsified by the action it triggered. This reflexivity distinguishes social epistemology from natural science epistemology fundamentally.

### The Humean limit
The simulation has no causal model. It can tell you a network is degrading but not why. A proper epistemological upgrade would move toward Pearl's do-calculus, where counterfactual questions become answerable: what would have happened had we added a second supplier for Factory 1?

### Pragmatism
The deepest commitment in the system is pragmatist in the tradition of Peirce and Dewey. The simulation is valuable not because it is true in a correspondence sense, but because acting on it produces better outcomes than not acting on it — the quiet foundation of most applied machine learning.

---

## Tech stack

- React + TypeScript
- Tailwind CSS
- Canvas API (no external graph or ML libraries)

---

## Built with

Claude Sonnet 4.6 — March 2026
