# Chapter 2: Background and Literature Review

## 2.1 Overview

To understand Automated Function Prediction (AFP) and why Gene Ontology (GO) term representations matter, it helps to review the basic terminology from two domains: biology and machine learning. This section introduces the biological concepts, sequence comparison tools, and GO conventions first, followed by the machine learning problem setup, representation ideas, and evaluation metrics used throughout this thesis.

### 2.1.1 Biology

Bioinformatics focuses on developing computational methods to analyze and interpret biological data. Among biological macromolecules, proteins are the main building blocks of cellular structure and biochemical activity [7], [8].

A protein is a large molecule built from up to twenty standard organic molecules called amino acids. Every amino acid has an amino group (−NH~2~), a carboxyl group (−COOH), a central carbon atom, and a side chain that determines its chemical behavior. Amino acids join together through chemical connections called peptide bonds. During peptide bond formation, a water molecule (H~2~O) is removed from the joining groups. Because an amino acid inside a protein chain loses its free acidic and basic ends, it is technically called an amino acid residue. A short chain of amino acids is called a peptide, while a long chain is called a polypeptide, which in practice often refers to a protein. Protein length varies widely, ranging from a few dozen to several thousand amino acid residues.

A core principle in molecular biology is that a protein's amino acid sequence dictates its 3D structure, and its structure dictates its biological functionality [9]. Protein structure is usually described at four levels. Primary structure views the protein simply as its linear chain of amino acid residues, represented in bioinformatics as a character string using standard single-letter amino acid codes. Secondary structure looks at regular, locally folded patterns held together by hydrogen bonds along the backbone, mainly α-helices and β-sheets connected by loops. Tertiary structure views the complete 3D fold of the entire polypeptide chain rather than isolated local patterns. This level is especially important because the overall 3D shape determines how the protein binds and interacts with other molecules. Quaternary structure views a protein as a larger complex made of multiple folded tertiary chains; only some proteins have a quaternary structure, while others function as a single chain.

Even with the exact same primary sequence, a protein is not completely rigid. Its 3D shape (called its conformation) can shift slightly over time, and many proteins contain both ordered regions and flexible, disordered regions. Distinct proteins can also adopt very similar 3D shapes (called folds) even when their sequences differ substantially. Still, proteins are mainly distinguished by differences in their amino acid sequences.

Proteins are synthesized through gene expression, the process in which information in a gene is used to produce new gene products (either RNA or protein). The molecular regulators controlling gene expression are often organized into a directed regulatory network called a Gene Regulatory Network (GRN). Inside a protein's sequence and structure, biologists also examine two recurring functional units: protein domains and protein sequence motifs. A protein domain is a self-stabilizing region of a protein whose 3D fold is independent from the rest of the polypeptide's conformation. One protein can contain several domains, and the same domain can appear across many different proteins. A protein sequence motif, by contrast, is a short, recurring sequence pattern of amino acids (or nucleotides) that is linked to a biological function. While a sequence motif focuses on an observed linear pattern and a protein domain focuses on an independent 3D folding unit, the two are closely related because both contribute to function, and a motif often sits inside a domain. However, statistical frequency alone is not enough to establish a functional motif; experimental validation is generally needed to confirm that a conserved pattern plays a consistent biological role.

When several proteins share a common evolutionary ancestor, they belong to the same protein family and are said to be homologous. Because homologous proteins evolved from the same ancestor, they often share strong similarities in their sequence motifs, domains, 3D structures, and biological functions.

Proteins perform a wide range of biological roles inside living organisms, including structural support, enzymatic catalysis, molecular transport, immune defense, hormonal signaling, muscle contraction, nutrient storage, and gene regulation [7], [8]. What "protein function" means also depends on perspective: biochemically, it refers to specific molecular activities, whereas in functional genomics it refers to broader biological processes. One protein can play several roles in different parts of the cell, and because its 3D shape and binding partners depend on the local environment, identical sequences can occasionally behave differently across cellular contexts or species [8], [10]. Most cellular activities also rely on proteins physically binding to one another via Protein-Protein Interactions (PPIs), driven by electrostatic forces, hydrogen bonding, and hydrophobic effects. Like gene regulation, PPIs are commonly represented as a network graph [11].

Comparing an unknown protein against proteins with known functions is a central technique in classical bioinformatics. Sequence alignment places two or more sequences side by side to locate regions of similarity, closely related to the edit distance problem of counting how many insertions, deletions, and substitutions separate two strings. Matching regions point to shared ancestry and function, while mismatches reflect evolutionary mutations. Sequence alignment methods are commonly grouped by sequence count and comparison scope. Pairwise alignment compares two sequences directly, whereas multiple sequence alignment (MSA) compares three or more sequences together (typically built from multiple pairwise steps) to locate conserved patterns across a protein family. Global alignment (such as Needleman-Wunsch [12]) aligns sequences from start to finish by inserting gaps, which suits sequences of similar length and high overall similarity. Local alignment (such as Smith-Waterman [13], FASTA [14], and BLAST [15]) searches for highly conserved local regions inside sequences that may otherwise differ widely in length or composition, and is generally preferred for database searches.

Alignment tools also differ by computational approach: dynamic programming checks all valid alignments to guarantee a formally optimal solution, heuristic algorithms trade strict optimality for speed, and probabilistic methods (such as profile Hidden Markov Models) estimate the probability that sequences belong to the same family. Historically, the FASTA suite [14] popularized fast heuristic sequence searching and gave its name to the widely used FASTA text format for storing biological sequences as single-letter strings. In practice, BLAST (Basic Local Alignment Search Tool) [15], [16] and faster modern tools like DIAMOND [17] have largely replaced the FASTA program for searching large databases. Alongside string-based comparison, structural alignment measures similarity directly across 3D structures, helping biologists detect functional similarity even when primary sequences have diverged heavily.

Because free-text descriptions of protein function vary across labs and papers, biologists first published the Gene Ontology (GO) in 2000 as a universal, computer-readable vocabulary [2], [3]. As of the 2023 GO knowledgebase release used in CAFA5, GO comprised over 43,000 formal concepts [3] arranged as a Directed Acyclic Graph (DAG), where each node is a unique GO term and each directed edge is a formal GO relation. GO is split into three subontologies (also called aspects), each with its own root node: Molecular Function (MF), which describes molecular-level activities performed by individual gene products (such as ATP binding or kinase activity); Biological Process (BP), which describes broader pathways made up of multiple molecular activities (such as mitotic cell cycle); and Cellular Component (CC), which describes the cellular location or complex where an activity takes place (such as mitochondrion). Benchmarks like CAFA evaluate MF, BP, and CC separately, though the full GO graph also includes cross-ontology relations such as *occurs_in* and *part_of* linking activities to processes and locations [3].

A GO annotation records the latest biological understanding linking a gene product to one or more GO terms, along with evidence codes indicating how the link was established. In CAFA benchmarks, these include the six standard experimental codes (EXP, IDA, IPI, IMP, IGI, and IEP), the five high-throughput experimental codes included since CAFA4 (HTP, HDA, HMP, HGI, and HEP), and the curated statement codes TAS (Traceable Author Statement) and IC (Inferred by Curator, distinct from Information Content in Section 2.1.2). Alongside standard pairwise annotations, the GO Consortium also supports the GO-CAM (Gene Ontology Causal Activity Modeling) standard for modeling causal biological pathways [3]. Each GO term record stores structured fields: a unique accession ID (such as GO:0005739), name, subontology, synonyms, alternative IDs, textual definition, comments, history, subsets, and relationships to other terms.

The edges linking GO terms are formally defined in the Relation Ontology (RO). One of the most common relations is *is_a*, which represents a subtype link: if term *A* *is_a* term *B* (for example, *mitotic cell cycle* *is_a* *cell cycle*), then any protein performing *A* is guaranteed to perform *B*, while performing *B* does not guarantee *A*. Another common relation is *part_of*, which expresses a necessary part-whole link: in GO semantics, if term *C* is *part_of* term *D* (for example, *mitochondrial inner membrane* is *part_of* *mitochondrion*), then whenever *C* exists it is necessarily part of *D*, so annotating *C* guarantees association with *D*, while *D* does not automatically guarantee *C* [3]. Regulatory relations (*regulates*, *positively_regulates*, and *negatively_regulates*) record how one process modulates another. GO relations also support logical relation interpretation through composition rules: for instance, if *A* *is_a* *B* and *B* is *part_of* *C*, it can be logically inferred that *A* is *part_of* *C*. This hierarchy gives rise to the True Path Rule: whenever a protein is annotated with a specific child GO term, it must also be annotated with all of that term's ancestor terms up to the root [2], [18].

### 2.1.2 Machine Learning

In machine learning terms, Automated Function Prediction (AFP) is a large-scale hierarchical multi-label classification problem [8], [18], [19]. Given a training dataset $\mathcal{D} = \{(p_1, T_1), (p_2, T_2), \dots, (p_N, T_N)\}$, where each protein *p*~*i*~ has an amino acid sequence *s*~*i*~ and a set of verified GO terms $T_i \subset \mathcal{O}$, the goal is to predict a probability vector $\hat{y} \in [0, 1]^{|\mathcal{O}|}$ over all candidate GO terms for an unseen protein. Three properties make AFP much harder than ordinary multi-class classification. A single protein often carries out several functions at once, making the output multi-label [19]. The labels are also coupled under the True Path Rule, so a child term should not receive a higher predicted score than its parent [20]. In addition, the label distribution is severely imbalanced and long-tailed: a small set of broad GO terms annotate thousands of proteins, whereas many specific GO terms have very few (e.g., fewer than 100) experimentally annotated proteins [21]. Under this skew, standard classifiers learn frequent terms easily but struggle on rare, specific functions.

Machine learning models require numerical input, so raw biological data must be turned into numbers first. That numerical form is called a representation [22]. In AFP, this applies on both sides: a protein representation for the input sequence, and a GO term representation for the output labels. Historically, building representations has followed two main paths. In feature extraction (also called feature engineering) [22], domain experts manually design numerical features from sequences, such as amino acid frequencies, *k*-mer counts, physicochemical properties, evolutionary Position-Specific Scoring Matrices (PSSMs), or InterPro domain indicators [23]. Manual features are easy to interpret, but they take substantial domain effort to construct and can miss subtle nonlinear sequence patterns [23], [24]. In representation learning (or feature learning), a neural network learns how to map raw data into dense numerical vectors (embeddings) automatically through backpropagation, replacing manual feature design [22].

A major practical limit for supervised deep learning in bioinformatics is the shortage of experimentally annotated proteins compared to the hundreds of millions of raw sequences in UniProt [1]. Self-supervised learning addresses this shortage by training a model on unlabeled data with a pretext task, meaning an auxiliary task whose labels come directly from the raw data itself. The internal features learned while solving this pretext task are then reused for downstream prediction. On the protein side, Protein Language Models (PLMs) [25], [26], [27] train Transformers on massive unlabeled sequence databases via self-supervised language modeling objectives (such as Masked Language Modeling, MLM) to capture evolutionary and structural signals without requiring functional labels. On the GO label side, unsupervised and self-supervised objectives are similarly applied to build GO term embeddings, including predicting a term's ancestors and subontology from its ID [28], encoding GO definitions with a pre-trained biomedical language model such as PubMedBERT [29], or adapting distributional matrix factorization via Positive Pointwise Mutual Information (PPMI) and Singular Value Decomposition (SVD) [30], [31] to empirical annotation co-occurrence.

Different deep learning architectures suit different aspects of biological data [32], [33]. Multilayer Perceptrons (MLPs) stack fully connected layers and are often used on top of pre-computed features. One-dimensional Convolutional Neural Networks (1D-CNNs) slide learnable filters of varying window lengths along a one-hot encoded sequence; because each filter responds strongly to local subsequence patterns, multi-scale 1D-CNNs are well suited for detecting conserved protein sequence motifs [5]. Recurrent Neural Networks (RNNs) such as Long Short-Term Memory (LSTM) networks read sequences one step at a time, though they are slower to parallelize and harder to scale on long chains [32]. Transformers [34] rely on self-attention to capture pairwise interactions across all positions at once, powering both Protein Language Models (ESM-2 [27], ProtTrans [26]) and biomedical text encoders (PubMedBERT [29]).

For relational biological data, Graph Neural Networks (GNNs) such as Graph Convolutional Networks (GCNs) operate directly on graphs like residue contact maps, PPI networks, or the GO DAG [35], [36], [37]. A related technique used in this thesis is Graph Laplacian regularization, which builds a similarity graph from label embeddings and encourages the classifier weights of semantically related GO terms to stay close to one another without compressing the classifier into a low-dimensional subspace.

In most standard deep learning AFP models, including DeepGOPlus [5], GO terms are treated as independent output units in a final dense layer ($W \in \mathbb{R}^{C \times d_{\text{in}}}$, where $C = |\mathcal{O}|$ is the number of target GO terms and $d_{\text{in}}$ is the protein feature dimension). With independent outputs, the model has no prior knowledge that two GO terms share an ancestor, describe closely related biochemical activities, or routinely appear on the same proteins; every class must learn its weights from scratch. GO term representations supply this missing label structure by giving each term *i* a dense vector $e_i \in \mathbb{R}^{d}$ [28], [35], [38]. However, the way label embeddings are integrated into the output layer can influence predictive performance as strongly as the choice of embedding itself. A common approach replaces the full dense layer with a factorized bilinear projection $W_{\text{eff}} = E P^\top$. When the embedding size *d* is much smaller than the number of GO terms and protein features ($d \ll \min(C, d_{\text{in}})$), this factorization caps the classifier rank at $\text{rank}(W_{\text{eff}}) \le d$, which can hurt performance on frequent GO terms. Examining both the embedding source and this rank bottleneck is the central topic of this thesis.

To evaluate AFP models fairly, the field follows the Critical Assessment of Functional Annotation (CAFA) benchmark protocol [18], [39], [40], which uses time-delayed train/test splits and evaluates MF and BP—and, starting from CAFA2, CC—separately. Standard protein-centric CAFA metrics include *F*~max~, *S*~min~, and AUPR. *F*~max~ is the maximum harmonic mean of average precision pr(*τ*) and recall rc(*τ*) over decision thresholds *τ* ∈ [0, 1]:
$$F_{\max} = \max_{\tau} \left\{ \frac{2 \cdot \text{pr}(\tau) \cdot \text{rc}(\tau)}{\text{pr}(\tau) + \text{rc}(\tau)} \right\}$$
*S*~min~ (minimum semantic distance) [41] weights each GO term by its conditional Information Content (IC, also termed information accretion), penalizing errors on specific child terms more heavily than errors on broad root terms (lower is better):
$$S_{\min} = \min_{\tau} \sqrt{\text{ru}(\tau)^2 + \text{mi}(\tau)^2}$$
where ru(*τ*) (remaining uncertainty) is the average conditional Information Content of missed true terms and mi(*τ*) (misinformation) is the average conditional Information Content of false-positive predictions at threshold *τ*. AUPR (Area Under the Precision-Recall Curve), commonly reported alongside *F*~max~ in AFP benchmarks [42], summarizes threshold-independent precision-recall performance under class imbalance. Along with protein-centric metrics, term-centric (class-centric) evaluation is equally important. Because protein-centric *F*~max~ is heavily driven by frequent GO terms that appear on thousands of proteins, measuring macro-averaged class AUROC across evaluated test GO terms—and specifically isolating rare classes [21], [39] (terms with fewer than 100 training proteins in this study)—is necessary to tell whether semantic GO representations help on scarce labels.

## 2.2 Literature Review

Over the last several decades, protein function prediction has moved through several clear stages as sequence databases grew and machine learning tools matured [24], [33]. This section traces that history before looking closely at GO term representation strategies.

### 2.2.1 From Wet-Lab Experiments to Homology-Based Approaches

Early molecular biology determined protein functions purely through manual wet-lab experiments, such as biochemical assays, crystallography, and genetic perturbation studies [24]. Although wet-lab verification remains the gold standard, it cannot keep pace with modern genome sequencing, leaving the vast majority of public protein sequences in UniProtKB without experimental annotations [1].

To narrow this gap, the first generation of computational AFP tools relied on homology-based transfer: searching an unknown sequence against a database of experimentally annotated proteins and copying GO annotations from its closest matches [23]. Alignment algorithms such as Needleman-Wunsch [12], Smith-Waterman [13], FASTA [14], BLAST [15], Position-Specific Iterated BLAST (PSI-BLAST) [16], and faster high-throughput tools like DIAMOND [17] enabled alignment-based systems such as GOtcha [43] (which aggregates BLAST E-values across the GO hierarchy) and GoFDR [44] (which scores query proteins using functionally discriminating residues derived from PSI-BLAST alignments) to transfer annotations from homologous sequences.

Homology transfer is straightforward and very accurate whenever close homologs exist in the database. However, it faces two well-known limitations. Accuracy drops off sharply in the "twilight zone" (around 20% to 35% sequence identity and below), where two proteins can still share a similar 3D fold and function even though their sequences look quite different [45]. Homology transfer also fails completely when a query protein has no annotated homolog in the database at all [33].

### 2.2.2 Shallow Machine Learning and Early Hierarchical Classifiers

To handle proteins without close homologs, researchers in the 2000s and 2010s turned to shallow machine learning models trained on manually extracted sequence features [23], [24]. For instance, FFPred 3 [46] extracted biophysical descriptors, localization signals, and predicted secondary structure traits and trained Support Vector Machines (SVMs) across all three GO subontologies. Ensemble frameworks later pushed feature-based models to the top of CAFA leaderboards. GOLabeler [47] combined Naive frequency, BLAST k-Nearest Neighbors (BLAST-KNN), amino acid trigram (3-mer) logistic regression, InterPro domain features, and ProFET biophysical features inside a Learning-to-Rank (LTR) framework and ranked at the top of CAFA3 [40]. Its successors, NetGO [42], NetGO 2.0 [48], and NetGO 3.0 [49], extended that LTR ensemble by adding STRING PPI networks, biomedical text, and later protein language model features.

During the same period, researchers also pointed out that training independent binary classifiers for every GO term ignores label dependencies and can violate the True Path Rule. Early hierarchy-aware attempts included Barutcuoglu et al. [20], who connected independent SVM outputs inside a Bayesian network mirroring the GO DAG, and GOstruct (Sokolov and Ben-Hur) [50], which used structured-output SVMs to predict consistent GO subgraphs directly. Because structured graphical inference scales poorly as the label count grows, those early methods were limited to small subsets of GO (for example, 105 GO terms in [20]) and proved impractical for full-scale GO annotation [5], [50].

### 2.2.3 Deep Learning and Protein Language Models in AFP

As sequence repositories grew and GPUs became widely available, deep learning gradually replaced manual feature engineering in AFP [32], [33]. One of the earliest deep learning AFP systems, DeepGO (Kulmanov et al., 2018) [4], combined a 1D-CNN over amino acid trigram embeddings with PPI network embeddings. DeepGO built the GO hierarchy directly into the network: each GO term had dedicated fully connected classification layers, and internal parent nodes applied maximum-merge layers over their own output and those of their children to enforce the True Path Rule. Although this architecture enforces hierarchical consistency directly inside the network, it illustrates the scalability limitation noted in Chapter 1. Instantiating thousands of GO terms as individual neural layers became too complex and memory-heavy for hardware at the time, forcing DeepGO to restrict its output to roughly 2,000 frequent GO classes [4], [5].

To address that scalability bottleneck, the same authors proposed DeepGOPlus (Kulmanov and Hoehndorf, 2020) [5]. DeepGOPlus dropped both the trigram embedding layer and the rigid per-term hierarchical layers, replacing them with a flat multi-scale 1D-CNN (DeepGOCNN) over one-hot encoded sequences up to length 2,000, blended with DIAMOND sequence similarity scores (DiamondScore) and lightweight True Path post-processing. Removing the per-term neural hierarchy let DeepGOPlus scale cleanly to thousands of GO terms and annotate roughly 40 proteins per second on standard hardware while remaining competitive with top CAFA3 predictors [5]. Because DeepGOPlus relies solely on sequence, trains efficiently, and keeps a clean separation between its 1D-CNN feature extractor and its final linear classification layer, it serves as a suitable controlled baseline for studying GO term representations.

After DeepGOPlus, deep learning AFP research branched mainly into two tracks. On the structural and multimodal track, DeepGraphGO [36] applied GCNs to multispecies PPI graphs with InterPro features, while DeepFRI [37] applied GCNs to 3D residue contact graphs from experimental Protein Data Bank (PDB) and homology-modeled structures, and later models such as Struct2GO [51] extended graph-based function prediction to AlphaFold2-predicted structures [52]. On the sequence-modeling track, Transformer-based [34] self-supervised Protein Language Models (PLMs) such as ESM-1b [25], ProtTrans [26], and ESM-2 [27] showed that pre-training on tens to hundreds of millions of unlabeled sequences extracts strong evolutionary and structural signals directly from primary sequence [53], while ProteinBERT [54] combined sequence language modeling with GO annotation prediction during pre-training. Frameworks such as ATGO and ATGO+ (Zhu et al., 2022) [55] paired ESM-1b representations with triplet metric learning (and, in ATGO+, homology transfer), achieving clear gains across MF, BP, and CC [32], [55].

### 2.2.4 Gene Ontology Term Representation Strategies

While much of the AFP literature concentrates on stronger protein encoders, another important direction asks how to represent the GO terms themselves so that a classifier can share information across related biological functions. Based on what kind of GO information they use, existing strategies fall into five main groups.

Hierarchy- and ancestor-based methods derive GO term vectors directly from ancestral paths in the GO DAG. In TALE (Cao and Shen, 2021) [38], each GO term is encoded as a binary ancestor-indicator vector over a topologically sorted DAG and projected into a dense space aligned with Transformer protein features. Taking a self-supervised route, Anc2Vec (Edera et al., 2022) [28] trains a lightweight neural encoder on the entire GO ontology to reconstruct three structural properties for every non-root term: its full ancestor set, its subontology namespace, and its own identity. Because Anc2Vec depends only on the GO OBO ontology file, it produces complete structural embeddings even for rare GO terms that have very few annotated proteins.

Graph-based (DAG topology) methods treat GO as a general graph and model local or multi-hop neighborhoods. GO2Vec (Zhong et al., 2019) [56] applies random-walk node2vec embeddings to the GO graph, while DeepGOA (Zhou et al., 2019) [35] builds a weighted GO hierarchy graph combining DAG structure with parent-child annotation correlations and passes it through a GCN. More recently, PFresGO (Pan et al., 2023) [57] starts from Anc2Vec embeddings and refines them via cross-attention against ProtT5 residue representations.

Text- and knowledge-graph (KG)-based methods exploit the natural-language metadata attached to every GO term, including its canonical name, synonyms, and biochemical definition, which pure graph edges leave out. Earlier Word2Vec-based ontology embedders progressed from formal axioms alone in Onto2Vec [58] to combining formal axioms with natural-language metadata (labels, definitions, and synonyms) in OPA2Vec [59]. With biomedical Transformers trained from scratch on PubMed abstracts and full-text articles, such as PubMedBERT (Gu et al., 2022) [29], GO definitions can be encoded directly into dense semantic vectors. Systems such as OntoProtein (Zhang et al., 2022) [60] align protein embeddings with PubMedBERT-encoded GO definitions through contrastive pre-training, and ProtNote (Char et al., 2025) [61] matches protein vectors against free-text GO descriptions for zero-shot prediction.

Distributional co-occurrence methods ignore both ontology edges and text definitions, looking instead at which GO terms repeatedly annotate the same proteins in a dataset. GO terms that frequently annotate the same proteins often describe related biochemical pathways or cellular complexes, even across MF, BP, and CC. In natural language processing (NLP), Levy and Goldberg [30] and Levy, Goldberg, and Dagan [31] showed that factorizing a Positive Pointwise Mutual Information (PPMI) co-occurrence matrix with truncated SVD (*E* = *U*Σ^0.5^) yields dense embeddings competitive with neural skip-gram models. Applied to training protein-GO annotations, PPMI-SVD captures empirical co-annotation structure directly from data. One caveat is that because standard training annotations are propagated upward under the True Path Rule, empirical co-occurrence reflects both cross-term functional relationships and parent-child overlap introduced by the hierarchy.

Formal axiom and geometric methods go beyond *is_a* and *part_of* edges to use GO's Description Logic axioms in $\mathcal{EL}^{++}$ [21]. DeepGOZero (Kulmanov and Hoehndorf, 2022) [21] represents each GO term geometrically as an *n*-dimensional ball satisfying normalized $\mathcal{EL}^{++}$ constraints, supporting few-shot and zero-shot prediction. DeepGO-SE (Kulmanov et al., 2024) [62] builds on this idea by pairing ESM-2 features with an ensemble of geometric $\mathcal{EL}$ models to treat protein function prediction as checking logical entailment within a geometric ontology space. Table 2.1 summarizes these five representation families.

Table 2.1. Summary of Gene Ontology term representation families.

| GO Representation Strategy | Information Source Exploited | Representative Methods | Key Strengths | Main Limitations |
| :--- | :--- | :--- | :--- | :--- |
| Hierarchy / Ancestor-Based (Selected: Anc2Vec) | GO DAG ancestor sets, subontology membership, term identity | TALE [38], Anc2Vec [28] | Directly encodes True Path lineage; full coverage even for rare GO terms | Ignores textual definitions and cross-ontology co-annotations |
| Graph-Based (DAG) | Local and multi-hop GO graph edges | GO2Vec [56], DeepGOA [35], PFresGO [57] | Models neighborhood topology; fits GNNs and attention | Sparse leaf neighborhoods; potential GCN over-smoothing |
| Text / KG-Based (Selected: PubMedBERT) | GO textual definitions, names, synonyms, biomedical text | OPA2Vec [59], OntoProtein [60], PubMedBERT [29], ProtNote [61] | Captures biomedical meaning independent of training counts | Relies on text encoder quality; does not strictly enforce DAG edges |
| Distributional Co-occurrence (Selected: PPMI-SVD) | Empirical protein-GO co-annotation matrix in training set | PPMI-SVD [30], [31] | Captures real cross-ontology functional coupling from training data | Noisy when term counts are small (< 100); confounded by True Path propagation |
| Formal Axiom / Geometric | Formal ontology / $\mathcal{EL}^{++}$ Description Logic axioms | Onto2Vec [58], DeepGOZero [21], DeepGO-SE [62] | Mathematically grounded; supports zero-shot and few-shot reasoning | More complex training loss; relies on axiom completeness |

*Note: Three distinct families (Anc2Vec, PubMedBERT, and PPMI-SVD) are selected for controlled comparison in this thesis. Source: Author's taxonomy compiled from the reviewed AFP literature.*

### 2.2.5 Research Gap and Positioning of This Thesis

Reviewing the AFP literature highlights two practical gaps. First, most published studies modify many components at once: systems like TALE [38], DeepGOA [35], PFresGO [57], DeepGOZero [21], and DeepGO-SE [62] alter the protein encoder, auxiliary data sources (InterPro domains, PPI networks, or AlphaFold2 structures), dataset splits, bias initialization, and GO representation simultaneously. As a result, it is difficult to isolate how much of the reported gain comes specifically from the GO term representation itself. Second, the architectural trade-offs of output-head integration are rarely isolated directly. Replacing a dense classification layer with a low-rank bilinear projection ($W_{\text{eff}} = E P^\top$) is a common way to incorporate fixed label embeddings, yet its specific impact on frequent GO terms—separate from bias initialization or generic weight regularization—is seldom examined under controlled conditions.

This thesis addresses both gaps by holding the DeepGOPlus 1D-CNN sequence backbone [5] and CAFA5 evaluation pipeline [6] fixed while systematically comparing ontology-structure (Anc2Vec), textual-definition (PubMedBERT), and co-occurrence (PPMI-SVD) embeddings against matched Dense, Dense+Prior, and Random controls. After diagnosing why factorized rank-200 projection degrades frequent-term performance, this study evaluates a full-rank Semantic Graph Laplacian head (SemLap50) designed to preserve frequent-term capacity while supporting rare-term transfer.

## References (IEEE Format)

[1] The UniProt Consortium, "UniProt: the universal protein knowledgebase in 2023," *Nucleic Acids Research*, vol. 51, no. D1, pp. D523–D531, Jan. 2023.

[2] M. Ashburner *et al.*, "Gene Ontology: tool for the unification of biology," *Nature Genetics*, vol. 25, no. 1, pp. 25–29, May 2000.

[3] The Gene Ontology Consortium, S. A. Aleksander *et al.*, "The Gene Ontology knowledgebase in 2023," *Genetics*, vol. 224, no. 1, Art. no. iyad031, May 2023.

[4] M. Kulmanov, M. A. Khan, and R. Hoehndorf, "DeepGO: predicting protein functions from sequence and interactions using a deep ontology-aware classifier," *Bioinformatics*, vol. 34, no. 4, pp. 660–668, Feb. 2018.

[5] M. Kulmanov and R. Hoehndorf, "DeepGOPlus: improved protein function prediction from sequence," *Bioinformatics*, vol. 36, no. 2, pp. 422–429, Jan. 2020.

[6] I. Friedberg *et al.*, "CAFA 5 Protein Function Prediction," Kaggle, 2023. [Online]. Available: https://www.kaggle.com/competitions/cafa-5-protein-function-prediction

[7] B. Alberts, "The cell as a collection of protein machines: preparing the next generation of molecular biologists," *Cell*, vol. 92, no. 3, pp. 291–294, Feb. 1998.

[8] P. Radivojac, "A (not so) quick introduction to protein function prediction," Indiana Univ., Bloomington, IN, USA, Online Tutorial, Sep. 2013. [Online]. Available: https://www.biofunctionprediction.org/cafa-targets/Introduction_to_protein_prediction.pdf

[9] C. B. Anfinsen, "Principles that govern the folding of protein chains," *Science*, vol. 181, no. 4096, pp. 223–230, Jul. 1973.

[10] D. Lee, O. Redfern, and C. Orengo, "Predicting protein function from sequence and structure," *Nature Reviews Molecular Cell Biology*, vol. 8, no. 12, pp. 995–1005, Dec. 2007.

[11] R. Sharan, I. Ulitsky, and R. Shamir, "Network-based prediction of protein function," *Molecular Systems Biology*, vol. 3, no. 1, Art. no. 88, Mar. 2007.

[12] S. B. Needleman and C. D. Wunsch, "A general method applicable to the search for similarities in the amino acid sequence of two proteins," *Journal of Molecular Biology*, vol. 48, no. 3, pp. 443–453, Mar. 1970.

[13] T. F. Smith and M. S. Waterman, "Identification of common molecular subsequences," *Journal of Molecular Biology*, vol. 147, no. 1, pp. 195–197, Mar. 1981.

[14] W. R. Pearson and D. J. Lipman, "Improved tools for biological sequence comparison," *Proceedings of the National Academy of Sciences*, vol. 85, no. 8, pp. 2444–2448, Apr. 1988.

[15] S. F. Altschul, W. Gish, W. Miller, E. W. Myers, and D. J. Lipman, "Basic local alignment search tool," *Journal of Molecular Biology*, vol. 215, no. 3, pp. 403–410, Oct. 1990.

[16] S. F. Altschul *et al.*, "Gapped BLAST and PSI-BLAST: a new generation of protein database search programs," *Nucleic Acids Research*, vol. 25, no. 17, pp. 3389–3402, Sep. 1997.

[17] B. Buchfink, C. Xie, and D. H. Huson, "Fast and sensitive protein alignment using DIAMOND," *Nature Methods*, vol. 12, no. 1, pp. 59–60, Jan. 2015.

[18] P. Radivojac *et al.*, "A large-scale evaluation of computational protein function prediction," *Nature Methods*, vol. 10, no. 3, pp. 221–227, Mar. 2013.

[19] M.-L. Zhang and Z.-H. Zhou, "A review on multi-label learning algorithms," *IEEE Transactions on Knowledge and Data Engineering*, vol. 26, no. 8, pp. 1819–1837, Aug. 2014.

[20] Z. Barutcuoglu, R. E. Schapire, and O. G. Troyanskaya, "Hierarchical multi-label prediction of gene function," *Bioinformatics*, vol. 22, no. 7, pp. 830–836, Apr. 2006.

[21] M. Kulmanov and R. Hoehndorf, "DeepGOZero: improving protein function prediction from sequence and zero-shot learning based on ontology axioms," *Bioinformatics*, vol. 38, Suppl. 1, pp. i238–i245, Jul. 2022.

[22] Y. Bengio, A. Courville, and P. Vincent, "Representation learning: a review and new perspectives," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 35, no. 8, pp. 1798–1828, Aug. 2013.

[23] R. Bonetta and G. Valentino, "Machine learning techniques for protein function prediction," *Proteins: Structure, Function, and Bioinformatics*, vol. 88, no. 3, pp. 397–413, Mar. 2020.

[24] A. Shehu, D. Barbará, and K. Molloy, "A survey of computational methods for protein function prediction," in *Big Data Analytics in Genomics*, K.-C. Wong, Ed. Cham, Switzerland: Springer, 2016, pp. 225–298.

[25] A. Rives *et al.*, "Biological structure and function emerge from scaling unsupervised learning to 250 million protein sequences," *Proceedings of the National Academy of Sciences*, vol. 118, no. 15, Art. no. e2016239118, Apr. 2021.

[26] A. Elnaggar *et al.*, "ProtTrans: toward understanding the language of life through self-supervised learning," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 44, no. 10, pp. 7112–7127, Oct. 2022.

[27] Z. Lin *et al.*, "Evolutionary-scale prediction of atomic-level protein structure with a language model," *Science*, vol. 379, no. 6637, pp. 1123–1130, Mar. 2023.

[28] A. A. Edera, D. H. Milone, and G. Stegmayer, "Anc2vec: embedding Gene Ontology terms by preserving ancestors relationships," *Briefings in Bioinformatics*, vol. 23, no. 2, Art. no. bbac003, Mar. 2022.

[29] Y. Gu *et al.*, "Domain-specific language model pretraining for biomedical natural language processing," *ACM Transactions on Computing for Healthcare*, vol. 3, no. 1, Art. no. 2, pp. 1–23, Jan. 2022.

[30] O. Levy and Y. Goldberg, "Neural word embedding as implicit matrix factorization," in *Proc. Adv. Neural Inf. Process. Syst. (NIPS)*, vol. 27, Dec. 2014, pp. 2177–2185.

[31] O. Levy, Y. Goldberg, and I. Dagan, "Improving distributional similarity with lessons learned from word embeddings," *Transactions of the Association for Computational Linguistics*, vol. 3, pp. 211–225, May 2015.

[32] F. Boadu, A. Lee, and J. Cheng, "Deep learning methods for protein function prediction," *Proteomics*, vol. 25, no. 1–2, Art. no. e2300471, Jan. 2025.

[33] M. Wang, Z. Nie, Y. He, A. V. Vasilakos, Q. Cheng, and Z. Ren, "Deep learning methods for protein representation and function prediction: a comprehensive overview," *Engineering Applications of Artificial Intelligence*, vol. 155, Art. no. 110977, Sep. 2025.

[34] A. Vaswani *et al.*, "Attention is all you need," in *Proc. Adv. Neural Inf. Process. Syst. (NIPS)*, vol. 30, Dec. 2017, pp. 5998–6008.

[35] G. Zhou, J. Wang, X. Zhang, and G. Yu, "DeepGOA: predicting Gene Ontology annotations of proteins via graph convolutional network," in *Proc. IEEE Int. Conf. Bioinformatics and Biomedicine (BIBM)*, San Diego, CA, USA, Nov. 2019, pp. 1836–1841.

[36] R. You, S. Yao, H. Mamitsuka, and S. Zhu, "DeepGraphGO: graph neural network for large-scale, multispecies protein function prediction," *Bioinformatics*, vol. 37, Suppl. 1, pp. i262–i271, Jul. 2021.

[37] V. Gligorijević *et al.*, "Structure-based protein function prediction using graph convolutional networks," *Nature Communications*, vol. 12, no. 1, Art. no. 3168, May 2021.

[38] Y. Cao and Y. Shen, "TALE: Transformer-based protein function annotation with joint sequence–label embedding," *Bioinformatics*, vol. 37, no. 18, pp. 2825–2833, Sep. 2021.

[39] Y. Jiang *et al.*, "An expanded evaluation of protein function prediction methods shows an improvement in accuracy," *Genome Biology*, vol. 17, no. 1, Art. no. 184, Sep. 2016.

[40] N. Zhou *et al.*, "The CAFA challenge reports improved protein function prediction and new functional annotations for hundreds of genes through experimental screens," *Genome Biology*, vol. 20, no. 1, Art. no. 244, Nov. 2019.

[41] W. T. Clark and P. Radivojac, "Information-theoretic evaluation of predicted ontological annotations," *Bioinformatics*, vol. 29, no. 13, pp. i53–i61, Jul. 2013.

[42] R. You *et al.*, "NetGO: improving large-scale protein function prediction with massive network information," *Nucleic Acids Research*, vol. 47, no. W1, pp. W379–W387, Jul. 2019.

[43] D. M. A. Martin, M. Berriman, and G. J. Barton, "GOtcha: a new method for prediction of protein function assessed by the annotation of seven genomes," *BMC Bioinformatics*, vol. 5, Art. no. 178, Nov. 2004.

[44] Q. Gong, W. Ning, and W. Tian, "GoFDR: a sequence alignment based method for predicting protein functions," *Methods*, vol. 93, pp. 3–14, Jan. 2016.

[45] B. Rost, "Twilight zone of protein sequence alignments," *Protein Engineering*, vol. 12, no. 2, pp. 85–94, Feb. 1999.

[46] D. Cozzetto, F. Minneci, H. Currant, and D. T. Jones, "FFPred 3: feature-based function prediction for all Gene Ontology domains," *Scientific Reports*, vol. 6, Art. no. 31865, Aug. 2016.

[47] R. You, Z. Zhang, Y. Xiong, F. Sun, H. Mamitsuka, and S. Zhu, "GOLabeler: improving sequence-based large-scale protein function prediction by learning to rank," *Bioinformatics*, vol. 34, no. 14, pp. 2465–2473, Jul. 2018.

[48] S. Yao, R. You, S. Wang, Y. Xiong, X. Huang, and S. Zhu, "NetGO 2.0: improving large-scale protein function prediction with massive sequence, text, domain, family and network information," *Nucleic Acids Research*, vol. 49, no. W1, pp. W469–W475, Jul. 2021.

[49] S. Wang, R. You, Y. Liu, Y. Xiong, and S. Zhu, "NetGO 3.0: protein language model improves large-scale functional annotations," *Genomics, Proteomics & Bioinformatics*, vol. 21, no. 2, pp. 349–358, Apr. 2023.

[50] A. Sokolov and A. Ben-Hur, "Hierarchical classification of Gene Ontology terms using the GOstruct method," *Journal of Bioinformatics and Computational Biology*, vol. 8, no. 2, pp. 357–376, Apr. 2010.

[51] P. Jiao, B. Wang, X. Wang, B. Liu, Y. Wang, and J. Li, "Struct2GO: protein function prediction based on graph pooling algorithm and AlphaFold2 structure information," *Bioinformatics*, vol. 39, no. 10, Art. no. btad637, Oct. 2023.

[52] J. Jumper *et al.*, "Highly accurate protein structure prediction with AlphaFold," *Nature*, vol. 596, no. 7873, pp. 583–589, Aug. 2021.

[53] S. Unsal, H. Atas, M. Albayrak, K. Turhan, A. C. Acar, and T. Doğan, "Learning functional properties of proteins with language models," *Nature Machine Intelligence*, vol. 4, no. 3, pp. 227–245, Mar. 2022.

[54] N. Brandes, D. Ofer, Y. Peleg, N. Rappoport, and M. Linial, "ProteinBERT: a universal deep-learning model of protein sequence and function," *Bioinformatics*, vol. 38, no. 8, pp. 2102–2110, Apr. 2022.

[55] Y.-H. Zhu, C. Zhang, D.-J. Yu, and Y. Zhang, "Integrating unsupervised language model with triplet neural networks for protein Gene Ontology prediction," *PLOS Computational Biology*, vol. 18, no. 12, Art. no. e1010793, Dec. 2022.

[56] X. Zhong, R. Kaalia, and J. C. Rajapakse, "GO2Vec: transforming GO terms and proteins to vector representations via graph embeddings," *BMC Genomics*, vol. 20, Suppl. 9, Art. no. 918, Dec. 2019.

[57] T. Pan *et al.*, "PFresGO: an attention mechanism-based deep-learning approach for protein annotation by integrating Gene Ontology inter-relationships," *Bioinformatics*, vol. 39, no. 3, Art. no. btad094, Mar. 2023.

[58] F. Z. Smaili, X. Gao, and R. Hoehndorf, "Onto2Vec: joint vector-based representation of biological entities and their ontology-based annotations," *Bioinformatics*, vol. 34, no. 13, pp. i52–i60, Jul. 2018.

[59] F. Z. Smaili, X. Gao, and R. Hoehndorf, "OPA2Vec: combining formal and informal content of biomedical ontologies to improve similarity-based prediction," *Bioinformatics*, vol. 35, no. 12, pp. 2133–2140, Jun. 2019.

[60] N. Zhang *et al.*, "OntoProtein: protein pretraining with Gene Ontology embedding," in *Proc. Int. Conf. Learning Representations (ICLR)*, Virtual Event, Apr. 2022.

[61] S. Char, N. Corley, S. Alamdari, K. K. Yang, and A. P. Amini, "ProtNote: a multimodal method for protein–function annotation," *Bioinformatics*, vol. 41, no. 5, Art. no. btaf170, May 2025.

[62] M. Kulmanov, F. J. Guzmán-Vega, P. Duek Roggli, L. Lane, S. T. Arold, and R. Hoehndorf, "Protein function prediction as approximate semantic entailment," *Nature Machine Intelligence*, vol. 6, no. 2, pp. 220–228, Feb. 2024.

[63] D. P. Kingma and J. Ba, "Adam: a method for stochastic optimization," in *Proc. Int. Conf. Learning Representations (ICLR)*, San Diego, CA, USA, May 2015.

[64] M. C. De Paolis Kaluza, P. Joshi, R. Ramola, I. Friedberg, and P. Radivojac, "CAFA 5 Evaluation Data," Zenodo, May 2026, doi: 10.5281/zenodo.20186533. [Online]. Available: https://zenodo.org/records/20186533