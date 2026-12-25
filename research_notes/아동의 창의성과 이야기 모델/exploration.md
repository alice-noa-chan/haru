# Exploration, examples and idea selection

## When do examples, instruction or prior beliefs narrow search?

### Takeaway

An example can make a feature easier to copy. The way a person presents the same evidence can also change what children choose to try. These are task effects. They cannot establish a general childhood advantage in creativity.

### Cited Findings

- Bonawitz and colleagues tested 85 preschoolers aged 48 to 72 months with a toy. After a teacher showed one function, the children tried an average of 4.00 kinds of actions. The means were 5.30 after an interrupted lesson, 5.90 after an apparently accidental discovery and 6.15 without a demonstration. The planned contrast compared the lesson with the other three groups together. The pattern held in the first minute. Children found 0.72 of three other functions after the lesson versus 1.30, 1.20 and 1.15 in the other groups. The authors suggest a learner may reasonably assume a knowledgeable teacher would show everything important. This was a test of exploration with a toy. [Bonawitz et al., 2011, experiment 1, pp. 324–326](https://cocolab.stanford.edu/papers/BonawitzEtAl2011-Cognition.pdf)
- In three studies of invented creatures or toys, seeing examples made participants more likely to include their distinctive features. In experiment 3, the 80 introductory psychology students included a group explicitly asked to diverge. This instruction did not significantly reduce conformity relative to ordinary exposure. The outcome captured feature reuse, which leaves the overall merit of a design open. [Smith, Ward and Schumacher, 1993](https://people.it.tamu.edu/~stevesmith/SmithCreativity/SmithWardSchumacher1993.pdf)
- Four- and five-year-olds and adults saw evidence about how a device worked. When the evidence favored a combination of objects, 63% of children and 22% of adults endorsed one object that worked in combination on the first test repetition. The usual rule that individual objects worked produced no comparable age difference. Adults may have relied more on a familiar assumption. This is one judgment in a causal learning task. The figures are not creativity scores. [Lucas et al., 2014, experiment 1](https://cocosci.princeton.edu/papers/WhenChildrenAreBetter.pdf)

### Inferences

- For Haru, keep story facts fixed and compare a prompt with no example, one example, or several examples using different solutions. Match generation budgets and compare reuse of arbitrary example features against the no-example baseline. Score story facts separately. A high rate of copying the owner of an object can be desirable while copying the example's unrelated ending can signal fixation.
- Add a story where two objects must work together and counterbalance whether single-object or joint solutions fit. The test asks whether the model follows local evidence when a familiar association conflicts with it.

### Gaps

- These studies do not establish that teaching always suppresses creativity or that fewer years of experience explain a general difference between age groups. They do not specify a sampling temperature, a memory architecture or a training objective for Haru.

## Why measure idea generation and selection separately?

### Takeaway

The pool of options and the choice from that pool can respond differently to the same intervention. A focused problem can help idea generation. A rule that rewards originality alone can harm fit.

### Cited Findings

- In a brainstorming experiment, narrowing the problem and asking for creativity rather than personal relevance each improved the creativity of ideas generated. Only the creativity instruction improved the creativity of ideas selected. [Rietzschel, Nijstad and Stroebe, 2014](https://doi.org/10.1080/10400419.2014.901084)
- Across studies, participants tended to choose feasible, desirable ideas at the expense of originality. Explicit emphasis on originality improved that aspect of selection while reducing satisfaction and the rated effectiveness of chosen ideas. The effectiveness ratings do not measure real-world impact. [Rietzschel, Nijstad and Stroebe, 2010](https://pubmed.ncbi.nlm.nih.gov/19267959/)

### Inferences

- Give each method the same number of attempts. Save every candidate. Count distinct meaningful approaches, the fraction that respect known facts, and how often the pool contains at least one fitting and unusual option. Have blind readers rate originality and story fit separately. Count repeated paraphrases of one plan as one approach. Treat automated diversity scores as diagnostic measures.
- Freeze the candidate pool before comparing selection rules. Compare a random choice, highest model probability, and a choice that preserves facts while favoring unusual ideas. Report selection results separately from pool coverage. If the pool has no good option, selection cannot rescue it. If the pool does but the output fails, inspect the scoring rule.

### Gaps

- These experiments support measuring two stages. They do not prove that separate neural modules, a one-way sequence, or a particular balance between novelty and fit will improve a model. A hand-built list of possible endings tests selection only.
