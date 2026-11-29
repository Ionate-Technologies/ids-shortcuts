# Related work: known dataset flaws and shortcut findings

Tracked in [#13](https://github.com/Ionate-Technologies/ids-shortcuts/issues/13).
Each entry: **citation · finding · implication for this repo**. Citations were checked
against the publisher/DBLP/arXiv listing on 2026-11-29. Claims marked *(abstract)* are
based on the abstract or project page only; read the full paper before quoting numbers.
Add entries in the same format (both of us).

## The datasets

**[S18] Sharafaldin, Habibi Lashkari, Ghorbani (2018).** *Toward Generating a New Intrusion
Detection Dataset and Intrusion Traffic Characterization.* ICISSP 2018.
- The original CIC-IDS2017: 5 weekdays (3–7 July 2017), B-Profile benign traffic, attacks
  scheduled by day, CICFlowMeter flow features. Required citation for any use (UNB page).
- *Implication:* the attack schedule is the reason attack families don't overlap across days,
  which is what makes our `temporal` split hard (docs/data.md#temporal-split-on-cic-ids2017).

**[MS15] Moustafa & Slay (2015).** *UNSW-NB15: a comprehensive data set for network intrusion
detection systems.* MilCIS 2015. Plus Moustafa & Slay (2016), *The evaluation of Network Anomaly
Detection Systems: Statistical analysis of the UNSW-NB15 data set and the comparison with the
KDD99 data set*, Information Security Journal: A Global Perspective.
- Required citations for UNSW-NB15 (phase 5). Features come from Argus/Bro-IDS, not CICFlowMeter.

## CIC-IDS2017 labelling and flow-construction errors

**[E21] Engelen, Rimmer, Joosen (2021).** *Troubleshooting an Intrusion Detection Dataset:
the CICIDS2017 Case Study.* IEEE Security and Privacy Workshops (SPW/WTMC), pp. 7–12.
- Problems in traffic generation, flow construction (CICFlowMeter ends TCP flows after a single
  FIN and ignores RST), feature extraction and labelling. After regenerating, **more than 20% of
  traces were reconstructed or relabelled**. Introduces the "Attempted" label for attack flows
  with no malicious payload. *(project page + abstract)*
- *Implication:* use a corrected release (done, #7). "Attempted" flows are relabelled BENIGN.

**[L22] Liu, Engelen, Lynar, Essam, Joosen (2022).** *Error Prevalence in NIDS datasets: A Case
Study on CIC-IDS-2017 and CSE-CIC-IDS-2018.* IEEE CNS 2022, pp. 254–262.
- Many previously undocumented errors (attack orchestration, feature generation, documentation,
  labelling). Releases a fully recreated dataset with reverse-engineered, published labelling
  logic. Recommends never training on "Attempted" as its own class. *(project page + abstract)*
- *Implication:* **this is our `cicids2017`.** Cite it alongside [S18] and [E21].

**[La22] Lanvin, Gimenez, Han, Majorczyk, Mé, Totel (2022/2023).** *Errors in the CICIDS2017
Dataset and the Significant Differences in Detection Performances It Makes.* CRiSIS 2022,
Springer LNCS (2023). DOI 10.1007/978-3-031-31108-6_2.
- Independent analysis: packet misordering and duplication, attacks that were performed but
  mislabelled. Corrections significantly change supervised detection results. *(abstract)*
- *Implication:* a second, independent confirmation that original-release scores are unreliable.
  TODO: check whether their corrected version is public, as a robustness check.

## Shortcuts, spurious correlations and evaluation pitfalls

**[A22] Arp, Quiring, Pendlebury, Warnecke, Pierazzi, Wressnegger, Cavallaro, Rieck (2022).**
*Dos and Don'ts of Machine Learning in Computer Security.* USENIX Security 2022, pp. 3971–3988.
- Ten pitfalls, common in top-venue security ML papers, including **sampling bias**, **label
  inaccuracy**, **data snooping** (e.g. temporal snooping: training on data from after the test
  data) and **spurious correlations** (artefacts unrelated to the task that separate the classes).
- *Implication:* our `temporal` setup targets data snooping; `shortcut_removal` and phase-4
  attribution target spurious correlations. This is the framing paper for the write-up.

**[F24] Flood, Engelen, Aspinall, Desmet (2024).** *Bad Design Smells in Benchmark NIDS
Datasets.* IEEE EuroS&P 2024, pp. 658–675.
- Manual analysis of seven highly cited NIDS benchmarks finds six recurring "data design
  smells", which correlate with poor data diversity, murky labelling and poorly defined
  generalisation criteria. *(abstract)*
- *Implication:* TODO (Chirag/Devaansh): read the full paper and list which smells apply to
  CIC-IDS2017; any feature-level artefacts they name are candidates for `SHORTCUT_CANDIDATES`.

**[G20] Geirhos, Jacobsen, Michaelis, Zemel, Brendel, Bethge, Wichmann (2020).** *Shortcut
learning in deep neural networks.* Nature Machine Intelligence 2, 665–673.
- General definition of shortcut learning: decision rules that do well on standard benchmarks
  but fail to transfer to more challenging test conditions.
- *Implication:* the vocabulary for the write-up. Our honest splits are the "more challenging
  test conditions".

## Generalisation across datasets / time

**[D20] D'hooge, Wauters, Volckaert, De Turck (2020).** *Inter-dataset generalization strength
of supervised machine learning methods for intrusion detection.* Journal of Information Security
and Applications (Oct 2020; venue per our records, verify before citing).
- Reference scores on CIC-IDS2017 and CSE-CIC-IDS2018: **strong intra-dataset performance does
  not imply inter-dataset generalisation**. *(abstract)*
- *Implication:* motivates `cross_dataset` (phase 5); expect large drops.

**[SLP] Sarhan, Layeghy, Portmann.** *Towards a Standard Feature Set for Network Intrusion
Detection System Datasets.* arXiv:2101.11315 (a journal version exists; verify venue before citing).
- Proposes NetFlow-based feature sets (12 and 43 features) and releases NetFlow versions of
  UNSW-NB15, BoT-IoT, ToN-IoT and CSE-CIC-IDS2018. *(abstract)*
- *Implication:* the obvious candidate for the **shared feature set** in `cross_dataset`
  (docs/data.md#cross-dataset-feature-mapping): NF-UNSW-NB15 vs a NetFlow re-extraction of
  CIC-IDS2017, or a hand-mapped CICFlowMeter↔Argus subset.

## UNSW-NB15 known issues
- TODO (phase 5): collect analyses of UNSW-NB15 artefacts (e.g. TTL-based features such as
  `sttl`/`dttl` reported as near-perfect separators in some work; verify the source before citing).

## How this changes our design
1. **Dataset:** corrected CIC-IDS2017 [L22] instead of the original [S18]; "Attempted" → BENIGN. (#7, done)
2. **Splits:** `temporal` is our data-snooping control [A22]. On CIC-IDS2017 it also tests
   transfer to *unseen attack families*, so temporal is binary-only. (#8, done)
3. **Shortcut candidates:** keep ports + initial window sizes for now. Add features only with
   evidence from probes (#5) or a cited source. Suspects: `min_seg_size_forward`, `Protocol`,
   ICMP fields, `Total TCP Flow Time`.
4. **Cross-dataset:** use a NetFlow-style shared feature set [SLP]; expect weak transfer [D20].
5. **Write-up framing:** shortcut learning [G20] and spurious correlations / data snooping [A22],
   on a dataset whose label noise is already documented [E21, L22, La22].
