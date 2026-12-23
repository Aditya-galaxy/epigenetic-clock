# epigenetic-clock

**Do epigenetic clocks measure what they are used for?** Three strands of work on two public blood
methylation cohorts, GSE40279 (n = 656) and GSE41169 (n = 89). Everything runs from public
accessions; `reproduce` steps are in the Run section.

| | Strand | Headline |
|---|---|---|
| 1 | **Calibration** | A 5.95-year bias that looks like cross-laboratory transfer failure is an age artifact, and it is specific to one clock rather than general |
| 2 | **Causal selection** | Epigenome-wide Mendelian randomisation calls 51% of clock CpGs causal for adult height, a negative control. Without colocalization, naive EWMR appears close to uninformative |
| 3 | **Measurement validity** | The clocks agree moderately about individuals, carry one dominant component but not one latent quantity, and a group difference does not survive adjusting for blood cell composition |

Strand 3 and the companion [reporting audit](https://github.com/Aditya-galaxy/clock-reporting-audit)
are written up as a preprint. Errors found and corrected during the work, including several where a
result moved against this repository's own hypothesis, are kept in the history rather than quietly
fixed; the section headings say so.

---

## Strand 1: calibration

**A DNA methylation age clock reads an outside cohort almost six years too old. That looks like a transfer failure. It is not.**

Trained on 656 blood samples and tested on 89 from a different country and laboratory, the clock predicts ages **5.95 years too high** on average. The obvious conclusion is that clocks do not survive a change of lab. Checking the clock against its own training cohort, split by age, says otherwise:

| Age band | Cohort | n | MAE (years) | Bias (predicted − actual) |
|---|---|---:|---:|---:|
| under 40 | training, cross-validated | 35 | 6.67 [5.51, 7.86] | **+6.67** |
| under 40 | independent | 75 | 6.78 [6.04, 7.57] | **+6.46** |
| 40 and over | training, cross-validated | 621 | 5.13 [4.80, 5.46] | −0.40 |
| 40 and over | independent | 14 | 4.17 [2.76, 5.80] | +3.23 |

The clock over-reads young people by about six and a half years **in both cohorts, by almost the same amount**. The independent cohort is young — 75 of its 89 samples are under 40, against 35 of 656 in training — so what looked like a cross-laboratory failure is mostly the clock regressing young people toward the mean age it was trained on, which is 64.

![Error against age in both cohorts](results/bias_by_age.png)

## What transfers and what does not

| | Training cohort (5-fold CV) | Independent cohort |
|---|---|---|
| MAE | 5.21 years [4.90, 5.54] | 6.37 years [5.69, 7.06] |
| Correlation with age | r = 0.892 | r = 0.920 |
| Bias | — | +5.95 years |

**Ranking transfers; calibration does not.** The correlation with true age is if anything slightly higher on the cohort the clock never saw, so the clock still orders people by age correctly. What fails is the absolute number, and it fails in a direction the training data predicts.

For scale, predicting the training cohort's mean age for every person gives an MAE of 32.74 years, so the clock is doing real work either way.

![Predicted against actual age](results/age_predictions.png)

## Does the age range explain it?

Partly, but not by itself. Restricting the training cohort's cross-validated predictions to the independent cohort's age range (18 to 65) gives MAE 4.96 [4.52, 5.42], which is still better than the 6.37 seen on the independent cohort. Range restriction alone does not close the gap; the age-band table above is what explains it, because the bias is concentrated under 40 where the training data is thinnest.

## Age acceleration in schizophrenia: no evidence here

The independent cohort is 33 controls and 56 schizophrenia patients. Age acceleration (the residual after regressing predicted on chronological age within the cohort) differs by **+1.20 years [−0.37, +2.76]**, controls higher than patients. The interval includes zero, so this sample shows no difference, and the point estimate runs opposite to the usual claim in the literature. With 33 versus 56 people this is underpowered, and the strong age-dependent bias above makes the residual itself unreliable. It is reported because it was measured, not because it settles anything.

## Is this true of clocks in general? No.

The obvious next question is whether any clock that regresses on chronological age does this.
`scripts/run_published_clocks.py` answers it by running six published clocks on the same two
cohorts, using coefficients and transforms from `biolearn` so each is applied as its authors
defined it. Nothing is fitted here: these are published weights on data they did not see. All six
clocks have 100% of their CpGs present in both cohorts, so no result rests on imputed sites.

**On the independent cohort, GSE41169, 89 samples with 75 under 40:**

| Clock | Slope | Bias | Bias under 40 | r |
|---|---:|---:|---:|---:|
| Horvath (2013) | 0.99 | **+0.43** | +0.50 | 0.936 |
| Hannum (2013) | 1.00 | **+0.41** | +0.36 | 0.931 |
| CausAge (Ying 2024) | 0.96 | **−6.33** | −6.16 | 0.921 |
| the elastic net above | — | **+5.95** | +6.46 | 0.920 |

Horvath and Hannum read this cohort almost exactly right. **So the six-year error above is a
property of this clock and the cohort it was trained on, not of age-regressed clocks in general**,
and the claim should not be widened beyond that. A clock trained where only 35 of 656 samples are
under 40 reads young people badly; clocks trained across a wider age range do not.

The second row of the table is the one worth keeping. **CausAge, built from CpGs selected by
epigenome-wide Mendelian randomisation, is the worst calibrated of the three on this cohort**, and
it is off in the opposite direction. Ying et al. showed that existing clocks are not enriched for
causal sites and built ones that are, which changes what a clock measures. On this evidence it
does not change how it calibrates, so causal enrichment and calibration look like separate
problems.

On the training cohort, which spans 19 to 101, every clock compresses toward the middle: slopes
run 0.50 to 0.84, CausAge among them at 0.76. Compression is general. What it does to the bias at
test time depends on the age range of the cohort you apply it to, which is why it shows up here
and not in Horvath or Hannum.

![Error against age for published clocks](results/published_clocks_bias.png)

**Limits of this comparison.** GSE40279 is Hannum's own training cohort, so Hannum's numbers there
are not out-of-sample and must not be read as such. PhenoAge predicts phenotypic rather than
chronological age, so its negative bias is expected and is not a defect. DamAge and AdaptAge are
not chronological-age predictors at all (r = 0.66), so a bias in years is not a meaningful summary
of them, and they are reported only because they were run. 190 of roughly 290,000 test beta values
were missing and filled with the training mean. One cohort pair, one platform, one tissue.

## Reporting standard, assumptions and terminology

The Mendelian randomisation work below is reported against **STROBE-MR** (Skrivankova et al.,
*JAMA* 2021, PMID 34698778, doi 10.1001/jama.2021.18236), the reporting guideline for MR studies.
The items that most often go unstated are stated here.

**Design.** Two-sample Mendelian randomisation. Exposure and outcome associations come from
separate samples, so the standard caveats about sample overlap apply and no individual-level data
is used.

**Exposure.** DNA methylation at clock CpG sites, instrumented by cis-mQTLs from GoDMC
(Min et al., *Nat Genet* 2021) at p < 5e-8.

**Outcomes.** Parental lifespan (Timmers et al. 2019, GWAS Catalog GCST006698); type 2 diabetes
(Xue et al. 2018, GCST006867) as a **positive control outcome**, an ageing-related trait not among
the selection criteria of the clocks under test; adult height (GCST006901) as a **negative control
outcome**, chosen because it is not an ageing phenotype and a causal signal there indicates the
method rather than the biology.

**The three instrumental-variable assumptions, and what is and is not checked.**

| Assumption | Status in this analysis |
|---|---|
| **Relevance**: the instrument associates with the exposure | Checked. Instruments taken at p < 5e-8 have F near 30 or above, so an F > 10 filter excludes nothing and is not presented as though it did. |
| **Independence**: no confounding of instrument and outcome | Assumed, not testable here. European-ancestry samples throughout, which limits but does not remove population stratification. |
| **Exclusion restriction**: the instrument affects the outcome only through the exposure | **Not satisfied in general, and this is the headline finding.** 64% of CpGs tested against lifespan have a single instrument, so MR-Egger and heterogeneity statistics cannot be computed at those sites, and a one-instrument Wald ratio is numerically the SNP-outcome association. The APOE region is the clearest violation and is removed in a declared sensitivity analysis. |

**Estimators.** Wald ratio for a single instrument, inverse-variance weighting for more. Standard
errors use the first-order approximation, which ignores uncertainty in the exposure effect.

**Multiple testing.** Benjamini-Hochberg across CpGs within an outcome. The source work being
compared against used Bonferroni plus colocalization plus Egger-intercept screening, so the
pipelines are not equivalent and the comparison is stated as such rather than as a replication.

**Harmonisation.** Palindromic SNPs are dropped rather than resolved by allele frequency, which
costs power and avoids silently inverting a sign.

**Terminology used in this repository.**

| Term here | Standard term |
|---|---|
| "clock CpGs" | exposures |
| "outcome GWAS" | outcome summary statistics |
| "unassessable" | no instrument available; absence of evidence, not evidence of no effect |
| "circular" | non-independence of the test outcome from the instrument-selection criterion |
| "negative control" | negative control outcome (Lipsitch et al.) |
| "clock agreement" | between-instrument concordance of a derived measure |
| "age acceleration" | residual of predicted on chronological age |

## Which of these CpGs can Mendelian randomisation speak to at all?

Before asking whether a clock is built from causal sites, there is a prior question with a factual
answer: do its CpGs have genetic instruments? `scripts/fetch_mqtls.py` pulls cis-mQTLs from
[GoDMC](http://api.godmc.org.uk) (Min et al., Nature Genetics 2021) at p < 5e-8, which is public
and needs no account, and `scripts/instrument_strength.py` summarises them.

| Clock | CpGs | Instrumented | **Unassessable** | Median instruments | Median best F | Selection |
|---|---:|---:|---:|---:|---:|---|
| Horvath (2013) | 353 | 57.8% | **42.2%** | 1 | 285 | methylation only |
| Hannum (2013) | 71 | 71.8% | **28.2%** | 1 | 306 | methylation only |
| PhenoAge | 513 | 55.2% | **44.8%** | 1 | 357 | methylation only |
| CausAge | 585 | 100.0% | 0.0% | 2 | 694 | MR-selected |
| DamAge | 1089 | 100.0% | 0.0% | 2 | 823 | MR-selected |
| AdaptAge | 999 | 100.0% | 0.0% | 2 | 793 | MR-selected |

**The 100% is not a finding.** Epigenome-wide MR can only select CpGs that have instruments, so
those three columns had to come out that way, and the run is a check that the pipeline does what
it is meant to rather than evidence of anything. Had they come out lower, I would have
misunderstood how those clocks were built.

The informative column is the one next to it. **Between 28% and 45% of the CpGs in the
conventional clocks have no genome-wide significant cis-mQTL**, so MR cannot say anything about
them in either direction. That is absence of evidence, not evidence that a site is not causal, and
it bounds what a comparison of causal enrichment between these clocks can mean: it can only be a
comparison over the assessable part, which is all of one set and roughly 60% of the other.

An F threshold is reported in the script output only to show it does nothing here. Instruments
pulled at p < 5e-8 already have F near 30 or above, so a weak-instrument filter at F > 10 excludes
nothing and should not be presented as though it had.

Taken with the calibration result above, the picture is consistent: the MR-selected clock has
strictly better instruments, roughly twice the median best F, and calibrated worse on the
independent cohort. Causal selection bought one thing and not the other.

**This is the exposure half of an MR, not an MR.** Nothing here estimates an effect of methylation
on anything. That needs outcome GWAS summary statistics, and the obvious source, OpenGWAS, has
required an access token since 1 May 2024.

## The MR itself: methylation on parental lifespan

Exposure is the GoDMC cis-mQTLs above. Outcome is Timmers et al. 2019, lifespan of both parents
combined, from GWAS Catalog GCST006698, streamed and filtered rather than downloaded whole.
Estimators are the Wald ratio for one instrument and inverse-variance weighting for more.

**No individual CpG survives.** Six pass FDR across 2,417 tested, and two of those are
instrumented from chr19 around 45 Mb, which is **APOE**: the strongest and most pleiotropic locus
in human lifespan genetics, acting through Alzheimer's and cardiovascular disease. A cis-mQTL
there tracks lifespan whether or not methylation at that CpG does anything, so those are
horizontal pleiotropy, not causal evidence. The largest, at p = 5e-36 from a single SNP, is one of
them. **With the APOE region removed, nothing passes FDR at all: 0 of 2,403.**

**In aggregate there is a difference, and it survives removing APOE.**

| Set | n | Nominal p < 0.05 | 95% CI | |
|---|---:|---:|---|---|
| MR-selected CpGs | 2,020 | **0.090** | [0.078, 0.103] | excludes 0.05 |
| Conventional-only CpGs | 383 | 0.044 | [0.026, 0.070] | includes 0.05 |

CpGs in CausAge, DamAge and AdaptAge show roughly twice the rate of nominal association with
lifespan expected under the null. CpGs unique to Horvath, Hannum and PhenoAge sit exactly at the
null. Read on before taking that as support for anything.

**The enrichment above is circular, and I checked.** Ying et al. name their eight EWMR outcomes
in their Results, and the first is a "GWAS of lifespan from 512,047 mothers and 500,193 fathers of
European ancestry (Timmers et al.)". That is the same GWAS used here. Their primary trait,
Aging-GIP1, is a genetic principal component of six traits that include father and mother
lifespan.

So this analysis asks whether CpGs selected for association with parental lifespan are associated
with parental lifespan. They are, and that is not evidence of anything. **The table above
confirms that their selection worked, not that their claim holds.**

It is not an instrument-strength artifact, which was the other obvious explanation and is worth
recording because it was ruled out rather than assumed. Their CpGs have much stronger instruments
(median best F 834 against 372), and more power produces more nominal significance for any
outcome. Stratifying by instrument strength leaves the gap intact in every quartile:

| Best-instrument F | MR-selected | Conventional |
|---|---:|---:|
| 26 to 245 | 0.100 (n=451) | 0.032 (n=154) |
| 245 to 731 | 0.086 (n=498) | 0.056 (n=107) |
| 731 to 1,614 | 0.082 (n=547) | 0.052 (n=58) |
| 1,614 to 12,486 | 0.097 (n=537) | 0.044 (n=68) |

**What a non-circular test would need.** Their eight outcomes are lifespan, extreme longevity,
healthspan, frailty index, self-rated health, Aging-GIP1, Aging-GIP1 adjusted for income and
deprivation, and healthy ageing. Any test against those, or against a component of Aging-GIP1, is
circular. They used no disease-specific outcome, so a single age-related disease is the nearest
independent option, though their healthspan outcome is defined as age at first incidence of any
major age-related disease, which overlaps even that. Finding a genuinely independent ageing
outcome is harder than it looks, and that is itself worth knowing before anyone tries.

**Other limits.** 64% of tested CpGs have exactly one usable instrument, so pleiotropy cannot be
checked at those sites by MR-Egger or heterogeneity, and the six-of-2,417 result is what low power
looks like. Standard errors use the first-order approximation, ignoring uncertainty in the
exposure effect. Palindromic SNPs are dropped rather than resolved by frequency, which costs power
and avoids silently flipping a sign. 3,870 of 4,641 instruments were present in the outcome GWAS,
and harmonisation removed more, so the conventional clocks fall from 55-72% instrumented to
45-51% tested.

## Two controls, and what they do to the result above

The lifespan enrichment is circular, so it settles nothing. Two further outcomes test it from
outside: type 2 diabetes (Xue et al. 2018, GCST006867), which is **not** among Ying et al.'s eight
outcomes, and adult height (Wood et al. and UK Biobank, GCST006901), which is not an ageing
phenotype at all and is here as a negative control.

| Outcome | MR-selected | Conventional-only | Fisher | Ratio |
|---|---:|---:|---:|---:|
| Parental lifespan *(selected on)* | 0.091 | 0.044 | **0.0017** | 2.07x |
| Type 2 diabetes | 0.189 | 0.165 | 0.40 | 1.15x |
| **Height (negative control)** | **0.514** | **0.470** | 0.30 | 1.09x |

Rates are the fraction of tested CpGs with nominal p < 0.05, against 0.05 expected under the null.

**Over half of these CpGs show a causal association with height**, and 446 of them survive FDR.
Height is not an ageing phenotype, so this is not a result about ageing. The rate tracks the power
of the outcome GWAS and nothing else: 0.09 for lifespan, whose per-SNP effects are tiny, 0.19 for
type 2 diabetes, 0.51 for height.

The reason is the instrument count. On the height run, 87% of tested CpGs have exactly one usable
instrument (1,010 of 1,158), and a one-instrument Wald ratio has the same p-value as the
SNP-outcome association itself. The 64% quoted earlier is the lifespan run, where fewer CpGs
survive harmonisation against a GWAS with much smaller per-SNP effects; the single-instrument
share is 78% on type 2 diabetes. So "causal
CpG" collapses into "this locus associates with the outcome", which in a well-powered GWAS of a
polygenic trait is a large share of genomically active loci. That is pleiotropy detection, not
causal inference about methylation.

**What survives.** The MR-selected advantage is 2.07x on the outcome Ying et al. selected on, and
1.15x and 1.09x on the two they did not, neither significant. The advantage does not generalise
beyond the selection set. That part is not circular, because neither control outcome is in their
eight.

**What this is not.** It is not evidence that their selection is wrong. Ying et al. used Bonferroni
correction plus colocalization at PP.H4 > 70% plus Egger intercept screening; the pipeline here
uses Benjamini-Hochberg and none of those. So the honest conclusion is narrower and more useful:
**naive epigenome-wide MR, without colocalization, is uninformative about causal CpGs**, because it
says yes to half of them for a trait chosen precisely because it should say no. If anything this is
an argument that their colocalization step is doing the work.

## Do different clocks agree about who is ageing fast?

If a trial reports that a treatment slowed "the epigenetic clock" on two of the five clocks it
measured, one explanation is that the treatment moved some biology and not other biology. Another
is that the clocks disagree about individuals before any treatment is given.

`scripts/clock_agreement.py` measures the second. Age acceleration is the residual of predicted on
chronological age, the standard definition, and the question is how far two clocks agree about who
has a large one.

| | GSE40279 (n=656) | GSE41169 (n=89) |
|---|---:|---:|
| Horvath vs Hannum, Pearson r | **0.61** | **0.36** |
| Horvath vs PhenoAge | 0.53 | 0.47 |
| Hannum vs PhenoAge | 0.56 | 0.69 |
| Median across all 15 pairs | 0.50 | 0.47 |
| **Top-decile overlap, Horvath vs Hannum** | **27 of 66 (J = 0.26)** | **2 of 9 (J = 0.12)** |

The two most used clocks in the field agree on about a quarter of the people they call fastest
ageing, and on the younger cohort rather less. DamAge and AdaptAge correlate at r = -0.62 with
each other, which is by design: they were built to separate damaging from adaptive change.

## One process measured noisily, or different biology?

This is the discriminating question behind Figure 1b of Belsky and Ryan (*Nat Med* 2026): an
intervention can move a clock through aging biology, or through other biology the clock also
responds to. The two worlds make opposite predictions about how the clocks hang together.

`scripts/ensemble_test.py` runs four tests on the clocks that each claim to estimate biological
age: Horvath, Hannum, PhenoAge and CausAge. **DamAge and AdaptAge are excluded from the primary
set and reported separately**, because Ying et al. built them to separate damaging from adaptive
change and they correlate at about -0.6 by construction. Including them rejects unidimensionality
for a reason that is designed in rather than discovered. That choice was made before the result
was seen.

**These four-clock numbers are superseded. Read the eight-clock section below before relying on
them.** They are kept because the correction is only legible beside what it corrects.

| Test | GSE40279 (n=656) | GSE41169 (n=89) |
|---|---|---|
| Variance explained by the first component | 67.2% | 65.0% |
| Components retained by parallel analysis | **1** | **1** |
| Tetrad differences violated (bootstrap CI excludes zero) | **2 of 3** | 1 of 3 |
| Loading congruence across cohorts (Tucker's phi) | **+0.997** | |

**There is one dominant, highly replicable dimension.** Parallel analysis retains a single
component in both cohorts, and the loading pattern is almost identical across them (phi = 0.997,
loadings all between 0.45 and 0.54). On that evidence the clocks are not measuring four different
things.

**But it is not a clean single factor, and averaging does not help.** The rank-one structure that
a single latent factor implies is rejected by the tetrad test in the larger cohort. And on the one
external contrast available, averaging the clocks buys nothing:

| | Cohen's d, 33 controls vs 56 schizophrenia patients |
|---|---:|
| Horvath | -0.395 |
| Hannum | -0.276 |
| PhenoAge | -0.219 |
| CausAge | -0.441 |
| **Ensemble (mean of z-scores)** | **-0.415** (p = 0.062) |
| Gap over the median single clock | +0.080 [-0.094, +0.215] |

Under one-process-plus-independent-noise, averaging four indicators should cancel error and lift
the effect size. The interval includes zero, so no gain is detectable. **This is underpowered**:
n = 89 at d around 0.4, and the interval is also consistent with a gain of +0.2, so this rules
little out on its own. It is reported because it was pre-specified, not because it settles
anything.

**What would explain the combination.** A strong shared dimension that averaging cannot sharpen
would be what you see if the shared variance were not independent error around a true aging
signal but **common method variance**: the same array, the same tissue, the same preprocessing,
and above all the same leukocyte-composition confounding entering every clock. That was the
hypothesis when this section was first written. It is testable, and it is wrong.

### Testing it: leukocyte composition, estimated from purified cells

`scripts/build_cell_reference.py` builds a deconvolution reference from Reinius et al. (2012),
who profiled purified leukocyte populations on the same 450K platform as both cohorts
(GSE35069). Building it from the source accession rather than importing an R package keeps the
chain reproducible. `scripts/estimate_cell_composition.py` then solves for each sample's cell
proportions by non-negative least squares, which is Houseman's constrained projection.

The estimates validate before they are used:

| Check | Result |
|---|---|
| Reference study's own whole blood (n=6) | Gran 56%, CD4T 17%, Mono 7%, CD8T 7%, NK 7%, Bcell 6% |
| Raw weight sum, never constrained to 1 | **1.009** (whole blood), 1.015 and 0.989 (cohorts) |
| Relative reconstruction residual | 0.05 to 0.07 |
| Granulocytes rise with age (expected) | r = +0.122, p = 0.002 (GSE40279) |
| CD8 T cells fall with age (expected) | r = -0.175, p = 6e-06 |
| B cells fall with age (expected) | r = -0.256, p = 3e-11 |

Known age associations are recovered with the right signs without being fitted for, and the
weights sum to one without being made to.

### The result: the hypothesis was wrong, and something more useful is true

| | PC1 variance | Tetrads violated |
|---|---|---|
| Unadjusted, GSE40279 | 67.2% | **2 of 3** |
| Cell-adjusted, GSE40279 | **66.9%** | **0 of 3** |
| Unadjusted, GSE41169 | 65.0% | 1 of 3 |
| Cell-adjusted, GSE41169 | **69.2%** | **0 of 3** |

**The common factor is not cell composition.** PC1 moves by 0.3 points in the larger cohort.
The prediction that it would shrink is refuted.

**But cell composition was what broke the single-factor structure.** Every tetrad violation
disappears after adjustment, in both cohorts. Composition was contributing a second, smaller
dimension on top of the common factor. Once it is removed, the four clocks behave as noisy
measures of exactly one latent quantity.

### How much does the combined score actually move? Less than the structure result implies

The structure result above invites a stronger claim than it can carry: that a factor built
without adjusting for composition is substantially a composition factor. `scripts/factor_divergence.py`
tests that directly, by building the combined score both ways on the same people. Score A follows
the order used by Voloshchuk et al.: residualise each clock on chronological age, then one-factor
analysis. Score B residualises on age and estimated cell proportions first, then runs the same
analysis. Both use principal-axis factoring with Bartlett scores, implemented here rather than
imported.

| Clock set | Cohort | n | r between scores | Quintile changes | Top-decile Jaccard |
|---|---|---:|---:|---:|---:|
| Four | GSE40279 | 656 | **0.963** [0.952, 0.971] | **31%** | 0.67 |
| Four | GSE41169 | 89 | 0.943 [0.899, 0.969] | 34% | 0.80 |
| Six | GSE40279 | 656 | 0.953 [0.940, 0.964] | 34% | 0.61 |
| Six | GSE41169 | 89 | 0.942 [0.897, 0.968] | **42%** | 0.50 |

**The strong claim is not supported, and is withdrawn.** The two scores correlate at 0.94 to
0.96, and the loadings barely move: in GSE40279 no loading shifts by more than 0.055. A factor
built without composition adjustment is not mostly a composition factor. Any population-level
association estimated from one score would be close to the same estimated from the other, so the
Cebu analysis's conclusions are not threatened by where it placed the adjustment.

**What survives is narrower and about individuals, not populations.** The mean absolute shift is
0.22 to 0.27 standard deviations and the maximum exceeds a full standard deviation. Between 31%
and 42% of people change quintile depending on which score is used, and the "fastest ageing" top
decile overlaps by as little as 0.50. Aggregate stability and individual stability are different
properties, and a correlation of 0.96 conceals a third of people moving a rank band.

So the defensible statement is: **a combined epigenetic clock score is robust enough for
population association and not robust enough to rank individuals**, unless composition is handled
before the factor rather than after. That bears on any use that sorts people, a clinical
high-risk group or a public leaderboard included, and not on the regression use the Cebu paper
makes of it.

### What this does to a reported finding

The group comparison in `clock_choice_flips` becomes a worked example. Welch tests, 33 controls
against 56 patients. Differences are controls minus patients, so a positive value means controls
read older:

| Clock | Unadjusted | Cell-adjusted |
|---|---|---|
| Horvath | +1.51 y, p = 0.075 | +1.27 y, p = 0.119 |
| Hannum | +1.13 y, p = 0.191 | +0.60 y, p = 0.421 |
| PhenoAge | +1.08 y, p = 0.285 | +0.68 y, p = 0.465 |
| **CausAge** | **+1.84 y, p = 0.031** | **+1.40 y, p = 0.082** |

Every estimate shrinks, and the one result that cleared p < 0.05 no longer does. (These are four clocks.
DunedinPACE does clear p < 0.05 after the same adjustment, in the other direction: see the seven-clock
table under "Does that disagreement change an answer?") A paper
reporting CausAge alone would have claimed slower epigenetic ageing in schizophrenia; the claim does
not survive adjustment for who was in the blood tube.

**This is not the same as calling it an artefact.** Immune composition shifts with age are part
of ageing, not only a technical nuisance, so cell proportion is partly a mediator and not purely
a confounder. Adjusting for it removes real ageing signal along with any contamination. The
honest reading is that the finding is **attributable to composition**, and whether that
composition change is itself ageing is a separate question this design cannot settle. What it
does establish is that the result is not independent of composition, which is the arm of Belsky
and Ryan's Figure 1b that the commentary warns about.

**With DamAge and AdaptAge included**, parallel analysis retains 2 components and 27 of 45 tetrads
are violated in GSE40279, as expected from their construction. The pre-specified exclusion was
the right call.

## Seven clocks instead of four: one dominant component, but not a single factor

A one-factor model over four indicators is just-identified. In the corrected accounting it has
**two** vanishing-tetrad constraints, not three: a quadruple admits three pairwise differences but
the third is the difference of the other two, so reporting "2 of 3" both overstated the number of
tests and understated the rejection. `scripts/run_more_clocks.py` removes the width limitation by
running more published clocks on the same people.

**The primary wide set is seven clocks, and GrimAge is not one of them.** 7% of GrimAgeV2's CpGs
are absent from GSE40279 entirely; biolearn freezes those at reference medians, so it is the one
indicator with a degraded input. It is also the indicator the earlier two-component reading
rested on: dropping it returns one component in both cohorts. An indicator that flips the verdict
and has a damaged input cannot carry a primary analysis. It is reported as a declared
sensitivity instead.

| Clock set | Cohort | PC1 | Components | Tetrads violated (FDR) | df |
|---|---|---:|---:|---:|---:|
| Four | GSE40279 | 67.2% | 1 | 1 of 2 | 2 |
| **Seven** | GSE40279 | **54.8%** | **1** | **21 of 70** (22/35 quadruples) | 14 |
| **Seven** | GSE41169 | **53.6%** | **1** | **19 of 70** (22/35 quadruples) | 14 |
| Seven + GrimAge | GSE40279 | 50.9% | **2** | 80 of 140 | 20 |
| Seven + GrimAge | GSE41169 | 46.9% | **2** | 57 of 140 | 20 |

Counts are bootstrap tests surviving Benjamini-Hochberg across the family. Without a correction,
5% of this many overlapping intervals exclude zero by construction.

**One dominant component survives a properly over-identified test.** Seven indicators give
fourteen degrees of freedom where four gave two. Parallel analysis retains one component in both
cohorts and the loading pattern replicates at Tucker's phi 0.980. The earlier finding was not an
artefact of width; it holds where the test has power to reject it.

**Rank one is nonetheless rejected.** Twenty-one of seventy tests survive FDR in the larger
cohort, and twenty-two of thirty-five quadruples violate. So the clocks are neither seven
unrelated measurements nor one latent quantity: there is a strong first dimension and reliable
structure beyond it.

**Cell adjustment no longer looks like the explanation.** At four indicators every violation
disappeared after adjusting for leukocyte proportions, which read as composition being the source
of the departure. At seven it moves 21 to 22 in GSE40279, which is nothing. The earlier result
was the behaviour of a nearly saturated model. It drops from 19 to 7 in GSE41169, but that cohort
has 89 people and its intervals are wide.

**What the GrimAge row is doing here.** Adding one clock with 7% of its sites frozen at external
medians takes the verdict from one component to two, in both cohorts. That is worth keeping
visible: a dimensionality conclusion that turns on a single indicator is fragile regardless of
which way it points, and this one happened to point at the more interesting answer.

## Related work: an independent single-factor result, and where this differs

While this section was being written, Voloshchuk and colleagues published a factor analysis
of six epigenetic clocks: "Greater than the sum of its parts: Combining epigenetic clocks to
characterize the association of biological age acceleration and adiposity in young Filipino
adults", *PLoS One* 2026, PMID 43084648, doi 10.1371/journal.pone.0347070, n = 1,745 from the
Cebu Longitudinal Health and Nutrition Survey. It asks the same structural question on a much
larger and entirely different sample, so it is worth setting the two side by side rather than
ignoring it.

**It agrees on the headline, from a different population.**

| | Cebu (PLoS One 2026) | Here |
|---|---|---|
| Sample | 1,745 Filipino adults, 21.7 ± 0.3 years | 656 and 89, wide age range |
| Clocks | 6, in PC and non-PC form | 4 primary, 6 in sensitivity |
| Factors retained | **1** | **1** |
| Basis for that count | eigenvalue > 1 and scree plots | parallel analysis against random data |

Two unrelated cohorts, different clock sets, one dominant factor in both. That is independent
corroboration and should be read as such.

**It also agrees, without setting out to, that pace clocks are not level clocks.** In their PC
analysis "all clocks except for DunedinPACE and GrimAge loaded at 0.78 or higher". DunedinPACE
does not load with the PC level clocks in a 1,745-person cross-section. That is the same split
seen from the trial side, where CALERIE moved DunedinPACE and not PhenoAge or GrimAge in either
their original or PC forms, while COSMOS moved PCPhenoAge and PCGrimAge and not DunedinPACE.
Cross-sectional structure and intervention response point the same way.

**Three things are tested here that are not tested there.**

1. **Unidimensionality is never tested in that paper.** The factor count comes from eigenvalues
   and scree plots. One eigenvalue above 1 is a weaker claim than a rank-one correlation
   structure, and the two can come apart. The tetrad test here addresses rank one directly, and
   rejects it in the larger cohort: 2 of 3 tetrad differences have bootstrap intervals excluding
   zero.
2. **Parallel analysis rather than the Kaiser rule.** Retaining components with eigenvalue above
   1 over-extracts, which is why parallel analysis exists. Both approaches happen to return one
   factor here, so this is a difference in the strength of the evidence rather than in the
   answer.
3. **Cell composition enters at a different point, and the point matters.** In the Cebu analysis,
   clock values are residualised on chronological age, the factor is built from those residuals,
   and leukocyte proportions enter later as covariates in the adiposity regressions. The result
   in the section above is that composition is what breaks the single-factor structure: adjusting
   for it leaves every tetrad violation gone in both cohorts. If that holds, a factor built from
   age-residualised-only values is partly a composition factor, and adjusting for proportions in
   a downstream regression does not remove contamination already built into the factor score.

**Neither study demonstrates the claim in that paper's title.** "Greater than the sum of its
parts" is shown there as the combination being associated with adiposity, not as the combination
outperforming any single clock. That comparison is made directly here, and the ensemble shows no
detectable gain over the median single clock: +0.08, 95% CI [-0.09, +0.22]. That test is
underpowered at n = 89 and settles nothing on its own, but it is the comparison the phrase
implies, and it is not made in either paper.

## Does that disagreement change an answer?

`scripts/clock_choice_flips.py` asks it directly. GSE41169 holds 33 controls and 56 schizophrenia
patients, which has the shape of a trial analysis: one group difference, several clocks, one
conclusion per clock. Differences are controls minus patients.

| Clock | Difference (years) | 95% CI | p | |
|---|---:|---|---:|---|
| Horvath | +1.51 | [-0.14, +3.16] | 0.075 | null |
| Hannum | +1.13 | [-0.49, +2.86] | 0.191 | null |
| PhenoAge | +1.08 | [-0.82, +3.03] | 0.285 | null |
| **CausAge** | **+1.84** | **[+0.26, +3.50]** | **0.031** | **difference** |
| DamAge | +1.08 | [-2.85, +4.93] | 0.591 | null |
| AdaptAge | +1.43 | [-1.92, +4.93] | 0.426 | null |
| the elastic net in this repo | +1.20 | [-0.37, +2.76] | | null |

**Within this set, every estimate points the same way, between +1.1 and +1.8 years, and one clears
p < 0.05.** That does not hold once more clocks are added: see the seven-clock table below.
Nothing about the biology differs between rows. What differs is precision and which side of a
threshold each clock lands on. A paper reporting only CausAge would conclude that schizophrenia
shows slower epigenetic ageing; one reporting only Horvath would conclude it does not.

### All seven clocks: the direction changes too

The table above predates the wide clock set and has no DunedinPACE. `scripts/wide_group_contrast.py`
runs the same contrast on the seven primary clocks. **Differences here are patients minus controls**,
the opposite sign to the table above, in years except for DunedinPACE, which is a pace.

| Clock | Age only | Age and cell proportions |
|---|---|---|
| Horvath | -1.50, p = 0.078 | -1.25, p = 0.124 |
| Horvath skin and blood | -1.37, p = 0.036 | -1.15, p = 0.068 |
| Hannum | -1.09, p = 0.205 | -0.55, p = 0.453 |
| Lin | -0.89, p = 0.403 | -0.73, p = 0.479 |
| PhenoAge | -1.04, p = 0.302 | -0.64, p = 0.487 |
| CausAge | -1.70, p = 0.049 | -1.27, p = 0.118 |
| **DunedinPACE** | **+0.066, p = 0.002** | **+0.055, p = 0.003** |
| GrimAge v2 (sensitivity only) | +4.28, p = 0.0001 | +3.64, p = 0.0005 |

Six clocks put patients younger and DunedinPACE has them ageing faster. DunedinPACE is the only one of
the seven that passes after Holm correction (p = 0.014, and 0.021 with cell proportions). CausAge
differs slightly from the table above because the wide set is computed by a separate pipeline. None of
this is evidence about schizophrenia: smoking and medication are not adjusted for.

This is a lower bound on the problem rather than a measurement of it: one cohort, one comparison,
underpowered at 33 against 56. It shows the conclusion can turn on clock choice, not how often it
does.

## Data

Public Illumina 450K methylation arrays from GEO, both whole blood:

| Role | Accession | n | Ages | Notes |
|---|---|---:|---|---|
| Train | [GSE40279](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279) | 656 | 19 to 101 (mean 64) | Hannum et al. |
| Test | [GSE41169](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE41169) | 89 | 18 to 65 (mean 31.3) | Dutch cohort; 6 samples the depositors marked `used_in_analysis: no` are dropped |

473,034 probes are present in both. The clock uses the 20,000 most variable in the training cohort, chosen without reference to age so the selection cannot leak the target. **No probe was missing from the test cohort**, so nothing had to be filled in and any transfer failure is a genuine one rather than absent measurements.

**What this repository used to contain.** Until this rewrite there was no real data here at all. A
`MethylationCohortGenerator` invented beta values for 500 fictional donors across five tissues, and
the README reported its output as findings: a multi-tissue clock at MAE 7.13 years and r = 0.945, 35
loci mapped to named genes and pathways, and a Yamanaka (OSKM) reprogramming benchmark showing a
12-year age reversal and 98.4% rejuvenation in iPSCs. None of it was measured. The simulator, the
reprogramming module, the interpretability module and all four figures are deleted, and every number
above comes from the two GEO cohorts named in the table. The earlier version is still in the commit
history, at `252d6f3`.

## Method

- Elastic net (l1_ratio 0.5) with the penalty chosen by inner cross-validation; 454 probes receive non-zero weight.
- Within-cohort performance is 5-fold cross-validated, never in-sample.
- Every clock is compared against predicting the training mean age, because a model that cannot beat that is worthless however good its correlation looks.
- Intervals are 95% bootstrap intervals over samples.
- Horvath's logarithmic age transform is implemented but off by default: both cohorts are adults, so it is not needed, and leaving it off keeps one fewer moving part.

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data/raw && cd data/raw
curl -O https://ftp.ncbi.nlm.nih.gov/geo/series/GSE40nnn/GSE40279/matrix/GSE40279_series_matrix.txt.gz
curl -O https://ftp.ncbi.nlm.nih.gov/geo/series/GSE41nnn/GSE41169/matrix/GSE41169_series_matrix.txt.gz
cd ../.. && .venv/bin/python scripts/run_clock.py      # writes results/
.venv/bin/python -m pytest tests -q
```

The download is about 1.4 GB and the first run caches the prepared matrices, so later runs skip it. Tests use a small synthetic series matrix, clearly marked as fake, and check the parser against the quirks of real GEO files (missing values written as `NA`, `null` or an empty field; age buried in any characteristics line; samples without an age).

## Limits

Two cohorts, one tissue, one array platform, one country each. The clock is a quick elastic net on the most variable probes, not a careful reproduction of a published clock, and its within-cohort MAE of 5.21 years is worse than the roughly 3.6 to 3.9 years reported for the Horvath and Hannum clocks. Only 35 training samples are under 40, which is the direct cause of the main finding and also means that finding rests on few people. Nothing here says anything about whether an epigenetic clock measures biological ageing rather than a correlate of it.

## References

Hannum, G. et al. (2013). Genome-wide methylation profiles reveal quantitative views of human aging rates. *Molecular Cell*. Data: GEO GSE40279.

Horvath, S. et al. (2012). Aging effects on DNA methylation modules in human brain and blood tissue. Data: GEO GSE41169.

## Licence

Code: MIT. Data: from GEO, under the terms of the original depositors.
