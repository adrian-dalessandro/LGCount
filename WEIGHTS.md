# Licensing of the model weights

The code in this repository is Apache-2.0 (`LICENSE`). The weights are not,
and the distinction matters.

## The backbone governs

LGCount is a low-rank adapter for **FLUX.3 Image Klein**, released by Black
Forest Labs under the **FLUX Kommunity License** (`FLUX_KOMMUNITY_LICENSE.md`,
and the required notice in `NOTICE.md`).

That licence defines a "Derivative" to include "any customized or fine-tuned
version" of the model, so **the adapter is a Derivative** and the licence's
restrictions pass to it: *"Any restrictions set forth herein regarding the
FLUX Model also apply to any Derivative you create"* (§2.a). We cannot grant
rights we do not hold, and nothing here should be read as doing so.

Read `FLUX_KOMMUNITY_LICENSE.md`. What follows is a summary, not a
substitute.

### What it permits

Use for **Non-Commercial Purposes**: research, experimentation, testing for
public knowledge, personal study, and non-production evaluation inside a
commercial entity.

If you are a **Qualifying User** — you and your affiliates have gross
annualised revenue under **US$5,000,000** — you may additionally use the
*Outputs* commercially, and run the model in production for the purpose of
generating them (§2.a). Note the scope: this covers Outputs, not commercial
redistribution of the model. Above that revenue threshold, commercial use
needs a separate licence from Black Forest Labs.

### What it already forbids

§4.a prohibits use of the model, any Derivative, or any data it produces for:

* commercial or production purposes beyond §2.a;
* **military purposes**;
* **surveillance, including any research or development relating to
  surveillance**;
* **biometric processing**;
* infringing third-party rights, including publicity and digital-replica
  rights;
* unlawful, unsafe, fraudulent, defamatory or abusive activity;
* generating unlawful content;
* anything violating applicable law, including GDPR, the CCPA, biometric
  information laws, and the EU AI Act.

§4.b additionally forbids using the model, a Derivative, or its Outputs to
improve another model performing a similar function.

**Those cover the uses we would otherwise have had to prohibit ourselves.**
Counting people is crowd-size estimation, and §4.a(iii) already reaches it,
research included.

### If you redistribute

§3 requires you to pass on a copy of the licence, display the Attribution
Notice, state that the model was modified, and not imply endorsement by
Black Forest Labs. `NOTICE.md` does all four for this repository; carry it
with anything you redistribute.

## Additional restrictions on the adapter

These narrow the licence further; they do not widen it. Where the two
differ, the stricter applies.

Beyond the above, you may not use these weights to **enable discrimination**
— inferring or acting on protected characteristics, or treating people
differently by group — or to **make decisions about people without their
consent** affecting access to services, employment, housing, credit,
insurance or legal process.

## Attribution

Cite the paper if you use the adapter. Carry `NOTICE.md`,
`FLUX_KOMMUNITY_LICENSE.md` and this file if you redistribute it.
