---
name: grant-profitability-analyzer
description: >
  Use this skill when analyzing profitability of Italian public works construction grants (appalti pubblici, gare d'appalto).
  Triggers include: 'computo metrico', 'analisi di profittabilità', 'ribasso', 'prezzi unitari', 'materiale edile',
  'costi lavorazione', 'analisi offerta', 'margini di guadagno', 'difficoltà approvvigionamento'.
  Also use for evaluating bid opportunities, calculating optimal ribassi percentages (20-33% range),
  or assessing material availability and market price comparisons for construction projects.
  Do NOT use for residential renovation quotes, private contracts without computo metrico, or non-Italian projects.
version: 1.0.0
author: mntvsdesign
---

# Grant Profitability Analyzer

## Overview

This skill analyzes Italian public works construction grants by dissecting the **computo metrico** (Bill of Quantities) to determine project profitability. It extracts and classifies major work items, retrieves verified material prices via CUDASO, assesses supply chain complexity and execution difficulty, and calculates optimal bid discounts (ribassi) in the 20-33% range. Output is a strategic profitability report helping construction firms decide whether to bid and at what discount level.

**Primary input**: Computo metrico document (text, PDF, or structured data)
**Primary output**: Profitability analysis report with material classifications, price comparisons, and ribasso recommendations
**Value delivered**: Data-driven bidding decisions with quantified profit margins and risk assessments

## Prerequisites

- **Document**: Computo metrico or BoQ file (PDF, DOCX, CSV, or plain text) from the public tender
- **CUDASO skill**: Must be available for verified Italian construction material prices
- **Web search**: Enabled for market price verification and supply chain intelligence
- **Corpus**: Optional project documents (specifications, drawings, addendums) for context

## Quick Reference

| Scenario | Approach |
|----------|----------|
| Large BoQ with 100+ items | Focus on top 10-15 items by total value (80/20 rule) |
| Missing material specifications | Use web search to identify standard specs for the work category |
| CUDASO price unavailable | Use web search + deductive reasoning from first principles |
| Ambiguous work descriptions | Cross-reference with corpus documents or search standard Italian construction practices |
| Conflicting price sources | Prioritize: CUDASO > official price lists > market indices > web estimates |

## Core Workflow

### Step 1 — Parse and Identify Major Items

Extract the most significant work items from the computo metrico based on total value (quantity × unit price), not just quantity or unit price alone.

**Process:**
1. If document is PDF/image: Use `read_document` or `ocr` tools to extract text
2. Identify columns: codice, descrizione, unita_di_misura, quantita, prezzo_unitario, importo
3. Sort by `importo` (total value) descending
4. Select top 10-15 items covering at least 70% of total project value

**Classification categories for major items:**
- **Strutturali**: Cement, steel (ferro), concrete work, foundations
- **Impiantistici**: Electrical, plumbing, HVAC, fire systems
- **Finiture**: Flooring, painting, fixtures, doors/windows
- **Esterni**: Excavation, paving, landscaping, fencing

### Step 2 — Extract Materials and Classify Supply Chain

For each major item, decompose into constituent materials and classify their supply characteristics.

**Material classification matrix:**

| Attribute | Values | Impact on Bid Strategy |
|-----------|--------|----------------------|
| **Availability** | Standard / Seasonal / Scarce / Import | Scarce/import = higher contingency |
| **Lead Time** | Immediate / 2-4 weeks / 1-3 months / 3+ months | Long lead time = cash flow impact |
| **Price Volatility** | Stable / Moderate / High / Speculative | High volatility = price escalation clause |
| **Supplier Base** | Multiple local / Limited / Single source / Import only | Limited suppliers = negotiation leverage |

**Process:**
1. Parse each item description for material keywords (cemento, acciaio, laterizio, etc.)
2. Use **CUDASO skill** to get verified current prices for Italian construction materials
3. If CUDASO data unavailable, use `mcp__uwot__search_web` for current market prices
4. Apply first-principles reasoning when exact matches unavailable (e.g., price steel rebar as function of raw steel + processing)

### Step 3 — Assess Execution Complexity

Evaluate each major item for construction difficulty and labor intensity.

**Complexity factors:**
- **Technical difficulty**: Standard work vs specialized skills (welding certification, specialized equipment)
- **Labor intensity**: Man-hours per unit of work
- **Weather sensitivity**: Can work proceed year-round or only in dry season?
- **Coordination requirements**: Sequential dependencies, other contractors' work
- **Site constraints**: Access limitations, urban context, environmental restrictions

**Scoring (1-5 scale):**
- 1 = Simple, repetitive, mechanized work
- 3 = Standard construction requiring skilled labor
- 5 = Highly specialized, weather-dependent, tightly sequenced

### Step 4 — Price Analysis and Market Comparison

Compare computo metrico prices against verified market rates to identify profit opportunities.

**Price comparison table format:**

| Item | BoQ Price | CUDASO/Market Price | Variance % | Assessment |
|------|-----------|---------------------|------------|------------|
| Cemento | €85/m³ | €78/m³ | +9% | Favorable |
| Acciaio B450C | €0.92/kg | €0.95/kg | -3% | Unfavorable |

**Assessment rules:**
- **Favorable**: BoQ price ≥ 10% above market → significant profit margin
- **Neutral**: BoQ price within ±10% of market → standard margin achievable
- **Unfavorable**: BoQ price > 10% below market → challenging, may require value engineering

**Use web search to verify** when:
- CUDASO lacks the specific material variant
- Prices seem anomalous (check if they're outdated)
- Regional price variations may apply (Sicily vs Lombardy)

### Step 5 — Calculate Profit Margins with Ribassi

Calculate net profitability after applying typical bid discounts (ribassi).

**Standard ribasso ranges:**
- **Conservative**: 20-22% (safe choice, good for first-time bidders)
- **Aggressive**: 25-28% (competitive, requires cost discipline)
- **Speculative**: 30-33% (high risk, only if significant favorable price variances identified)

**Calculation formula:**
```
Direct Costs = Material Costs + Labor Costs + Equipment Costs
Overhead (15-20%) = Direct Costs × 0.175
Total Cost = Direct Costs + Overhead
BoQ Value = Sum of all item importi

At Ribasso R%:
Offer Price = BoQ Value × (1 - R/100)
Profit Margin = Offer Price - Total Cost
Profit % = (Profit Margin / Offer Price) × 100
```

**Decision thresholds:**
- If Profit % < 3% at 20% ribasso → **DO NOT BID** (too tight)
- If Profit % 3-7% at 25% ribasso → **Cautious bid** (good execution required)
- If Profit % > 7% at 28% ribasso → **Aggressive bid recommended**

### Step 6 — Risk Assessment and Strategic Recommendations

Synthesize findings into actionable bidding strategy.

**Risk matrix:**

| Risk Factor | Low | Medium | High |
|-------------|-----|--------|------|
| Material price volatility | Stable materials, long-term contracts | Seasonal variations, local suppliers | Import-dependent, speculative markets |
| Supply chain | Multiple local sources | Limited suppliers, regional | Single source, long lead times |
| Execution complexity | Repetitive, mechanized | Skilled labor required | Specialized, weather-dependent, sequenced |
| Price variance vs market | ≥10% favorable | ±10% neutral | >10% unfavorable |

**Final recommendation structure:**
1. **Overall assessment**: Bid/No-bid with confidence level
2. **Optimal ribasso range**: Specific percentage recommendation with justification
3. **Key risks**: Top 3 risks with mitigation strategies
4. **Critical items**: Which BoQ items require closest cost control
5. **Opportunities**: Where the project offers above-market margins

## Decision Logic

- IF BoQ contains ≥30% of value in "unfavorable" price items → Recommend conservative ribasso (18-22%) or no-bid
- IF materials classified as "scarce" or "import" ≥3 major items → Add 2-3% contingency to calculated costs
- IF project location is islands (Sardegna, Sicilia) or remote areas → Increase transport costs by 15-25%
- IF execution complexity score average >3.5 → Factor in skilled labor premium (10-15%)
- IF user has corpus files with specifications → Cross-reference BoQ items before price analysis
- IF CUDASO unavailable AND web search yields conflicting prices → Flag uncertainty, provide range, recommend verification
- IF total project value <€100k → Simplified analysis, focus on top 5 items only

## Output Specification

**Format**: Structured markdown report

**Required sections:**
1. **Executive Summary**: Bid/No-bid recommendation with optimal ribasso percentage
2. **Major Items Analysis**: Table of top 10-15 items with classifications
3. **Material Intelligence**: Prices, availability, lead times for key materials
4. **Price Variance Matrix**: BoQ vs market comparison with profit potential
5. **Risk Assessment**: Risk matrix and mitigation strategies
6. **Profitability Scenarios**: 20%, 25%, 30% ribasso scenarios with net margins

**Quality criteria:**
- Every major item has material classification
- Every price comparison cites source (CUDASO, web search, or reasoning)
- Ribasso recommendation includes quantitative justification
- Risk factors have specific mitigation actions
- Report acknowledges data gaps explicitly

## Error Handling

| Error | Likely Cause | Resolution |
|-------|--------------|------------|
| Cannot parse computo metrico | Poor scan quality or non-standard format | Ask user for cleaner document or structured export (CSV/XLSX) |
| CUDASO returns no price data | Material not in database or query malformed | Use web search with "prezzo [materiale] Italia 2024" pattern |
| Major items don't sum to 70% | Too many small items or parsing error | Lower threshold to 50% or manually review item selection |
| All prices unfavorable | Outdated price lists or specialty project | Verify with web search; consider if specialized expertise justifies premium |
| Corpus files conflict with BoQ | Specification changes or different project phase | Flag discrepancies, ask user which document reflects current scope |

## Edge Cases & Gotchas

- **Regional price variations**: Northern Italy (Lombardia, Veneto) typically 10-15% cheaper than Southern Italy or islands due to logistics
- **Seasonal materials**: Asphalt work only executable April-October in most regions; factor storage costs if early procurement needed
- **Union labor requirements**: Public works require CCNL Construction workers; verify labor rates against current national contracts
- **Environmental surcharges**: Some materials (cement, steel) have carbon surcharges not always reflected in base prices
- **Small lots penalty**: Materials for small quantities (<1 ton steel, <10m³ concrete) often cost 20-30% more per unit
- **Price validity**: CUDASO and web prices are point-in-time; for projects >6 months, include escalation factors (2-4% quarterly for volatile materials)
- **Ribasso anomalies**: Some tenders attract 40%+ ribassi due to desperate bidders or hidden cost offsets; recommend staying within 20-33% range for sustainable business

## Reference Files

No bundled references required. This skill relies on:
- **CUDASO skill** for verified Italian construction material prices
- **Web search** for real-time market intelligence
- **Corpus** (user-provided) for project specifications and context

## Changelog

- **1.0.0** — Initial release covering computo metrico analysis, material classification, CUDASO integration, and ribasso calculation
