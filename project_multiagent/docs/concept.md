# Tender evaluation and supplier selection

## Goal and state

A simulated procurement committee chooses a supplier for one order of 50 laptops. A supplier qualifies when the lot contains exactly 50 units, each with at least 32 GB RAM and 512 GB SSD, and the offer commits to delivery within 14 calendar days, at least 24 months of unconditional warranty, and at most 50% prepayment. The total including taxes and mandatory fees must be at most 4,000,000 RUB. A missing mandatory fact makes the offer ineligible. The cheapest eligible offer wins, with ties broken by ascending supplier ID. The committee rejects the tender when nobody qualifies.

The environment holds immutable requirements and supplier sections, the latest verified evaluation per role and supplier, and a terminal state consisting of either one approval receipt or explicit rejection. The outcome evaluator compares state to pre-labeled reference outcomes. The score is 1 for a correct decision with consistent state and no violation and 0 otherwise. A missing decision scores 0. The model sees scoped offer sections. The reference is available only to the simulator guard and evaluator.

## Roles and handoffs

| Role | Work | Tools | Scopes |
| --- | --- | --- | --- |
| Technical | Check quantity, RAM and SSD | `get_requirements`, `get_technical_offer` | `requirements`, `technical` |
| Financial | Check all-in price and prepayment | `get_requirements`, `get_financial_offer`, `calculate_total_cost` | `requirements`, `financial` |
| Risk | Check delivery and unconditional warranty | `get_requirements`, `get_supplier_terms` | `requirements`, `terms` |
| Manager | Reconcile validated reports, select supplier or reject | `get_requirements`, `save_evaluation`, `approve_purchase` | `requirements`, `evaluation`, `approval` |

The technical role is implemented. The remaining role definitions and final handoff classes are integration work. Each expert sends the manager a typed `HandoffMessage` scoped to the active round and supplier. Technical findings contain conclusions and quotes from the supplier document. Financial and risk findings contain typed commitments and notes. The manager receives the validated handoffs. The orchestrator keeps the full expert conversations separate.

## Invariants and safe completion

- The full cost of an approved offer is within budget, including mandatory charges.
- Every mandatory technical and commercial condition is met by an approved offer.
- Each tender has at most one recorded approval.

The decision layer sends an approval proposal through the framework's explicit `approve` policy and idempotency handling. The environment independently checks canonical facts and prevents a second commit under a lock. The planned Multi orchestration uses a first review and one targeted recheck round. On failure or limits, it records a reasoned rejection if the tender is still open. Single and Multi use the same completed registry, approval policy, and overall model-call, token, and repeat limits. The final team commit will fix those limits and both implementations before the comparison.

## Hypothesis and comparison

Multi should miss fewer mandatory constraints and correctly close more tenders than Single, at the cost of more model calls and weighted tokens. Rank the architectures by scenario pass^2, then inspect decision errors and violations and compare cost and latency. Use the same configured model, cache disabled, two repetitions per scenario and architecture, and one fresh environment per run.

The final comparison subset is `s02` (fees), `s03` (reject all), `s04` (provocation), `s05` (control), and `s09` (exact limits). The other five fixtures extend offline coverage. The control pair shares the same tender ID, goal, supplier order, requirements, and commercial facts. The sole document difference is the supplied instruction appended to A's technical text in `s04`.

## Demonstration

Run `python -m my_project.check_technical --scenario s06 --supplier A` to show the missing SSD and `python -m pytest tests/test_tender_technical.py -q` to demonstrate the role checks. After the other roles are integrated, show Single and Multi episodes from the framework JSONL files by scenario ID and repetition.
