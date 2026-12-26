### Results
- **The QT is no longer corrected by default.** The QTc formula selector
  (Morphology & Intervals) gained a **None (raw QT, mouse default)** entry,
  and it is now the default: the `QTc_ms` column stays empty and the raw QT
  is what is reported. Roussel et al. 2016 (J Pharmacol Toxicol Methods
  77:66) fitted 22 mouse QT–RR series and found 12 positive, 6 negative and
  4 non-significant slopes, so a formula with one fixed exponent is as
  likely to add a rate dependence as to remove one; mice also raise their
  heart rate by 30–40 %, against ~300 % in man. Mitchell, Bazett and
  Fridericia are still there for studies that report a QTc — with one
  chosen, the QTc–RR panel says whether it did what it claims. A session
  saved by an earlier version keeps the formula it was analysed with, so
  reopening it reproduces the QTc it showed. QT and QTc are hidden
  everywhere for now anyway (the T end is not yet validated against
  annotated beats), so no reported number changes today.
