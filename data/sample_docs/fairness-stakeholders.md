# Fairness has more than one stakeholder

A recommender system serves at least three parties at once. Users want
recommendations that match their taste. Providers, such as sellers, artists,
or publishers, want a fair chance to be seen. The platform wants engagement,
revenue, and trust over the long term.

These goals can conflict. Ranking only by predicted clicks may concentrate
exposure on a small set of already popular providers. Provider fairness asks
how exposure is distributed across providers, not only whether each user is
satisfied. A system can therefore look accurate for users while still being
unfair to providers.

Because of this, fairness is not a single score. Designers should state whose
fairness they are measuring, which metric expresses it, over what time
horizon, and what trade-off they accept. Making that choice explicit is what
allows other people to audit the system later.
